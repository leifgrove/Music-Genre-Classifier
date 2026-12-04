"""Fine-tune AST on MTG-Jamendo genre tags and classify audio."""
"""Code written by Leif Grove with Copilot to assist"""

from __future__ import annotations

import argparse
import ast
import csv
import os
import random
import tarfile
import tempfile
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader, IterableDataset
from transformers import ASTConfig, AutoFeatureExtractor, ASTForAudioClassification

from audio_pipeline import AudioConfig, AudioPreprocessor


DATASET_ID = "rkstgr/mtg-jamendo"
DEFAULT_AST_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
DEFAULT_CHECKPOINT = Path(__file__).resolve().with_name("mtg_jamendo_ast.pt")
TRAIN_SHARD_COUNT = 200
VALIDATION_SHARD_COUNT = 22


def get_hugging_face_token() -> str | None:
    """Read authentication from the standard Hugging Face environment variable."""
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def load_genre_labels() -> tuple[str, ...]:
    """Read the training split metadata and return its sorted genre vocabulary."""
    metadata_path = hf_hub_download(
        repo_id=DATASET_ID,
        filename="train.tsv",
        repo_type="dataset",
        token=get_hugging_face_token(),
    )
    labels: set[str] = set()
    with open(metadata_path, encoding="utf-8", newline="") as metadata:
        for row in csv.DictReader(metadata, delimiter="\t"):
            labels.update(ast.literal_eval(row["genres"]))
    if not labels:
        raise ValueError(f"No genre labels found in {DATASET_ID}/train.tsv")
    return tuple(sorted(labels))


def read_split_labels(
    split: str,
    labels: tuple[str, ...],
) -> dict[str, torch.Tensor]:
    """Map track IDs to multi-hot genre labels from the Hugging Face TSV."""
    filename = "valid.tsv" if split == "val" else "train.tsv"
    metadata_path = hf_hub_download(
        repo_id=DATASET_ID,
        filename=filename,
        repo_type="dataset",
        token=get_hugging_face_token(),
    )
    label_indices = {label: index for index, label in enumerate(labels)}
    track_labels: dict[str, torch.Tensor] = {}
    with open(metadata_path, encoding="utf-8", newline="") as metadata:
        for row in csv.DictReader(metadata, delimiter="\t"):
            genres = ast.literal_eval(row["genres"])
            if not genres:
                continue
            target = torch.zeros(len(labels), dtype=torch.float32)
            for genre in genres:
                if genre in label_indices:
                    target[label_indices[genre]] = 1.0
            if not target.any():
                continue
            track_labels[row["id"]] = target
    return track_labels


class MTGJamendoDataset(IterableDataset[tuple[torch.Tensor, torch.Tensor]]):
    """Stream audio tar shards and genre targets from the Hugging Face dataset."""

    def __init__(
        self,
        split: str,
        labels: tuple[str, ...],
        audio_processor: AudioPreprocessor,
        max_shards: int | None = None,
    ) -> None:
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'")
        shard_count = TRAIN_SHARD_COUNT if split == "train" else VALIDATION_SHARD_COUNT
        if max_shards is not None and max_shards <= 0:
            raise ValueError("max_shards must be positive")
        self.split = split
        self.labels = labels
        self.shard_ids = list(range(shard_count))
        self.max_shards = max_shards
        self.track_labels = read_split_labels(split, labels)
        self.audio_processor = audio_processor
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        shard_ids = self.shard_ids.copy()
        if self.max_shards is None:
            random.Random(42 + self.epoch).shuffle(shard_ids)
        usable_shards = 0
        for shard_id in shard_ids:
            archive_path = hf_hub_download(
                repo_id=DATASET_ID,
                filename=f"data/{self.split}/{shard_id}.tar",
                repo_type="dataset",
                token=get_hugging_face_token(),
            )
            with tarfile.open(archive_path, mode="r:*") as archive:
                labeled_members = [
                    member
                    for member in archive
                    if member.isfile()
                    and Path(member.name).suffix.lower() == ".opus"
                    and Path(member.name).stem in self.track_labels
                ]
                if not labeled_members:
                    print(
                        f"Skipping MTG-Jamendo {self.split} shard {shard_id}: "
                        "no genre-labeled tracks"
                    )
                    continue
                decoded_in_shard = 0
                for member in labeled_members:
                    track_id = Path(member.name).stem
                    target = self.track_labels[track_id]
                    audio_file = archive.extractfile(member)
                    if audio_file is None:
                        continue
                    temporary_path: Path | None = None
                    try:
                        with tempfile.NamedTemporaryFile(suffix=".opus", delete=False) as audio:
                            temporary_path = Path(audio.name)
                            audio.write(audio_file.read())
                        spectrogram = self.audio_processor.process(temporary_path)
                    except (OSError, RuntimeError, ValueError) as exc:
                        print(f"Skipping undecodable MTG-Jamendo track {track_id}: {exc}")
                        continue
                    finally:
                        if temporary_path is not None:
                            temporary_path.unlink(missing_ok=True)
                    decoded_in_shard += 1
                    yield spectrogram, target
                if decoded_in_shard:
                    usable_shards += 1
                    if self.max_shards is not None and usable_shards >= self.max_shards:
                        break


def build_ast_model(
    labels: tuple[str, ...],
    model_name: str = DEFAULT_AST_MODEL,
    hf_token: str | None = None,
):
    id2label = {index: label for index, label in enumerate(labels)}
    label2id = {label: index for index, label in enumerate(labels)}
    config = ASTConfig.from_pretrained(model_name, token=hf_token)
    config.num_labels = len(labels)
    config.id2label = id2label
    config.label2id = label2id
    config.problem_type = "multi_label_classification"
    model = ASTForAudioClassification.from_pretrained(
        model_name,
        config=config,
        ignore_mismatched_sizes=True,
        token=hf_token,
    )
    model.config.problem_type = "multi_label_classification"
    return model


def evaluate(
    model: ASTForAudioClassification,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    examples = 0
    with torch.no_grad():
        for spectrograms, targets in loader:
            spectrograms = spectrograms.to(device)
            targets = targets.to(device)
            outputs = model(input_values=spectrograms, labels=targets)
            batch_size = targets.size(0)
            total_loss += float(outputs.loss.item()) * batch_size
            predictions = torch.sigmoid(outputs.logits) >= 0.5
            expected = targets >= 0.5
            true_positives += int((predictions & expected).sum().item())
            false_positives += int((predictions & ~expected).sum().item())
            false_negatives += int((~predictions & expected).sum().item())
            examples += batch_size
    if not examples:
        raise ValueError("No MTG-Jamendo validation audio was decoded from the selected shards")
    f1 = (2 * true_positives) / max(
        2 * true_positives + false_positives + false_negatives, 1
    )
    return total_loss / max(examples, 1), f1


def train(
    checkpoint_path: Path,
    epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 1e-5,
    max_train_shards: int | None = None,
    max_validation_shards: int | None = None,
    model_name: str = DEFAULT_AST_MODEL,
) -> None:
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    hf_token = get_hugging_face_token()
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    labels = load_genre_labels()
    feature_extractor = AutoFeatureExtractor.from_pretrained(
        model_name,
        token=hf_token,
    )
    audio_processor = AudioPreprocessor(
        AudioConfig(
            sample_rate=feature_extractor.sampling_rate,
            n_mels=feature_extractor.num_mel_bins,
            target_frames=feature_extractor.max_length,
        ),
        feature_extractor,
    )
    train_dataset = MTGJamendoDataset(
        "train", labels, audio_processor, max_shards=max_train_shards
    )
    validation_dataset = MTGJamendoDataset(
        "val", labels, audio_processor, max_shards=max_validation_shards
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, num_workers=0)
    validation_loader = DataLoader(validation_dataset, batch_size=batch_size, num_workers=0)

    model = build_ast_model(labels, model_name, hf_token=hf_token).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    best_f1 = -1.0
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        train_dataset.set_epoch(epoch)
        model.train()
        loss_sum = 0.0
        examples = 0
        for spectrograms, targets in train_loader:
            spectrograms = spectrograms.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(input_values=spectrograms, labels=targets)
            outputs.loss.backward()
            optimizer.step()
            batch_size_actual = targets.size(0)
            loss_sum += float(outputs.loss.item()) * batch_size_actual
            examples += batch_size_actual

        if not examples:
            raise ValueError("No MTG-Jamendo training audio was decoded from the selected shards")
        validation_loss, validation_f1 = evaluate(model, validation_loader, device)
        train_loss = loss_sum / max(examples, 1)
        print(
            f"epoch {epoch + 1:02d}/{epochs} "
            f"train_loss={train_loss:.4f} validation_loss={validation_loss:.4f} "
            f"validation_micro_f1={validation_f1:.4f}"
        )
        if validation_f1 > best_f1:
            best_f1 = validation_f1
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "labels": list(labels),
                    "model_name": model_name,
                },
                checkpoint_path,
            )
    print(f"Saved best MTG-Jamendo checkpoint to {checkpoint_path}")


class GenreClassifier:
    """Load an AST model fine-tuned on MTG-Jamendo genre annotations."""

    def __init__(
        self,
        checkpoint_path: Path | str = DEFAULT_CHECKPOINT,
        device: str | None = None,
        hf_token: str | None = None,
    ) -> None:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"MTG-Jamendo model checkpoint not found: {checkpoint_path}. "
                "Train it with `python model.py train` first."
            )
        self.device = torch.device(
            device
            or (
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )
        )
        checkpoint = torch.load(
            checkpoint_path, map_location=self.device, weights_only=False
        )
        self.labels = tuple(checkpoint["labels"])
        self.model_name = checkpoint["model_name"]
        hf_token = hf_token or get_hugging_face_token()
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            self.model_name,
            token=hf_token,
        )
        self.audio_processor = AudioPreprocessor(
            AudioConfig(
                sample_rate=self.feature_extractor.sampling_rate,
                n_mels=self.feature_extractor.num_mel_bins,
                target_frames=self.feature_extractor.max_length,
            ),
            self.feature_extractor,
        )
        self.model = build_ast_model(
            self.labels,
            self.model_name,
            hf_token=hf_token,
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device)
        self.model.eval()

    def predict_top_k(
        self,
        spectrogram: torch.Tensor,
        k: int = 10,
    ) -> list[tuple[str, float]]:
        if not 1 <= k <= len(self.labels):
            raise ValueError(f"k must be between 1 and {len(self.labels)}")
        if spectrogram.ndim != 2:
            raise ValueError(
                f"expected a 2D AST spectrogram, got {tuple(spectrogram.shape)}"
            )
        expected_shape = (
            self.audio_processor.target_frames,
            self.audio_processor.n_mels,
        )
        if tuple(spectrogram.shape) != expected_shape:
            raise ValueError(
                f"expected an AST spectrogram with shape {expected_shape}, "
                f"got {tuple(spectrogram.shape)}"
            )
        with torch.no_grad():
            logits = self.model(
                input_values=spectrogram.unsqueeze(0).to(self.device)
            ).logits
            probabilities = torch.sigmoid(logits)[0].cpu().numpy()
        indices = np.argsort(probabilities)[-k:][::-1]
        return [(self.labels[int(index)], float(probabilities[index])) for index in indices]

    def predict(
        self,
        spectrogram: torch.Tensor,
    ) -> tuple[str, float]:
        return self.predict_top_k(spectrogram, k=1)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="fine-tune AST on MTG-Jamendo")
    train_parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    train_parser.add_argument("--epochs", type=int, default=3)
    train_parser.add_argument("--batch-size", type=int, default=4)
    train_parser.add_argument("--learning-rate", type=float, default=1e-5)
    train_parser.add_argument(
        "--max-train-shards",
        type=int,
        help="maximum number of genre-labeled training shards to use",
    )
    train_parser.add_argument(
        "--max-validation-shards",
        type=int,
        help="maximum number of genre-labeled validation shards to use",
    )
    train_parser.add_argument("--model-name", default=DEFAULT_AST_MODEL)

    classify_parser = subparsers.add_parser("classify", help="classify audio with the trained model")
    classify_parser.add_argument("audio", type=Path)
    classify_parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    classify_parser.add_argument("--top-k", type=int, default=10)

    args = parser.parse_args()
    if args.command == "train":
        train(
            args.checkpoint,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            max_train_shards=args.max_train_shards,
            max_validation_shards=args.max_validation_shards,
            model_name=args.model_name,
        )
        return

    classifier = GenreClassifier(args.checkpoint)
    spectrogram = classifier.audio_processor.process(args.audio)
    for label, confidence in classifier.predict_top_k(spectrogram, k=args.top_k):
        print(f"{label}: {confidence:.4f}")


if __name__ == "__main__":
    main()
