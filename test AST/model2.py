"""Fine-tune AST on the folder-based GTZAN music genre dataset."""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import librosa
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import ASTConfig, AutoFeatureExtractor, ASTForAudioClassification


DEFAULT_AST_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
DEFAULT_CHECKPOINT = Path(__file__).resolve().with_name("gtzan_ast.pt")
SAMPLE_RATE = 16_000
DURATION_SECONDS = 10
AUDIO_EXTENSIONS = frozenset({".au", ".flac", ".mp3", ".ogg", ".wav"})


def get_hugging_face_token() -> str | None:
    """Read authentication from the standard Hugging Face environment variable."""
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def find_dataset_root(data_dir: Path) -> Path:
    """Accept a GTZAN root or its ``genres``/``genres_original`` subdirectory."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"GTZAN directory not found: {data_dir}")
    for name in ("genres", "genres_original"):
        genres_dir = data_dir / name
        if genres_dir.is_dir():
            return genres_dir
    return data_dir


def load_samples(data_dir: Path) -> tuple[tuple[str, ...], list[tuple[Path, int]]]:
    """Collect audio files from one subdirectory per genre."""
    root = find_dataset_root(data_dir)
    genre_dirs = sorted(path for path in root.iterdir() if path.is_dir())
    samples: list[tuple[Path, int]] = []
    labels: list[str] = []
    for genre_dir in genre_dirs:
        audio_files = sorted(
            path
            for path in genre_dir.iterdir()
            if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
        )
        if audio_files:
            labels.append(genre_dir.name)
            samples.extend((path, len(labels) - 1) for path in audio_files)

    if len(labels) < 2:
        raise ValueError(
            f"Expected at least two genre folders containing audio files in {root}"
        )
    return tuple(labels), samples


def split_samples(
    labels: tuple[str, ...],
    samples: list[tuple[Path, int]],
    validation_fraction: float,
    seed: int,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Create a deterministic stratified train/validation split."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    by_label: list[list[tuple[Path, int]]] = [[] for _ in labels]
    for sample in samples:
        by_label[sample[1]].append(sample)

    rng = random.Random(seed)
    training: list[tuple[Path, int]] = []
    validation: list[tuple[Path, int]] = []
    for label, genre_samples in zip(labels, by_label):
        if len(genre_samples) < 2:
            raise ValueError(
                f"Genre {label!r} needs at least two audio files for a train/validation split"
            )
        rng.shuffle(genre_samples)
        validation_count = min(
            len(genre_samples) - 1,
            max(1, round(len(genre_samples) * validation_fraction)),
        )
        training.extend(genre_samples[:-validation_count])
        validation.extend(genre_samples[-validation_count:])

    rng.shuffle(training)
    rng.shuffle(validation)
    return training, validation


class GTZANDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Load fixed-length audio clips and integer genre labels."""

    def __init__(
        self,
        samples: list[tuple[Path, int]],
        feature_extractor,
        training: bool,
    ) -> None:
        self.samples = samples
        self.feature_extractor = feature_extractor
        self.training = training

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        path, label = self.samples[index]
        try:
            waveform, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"Could not decode GTZAN audio file {path}: {exc}") from exc
        if waveform.size == 0:
            raise ValueError(f"GTZAN audio file contains no samples: {path}")

        clip_length = SAMPLE_RATE * DURATION_SECONDS
        if waveform.size > clip_length:
            if self.training:
                start = random.randint(0, waveform.size - clip_length)
            else:
                start = (waveform.size - clip_length) // 2
            waveform = waveform[start : start + clip_length]
        elif waveform.size < clip_length:
            waveform = np.pad(waveform, (0, clip_length - waveform.size))

        peak = np.max(np.abs(waveform))
        if peak > 0:
            waveform = waveform / peak
        features = self.feature_extractor(
            waveform,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
        )["input_values"].squeeze(0)
        return features, torch.tensor(label, dtype=torch.long)


def build_ast_model(
    labels: tuple[str, ...],
    model_name: str = DEFAULT_AST_MODEL,
    hf_token: str | None = None,
) -> ASTForAudioClassification:
    id2label = {index: label for index, label in enumerate(labels)}
    label2id = {label: index for index, label in enumerate(labels)}
    config = ASTConfig.from_pretrained(model_name, token=hf_token)
    config.num_labels = len(labels)
    config.id2label = id2label
    config.label2id = label2id
    config.problem_type = "single_label_classification"
    return ASTForAudioClassification.from_pretrained(
        model_name,
        config=config,
        ignore_mismatched_sizes=True,
        token=hf_token,
    )


def evaluate(
    model: ASTForAudioClassification,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    examples = 0
    with torch.no_grad():
        for input_values, targets in loader:
            input_values = input_values.to(device)
            targets = targets.to(device)
            outputs = model(input_values=input_values, labels=targets)
            batch_size = targets.size(0)
            loss_sum += float(outputs.loss.item()) * batch_size
            correct += int((outputs.logits.argmax(dim=1) == targets).sum().item())
            examples += batch_size
    if not examples:
        raise ValueError("The GTZAN validation split contains no audio files")
    return loss_sum / examples, correct / examples


def train(
    data_dir: Path,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    epochs: int = 10,
    batch_size: int = 4,
    learning_rate: float = 1e-5,
    validation_fraction: float = 0.2,
    seed: int = 42,
    model_name: str = DEFAULT_AST_MODEL,
) -> None:
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    labels, samples = load_samples(data_dir)
    training_samples, validation_samples = split_samples(
        labels, samples, validation_fraction, seed
    )

    hf_token = get_hugging_face_token()
    feature_extractor = AutoFeatureExtractor.from_pretrained(
        model_name,
        token=hf_token,
    )
    training_loader = DataLoader(
        GTZANDataset(training_samples, feature_extractor, training=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    validation_loader = DataLoader(
        GTZANDataset(validation_samples, feature_extractor, training=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    model = build_ast_model(labels, model_name, hf_token=hf_token).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1.0

    print(
        f"Training on {len(training_samples)} clips across {len(labels)} genres; "
        f"validating on {len(validation_samples)} clips using {device}"
    )
    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        examples = 0
        for input_values, targets in training_loader:
            input_values = input_values.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(input_values=input_values, labels=targets)
            outputs.loss.backward()
            optimizer.step()
            batch_examples = targets.size(0)
            loss_sum += float(outputs.loss.item()) * batch_examples
            examples += batch_examples

        validation_loss, validation_accuracy = evaluate(
            model, validation_loader, device
        )
        train_loss = loss_sum / examples
        print(
            f"epoch {epoch + 1:02d}/{epochs} "
            f"train_loss={train_loss:.4f} validation_loss={validation_loss:.4f} "
            f"validation_accuracy={validation_accuracy:.4f}"
        )
        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "labels": list(labels),
                    "model_name": model_name,
                },
                checkpoint_path,
            )
    print(f"Saved best GTZAN checkpoint to {checkpoint_path}")


class GenreClassifier:
    """Load a GTZAN-fine-tuned AST checkpoint for single-label prediction."""

    def __init__(
        self,
        checkpoint_path: Path | str = DEFAULT_CHECKPOINT,
        device: str | None = None,
    ) -> None:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"GTZAN checkpoint not found: {checkpoint_path}. "
                "Train it with `python model2.py train DATA_DIR` first."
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
        hf_token = get_hugging_face_token()
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            self.model_name,
            token=hf_token,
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
        audio_path: Path,
        k: int = 3,
    ) -> list[tuple[str, float]]:
        if not 1 <= k <= len(self.labels):
            raise ValueError(f"k must be between 1 and {len(self.labels)}")
        try:
            waveform, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"Could not decode audio file {audio_path}: {exc}") from exc
        if waveform.size == 0:
            raise ValueError(f"Audio file contains no samples: {audio_path}")
        clip_length = SAMPLE_RATE * DURATION_SECONDS
        if waveform.size > clip_length:
            start = (waveform.size - clip_length) // 2
            waveform = waveform[start : start + clip_length]
        elif waveform.size < clip_length:
            waveform = np.pad(waveform, (0, clip_length - waveform.size))
        peak = np.max(np.abs(waveform))
        if peak > 0:
            waveform = waveform / peak
        inputs = self.feature_extractor(
            waveform,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = self.model(
                input_values=inputs["input_values"].to(self.device)
            ).logits
            probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
        indices = np.argsort(probabilities)[-k:][::-1]
        return [
            (self.labels[int(index)], float(probabilities[index]))
            for index in indices
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="fine-tune AST on GTZAN")
    train_parser.add_argument(
        "data_dir",
        type=Path,
        help="directory containing genre folders, or a GTZAN root with a genres/ folder",
    )
    train_parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    train_parser.add_argument("--epochs", type=int, default=10)
    train_parser.add_argument("--batch-size", type=int, default=4)
    train_parser.add_argument("--learning-rate", type=float, default=1e-5)
    train_parser.add_argument("--validation-fraction", type=float, default=0.2)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--model-name", default=DEFAULT_AST_MODEL)

    classify_parser = subparsers.add_parser(
        "classify", help="classify an audio file with the trained GTZAN model"
    )
    classify_parser.add_argument("audio", type=Path)
    classify_parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    classify_parser.add_argument("--top-k", type=int, default=3)

    args = parser.parse_args()
    if args.command == "train":
        train(
            args.data_dir,
            checkpoint_path=args.checkpoint,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            validation_fraction=args.validation_fraction,
            seed=args.seed,
            model_name=args.model_name,
        )
        return

    classifier = GenreClassifier(args.checkpoint)
    for label, confidence in classifier.predict_top_k(args.audio, k=args.top_k):
        print(f"{label}: {confidence:.4f}")


if __name__ == "__main__":
    main()
