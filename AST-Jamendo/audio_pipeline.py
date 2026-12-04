"""Prepare user-submitted audio files for music classification."""
"""Code written by Leif A. Grove and Copilot was used to correct errors and assist$"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch
import torchaudio


SUPPORTED_EXTENSIONS = frozenset({".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus"})
AST_FEATURE_MEAN = -4.2677393
AST_FEATURE_STD = 4.5689974
AST_FEATURE_FRAMES = 1024


@dataclass(frozen=True)
class AudioConfig:
    """Parameters shared by AST log-mel spectrogram preprocessing."""

    sample_rate: int = 16_000
    duration_seconds: float = 10.0
    frame_length_ms: float = 25.0
    frame_shift_ms: float = 10.0
    n_mels: int = 128
    target_frames: int = AST_FEATURE_FRAMES


class AudioPreprocessor:
    """Decode audio and convert it to AST-compatible log-mel features."""

    def __init__(self, config: AudioConfig | None = None, feature_extractor=None) -> None:
        self.config = config or AudioConfig()
        if self.config.sample_rate <= 0 or self.config.duration_seconds <= 0:
            raise ValueError("sample_rate and duration_seconds must be positive")
        if self.config.frame_length_ms <= 0 or self.config.frame_shift_ms <= 0:
            raise ValueError("frame_length_ms and frame_shift_ms must be positive")
        if self.config.n_mels <= 0 or self.config.target_frames <= 0:
            raise ValueError("n_mels and target_frames must be positive")
        self.n_mels = getattr(feature_extractor, "num_mel_bins", self.config.n_mels)
        self.target_frames = getattr(
            feature_extractor, "max_length", self.config.target_frames
        )
        self.feature_mean = getattr(feature_extractor, "mean", AST_FEATURE_MEAN)
        self.feature_std = getattr(feature_extractor, "std", AST_FEATURE_STD)
        self.do_normalize = getattr(feature_extractor, "do_normalize", True)
        extractor_sample_rate = getattr(feature_extractor, "sampling_rate", self.config.sample_rate)
        if self.config.sample_rate != extractor_sample_rate:
            raise ValueError(
                f"sample_rate must match the AST feature extractor ({extractor_sample_rate})"
            )

    def process(self, path: Path) -> torch.Tensor:
        """Return a normalized AST spectrogram with shape ``[target_frames, n_mels]``."""
        waveform = self.process_waveform(path)
        return self.to_spectrogram(waveform)

    def to_spectrogram(self, waveform: torch.Tensor) -> torch.Tensor:
        """Convert a mono waveform at the configured rate to AST model features."""
        with torch.no_grad():
            spectrogram = torchaudio.compliance.kaldi.fbank(
                waveform,
                sample_frequency=self.config.sample_rate,
                frame_length=self.config.frame_length_ms,
                frame_shift=self.config.frame_shift_ms,
                window_type="hanning",
                num_mel_bins=self.n_mels,
            )
            spectrogram = self._fit_time_axis(spectrogram)
            if self.do_normalize:
                spectrogram = (spectrogram - self.feature_mean) / (
                    self.feature_std * 2
                )
        
        return spectrogram

    def process_waveform(self, path: Path) -> torch.Tensor:
        """Return a normalized mono waveform at the pipeline sample rate."""
        if not path.is_file():
            raise ValueError(f"audio path is not a regular file: {path}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"unsupported audio format: {path.suffix or '<none>'}")

        try:
            waveform, sample_rate = torchaudio.load(str(path))
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"could not decode audio file {path}: {exc}") from exc

        if waveform.numel() == 0 or waveform.shape[1] == 0:
            raise ValueError(f"audio file contains no samples: {path}")
        waveform = waveform.float()
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sample_rate != self.config.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform, sample_rate, self.config.sample_rate
            )

        target_samples = round(self.config.sample_rate * self.config.duration_seconds)
        waveform = waveform[:, :target_samples]
        if waveform.shape[1] < target_samples:
            waveform = torch.nn.functional.pad(waveform, (0, target_samples - waveform.shape[1]))

        peak = waveform.abs().max()
        if peak > 0:
            waveform = waveform / peak

        return waveform

    def _fit_time_axis(self, spectrogram: torch.Tensor) -> torch.Tensor:
        target = self.target_frames
        if spectrogram.shape[0] > target:
            return spectrogram[:target]
        if spectrogram.shape[0] < target:
            return torch.nn.functional.pad(
                spectrogram, (0, 0, 0, target - spectrogram.shape[0])
            )
        return spectrogram


def iter_audio_files(input_path: Path, recursive: bool = False) -> Iterable[Path]:
    """Yield supported files from an upload file or directory."""
    if input_path.is_file():
        yield input_path
        return
    if not input_path.is_dir():
        raise ValueError(f"input path does not exist: {input_path}")
    pattern = "**/*" if recursive else "*"
    yield from sorted(
        path
        for path in input_path.glob(pattern)
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def save_processed(
    processor: AudioPreprocessor,
    input_path: Path,
    output_dir: Path,
    recursive: bool = False,
    max_bytes: int = 100 * 1024 * 1024,
) -> int:
    """Process files and save tensors plus provenance metadata as ``.pt`` files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for path in iter_audio_files(input_path, recursive):
        if path.stat().st_size > max_bytes:
            raise ValueError(f"audio file exceeds the {max_bytes} byte limit: {path}")
        tensor = processor.process(path)
        relative = path.name if input_path.is_file() else path.relative_to(input_path)
        destination = output_dir / relative.with_suffix(".pt")
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "spectrogram": tensor,
                "source": str(relative),
                "config": asdict(processor.config),
            },
            destination,
        )
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="uploaded audio file or directory")
    parser.add_argument("output_dir", type=Path, help="directory for classification tensors")
    parser.add_argument("--recursive", action="store_true", help="scan nested directories")
    parser.add_argument("--sample-rate", type=int, default=AudioConfig.sample_rate)
    parser.add_argument("--duration", type=float, default=AudioConfig.duration_seconds)
    parser.add_argument("--max-bytes", type=int, default=100 * 1024 * 1024)
    args = parser.parse_args()

    config = AudioConfig(sample_rate=args.sample_rate, duration_seconds=args.duration)
    count = save_processed(
        AudioPreprocessor(config),
        args.input,
        args.output_dir,
        recursive=args.recursive,
        max_bytes=args.max_bytes,
    )
    print(f"Processed {count} audio file(s) into {args.output_dir}")


if __name__ == "__main__":
    main()
