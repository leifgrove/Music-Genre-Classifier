"""Prepare user-submitted audio files for music classification."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch
import soundfile as sf
import torchaudio
from torchaudio import transforms as T


SUPPORTED_EXTENSIONS = frozenset({".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus"})


@dataclass(frozen=True)
class AudioConfig:
    """Parameters shared by every example in a classification dataset."""

    sample_rate: int = 16_000
    duration_seconds: float = 10.0
    n_fft: int = 1024
    hop_length: int = 512
    n_mels: int = 128

    @property
    def target_frames(self) -> int:
        return 1 + int(self.sample_rate * self.duration_seconds // self.hop_length)


class AudioPreprocessor:
    """Load untrusted audio and convert it to a fixed-size log-mel tensor."""

    def __init__(self, config: AudioConfig | None = None) -> None:
        self.config = config or AudioConfig()
        if self.config.sample_rate <= 0 or self.config.duration_seconds <= 0:
            raise ValueError("sample_rate and duration_seconds must be positive")
        if self.config.n_fft <= 0 or self.config.hop_length <= 0:
            raise ValueError("n_fft and hop_length must be positive")
        if self.config.n_mels <= 0:
            raise ValueError("n_mels must be positive")
        self._mel_spectrogram = T.MelSpectrogram(
            sample_rate=self.config.sample_rate,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            n_mels=self.config.n_mels,
            power=2.0,
            norm="slaney",
            mel_scale="htk",
        )
        self._to_db = T.AmplitudeToDB(stype="power", top_db=80.0)

    def process(self, path: Path) -> torch.Tensor:
        """Return a ``[1, n_mels, target_frames]`` log-mel spectrogram."""
        waveform = self.process_waveform(path)
        with torch.no_grad():
            spectrogram = self._to_db(self._mel_spectrogram(waveform))
        return self._fit_time_axis(spectrogram)

    def process_waveform(self, path: Path) -> torch.Tensor:
        """Return a normalized mono waveform at the pipeline sample rate."""
        if not path.is_file():
            raise ValueError(f"audio path is not a regular file: {path}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"unsupported audio format: {path.suffix or '<none>'}")

        try:
            audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"could not decode audio file {path}: {exc}") from exc

        if audio.size == 0 or audio.shape[0] == 0:
            raise ValueError(f"audio file contains no samples: {path}")
        waveform = torch.from_numpy(audio.T.copy())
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
        target = self.config.target_frames
        if spectrogram.shape[-1] > target:
            return spectrogram[..., :target]
        if spectrogram.shape[-1] < target:
            return torch.nn.functional.pad(spectrogram, (0, target - spectrogram.shape[-1]))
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
