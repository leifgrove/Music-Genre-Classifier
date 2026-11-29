"""Flask web interface for the audio preprocessing pipeline."""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from flask import Flask, render_template, request
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from audio_pipeline import AudioConfig, AudioPreprocessor, SUPPORTED_EXTENSIONS

if TYPE_CHECKING:
    from model2 import GenreClassifier


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
PROCESSED_DIR = BASE_DIR / "processed"
MAX_UPLOAD_BYTES = 100 * 1024 * 1024


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    app.config["UPLOAD_FOLDER"] = UPLOAD_DIR
    app.config["PROCESSED_FOLDER"] = PROCESSED_DIR
    processor = AudioPreprocessor(AudioConfig())
    from model2 import GenreClassifier

    classifier = GenreClassifier()

    @app.get("/")
    def index():
        return render_template("index.html", max_upload_mb=MAX_UPLOAD_BYTES // (1024 * 1024))

    @app.post("/process")
    def process_uploads():
        files = [file for file in request.files.getlist("audio") if file.filename]
        if not files:
            return render_template(
                "index.html",
                error="Choose at least one audio file to process.",
                max_upload_mb=MAX_UPLOAD_BYTES // (1024 * 1024),
            ), 400

        results: list[dict[str, object]] = []
        errors: list[str] = []
        for file in files:
            try:
                results.append(_process_upload(file, processor, classifier, app))
            except ValueError as exc:
                errors.append(str(exc))
        return render_template(
            "index.html",
            results=results,
            errors=errors,
            max_upload_mb=MAX_UPLOAD_BYTES // (1024 * 1024),
        ), 400 if errors and not results else 200

    return app


def _process_upload(
    file: FileStorage,
    processor: AudioPreprocessor,
    classifier: GenreClassifier,
    app: Flask,
) -> dict[str, object]:
    original_name = secure_filename(file.filename or "")
    suffix = Path(original_name).suffix.lower()
    if not original_name or suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"{file.filename or 'Unnamed file'} is not a supported audio format.")

    token = secrets.token_hex(12)
    temporary_path = Path(app.config["UPLOAD_FOLDER"]) / f"{token}{suffix}"
    output_path = Path(app.config["PROCESSED_FOLDER"]) / f"{token}.pt"
    temporary_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        file.save(temporary_path)
        if temporary_path.stat().st_size > app.config["MAX_CONTENT_LENGTH"]:
            raise ValueError(
                f"{original_name} exceeds the {app.config['MAX_CONTENT_LENGTH'] // (1024 * 1024)} MB limit."
            )
        spectrogram = processor.process(temporary_path)
        waveform = processor.process_waveform(temporary_path)
        torch.save(
            {
                "spectrogram": spectrogram,
                "waveform": waveform,
                "source": original_name,
                "config": processor.config.__dict__,
            },
            output_path,
        )
        genres = classifier.predict_top_k(temporary_path, k=3)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"Could not process {original_name}: {exc}") from exc
    finally:
        temporary_path.unlink(missing_ok=True)

    return {
        "name": original_name,
        "output": output_path.name,
        "shape": " × ".join(str(value) for value in spectrogram.shape),
        "genres": genres,
    }


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5002, debug=False)
