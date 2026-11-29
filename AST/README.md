# Genrify: music genre classification

Genrify classifies uploaded music into genres. `audio_pipeline.py` converts
audio files into consistent log-mel spectrogram tensors for the classifier.

## Install

```bash
python -m pip install -r requirements.txt
```

## Hugging Face authentication

For gated or private Hugging Face datasets and models, set the standard
`HF_TOKEN` environment variable before running the training or web app:

```bash
export HF_TOKEN="your-hugging-face-token"
python model.py train --epochs 1 --max-train-shards 1 --max-validation-shards 1
```

Do not put the token directly in source files or commit it to version control.

## Process uploads

```bash
python audio_pipeline.py ./uploads ./processed --recursive
```

Supported formats are WAV, MP3, FLAC, OGG, M4A, and OPUS. Audio is decoded with
torchaudio, converted to mono, resampled to 16 kHz, peak-normalized, and
center-cropped or zero-padded to 10 seconds. Each output `.pt` file contains:

- `spectrogram`: a `[1, 128, 313]` log-mel tensor
- `source`: the source path relative to the input directory
- `config`: the preprocessing parameters

The fixed shape lets a classifier batch examples without additional padding.
Use `--sample-rate`, `--duration`, and `--max-bytes` to adjust the defaults.

## Run the web interface

```bash
python -m pip install -r requirements.txt
python app.py
```

Then open <http://127.0.0.1:5001> in a browser. The interface accepts multiple
audio files, processes each upload, and reports the saved `.pt` tensor and its
shape. Temporary uploaded audio is removed after processing; generated tensors
are kept in `processed/`.

The interface uses `model2.py` and its locally fine-tuned GTZAN checkpoint
(`gtzan_ast.pt`) to return the top three genre predictions for each uploaded
file. Train the checkpoint before starting the web app:

```bash
python model2.py train
python app.py
```

## Train on MTG-Jamendo

`rkstgr/mtg-jamendo` is a dataset repository, not a ready-made model. This
project fine-tunes the pretrained AST backbone on its multi-label genre
annotations and saves the result for the app:

```bash
python model.py train --checkpoint mtg_jamendo_ast.pt --epochs 3
```

The audio is stored in 200 training and 22 validation tar shards. Full training
downloads those shards from Hugging Face and may require hundreds of gigabytes
of disk space and substantial time. For a smoke run, limit downloads to the
first shard of each split (roughly 1 GB combined):

```bash
python model.py train --epochs 1 --max-train-shards 1 --max-validation-shards 1
```

After training, classify a file from the command line with:

```bash
python model.py classify path/to/audio.wav --top-k 10
```

An internet connection or a populated Hugging Face cache is required for the
dataset shards and pretrained AST weights. Start `app.py` after the checkpoint
has been created.

## Train on GTZAN

`model2.py` fine-tunes AST as a single-label classifier on a local GTZAN
directory. Point it at either the `genres/` or `genres_original/` directory,
or its parent directory;
each genre folder should contain its audio files (`.au`, `.wav`, `.mp3`, `.flac`,
or `.ogg`):

```bash
python model2.py train --epochs 10 --batch-size 4
python model2.py classify path/to/audio.wav
```

By default, training uses
`/Users/leifgrove/Public/Music-Genre-Classifier/AST/Data/genres_original`.
Pass a different dataset directory as the positional argument when needed.

Training saves the best validation-accuracy checkpoint as `gtzan_ast.pt`.
Training and validation clips are split per genre using a fixed seed by default;
set `--validation-fraction` or `--seed` to change the split. Pretrained AST
weights are downloaded from Hugging Face if they are not already cached.

### macOS OpenMP runtime error

If training aborts with `OMP: Error #15` about `libomp.dylib` already being
initialized, use a dedicated environment rather than allowing duplicate
OpenMP runtimes to load into the same process. For example:

```bash
conda create -n music-genre-ast python=3.13
conda activate music-genre-ast
python -m pip install -r requirements.txt
python model2.py train --epochs 1
```

Avoid mixing this project's PyTorch packages with packages from another
environment, and do not set `KMP_DUPLICATE_LIB_OK=TRUE`: that suppresses the
error but can cause crashes or incorrect results. Use `--epochs 1` to request one training epoch. The default dataset directory
is `/Users/leifgrove/Public/Music-Genre-Classifier/AST/Data/genres_original`.
