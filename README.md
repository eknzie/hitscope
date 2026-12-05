# HitScope

HitScope predicts a song's Spotify popularity score (0 to 100) from its audio and lyrics, and explains which features pushed each prediction up or down.

## Requirements

- macOS on Apple silicon (tested on a MacBook Pro with an M4 chip). The MERT and lyric models use PyTorch's `mps` device.
- Python 3.11
- System libraries: `ffmpeg` (audio decoding and Whisper) and `libomp` (LightGBM)
- Python packages, listed in `requirements.txt`: numpy, pandas, pyarrow, scipy, scikit-learn, librosa, soundfile, joblib, tqdm, matplotlib, jupyter, torch, torchaudio, transformers, nnAudio, sentence-transformers, lightgbm, shap, gradio, mlx-whisper

## Setup

```bash
brew install ffmpeg libomp
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

The project uses the Music4All database, which is not included in this repository. Request it from its authors, then unzip it into `data/music4all/` so that the `.csv` tables, `audios/` and `lyrics/` sit directly inside that folder.

## How to run

Run these from the repository's top folder, in order. Prefix long runs with `caffeinate -i` so the Mac does not sleep.

```bash
# 1. Clean the data, sample 20,000 songs, and split them into train/validation/test sets by artist
python src/prepare_data.py

# 2. Extract features (each script saves its results to cache/ and skips work already done)
python src/extract_audio.py       # basic audio features with librosa (about 10 minutes)
python src/extract_mert.py        # MERT audio embeddings (the slowest step; several hours)
python src/extract_lyrics.py      # lyric embeddings and counts

# 3. Train and evaluate baseline models (scores on the validation set)
python src/preliminary_baselines.py
python src/preliminary_audio.py

# 4. Train the prototype model, then predict
python src/prototype.py --train
python src/prototype.py --check-val 3                                   # check on 3 validation songs
python src/prototype.py path/to/song.mp3 --year 2015 --length-sec 210   # predict any MP3
```

`extract_audio.py` and `extract_mert.py` accept `--limit N` to time a short test run first.

## Where the code is

| File | Purpose |
| --- | --- |
| `src/config.py` | Paths and settings shared by every script (sample size, model names) |
| `src/prepare_data.py` | Data loading, cleaning, sampling and the train/validation/test split |
| `src/features.py` | Every feature calculation, shared by training and inference |
| `src/extract_audio.py`, `src/extract_mert.py`, `src/extract_lyrics.py` | Feature extraction for the whole dataset |
| `src/dataset.py` | Loads saved features, builds the model's input table, and scores predictions |
| `src/preliminary_baselines.py`, `src/preliminary_audio.py` | Baseline and first popularity models (training) |
| `src/prototype.py` | Training, inference and a command-line demo of the current model |

## Reference

This project uses the Music4All database. Any use of its data or of results from this project must cite:

> Igor André Pegoraro Santana, Fabio Pinhelli, Juliano Donini, Leonardo Catharin, Rafael Biazus Mangolin, Yandre Maldonado e Gomes da Costa, Valéria Delisandra Feltrim, and Marcos Aurélio Domingues. Music4All: A New Music Database and its Applications. In: *27th International Conference on Systems, Signals and Image Processing (IWSSIP 2020)*, 2020, Niterói, Brazil, pp. 399–404.

```bibtex
@inproceedings{santana2020music4all,
  author    = {Santana, Igor Andr{\'e} Pegoraro and Pinhelli, Fabio and Donini, Juliano and Catharin, Leonardo and Mangolin, Rafael Biazus and da Costa, Yandre Maldonado e Gomes and Feltrim, Val{\'e}ria Delisandra and Domingues, Marcos Aur{\'e}lio},
  title     = {Music4All: A New Music Database and its Applications},
  booktitle = {27th International Conference on Systems, Signals and Image Processing (IWSSIP 2020)},
  address   = {Niter{\'o}i, Brazil},
  pages     = {399--404},
  year      = {2020}
}
```
