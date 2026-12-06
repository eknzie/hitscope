# HitScope

## Requirements

- macOS on Apple silicon (tested on a MacBook Pro with an M4 chip). The MERT and lyric models use PyTorch's `mps` device.
- Python 3.11
- System libraries: `ffmpeg` (audio decoding and Whisper) and `libomp` (LightGBM)
- Python packages, listed in `requirements.txt`: numpy, pandas, pyarrow, scipy, scikit-learn, librosa, soundfile, joblib, tqdm, matplotlib, jupyter, torch, torchaudio, transformers, nnAudio, sentence-transformers, lightgbm, shap, gradio, mlx-whisper

## How to run

Install the dependencies:

```bash
brew install ffmpeg libomp
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The Music4All database is not included in this repository. Request it from its authors, then unzip it into `data/music4all/` so that the `.csv` tables, `audios/` and `lyrics/` sit directly inside that folder.

Then run these from the repository's top folder, in order. Prefix long runs with `caffeinate -i` so the Mac does not sleep.

```bash
# 1. Sample 20,000 songs, drop silent and duplicate clips, and split by artist (about 2 minutes)
python src/prepare_data.py

# 2. Extract features; each script saves to cache/ and skips work already done
python src/extract_audio.py       # basic audio features (about 10 minutes)
python src/extract_mert.py        # MERT audio embeddings (about 1.2 hours)
python src/extract_lyrics.py      # lyric embeddings and counts (about 10 minutes)

# 3. Baselines and the MERT layer comparison; set MERT_LAYER in src/config.py to the layer it reports
python src/baselines.py

# 4. Mood and genre models, whose predictions feed the popularity model
python src/train_submodels.py

# 5. Popularity model (LightGBM) with a likely range for each prediction (about 3 minutes)
python src/train_popularity.py

# 6. Three-branch neural network, compared with LightGBM and with the average of the two (under a minute)
python src/train_fusion.py

# 7. Final evaluation on the test set: results table, feature groups, SHAP and failures (about 1 minute)
jupyter nbconvert --to notebook --execute --inplace notebooks/02_evaluate.ipynb

# 8. Whisper check: score the model with dataset lyrics, Whisper transcripts and no lyrics (about 5 minutes, plus a 1.6 GB model download the first time)
python src/whisper_check.py

# 9. The demo app: build its lookup data once, then start it and open http://localhost:7860
python src/build_app_data.py
python app.py

# 10. Prototype popularity model (an early command-line version): train it, check it, and predict any MP3
python src/prototype.py --train
python src/prototype.py --check-val 3
python src/prototype.py path/to/song.mp3 --year 2015 --length-sec 210
```

`extract_audio.py` and `extract_mert.py` accept `--limit N`, and `whisper_check.py` accepts `--n N`, to time a short test run first.

## Where the code is

| File | Purpose |
| --- | --- |
| `src/config.py` | Paths and settings shared by every script |
| `src/prepare_data.py` | Data cleaning, sampling and the train/validation/test split |
| `src/features.py` | Every feature calculation, shared by training and inference |
| `src/extract_audio.py`, `src/extract_mert.py`, `src/extract_lyrics.py` | Feature extraction for the whole dataset |
| `src/dataset.py` | Loads the saved features, builds the model's input table, and scores predictions |
| `src/baselines.py` | Training: baselines and a ridge model on each MERT layer |
| `src/train_submodels.py` | Training: mood and genre models |
| `src/train_popularity.py` | Training: the main popularity model and its likely-range models |
| `src/fusion.py` | The three-branch neural network and its inputs |
| `src/train_fusion.py` | Training: the three-branch neural network, compared with LightGBM |
| `src/whisper_check.py` | Evaluation: lyrics transcribed by Whisper compared with the dataset's lyrics |
| `notebooks/02_evaluate.ipynb` | Evaluation: test-set scores, feature groups, SHAP explanations and failures |
| `src/preliminary_baselines.py`, `src/preliminary_audio.py` | Training: first baseline and popularity models |
| `src/build_app_data.py` | Inference: the similar-songs lookup and default release year used by the app |
| `app.py` | Demo: the Gradio app, which measures an uploaded MP3 and predicts its popularity |
| `src/prototype.py` | Training, inference and a command-line demo of the prototype model |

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
