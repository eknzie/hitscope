"""Paths and settings shared by every script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
M4A = DATA / "music4all"           # the dataset as downloaded; never edit it
AUDIO_DIR = M4A / "audios"
LYRICS_DIR = M4A / "lyrics"
PROCESSED = DATA / "processed"
CACHE = ROOT / "cache"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

SONGS = PROCESSED / "songs.parquet"   # cleaned table with the train/val/test split

SEED = 42
SAMPLE_SIZE = 20_000          # songs to use; set to None to use every song
DROP_ZERO_POPULARITY = False  # try both settings later and report the difference

MERT_NAME = "m-a-p/MERT-v1-95M"
LYRIC_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"

for folder in (PROCESSED, CACHE, MODELS, RESULTS):
    folder.mkdir(parents=True, exist_ok=True)
