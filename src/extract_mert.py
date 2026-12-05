"""MERT audio embeddings, shape (songs, 13 layers, 768), saved in chunks of 1,000.
Test first with:  python src/extract_mert.py --limit 200"""
import argparse
import time

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import AUDIO_DIR, CACHE, SONGS
from features import MertEncoder

OUT = CACHE / "mert"
CHUNK = 1000


def embed(enc, song_id):
    try:
        return enc(AUDIO_DIR / f"{song_id}.mp3")
    except Exception:
        return np.full((13, 768), np.nan, dtype="float16")


def main(limit=None):
    ids = pd.read_parquet(SONGS).id.tolist()
    ids_file = CACHE / "mert_ids.csv"
    if not limit and ids_file.exists():
        # Keep the song order of the chunks already saved, so a rerun never mixes two orders.
        saved = pd.read_csv(ids_file).id.tolist()
        saved_set = set(saved)
        new = [i for i in ids if i not in saved_set]
        if new:
            raise SystemExit(f"{len(new)} songs are not in {ids_file.name}; move cache/mert aside to start over.")
        ids = saved
    enc = MertEncoder()
    if limit:
        start = time.time()
        failed = sum(np.isnan(embed(enc, i)).any() for i in tqdm(ids[:limit]))
        secs = time.time() - start
        print(f"{limit} songs took {secs:.0f} s ({failed} failed); "
              f"all {len(ids):,} would take about {secs * len(ids) / limit / 3600:.1f} h")
        return
    OUT.mkdir(exist_ok=True)
    pd.Series(ids, name="id").to_csv(ids_file, index=False)
    for start in range(0, len(ids), CHUNK):
        out = OUT / f"{start:06d}.npy"
        if out.exists():
            continue
        embs = [embed(enc, i) for i in tqdm(ids[start:start + CHUNK], desc=out.name)]
        np.save(out, np.stack(embs))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, help="time a test run on this many songs, without saving")
    main(p.parse_args().limit)
