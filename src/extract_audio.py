"""Basic audio features (librosa) for every song, saved in chunks of 2,000.
Test first with:  python src/extract_audio.py --limit 500"""
import argparse
import time

import pandas as pd
from joblib import Parallel, delayed

from config import AUDIO_DIR, CACHE, SONGS
from features import basic_audio_features, load_clip

OUT = CACHE / "audio_basic"
CHUNK = 2000


def one(song_id):
    try:
        return {"id": song_id, **basic_audio_features(load_clip(AUDIO_DIR / f"{song_id}.mp3"))}
    except Exception as e:
        return {"id": song_id, "error": str(e)}


def main(limit=None, jobs=8, max_chunks=None):
    ids = pd.read_parquet(SONGS).id.tolist()
    if limit:
        start = time.time()
        rows = Parallel(n_jobs=jobs)(delayed(one)(i) for i in ids[:limit])
        secs = time.time() - start
        print(f"{limit} songs took {secs:.0f} s; all {len(ids):,} would take about {secs * len(ids) / limit / 60:.0f} min")
        print(pd.DataFrame(rows).describe().T.head(10))
        return
    OUT.mkdir(exist_ok=True)
    done = 0
    for start in range(0, len(ids), CHUNK):
        out = OUT / f"{start:06d}.parquet"
        if out.exists():
            continue
        if max_chunks is not None and done >= max_chunks:
            break
        done += 1
        rows = Parallel(n_jobs=jobs)(delayed(one)(i) for i in ids[start:start + CHUNK])
        pd.DataFrame(rows).to_parquet(out)
        print("saved", out.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, help="time a test run on this many songs, without saving")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--max-chunks", type=int, help="stop after saving this many new chunks")
    a = p.parse_args()
    main(a.limit, a.jobs, a.max_chunks)
