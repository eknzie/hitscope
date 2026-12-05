"""Lyric counts and embeddings for every song, in the same order as songs.parquet."""
import numpy as np
import pandas as pd
from tqdm import tqdm

from config import CACHE, LYRICS_DIR, SONGS
from features import lyric_features


def read_lyrics(song_id):
    path = LYRICS_DIR / f"{song_id}.txt"
    return path.read_text(encoding="utf-8", errors="ignore") if path.exists() else ""


def main():
    ids = pd.read_parquet(SONGS).id.tolist()
    stats, embs = [], []
    for song_id in tqdm(ids):
        s, e = lyric_features(read_lyrics(song_id))
        stats.append({"id": song_id, **s})
        embs.append(e)
    pd.DataFrame(stats).to_parquet(CACHE / "lyric_stats.parquet")
    np.save(CACHE / "lyric_emb.npy", np.stack(embs))
    print(f"Saved lyrics for {len(ids):,} songs; {sum(s['has_lyrics'] for s in stats):,} have lyrics.")


if __name__ == "__main__":
    main()
