"""Load Music4All, clean it, sample it, and split it into train/validation/test sets by artist.

After sampling, every audio clip is checked: silent clips are dropped, and clips whose MP3 files
are identical are treated as copies of one song. Songs are split by "artist group": the artist
name with spelling differences removed, with artists merged when they share an identical clip."""
import hashlib
import re
import unicodedata

import librosa
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupShuffleSplit

from config import AUDIO_DIR, CACHE, DROP_ZERO_POPULARITY, LYRICS_DIR, M4A, RESULTS, SAMPLE_SIZE, SEED, SONGS

SILENCE_PEAK = 1e-4   # a clip whose loudest sample is below this (-80 dB) counts as silent

TABLES = ["id_information.csv", "id_metadata.csv", "id_genres.csv", "id_lang.csv"]
NEEDED = ["id", "artist", "song", "popularity", "release", "genres", "lang"]


def read_table(name):
    path = M4A / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Files in {M4A}: {sorted(p.name for p in M4A.iterdir())}")
    return pd.read_csv(path, sep="\t")


def check_clip(song_id):
    """Returns the clip's file hash (to find identical copies) and its loudest sample (to find silence)."""
    path = AUDIO_DIR / f"{song_id}.mp3"
    y, _ = librosa.load(str(path), sr=8000, mono=True)
    return {"id": song_id, "md5": hashlib.md5(path.read_bytes()).hexdigest(),
            "peak": float(np.abs(y).max()) if len(y) else 0.0}


def check_clips(ids):
    """Checks every clip once and saves the result to cache/audio_check.parquet for later runs."""
    path = CACHE / "audio_check.parquet"
    done = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["id", "md5", "peak"])
    todo = sorted(set(ids) - set(done.id))
    if todo:
        print(f"Checking {len(todo):,} audio clips for silence and identical copies...")
        new = pd.DataFrame(Parallel(n_jobs=8)(delayed(check_clip)(i) for i in todo))
        done = pd.concat([done, new], ignore_index=True)
        done.to_parquet(path)
    return done.set_index("id").loc[ids].reset_index()


def artist_key(name):
    """The artist name with accents, letter case, punctuation, spaces and a leading "The" removed,
    so that "The Goo Goo Dolls" and "Goo Goo Dolls", or "M.I.A." and "MIA.", match."""
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(c for c in s if not unicodedata.combining(c)).casefold().strip()
    s = re.sub(r"^the\s+", "", s)
    return re.sub(r"[\W_]+", "", s) or str(name).casefold().strip()


def artist_groups(df):
    """Merges artist keys that share an identical audio clip, so all copies land in one group."""
    parent = {}

    def find(k):
        parent.setdefault(k, k)
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for keys in df.groupby("md5").artist_key.unique():
        for k in keys[1:]:
            a, b = find(keys[0]), find(k)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return df.artist_key.map(find)


def clean_sample(df):
    """Drops silent clips and duplicate copies, and adds the artist_group column.
    Returns the cleaned table and a table of how many songs each fix affected."""
    n0 = len(df)
    df = df.merge(check_clips(df.id.tolist()), on="id", how="left")
    silent = df.peak < SILENCE_PEAK
    df = df[~silent].copy()

    df["artist_key"] = df.artist.map(artist_key)
    df["artist_group"] = artist_groups(df)
    copies = df.duplicated("md5")    # keeps the first copy of each identical clip
    n_groups = df[df.duplicated("md5", keep=False)].md5.nunique()
    df = df[~copies].drop(columns=["md5", "peak"])
    # Counted on the songs that are kept
    spellings = df.groupby("artist_key").artist.transform("nunique") > 1
    merged = df.groupby("artist_group").artist_key.transform("nunique") > 1
    report = pd.DataFrame([
        ("Songs in the sample", n0),
        ("Dropped: silent audio clip", int(silent.sum())),
        ("Dropped: extra copy of an identical clip", int(copies.sum())),
        ("Groups of identical clips (one copy kept)", int(n_groups)),
        ("Regrouped: artist spelled more than one way (songs)", int(spellings.sum())),
        ("Regrouped: artist spelled more than one way (artists)", int(df[spellings].artist_key.nunique())),
        ("Regrouped: artists merged because they share a clip (songs)", int(merged.sum())),
        ("Regrouped: artists merged because they share a clip (groups)", int(df[merged].artist_group.nunique())),
        ("Songs kept", len(df)),
    ], columns=["step", "songs"])
    df = df.drop(columns="artist_key")
    return df, report


def main():
    info, meta, genres, lang = (read_table(t) for t in TABLES)
    df = (info.merge(meta, on="id")
              .merge(genres, on="id", how="left")
              .merge(lang, on="id", how="left"))
    missing = [c for c in NEEDED if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns {missing}. Columns found: {df.columns.tolist()}")

    print(f"Loaded {len(df):,} songs. Columns: {df.columns.tolist()}")
    df["audio_file"] = [(AUDIO_DIR / f"{i}.mp3").exists() for i in df.id]
    df["lyrics_file"] = [(LYRICS_DIR / f"{i}.txt").exists() for i in df.id]
    print(f"With audio: {df.audio_file.sum():,}. With lyrics: {df.lyrics_file.sum():,}.")
    print(f"Popularity 0: {(df.popularity == 0).sum():,} songs.")

    # Cleaning (write these decisions down for the presentation)
    df = df[df.audio_file]
    df = df.drop_duplicates(subset=["artist", "song"])
    if DROP_ZERO_POPULARITY:
        df = df[df.popularity > 0]
    # Genres are stored as one string per song; check the separator in your copy.
    df["genres"] = df["genres"].fillna("").map(lambda s: [g.strip() for g in str(s).split(",") if g.strip()])

    if SAMPLE_SIZE and len(df) > SAMPLE_SIZE:
        df = df.sample(SAMPLE_SIZE, random_state=SEED)
    df, report = clean_sample(df)
    df = df.reset_index(drop=True)
    report.to_csv(RESULTS / "data_cleaning.csv", index=False)
    print(report.to_string(index=False))

    # Split by artist group, about 70/15/15, so no artist (or copy of a clip) appears in two sets
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_i, rest_i = next(gss.split(df, groups=df.artist_group))
    rest = df.iloc[rest_i]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_i, test_i = next(gss2.split(rest, groups=rest.artist_group))
    df["split"] = "train"
    df.loc[rest.index[val_i], "split"] = "val"
    df.loc[rest.index[test_i], "split"] = "test"

    for col in ["artist_group", "artist"]:
        sets = df.groupby("split")[col].apply(set)
        assert not (sets["train"] & sets["val"]), f"an {col} is in both train and val"
        assert not (sets["train"] & sets["test"]), f"an {col} is in both train and test"
        assert not (sets["val"] & sets["test"]), f"an {col} is in both val and test"

    df.to_parquet(SONGS)
    print(f"Saved {len(df):,} songs by {df.artist.nunique():,} artists "
          f"({df.artist_group.nunique():,} artist groups) to {SONGS}")
    print(df.groupby("split").popularity.agg(["count", "mean", "std"]).round(2))


if __name__ == "__main__":
    main()
