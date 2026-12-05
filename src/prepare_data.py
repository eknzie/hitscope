"""Load Music4All, clean it, sample it, and split it into train/validation/test sets by artist."""
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from config import AUDIO_DIR, DROP_ZERO_POPULARITY, LYRICS_DIR, M4A, SAMPLE_SIZE, SEED, SONGS

TABLES = ["id_information.csv", "id_metadata.csv", "id_genres.csv", "id_lang.csv"]
NEEDED = ["id", "artist", "song", "popularity", "release", "genres", "lang"]


def read_table(name):
    path = M4A / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Files in {M4A}: {sorted(p.name for p in M4A.iterdir())}")
    return pd.read_csv(path, sep="\t")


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
    df = df.reset_index(drop=True)

    # Split by artist, about 70/15/15, so no artist appears in two sets
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_i, rest_i = next(gss.split(df, groups=df.artist))
    rest = df.iloc[rest_i]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_i, test_i = next(gss2.split(rest, groups=rest.artist))
    df["split"] = "train"
    df.loc[rest.index[val_i], "split"] = "val"
    df.loc[rest.index[test_i], "split"] = "test"

    sets = df.groupby("split").artist.apply(set)
    assert not (sets["train"] & sets["val"]), "an artist is in both train and val"
    assert not (sets["train"] & sets["test"]), "an artist is in both train and test"
    assert not (sets["val"] & sets["test"]), "an artist is in both val and test"

    df.to_parquet(SONGS)
    print(f"Saved {len(df):,} songs by {df.artist.nunique():,} artists to {SONGS}")
    print(df.groupby("split").popularity.agg(["count", "mean", "std"]).round(2))


if __name__ == "__main__":
    main()
