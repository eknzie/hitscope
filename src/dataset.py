"""Put the saved features together, score predictions, and build the popularity model's input table."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import joblib

from config import CACHE, MERT_LAYER, MODELS, RESULTS, SONGS
from features import BASIC_COLS, STAT_COLS


def load_songs():
    """Returns the songs table with the basic audio features and song length added.
    Needs only the basic audio cache, so it works before MERT and lyrics are extracted."""
    df = pd.read_parquet(SONGS)
    audio = pd.concat(pd.read_parquet(p) for p in sorted((CACHE / "audio_basic").glob("*.parquet")))
    df = df.merge(audio.drop(columns="error", errors="ignore"), on="id", how="left")
    df["length_sec"] = df.duration_ms / 1000   # full song length from the metadata, not the 30 s clip
    return df


def rows_by_id(array, cache_ids, ids, name):
    """Picks the rows of a saved feature array (stored in cache_ids order) for the songs in ids."""
    assert len(array) == len(cache_ids), f"{name} cache and its id list have different lengths"
    position = pd.Series(np.arange(len(cache_ids)), index=cache_ids)
    missing = ~ids.isin(position.index)
    if missing.any():
        raise ValueError(f"{missing.sum()} songs have no {name} features; rerun its extraction script")
    return array[position.loc[ids].to_numpy()]


def load_all():
    """Returns (songs table with basic audio, song length and lyric counts, MERT array (n, 13, 768),
    lyric embeddings (n, 384)), all in the same song order. The saved features are matched to
    songs by id. Songs whose MERT failed are dropped."""
    df = load_songs()
    lyric_stats = pd.read_parquet(CACHE / "lyric_stats.parquet")
    df = df.merge(lyric_stats, on="id", how="left")
    mert = np.concatenate([np.load(p) for p in sorted((CACHE / "mert").glob("*.npy"))])
    mert = rows_by_id(mert, pd.read_csv(CACHE / "mert_ids.csv").id, df.id, "MERT").astype("float32")
    lyr = rows_by_id(np.load(CACHE / "lyric_emb.npy"), lyric_stats.id, df.id, "lyric")
    ok = ~np.isnan(mert).any(axis=(1, 2))
    if (~ok).sum():
        print(f"Dropping {(~ok).sum()} songs whose MERT extraction failed")
    return df[ok].reset_index(drop=True), mert[ok], lyr[ok]


def load_submodel_predictions(df):
    """Returns (mood predictions (n, 3), genre probabilities (n, 20), genre names) for the songs
    in df, matched by id. Training songs have out-of-fold predictions."""
    mood = df[["id"]].merge(pd.read_parquet(CACHE / "mood_pred.parquet"), on="id", how="left")
    genre = df[["id"]].merge(pd.read_parquet(CACHE / "genre_pred.parquet"), on="id", how="left")
    assert not mood.isna().any().any() and not genre.isna().any().any(), "rerun train_submodels.py"
    sub = joblib.load(MODELS / "genre.joblib")
    assert sub["layer"] == MERT_LAYER, "the sub-models used a different MERT layer; rerun train_submodels.py"
    genre_names = sub["genres"]
    return (mood.drop(columns="id").to_numpy(float),
            genre[[f"genre_{g}" for g in genre_names]].to_numpy(float), genre_names)


def score(y, p):
    return {"MAE": mean_absolute_error(y, p),
            "RMSE": mean_squared_error(y, p) ** 0.5,
            "R2": r2_score(y, p),
            "Spearman": spearmanr(y, p).correlation}


def tier_cutoffs(y_train):
    """Popularity scores that split the training songs into equal thirds (low, medium, high)."""
    return np.quantile(y_train, [1 / 3, 2 / 3])


def tier_accuracy(y, p, cutoffs):
    """Share of songs whose predicted tier (low, medium or high) matches their true tier."""
    return float((np.digitize(y, cutoffs) == np.digitize(p, cutoffs)).mean())


def save_results(rows, step):
    """Adds rows (dicts with a "model" name and the score() numbers) to results/results.csv,
    replacing any earlier rows from the same step, so a script can be rerun safely."""
    path = RESULTS / "results.csv"
    new = pd.DataFrame(rows).assign(step=step, scored_on="validation").round(3)
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[old.step != step], new], ignore_index=True)
    new.to_csv(path, index=False)


class FeatureBuilder:
    """Compresses the embeddings with PCA (fitted on training songs only) and builds the
    popularity model's input table. Every column gets a group name for comparisons and SHAP."""

    def fit(self, mert_layer, lyr, langs_train):
        self.pca_audio = PCA(64, random_state=0).fit(mert_layer)
        self.pca_lyric = PCA(32, random_state=0).fit(lyr)
        # The ten most common training languages, always including the instrumental label
        # (spelled "INTRUMENTAL" in Music4All); every other language counts as "other".
        self.langs = langs_train.value_counts().index[:10].tolist()
        if "INTRUMENTAL" not in self.langs:
            self.langs.append("INTRUMENTAL")
        return self

    def transform(self, df, mert_layer, lyr, mood, genre, genre_names):
        parts = {
            "audio_basic": (df[BASIC_COLS].to_numpy(float), BASIC_COLS),
            "audio_mert": (self.pca_audio.transform(mert_layer), [f"mert_pc{i}" for i in range(64)]),
            "lyrics": (np.hstack([self.pca_lyric.transform(lyr), df[STAT_COLS].to_numpy(float)]),
                       [f"lyric_pc{i}" for i in range(32)] + STAT_COLS),
            "mood": (mood, ["valence_pred", "energy_pred", "dance_pred"]),
            "genre": (genre, [f"genre_{g}" for g in genre_names]),
            "language": (np.stack([(df.lang == l).to_numpy(float) for l in self.langs]
                                  + [(~df.lang.isin(self.langs)).to_numpy(float)], 1),
                         [f"lang_{l}" for l in self.langs] + ["lang_other"]),
            "length": (df[["length_sec"]].to_numpy(float), ["length_sec"]),
            "year": (df[["release"]].to_numpy(float), ["release_year"]),
        }
        X = np.hstack([m for m, _ in parts.values()])
        names = sum((n for _, n in parts.values()), [])
        groups = sum(([g] * m.shape[1] for g, (m, _) in parts.items()), [])
        return X, names, groups
