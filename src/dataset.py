"""Put the saved features together, score predictions, and build the popularity model's input table."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import CACHE, SONGS
from features import BASIC_COLS, STAT_COLS


def load_all():
    """Returns (songs table with basic audio and lyric counts, MERT array (n, 13, 768),
    lyric embeddings (n, 384)), all in the same song order. Songs whose MERT failed are dropped."""
    df = pd.read_parquet(SONGS)
    audio = pd.concat(pd.read_parquet(p) for p in sorted((CACHE / "audio_basic").glob("*.parquet")))
    df = df.merge(audio.drop(columns="error", errors="ignore"), on="id", how="left")
    df = df.merge(pd.read_parquet(CACHE / "lyric_stats.parquet"), on="id", how="left")
    mert = np.concatenate([np.load(p) for p in sorted((CACHE / "mert").glob("*.npy"))]).astype("float32")
    lyr = np.load(CACHE / "lyric_emb.npy")
    assert len(df) == len(mert) == len(lyr), "feature files do not cover the same songs; rerun extraction"
    ok = ~np.isnan(mert).any(axis=(1, 2))
    if (~ok).sum():
        print(f"Dropping {(~ok).sum()} songs whose MERT extraction failed")
    return df[ok].reset_index(drop=True), mert[ok], lyr[ok]


def score(y, p):
    return {"MAE": mean_absolute_error(y, p),
            "RMSE": mean_squared_error(y, p) ** 0.5,
            "R2": r2_score(y, p),
            "Spearman": spearmanr(y, p).correlation}


class FeatureBuilder:
    """Compresses the embeddings with PCA (fitted on training songs only) and builds the
    popularity model's input table. Every column gets a group name for comparisons and SHAP."""

    def fit(self, mert_layer, lyr, langs_train):
        self.pca_audio = PCA(64, random_state=0).fit(mert_layer)
        self.pca_lyric = PCA(32, random_state=0).fit(lyr)
        self.langs = langs_train.value_counts().index[:10].tolist()
        return self

    def transform(self, df, mert_layer, lyr, mood, genre, genre_names):
        parts = {
            "audio_basic": (df[BASIC_COLS].to_numpy(float), BASIC_COLS),
            "audio_mert": (self.pca_audio.transform(mert_layer), [f"mert_pc{i}" for i in range(64)]),
            "lyrics": (np.hstack([self.pca_lyric.transform(lyr), df[STAT_COLS].to_numpy(float)]),
                       [f"lyric_pc{i}" for i in range(32)] + STAT_COLS),
            "mood": (mood, ["valence_pred", "energy_pred", "dance_pred"]),
            "genre": (genre, [f"genre_{g}" for g in genre_names]),
            "language": (np.stack([(df.lang == l).to_numpy(float) for l in self.langs], 1),
                         [f"lang_{l}" for l in self.langs]),
            "year": (df[["release"]].to_numpy(float), ["release_year"]),
        }
        X = np.hstack([m for m, _ in parts.values()])
        names = sum((n for _, n in parts.values()), [])
        groups = sum(([g] * m.shape[1] for g, (m, _) in parts.items()), [])
        return X, names, groups
