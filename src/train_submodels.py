"""Mood and genre models. Their predictions become inputs to the popularity model.

Training songs get out-of-fold predictions: the training songs are split into five
groups by artist group, and each group is predicted by a model trained on the other four.
Validation and test songs are predicted by a model trained on all training songs.
Only validation scores are reported; test labels are never used here.

  python src/train_submodels.py --part mood --basic-only   # basic audio features only
  python src/train_submodels.py                            # both models, basic audio + MERT
"""
import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

from config import CACHE, MERT_LAYER, MODELS, RESULTS
from dataset import load_all, load_songs
from features import BASIC_COLS

MOOD_COLS = ["valence", "energy", "danceability"]
MOOD_PRED_COLS = ["valence_pred", "energy_pred", "dance_pred"]
N_GENRES = 20


def load_inputs(basic_only):
    """Returns (songs table, input matrix, a short description of the inputs)."""
    if basic_only:
        df = load_songs()
        return df, df[BASIC_COLS].to_numpy(float), "basic audio"
    if MERT_LAYER is None:
        raise SystemExit("Set MERT_LAYER in src/config.py first, or use --basic-only.")
    df, mert, _ = load_all()
    X = np.hstack([mert[:, MERT_LAYER], df[BASIC_COLS].to_numpy(float)])
    return df, X, f"basic audio + MERT layer {MERT_LAYER}"


def fit_with_oof(model, X, y, train, groups, method="predict"):
    """Fits the model on the training songs and predicts every song. Training songs
    get out-of-fold predictions, so they are as honest as the predictions for other songs."""
    oof = cross_val_predict(clone(model), X[train], y[train], groups=groups,
                            cv=GroupKFold(5), method=method)
    model.fit(X[train], y[train])
    pred = getattr(model, method)(X)
    pred[train] = oof
    return model, pred


def train_mood(df, X, tr, va):
    y = df[MOOD_COLS].to_numpy(float)
    model = make_pipeline(SimpleImputer(), StandardScaler(),
                          RidgeCV(alphas=np.logspace(-1, 4, 12), alpha_per_target=True))
    model, pred = fit_with_oof(model, X, y, tr, df.artist_group[tr])
    scores = [{"target": c, "metric": "R2",
               "train_out_of_fold": r2_score(y[tr, i], pred[tr, i]),
               "validation": r2_score(y[va, i], pred[va, i])}
              for i, c in enumerate(MOOD_COLS)]
    return model, pred, scores


def train_genre(df, X, tr, va):
    top = df.loc[tr, "genres"].explode().value_counts().index[:N_GENRES].tolist()
    Y = MultiLabelBinarizer(classes=top).fit_transform(df.genres.map(lambda gs: [g for g in gs if g in top]))
    model = make_pipeline(SimpleImputer(), StandardScaler(),
                          OneVsRestClassifier(LogisticRegression(C=0.1, max_iter=2000)))
    model, pred = fit_with_oof(model, X, Y, tr, df.artist_group[tr], method="predict_proba")

    def auc(rows, j):
        return roc_auc_score(Y[rows, j], pred[rows, j]) if Y[rows, j].std() > 0 else np.nan

    scores = [{"target": g, "metric": "ROC-AUC", "songs_with_tag": int(Y[va, j].sum()),
               "train_out_of_fold": auc(tr, j), "validation": auc(va, j)}
              for j, g in enumerate(top)]
    per_genre = pd.DataFrame(scores)
    scores.insert(0, {"target": f"all {len(top)} genres", "metric": "mean ROC-AUC",
                      "songs_with_tag": int(Y[va].any(axis=1).sum()),
                      "train_out_of_fold": per_genre.train_out_of_fold.mean(),
                      "validation": per_genre.validation.mean()})
    return model, pred, scores, top


def tempo_check(df, rows):
    """Share of songs where our tempo estimate agrees with Spotify's (within 5%),
    and where it agrees once tempo doubling and halving are allowed."""
    ours, spotify = df.tempo_est[rows].to_numpy(), df.tempo[rows].to_numpy()
    close = lambda a: np.abs(a - spotify) <= 0.05 * spotify
    exact = close(ours).mean()
    octave = (close(ours) | close(ours * 2) | close(ours / 2)).mean()
    print(f"Tempo agrees with Spotify's for {exact:.0%} of songs, {octave:.0%} allowing double or half tempo")


def save_scores(name, inputs, scores):
    """Adds these validation scores to results/<name>_scores.csv, replacing any earlier
    run with the same inputs."""
    path = RESULTS / f"{name}_scores.csv"
    new = pd.DataFrame(scores).assign(inputs=inputs).round(3)
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[old.inputs != inputs], new], ignore_index=True)
    new.to_csv(path, index=False)
    print(pd.DataFrame(scores).round(3).to_string(index=False))


def main(part, basic_only):
    df, X, inputs = load_inputs(basic_only)
    tr, va = (df.split == "train").to_numpy(), (df.split == "val").to_numpy()
    print(f"Inputs: {inputs} ({X.shape[1]} columns); {tr.sum():,} training songs, {va.sum():,} validation songs")
    info = {"inputs": inputs, "layer": None if basic_only else MERT_LAYER, "basic_cols": BASIC_COLS}

    if part in ("mood", "both"):
        model, pred, scores = train_mood(df, X, tr, va)
        joblib.dump({"model": model, "targets": MOOD_COLS, **info}, MODELS / "mood.joblib")
        pd.DataFrame(pred, columns=MOOD_PRED_COLS).assign(id=df.id.to_numpy()).to_parquet(CACHE / "mood_pred.parquet")
        print("\nMood model")
        save_scores("mood", inputs, scores)
        tempo_check(df, tr | va)

    if part in ("genre", "both"):
        model, pred, scores, top = train_genre(df, X, tr, va)
        joblib.dump({"model": model, "genres": top, **info}, MODELS / "genre.joblib")
        pd.DataFrame(pred, columns=[f"genre_{g}" for g in top]).assign(id=df.id.to_numpy()).to_parquet(CACHE / "genre_pred.parquet")
        print("\nGenre model")
        save_scores("genre", inputs, scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["mood", "genre", "both"], default="both")
    p.add_argument("--basic-only", action="store_true", help="use only the basic audio features (no MERT)")
    a = p.parse_args()
    main(a.part, a.basic_only)
