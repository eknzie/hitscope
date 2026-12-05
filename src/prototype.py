"""Early prototype of the app, from the command line: measure one MP3, predict its popularity,
and list the features that pushed the prediction up or down.
Train once:   python src/prototype.py --train
Predict:      python src/prototype.py path/to/song.mp3 [--year 2015] [--length-sec 210]
Validate:     python src/prototype.py --check-val 3"""
import argparse

import joblib
import lightgbm as lgb
import librosa
import numpy as np
import pandas as pd

from config import AUDIO_DIR, CACHE, MODELS, SONGS
from features import BASIC_COLS, KEYS, basic_audio_features, load_clip

COLS = BASIC_COLS + ["length_sec", "release"]
PATH = MODELS / "prototype_lgbm.joblib"


def train():
    df = pd.read_parquet(SONGS)
    audio = pd.concat(pd.read_parquet(p) for p in sorted((CACHE / "audio_basic").glob("*.parquet")))
    df = df.merge(audio.drop(columns="error", errors="ignore"), on="id")
    df["length_sec"] = df.duration_ms / 1000
    tr, va = df.split == "train", df.split == "val"
    m = lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    m.fit(df.loc[tr, COLS], df.loc[tr, "popularity"], eval_set=[(df.loc[va, COLS], df.loc[va, "popularity"])],
          callbacks=[lgb.early_stopping(200, verbose=False)])
    joblib.dump({"model": m, "median_year": float(df.loc[tr, "release"].median())}, PATH)
    print(f"Saved {PATH.name} ({m.best_iteration_} trees)")


def predict(path, year=None, length_sec=None, verbose=True):
    saved = joblib.load(PATH)
    f = basic_audio_features(load_clip(path))
    f["length_sec"] = length_sec or librosa.get_duration(path=str(path))
    f["release"] = year or saved["median_year"]
    X = pd.DataFrame([f])[COLS]
    score = float(np.clip(saved["model"].predict(X)[0], 0, 100))
    contrib = pd.Series(saved["model"].predict(X, pred_contrib=True)[0][:-1], index=COLS)  # tree SHAP values
    if not verbose:
        return score, f, contrib
    print(f"Tempo {f['tempo_est']:.0f} BPM | key {KEYS[f['key_guess']]} | length {f['length_sec']:.0f} s | "
          f"loudness {f['loudness_mean']:.3f} | brightness {f['centroid_mean']:.0f} Hz")
    print(f"Predicted popularity: {score:.0f} / 100")
    print("Features that moved the prediction most (points):")
    for name, v in contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:6].items():
        print(f"  {name:<18} {v:+.1f}")
    return score


def check_val(n=3, seed=7):
    """Run the full MP3 -> prediction path on random validation songs, whose artists the
    model never saw in training, and compare each prediction with the true popularity."""
    df = pd.read_parquet(SONGS)
    songs = df[df.split == "val"].sample(n, random_state=seed)
    print(f"Prototype check on {n} random validation songs (artists never seen in training).")
    print("Each MP3 is measured from scratch, then the model predicts its Spotify popularity.\n")
    rows, details = [], []
    for _, r in songs.iterrows():
        score, f, contrib = predict(AUDIO_DIR / f"{r.id}.mp3", r.release, r.duration_ms / 1000, verbose=False)
        rows.append({"Artist": r.artist, "Song": r.song, "Year": int(r.release), "True": int(r.popularity),
                     "Predicted": round(score), "Error": round(score - r.popularity)})
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:3]
        details.append(f"{r.song}: tempo {f['tempo_est']:.0f} BPM, key {KEYS[f['key_guess']]}, "
                       f"{f['length_sec']:.0f} s | biggest effects: "
                       + ", ".join(f"{k} {v:+.1f}" for k, v in top.items()))
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    print(f"\nMean absolute error on these {n} songs: {table.Error.abs().mean():.1f} points\n")
    print("\n".join(details))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mp3", nargs="?")
    p.add_argument("--train", action="store_true")
    p.add_argument("--year", type=float)
    p.add_argument("--length-sec", type=float)
    p.add_argument("--check-val", type=int, metavar="N", help="check the prototype on N random validation songs")
    a = p.parse_args()
    if a.train:
        train()
    if a.check_val:
        check_val(a.check_val)
    if a.mp3:
        predict(a.mp3, a.year, a.length_sec)
