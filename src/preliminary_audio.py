"""Models built on our own librosa audio features, scored on the validation set:
a first mood model and first popularity models, before MERT and lyric features are added."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import CACHE, RESULTS, SONGS
from dataset import score
from features import BASIC_COLS

df = pd.read_parquet(SONGS)
audio = pd.concat(pd.read_parquet(p) for p in sorted((CACHE / "audio_basic").glob("*.parquet")))
n_err = audio["error"].notna().sum() if "error" in audio else 0
df = df.merge(audio.drop(columns="error", errors="ignore"), on="id", how="left")
print(f"Audio features for {len(audio):,} songs, {n_err} failed to load")

tr, va = (df.split == "train").values, (df.split == "val").values
A = df[BASIC_COLS].to_numpy(float)

# Tempo sanity check against Spotify's tempo
ours, spotify_tempo = df["tempo_est"].to_numpy(), df["tempo"].to_numpy()
r = ours / spotify_tempo
close = np.abs(r - 1) < 0.04
octave = (np.abs(r - 2) < 0.08) | (np.abs(r - 0.5) < 0.02) | (np.abs(r - 1.5) < 0.06) | (np.abs(r - 2 / 3) < 0.03)
print(f"Tempo vs Spotify: within 4% {close.mean():.0%}, double/half/3:2 {octave.mean():.0%}")

# First mood model: our audio features -> Spotify's energy, valence, danceability
mood_rows = []
for target in ["energy", "danceability", "valence"]:
    m = make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))
    m.fit(A[tr], df.loc[tr, target])
    mood_rows.append({"target": target, "R2": round(r2_score(df.loc[va, target], m.predict(A[va])), 3)})
mood = pd.DataFrame(mood_rows)
mood.to_csv(RESULTS / "preliminary_mood.csv", index=False)
print(mood.to_string(index=False))

# First popularity models
y = df.popularity.to_numpy(float)
langs = df.loc[tr, "lang"].value_counts().index[:10]
lang_X = np.stack([(df.lang == l).to_numpy(float) for l in langs], 1)
top_genres = df.loc[tr, "genres"].explode().value_counts().index[:20]
genre_X = np.stack([df.genres.map(lambda gs: g in gs).to_numpy(float) for g in top_genres], 1)
year_X = df[["release"]].to_numpy(float)
length_X = df[["duration_ms"]].to_numpy(float)
spot_X = df[["danceability", "energy", "valence", "tempo", "key", "mode", "duration_ms"]].to_numpy(float)

def lgbm(X):
    m = lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(200, verbose=False)])
    return m.predict(X[va])

rows = []
def add(name, X):
    rows.append({"model": name, **{k: round(v, 3) for k, v in score(y[va], lgbm(X)).items()}})

add("Our audio features (librosa) + song length", np.hstack([A, length_X]))
add("Spotify audio measurements (reference)", spot_X)
add("Our audio + length + year", np.hstack([A, length_X, year_X]))
add("Our audio + length + year + language + genre tags", np.hstack([A, length_X, year_X, lang_X, genre_X]))
add("All of the above + Spotify measurements", np.hstack([A, length_X, year_X, lang_X, genre_X, spot_X]))
res = pd.DataFrame(rows)
res.to_csv(RESULTS / "preliminary_audio.csv", index=False)
print(res.to_string(index=False))
