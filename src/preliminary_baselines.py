"""Explore the data and train baseline models on the
metadata that comes with Music4All (release year, Spotify's audio measurements, genre, language).
Scores use the validation set only; the test set is kept for the final evaluation."""
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import M4A, RESULTS, SONGS
from dataset import score

# ---------- Exploration of the full dataset ----------
full = (pd.read_csv(M4A / "id_information.csv", sep="\t")
          .merge(pd.read_csv(M4A / "id_metadata.csv", sep="\t"), on="id")
          .merge(pd.read_csv(M4A / "id_lang.csv", sep="\t"), on="id"))
print(f"Full dataset: {len(full):,} songs, {full.artist.nunique():,} artists")
print(f"Duplicate artist + title pairs: {full.duplicated(['artist', 'song']).sum():,}")
print(f"Popularity: mean {full.popularity.mean():.1f}, std {full.popularity.std():.1f}, "
      f"median {full.popularity.median():.0f}, zeros {(full.popularity == 0).sum()}")
print(f"Release years: {int(full.release.min())} to {int(full.release.max())}")
print("Top languages:", (full.lang.value_counts(normalize=True).head(6) * 100).round(1).to_dict())
print(f"Correlation of popularity with release year: {full[['popularity', 'release']].corr().iloc[0, 1]:.2f}")
per_artist = full.groupby("artist").size()
print(f"Songs per artist: median {per_artist.median():.0f}, max {per_artist.max()}")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
axes[0].hist(full.popularity, bins=50, color="#4f81bd")
axes[0].set(title="Spotify popularity (all 109,269 songs)", xlabel="Popularity score", ylabel="Songs")
by_year = full[full.release >= 1960].groupby("release").popularity.mean()
axes[1].plot(by_year.index, by_year.values, color="#4f81bd")
axes[1].set(title="Average popularity by release year", xlabel="Release year", ylabel="Average popularity")
fig.tight_layout()
fig.savefig(RESULTS / "eda.png", dpi=200)

# ---------- Baselines on the 20,000-song sample (train vs validation) ----------
df = pd.read_parquet(SONGS)
tr, va = (df.split == "train").values, (df.split == "val").values
y = df.popularity.to_numpy(float)

spotify = ["danceability", "energy", "valence", "tempo", "key", "mode", "duration_ms"]
langs = df.loc[tr, "lang"].value_counts().index[:10]
lang_X = np.stack([(df.lang == l).to_numpy(float) for l in langs], 1)
top_genres = df.loc[tr, "genres"].explode().value_counts().index[:20]
genre_X = np.stack([df.genres.map(lambda gs: g in gs).to_numpy(float) for g in top_genres], 1)
year_X = df[["release"]].to_numpy(float)
spot_X = df[spotify].to_numpy(float)

def lgbm(X):
    m = lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(200, verbose=False)])
    return m.predict(X[va])

rows = []
def add(name, pred):
    rows.append({"model": name, **{k: round(v, 3) for k, v in score(y[va], pred).items()}})

add("Always guess the training mean", np.full(va.sum(), y[tr].mean()))
add("Linear, release year only", LinearRegression().fit(year_X[tr], y[tr]).predict(year_X[va]))
add("Ridge, Spotify audio measurements", make_pipeline(StandardScaler(), Ridge()).fit(spot_X[tr], y[tr]).predict(spot_X[va]))
add("LightGBM, Spotify audio measurements", lgbm(spot_X))
add("LightGBM, + release year", lgbm(np.hstack([spot_X, year_X])))
X_all = np.hstack([spot_X, year_X, lang_X, genre_X])
add("LightGBM, + year, language, top-20 genres", lgbm(X_all))

res = pd.DataFrame(rows)
res.to_csv(RESULTS / "preliminary_baselines.csv", index=False)
print(res.to_string(index=False))
