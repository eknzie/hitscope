"""Small lookup tables the app needs, saved to models/app_data.joblib:
  - the training songs' MERT embeddings (the chosen layer), for the "most similar songs" search,
    with each song's artist, title, release year and popularity
  - the median release year of the training songs, used when the user gives no year

The embeddings are centred on the training average before cosine similarity is measured. Every
MERT embedding shares a large common part, so without centring all songs look about equally similar."""
import joblib
import numpy as np

from config import MERT_LAYER, MODELS
from dataset import load_all

df, mert, _ = load_all()
tr = (df.split == "train").to_numpy()
emb = mert[tr, MERT_LAYER].astype("float32")
mean = emb.mean(axis=0)
centred = emb - mean
centred /= np.linalg.norm(centred, axis=1, keepdims=True)

joblib.dump({"layer": MERT_LAYER, "mert_mean": mean, "mert_unit": centred.astype("float32"),
             "songs": df.loc[tr, ["artist", "song", "release", "popularity"]].reset_index(drop=True),
             "default_year": int(df.release[tr].median())},
            MODELS / "app_data.joblib")
print(f"Saved {tr.sum():,} training songs for the similarity search; default release year "
      f"{int(df.release[tr].median())}")
