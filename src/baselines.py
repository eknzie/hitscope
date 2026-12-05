"""Simple baselines, and a ridge regression on each of MERT's 13 layers to find the most
useful layer. Everything is scored on the validation set; results go to results/results.csv.

The ridge strength is chosen by 5-fold cross-validation on the training songs, grouped by
artist, so the validation set is used only for scoring."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import load_all, save_results, score, tier_accuracy, tier_cutoffs
from features import BASIC_COLS

df, mert, _ = load_all()
tr, va = (df.split == "train").to_numpy(), (df.split == "val").to_numpy()
y = df.popularity.to_numpy(float)
artists = df.artist_group[tr]
cutoffs = tier_cutoffs(y[tr])


def ridge(X):
    """Ridge regression with missing values filled and features scaled; returns validation predictions."""
    model = make_pipeline(SimpleImputer(), StandardScaler(), Ridge())
    search = GridSearchCV(model, {"ridge__alpha": np.logspace(-1, 5, 7)}, cv=GroupKFold(5),
                          scoring="neg_mean_absolute_error")
    search.fit(X[tr], y[tr], groups=artists)
    return search.predict(X[va]), search.best_params_["ridge__alpha"]


rows = []
def add(name, pred, **extra):
    rows.append({"model": name, **score(y[va], pred), "tier_accuracy": tier_accuracy(y[va], pred, cutoffs), **extra})
    print(f"{name:40s} MAE {rows[-1]['MAE']:.3f}  R2 {rows[-1]['R2']:.3f}")


add("Always guess the training mean", np.full(va.sum(), y[tr].mean()))
year = df[["release"]].to_numpy(float)
add("Linear, release year only", LinearRegression().fit(year[tr], y[tr]).predict(year[va]))
pred, alpha = ridge(df[BASIC_COLS].to_numpy(float))
add("Ridge, basic audio", pred, alpha=alpha)

for layer in range(mert.shape[1]):
    pred, alpha = ridge(mert[:, layer])
    add(f"Ridge, MERT layer {layer}", pred, alpha=alpha)

save_results(rows, step=7)
layers = pd.DataFrame(rows[3:]).reset_index(names="layer")
best = layers.loc[layers.MAE.idxmin()]
print(f"\nBest MERT layer by validation MAE: {best.layer} (MAE {best.MAE:.3f}, R2 {best.R2:.3f}); "
      f"best by R2: {layers.loc[layers.R2.idxmax(), 'layer']}")
