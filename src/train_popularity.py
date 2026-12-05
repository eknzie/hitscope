"""The LightGBM popularity model, with 10th and 90th percentile models that give each
prediction a likely range.

PCA and the language list are fitted on training songs only. The mood and genre inputs are the
sub-models' predictions (out-of-fold for training songs), never the dataset's true labels, so
training sees the same kind of inputs as the app. Early stopping and the choice of settings use
the validation set, and only validation scores are reported here; the test set is scored once,
in the final evaluation.

The percentile models alone give ranges that are too narrow, so the range is widened by a margin
(conformal calibration). The margin is chosen from out-of-fold predictions on the training songs,
folded by artist group, so that 80% of them fall inside; the validation set then checks it."""
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from config import CACHE, MERT_LAYER, MODELS, RESULTS, SEED
from dataset import FeatureBuilder, load_all, save_results, score, tier_accuracy, tier_cutoffs

BASE = dict(min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
            random_state=SEED, verbose=-1)
SETTINGS = [dict(num_leaves=n, learning_rate=lr) for n in (31, 63, 127) for lr in (0.03, 0.05)]
GROUP_STEPS = [
    ("Basic audio only", {"audio_basic"}),
    ("+ MERT", {"audio_mert"}),
    ("+ lyrics and language", {"lyrics", "language"}),
    ("+ mood and genre", {"mood", "genre"}),
    ("+ length and year", {"length", "year"}),
]

# ---------- Feature table ----------
df, mert, lyr = load_all()
mood = df[["id"]].merge(pd.read_parquet(CACHE / "mood_pred.parquet"), on="id", how="left")
genre = df[["id"]].merge(pd.read_parquet(CACHE / "genre_pred.parquet"), on="id", how="left")
assert (mood.id.values == df.id.values).all() and not mood.isna().any().any(), "rerun train_submodels.py"
assert not genre.isna().any().any(), "rerun train_submodels.py"
sub = joblib.load(MODELS / "genre.joblib")
assert sub["layer"] == MERT_LAYER, "the sub-models used a different MERT layer; rerun train_submodels.py"
genre_names = sub["genres"]
mood = mood.drop(columns="id").to_numpy(float)
genre = genre[[f"genre_{g}" for g in genre_names]].to_numpy(float)

tr, va = (df.split == "train").to_numpy(), (df.split == "val").to_numpy()
layer = mert[:, MERT_LAYER]
builder = FeatureBuilder().fit(layer[tr], lyr[tr], df.lang[tr])
X, names, groups = builder.transform(df, layer, lyr, mood, genre, genre_names)
groups = np.array(groups)
y = df.popularity.to_numpy(float)
cutoffs = tier_cutoffs(y[tr])
print(f"Feature table: {X.shape[1]} columns; {tr.sum():,} training and {va.sum():,} validation songs")
print("Columns per group:", pd.Series(groups).value_counts(sort=False).to_dict())


def fit(cols, params, objective="regression", alpha=None, n_estimators=5000, early_stop=True):
    model = lgb.LGBMRegressor(objective=objective, alpha=alpha, n_estimators=n_estimators, **BASE, **params)
    kwargs = dict(eval_set=[(X[va][:, cols], y[va])], eval_metric="l1",
                  callbacks=[lgb.early_stopping(200, first_metric_only=True, verbose=False)]) if early_stop else {}
    return model.fit(X[tr][:, cols], y[tr], **kwargs)


def evaluate(pred):
    return {**score(y[va], pred), "tier_accuracy": tier_accuracy(y[va], pred, cutoffs)}


# ---------- Settings search (validation MAE) ----------
all_cols = np.arange(X.shape[1])
search = []
for params in SETTINGS:
    m = fit(all_cols, params)
    search.append({**params, "trees": m.best_iteration_, **evaluate(m.predict(X[va]))})
    print(f"num_leaves {params['num_leaves']:3d}, learning_rate {params['learning_rate']}: "
          f"MAE {search[-1]['MAE']:.3f}, trees {m.best_iteration_}")
search = pd.DataFrame(search)
search.round(3).to_csv(RESULTS / "lgbm_settings.csv", index=False)
best = search.loc[search.MAE.idxmin()]
params = dict(num_leaves=int(best.num_leaves), learning_rate=float(best.learning_rate))
print(f"Best settings: {params}")

model = fit(all_cols, params)
n_trees = model.best_iteration_
pred = model.predict(X[va])
final = evaluate(pred)

# ---------- Likely range: 10th and 90th percentile models, widened by a calibrated margin ----------
low = fit(all_cols, params, "quantile", 0.1, n_trees, early_stop=False)
high = fit(all_cols, params, "quantile", 0.9, n_trees, early_stop=False)


def likely_range(lo, hi, margin):
    return np.minimum(lo, hi) - margin, np.maximum(lo, hi) + margin


# Out-of-fold percentile predictions on the training songs, to measure how far off the range is
Xt, yt = X[tr], y[tr]
oof_lo, oof_hi = np.zeros(len(yt)), np.zeros(len(yt))
for fold_tr, fold_out in GroupKFold(5).split(Xt, yt, groups=df.artist_group[tr]):
    for alpha, out in ((0.1, oof_lo), (0.9, oof_hi)):
        m = lgb.LGBMRegressor(objective="quantile", alpha=alpha, n_estimators=n_trees, **BASE, **params)
        out[fold_out] = m.fit(Xt[fold_tr], yt[fold_tr]).predict(Xt[fold_out])
lo_oof, hi_oof = likely_range(oof_lo, oof_hi, 0)
miss = np.maximum(lo_oof - yt, yt - hi_oof)          # how far each song falls outside its range
margin = float(np.quantile(miss, min(1.0, np.ceil(0.8 * (len(miss) + 1)) / len(miss))))


def coverage_report(label, lo, hi):
    inside = float(((y[va] >= lo) & (y[va] <= hi)).mean())
    print(f"{label}: {inside:.1%} of validation songs inside (aim 80%); average width "
          f"{np.mean(hi - lo):.1f} points; below {(y[va] < lo).mean():.1%}, above {(y[va] > hi).mean():.1%}")
    return inside


coverage_raw = coverage_report("Percentile models alone", *likely_range(low.predict(X[va]), high.predict(X[va]), 0))
print(f"Calibrated margin from training songs (out-of-fold): {margin:.2f} points")
coverage = coverage_report("With the margin", *likely_range(low.predict(X[va]), high.predict(X[va]), margin))

# ---------- Feature-group comparison (validation) ----------
group_rows, keep = [], set()
for label, new in GROUP_STEPS:
    keep |= new
    cols = np.flatnonzero(np.isin(groups, list(keep)))
    m = fit(cols, params)
    group_rows.append({"model": f"LightGBM, {label}", "columns": len(cols), **evaluate(m.predict(X[va][:, cols]))})
groups_table = pd.DataFrame(group_rows)

# ---------- Save ----------
joblib.dump({"model": model, "low": low, "high": high, "builder": builder, "names": names,
             "groups": groups.tolist(), "params": params, "trees": n_trees, "layer": MERT_LAYER,
             "genre_names": genre_names, "tier_cutoffs": cutoffs, "range_margin": margin,
             "range_coverage_val": coverage},
            MODELS / "popularity_lgbm.joblib")

rows = [{"model": f"LightGBM, all features ({params['num_leaves']} leaves, rate {params['learning_rate']})",
         **final, "range_coverage": coverage, "range_coverage_uncalibrated": coverage_raw}] + group_rows
save_results(rows, step=9)

baselines = pd.read_csv(RESULTS / "results.csv")
baselines = baselines[baselines.step == 7]
mert_rows = baselines[baselines.model.str.startswith("Ridge, MERT")]
compare = pd.concat([baselines[~baselines.model.str.startswith("Ridge, MERT")],
                     mert_rows.loc[[mert_rows.MAE.idxmin()]], pd.DataFrame(rows[:1])])
cols = ["model", "MAE", "RMSE", "R2", "Spearman", "tier_accuracy"]
print("\nValidation scores compared with the baselines:")
print(compare.reindex(columns=cols).round(3).to_string(index=False))
print("\nFeature-group comparison (validation):")
print(groups_table[["model", "columns"] + cols[1:]].round(3).to_string(index=False))
