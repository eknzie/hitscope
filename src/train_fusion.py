"""A neural network with three branches, one each for audio, lyrics and song information, and
a comparison with the LightGBM model and with the average of the two.

  audio:            basic audio features + the full MERT layer (768 numbers)
  lyrics:           the full lyric embedding (384 numbers) + the lyric counts
  song information: predicted mood, predicted genre, language, length and release year

Each block of inputs is scaled with a scaler fitted on training songs only. Training stops when
the validation MAE has not improved for a few epochs, and the best epoch is kept.

The final model is LightGBM alone. Averaging it with the network lowers validation MAE by only
about 0.02, while retraining the network with different random seeds moves its own validation
MAE by about 0.1 (10.44 to 10.54), so the gain is not reliable. The network and the average are
kept as comparison rows.
Only validation scores are reported here; the test set is scored once, in the final evaluation."""
import json

import joblib
import lightgbm  # noqa: F401  must be imported before torch, or loading the LightGBM model crashes
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from config import MERT_LAYER, MODELS, SEED
from dataset import load_all, load_submodel_predictions, save_results, score, tier_accuracy
from features import BASIC_COLS, STAT_COLS

INFO_GROUPS = ["mood", "genre", "language", "length", "year"]
# The first setting is the standard one; the second has stronger regularization.
TRIES = [dict(hidden=128, dropout=0.3, lr=1e-3, weight_decay=1e-4),
         dict(hidden=128, dropout=0.5, lr=5e-4, weight_decay=1e-3)]
BATCH, PATIENCE, MAX_EPOCHS = 512, 5, 200
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
# LightGBM and PyTorch each bring their own copy of the OpenMP threading library. With both
# loaded, PyTorch's multi-threaded CPU code can freeze, so PyTorch uses one CPU thread here
# (the network itself trains on the GPU).
torch.set_num_threads(1)


class Fusion(nn.Module):
    """Each branch compresses its inputs to `hidden` numbers; the head combines the three."""

    def __init__(self, d_audio, d_lyric, d_info, hidden=128, dropout=0.3):
        super().__init__()
        branch = lambda d: nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout))
        self.audio, self.lyric, self.info = branch(d_audio), branch(d_lyric), branch(d_info)
        self.head = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, 1))

    def forward(self, a, l, m):
        return self.head(torch.cat([self.audio(a), self.lyric(l), self.info(m)], dim=1)).squeeze(1)


# ---------- Inputs ----------
df, mert, lyr = load_all()
mood, genre, genre_names = load_submodel_predictions(df)
lgbm = joblib.load(MODELS / "popularity_lgbm.joblib")
assert lgbm["layer"] == MERT_LAYER, "the LightGBM model used a different MERT layer; rerun train_popularity.py"
layer = mert[:, MERT_LAYER]

# The LightGBM table supplies the song information columns (its language list was fitted on
# training songs) and LightGBM's own predictions for the comparison.
X_lgbm, names, groups = lgbm["builder"].transform(df, layer, lyr, mood, genre, genre_names)
info_cols = np.isin(groups, INFO_GROUPS)
blocks = {"audio": np.hstack([df[BASIC_COLS].to_numpy(float), layer]),
          "lyrics": np.hstack([lyr, df[STAT_COLS].to_numpy(float)]),
          "info": X_lgbm[:, info_cols]}

tr, va = (df.split == "train").to_numpy(), (df.split == "val").to_numpy()
y = df.popularity.to_numpy(float)
cutoffs = lgbm["tier_cutoffs"]
scalers = {k: StandardScaler().fit(v[tr]) for k, v in blocks.items()}


def to_tensor(name, rows):
    """Scales one block of inputs; missing values become 0 (the training average)."""
    x = np.nan_to_num(scalers[name].transform(blocks[name][rows]), nan=0.0)
    return torch.tensor(x, dtype=torch.float32, device=device)


train_x = [to_tensor(k, tr) for k in blocks]
val_x = [to_tensor(k, va) for k in blocks]
train_y = torch.tensor(y[tr] / 100, dtype=torch.float32, device=device)   # popularity between 0 and 1
print(f"Inputs: audio {blocks['audio'].shape[1]}, lyrics {blocks['lyrics'].shape[1]}, "
      f"song information {blocks['info'].shape[1]} columns; {tr.sum():,} training, {va.sum():,} validation songs; "
      f"device {device}")


def predict(model, xs):
    model.eval()
    with torch.no_grad():
        return model(*xs).cpu().numpy() * 100


def train(hidden, dropout, lr, weight_decay):
    """Trains with early stopping on validation MAE; returns (model with the best weights, epochs, history)."""
    torch.manual_seed(SEED)
    model = Fusion(*(x.shape[1] for x in train_x), hidden=hidden, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    shuffle = torch.Generator().manual_seed(SEED)
    best_mae, best_state, best_epoch, history = np.inf, None, 0, []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for idx in torch.randperm(len(train_y), generator=shuffle).split(BATCH):
            idx = idx.to(device)
            loss = nn.functional.mse_loss(model(*(x[idx] for x in train_x)), train_y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        mae = float(np.abs(predict(model, val_x) - y[va]).mean())
        history.append(mae)
        if mae < best_mae:
            best_mae, best_epoch = mae, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return model, best_epoch, history


def evaluate(pred):
    return {**score(y[va], pred), "tier_accuracy": tier_accuracy(y[va], pred, cutoffs)}


# ---------- Train the network ----------
mean_mae = float(np.abs(y[tr].mean() - y[va]).mean())
tries = []
for settings in TRIES:
    model, epochs, history = train(**settings)
    pred = predict(model, val_x)
    tries.append({"settings": settings, "model": model, "epochs": epochs, "pred": pred, **evaluate(pred)})
    print(f"{settings}: best epoch {epochs} of {len(history)}, validation MAE {tries[-1]['MAE']:.3f} "
          f"(mean guess {mean_mae:.3f})")
best = min(tries, key=lambda t: t["MAE"])
if best["MAE"] >= mean_mae:
    raise SystemExit("The network does not beat always guessing the training mean; nothing was saved.")

# ---------- Compare with LightGBM and the average ----------
lgbm_pred = lgbm["model"].predict(X_lgbm[va])
candidates = {"LightGBM": lgbm_pred, "Network": best["pred"], "Average": (lgbm_pred + best["pred"]) / 2}
rows = [{"model": {"LightGBM": "LightGBM, all features (from train_popularity.py)",
                   "Network": f"Three-branch network ({best['settings']['hidden']} per branch, "
                              f"dropout {best['settings']['dropout']}, {best['epochs']} epochs)",
                   "Average": "Average of LightGBM and the network"}[k], **evaluate(p)}
        for k, p in candidates.items()]
for t in tries:
    if t is not best:
        rows.append({"model": f"Three-branch network, other setting (dropout {t['settings']['dropout']}, "
                              f"rate {t['settings']['lr']}, {t['epochs']} epochs)",
                     **{k: t[k] for k in ("MAE", "RMSE", "R2", "Spearman", "tier_accuracy")}})
FINAL_MODEL = "LightGBM"
save_results(rows, step=10)

# ---------- Save ----------
torch.save({"state_dict": {k: v.cpu() for k, v in best["model"].state_dict().items()},
            "dims": [x.shape[1] for x in train_x], "settings": best["settings"], "epochs": best["epochs"],
            "layer": MERT_LAYER, "info_names": [str(n) for n in np.array(names)[info_cols]]},
           MODELS / "fusion.pt")
joblib.dump(scalers, MODELS / "fusion_scalers.joblib")
(MODELS / "final_model.json").write_text(json.dumps(
    {"final_model": FINAL_MODEL,
     "reason": "averaging with the network gains about 0.02 validation MAE, much less than the "
               "network's spread across random seeds (about 0.1)",
     "validation_MAE": {k: round(float(np.abs(p - y[va]).mean()), 3) for k, p in candidates.items()}}, indent=2))

print("\nValidation scores:")
print(pd.DataFrame(rows).round(3).to_string(index=False))
print(f"\nFinal model: {FINAL_MODEL}")
