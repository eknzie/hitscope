"""The three-branch neural network and its inputs, shared by training and evaluation.

Import lightgbm before this module (it imports torch): LightGBM and PyTorch each bring their own
copy of the OpenMP threading library, and loading a LightGBM model after torch crashes. For the
same reason PyTorch is limited to one CPU thread here; the network itself runs on the GPU."""
import numpy as np
import torch
import torch.nn as nn

from features import BASIC_COLS, STAT_COLS

torch.set_num_threads(1)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
INFO_GROUPS = ["mood", "genre", "language", "length", "year"]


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


def input_blocks(df, mert_layer, lyr, X_lgbm, groups):
    """The network's three blocks of inputs. The song information columns are taken from the
    LightGBM table, whose language list was fitted on training songs.
      audio:  basic audio features + the full MERT layer
      lyrics: the full lyric embedding + the lyric counts
      info:   predicted mood, predicted genre, language, length and release year"""
    return {"audio": np.hstack([df[BASIC_COLS].to_numpy(float), mert_layer]),
            "lyrics": np.hstack([lyr, df[STAT_COLS].to_numpy(float)]),
            "info": X_lgbm[:, np.isin(groups, INFO_GROUPS)]}


def to_tensor(scaler, block):
    """Scales one block of inputs; missing values become 0 (the training average)."""
    x = np.nan_to_num(scaler.transform(block), nan=0.0)
    return torch.tensor(x, dtype=torch.float32, device=device)


def predict(model, xs):
    """Predicted popularity (0 to 100) from the list of three input tensors."""
    model.eval()
    with torch.no_grad():
        return model(*xs).cpu().numpy() * 100


def load_fusion(path):
    """Loads the saved network (weights and settings) for prediction."""
    saved = torch.load(path)
    model = Fusion(*saved["dims"], hidden=saved["settings"]["hidden"], dropout=saved["settings"]["dropout"])
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval()
