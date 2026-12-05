"""Every way a song is measured. Used by the extraction scripts AND by the app,
so a song is always measured the same way. Heavy models load only when first used."""
import re

import librosa
import numpy as np

from config import LYRIC_MODEL, MERT_NAME, MERT_REVISION

SR = 22050
KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


# ---------- Basic audio properties (librosa) ----------

def load_clip(path, sr=SR, length=30.0):
    """Load 30 seconds of audio. A full song (in the app) is cut to the 30 seconds
    starting a third of the way in; a Music4All clip is used whole."""
    total = librosa.get_duration(path=str(path))
    offset = total / 3 if total > 2 * length else 0.0
    y, _ = librosa.load(str(path), sr=sr, mono=True, offset=offset, duration=length)
    return y


def basic_audio_features(y, sr=SR):
    f = {}
    # Named tempo_est because Music4All's metadata already has Spotify's "tempo" column.
    # librosa.feature.tempo estimates tempo without the full beat tracker, which crashed
    # intermittently in testing; we only need the tempo itself.
    onset = librosa.onset.onset_strength(y=y, sr=sr)
    f["tempo_est"] = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=onset, sr=sr))[0])
    f["beat_strength"] = float(onset.mean())
    curves = {
        "loudness": librosa.feature.rms(y=y)[0],
        "centroid": librosa.feature.spectral_centroid(y=y, sr=sr)[0],
        "bandwidth": librosa.feature.spectral_bandwidth(y=y, sr=sr)[0],
        "rolloff": librosa.feature.spectral_rolloff(y=y, sr=sr)[0],
        "flatness": librosa.feature.spectral_flatness(y=y)[0],
        "zcr": librosa.feature.zero_crossing_rate(y)[0],
    }
    for name, v in curves.items():
        f[f"{name}_mean"], f[f"{name}_std"] = float(v.mean()), float(v.std())
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    for i in range(20):
        f[f"mfcc{i}_mean"], f[f"mfcc{i}_std"] = float(mfcc[i].mean()), float(mfcc[i].std())
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
    for i in range(12):
        f[f"chroma{i}"] = float(chroma[i])
    f["key_guess"] = int(chroma.argmax())
    return f


BASIC_COLS = (["tempo_est", "beat_strength"]
              + [f"{n}_{s}" for n in ["loudness", "centroid", "bandwidth", "rolloff", "flatness", "zcr"] for s in ["mean", "std"]]
              + [f"mfcc{i}_{s}" for i in range(20) for s in ["mean", "std"]]
              + [f"chroma{i}" for i in range(12)])


# ---------- MERT embeddings ----------

class MertEncoder:
    def __init__(self, device="mps"):
        import torch
        from transformers import AutoModel, Wav2Vec2FeatureExtractor
        self.torch = torch
        self.proc = Wav2Vec2FeatureExtractor.from_pretrained(
            MERT_NAME, revision=MERT_REVISION, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            MERT_NAME, revision=MERT_REVISION, trust_remote_code=True).to(device).eval()
        self.device = device

        # MERT's own model code does not return the per-layer outputs with recent
        # versions of transformers, so we record them with hooks instead. Layer 0 is
        # the input to the first transformer layer, and layers 1 to 12 are the outputs
        # of each transformer layer, matching the usual "hidden_states" output.
        self._hidden = []
        layers = self.model.encoder.layers
        layers[0].register_forward_pre_hook(lambda module, args: self._hidden.append(args[0]))
        for layer in layers:
            layer.register_forward_hook(
                lambda module, args, out: self._hidden.append(out[0] if isinstance(out, tuple) else out))

    def __call__(self, path):
        """Returns a (13, 768) array: the time-averaged output of every layer."""
        with self.torch.no_grad():
            y = load_clip(path, sr=24000)  # MERT expects 24 kHz audio
            x = self.proc(y, sampling_rate=24000, return_tensors="pt")["input_values"].to(self.device)
            self._hidden.clear()
            self.model(x)
            if len(self._hidden) != 13:
                raise RuntimeError(f"expected 13 MERT layers, got {len(self._hidden)}")
            layers = self.torch.stack(self._hidden).squeeze(1)  # (13, time, 768)
            self._hidden.clear()
            return layers.mean(dim=1).cpu().numpy().astype("float16")


# ---------- Lyric features ----------

_lyric_model = None
LYRIC_DIM = 384
STAT_COLS = ["has_lyrics", "n_words", "n_lines", "unique_word_ratio", "repeated_line_ratio"]


def _get_lyric_model():
    global _lyric_model
    if _lyric_model is None:
        from sentence_transformers import SentenceTransformer
        _lyric_model = SentenceTransformer(LYRIC_MODEL, device="mps")
    return _lyric_model


def lyric_features(text):
    """Returns (counts as a dict, a 384-number embedding). Lyrics are embedded in
    chunks of 8 lines, because the model reads only a few hundred words at a time."""
    lines = [l.strip() for l in (text or "").splitlines() if l.strip()]
    words = re.findall(r"\w+", " ".join(lines).lower())
    stats = {
        "has_lyrics": int(len(words) > 20),
        "n_words": len(words),
        "n_lines": len(lines),
        "unique_word_ratio": len(set(words)) / max(len(words), 1),
        "repeated_line_ratio": 1 - len(set(l.lower() for l in lines)) / max(len(lines), 1),
    }
    if not stats["has_lyrics"]:
        return stats, np.zeros(LYRIC_DIM, dtype="float32")
    chunks = ["\n".join(lines[i:i + 8]) for i in range(0, len(lines), 8)]
    emb = _get_lyric_model().encode(chunks, normalize_embeddings=True).mean(axis=0)
    return stats, emb.astype("float32")
