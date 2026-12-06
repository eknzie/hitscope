"""HitScope: upload a song and see its predicted Spotify popularity score (0 to 100).

The app measures the song with the same functions used in training (src/features.py) and uses the
saved models, so a song is measured the same way in both places. Every model loads once, at startup.

  python app.py

Data: Music4All (Santana et al., 2020, "Music4All: A New Music Database and its Applications",
IWSSIP 2020). See README.md for the full reference."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import lightgbm  # noqa: F401  must be imported before torch (both bring their own OpenMP library)
import torch

torch.set_num_threads(1)  # with LightGBM loaded, multi-threaded PyTorch CPU code can freeze

import gradio as gr
import joblib
import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlx_whisper
import numpy as np
import pandas as pd
import shap

from config import MERT_LAYER, MODELS, WHISPER_MODEL
from features import (BASIC_COLS, KEYS, SR, STAT_COLS, MertEncoder, basic_audio_features, load_clip,
                      lyric_features)

# Whether the lyrics Whisper transcribes are used as model inputs (see the Whisper check).
USE_LYRICS = True
LANGUAGES = {"en": "English", "pt": "Portuguese", "es": "Spanish", "ko": "Korean", "fr": "French",
             "ja": "Japanese", "de": "German", "pl": "Polish", "it": "Italian", "INTRUMENTAL": "Instrumental"}
GROUP_LABELS = {"audio_basic": "Basic audio (tempo, loudness, timbre)", "audio_mert": "MERT audio embedding",
                "lyrics": "Lyrics", "language": "Language", "mood": "Mood", "genre": "Genre",
                "length": "Song length", "year": "Release year"}
BLUE, RED, INK, INK_2, GRID, AXIS = "#257de0", "#ec4647", "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# ---------- Load every model once ----------
popularity = joblib.load(MODELS / "popularity_lgbm.joblib")
mood_model = joblib.load(MODELS / "mood.joblib")
genre_model = joblib.load(MODELS / "genre.joblib")
app_data = joblib.load(MODELS / "app_data.joblib")
assert popularity["layer"] == mood_model["layer"] == genre_model["layer"] == app_data["layer"] == MERT_LAYER
explainer = shap.TreeExplainer(popularity["model"])
mert = MertEncoder()
mlx_whisper.transcribe(np.zeros(16000, dtype=np.float32), path_or_hf_repo=WHISPER_MODEL)  # loads Whisper now


def transcribe(path):
    """Whisper's transcript of the whole song, one segment per line, and its language code."""
    r = mlx_whisper.transcribe(str(path), path_or_hf_repo=WHISPER_MODEL)
    return "\n".join(s["text"].strip() for s in r["segments"]), r["language"]


def predict_song(path, year=None):
    """Measures one audio file and predicts its popularity. Returns a dict with every
    intermediate result, so the measurements can be checked against the training features."""
    start = time.time()
    clip = load_clip(path)
    if len(clip) < 5 * SR:
        raise gr.Error("Could not read at least 5 seconds of audio from this file.")
    basic = basic_audio_features(clip)
    layers = mert(path)                                    # (13, 768), the same as cache/mert
    emb = layers[MERT_LAYER].astype("float32")
    length_sec = librosa.get_duration(path=str(path))
    text, whisper_lang = transcribe(path)
    stats, lyric_emb = lyric_features(text)
    language = whisper_lang if stats["has_lyrics"] else "INTRUMENTAL"   # Music4All's spelling
    if not USE_LYRICS:
        stats, lyric_emb = lyric_features("")
    year_given = bool(year)
    year = int(year) if year_given else app_data["default_year"]

    row = pd.DataFrame([{**basic, **stats, "lang": language, "length_sec": length_sec, "release": year}])
    x_sub = np.hstack([emb, row[BASIC_COLS].to_numpy(float)[0]])[None]   # the sub-models' inputs
    mood = mood_model["model"].predict(x_sub)
    genre = genre_model["model"].predict_proba(x_sub)
    X, names, groups = popularity["builder"].transform(row, emb[None], lyric_emb[None], mood, genre,
                                                       genre_model["genres"])

    score = float(popularity["model"].predict(X)[0])
    lo, hi = popularity["low"].predict(X)[0], popularity["high"].predict(X)[0]
    margin = popularity["range_margin"]
    low, high = min(lo, hi) - margin, max(lo, hi) + margin

    shap_values = pd.Series(explainer.shap_values(X)[0], index=groups).groupby(level=0).sum()

    query = emb - app_data["mert_mean"]
    similarity = app_data["mert_unit"] @ (query / np.linalg.norm(query))
    top = np.argsort(similarity)[::-1][:5]
    similar = app_data["songs"].iloc[top].assign(similarity=similarity[top].astype(float).round(2))

    return {"score": float(np.clip(score, 0, 100)), "low": float(np.clip(low, 0, 100)),
            "high": float(np.clip(high, 0, 100)), "basic": basic, "mert_layers": layers,
            "length_sec": length_sec, "year": year, "year_given": year_given, "language": language,
            "transcript": text, "lyric_stats": stats, "mood": mood[0], "genre": genre[0],
            "shap_by_group": shap_values, "expected_value": float(explainer.expected_value),
            "similar": similar, "seconds": time.time() - start}


# ---------- Display ----------

def heard_table(r):
    """The 'what the model heard' table."""
    genre_names = genre_model["genres"]
    top3 = np.argsort(r["genre"])[::-1][:3]
    valence, energy, dance = r["mood"]
    lines = [l for l in r["transcript"].splitlines() if l.strip()]
    excerpt = " / ".join(lines[:3])[:160] if r["language"] != "INTRUMENTAL" else "(no lyrics heard)"
    minutes, seconds = divmod(round(r["length_sec"]), 60)
    rows = [("Tempo", f"{r['basic']['tempo_est']:.0f} BPM"),
            ("Key (estimated tonic)", KEYS[r["basic"]["key_guess"]]),
            ("Length", f"{minutes}:{seconds:02d}"),
            ("Likely genres", ", ".join(f"{genre_names[i]} ({r['genre'][i]:.0%})" for i in top3)),
            ("Language", LANGUAGES.get(r["language"], r["language"])),
            ("Energy (0 to 1)", f"{energy:.2f}"),
            ("Danceability (0 to 1)", f"{dance:.2f}"),
            ("Positivity (0 to 1)", f"{valence:.2f}"),
            ("Lyrics excerpt", excerpt)]
    return pd.DataFrame(rows, columns=["What the model heard", "Value"])


def shap_chart(r):
    """One bar per feature group: how many points it added to or removed from the prediction."""
    sv = r["shap_by_group"].rename(index=GROUP_LABELS).sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(sv.index, sv.values, height=0.6, color=[BLUE if v >= 0 else RED for v in sv.values])
    span = max(abs(sv.values).max(), 0.5)
    for i, v in enumerate(sv.values):
        ax.text(v + (0.02 if v >= 0 else -0.02) * span * 2, i, f"{v:+.1f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8, color=INK_2)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_xlim(-span * 1.3, span * 1.3)
    ax.set_xlabel(f"Points added (blue) or removed (red) from the average score, {r['expected_value']:.0f}",
                  color=INK_2)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0, colors=INK)
    ax.tick_params(axis="x", colors=INK_2)
    fig.tight_layout()
    plt.close(fig)
    return fig


def run(path, year):
    if not path:
        raise gr.Error("Upload an MP3 first.")
    r = predict_song(path, year)
    year_note = f"release year {r['year']}" + ("" if r["year_given"] else " (not given, so the training median is used)")
    lyrics_note = "" if USE_LYRICS else "\n\nLyrics are not used: transcribed lyrics made predictions less accurate."
    headline = (f"## Predicted popularity: {r['score']:.0f} / 100\n"
                f"**Likely range: {r['low']:.0f} to {r['high']:.0f}** "
                f"(about 80% of test songs fell inside their range)\n\n"
                f"Based on {year_note}. Analysed in {r['seconds']:.0f} seconds.{lyrics_note}")
    similar = r["similar"].rename(columns={"artist": "Artist", "song": "Song", "release": "Year",
                                           "popularity": "True popularity", "similarity": "Similarity"})
    return headline, heard_table(r), shap_chart(r), similar


with gr.Blocks(title="HitScope") as demo:
    gr.Markdown("# HitScope\nUpload a song to estimate its Spotify popularity score (0 to 100) "
                "from its sound and lyrics.")
    with gr.Row():
        audio = gr.Audio(type="filepath", label="Song (MP3)")
        year = gr.Number(label="Release year (optional)", value=None, precision=0)
    button = gr.Button("Predict", variant="primary")
    headline = gr.Markdown()
    heard = gr.Dataframe(label="What the model heard", wrap=True)
    chart = gr.Plot(label="What pushed the prediction up or down (by feature group)")
    similar = gr.Dataframe(label="The 5 most similar training songs (by sound, MERT embedding)")
    button.click(run, [audio, year], [headline, heard, chart, similar])
    gr.Markdown("Trained on the Music4All database: Santana et al., *Music4All: A New Music Database and "
                "its Applications*, IWSSIP 2020.")

if __name__ == "__main__":
    demo.launch()
