"""How much accuracy is lost when the lyrics come from Whisper instead of the dataset.

The app will not have written lyrics: it will transcribe the uploaded song with Whisper. This
script transcribes test songs that have lyrics and scores the final LightGBM model on the same
songs with different lyric inputs:
  - the dataset's lyrics (what the model was trained on)
  - Whisper's transcript of the 30-second clip, as it comes
  - the same transcript with the word and line counts scaled from 30 seconds to the full song
    length, which is closer to what the app sees when it transcribes a whole song
  - no lyrics at all (counts and embedding set to zero, like an instrumental song)
Only the lyric features change; audio, mood, genre, language, length and year stay the same.

It also compares the lyric counts from the two sources and checks whether lyric length is
related to popularity among training songs with lyrics.

Transcripts are saved in cache/whisper/ (one file per song) and reused on later runs.

  python src/whisper_check.py            # 200 test songs
  python src/whisper_check.py --n 20     # a quick test run
"""
import argparse
import json
import re

import joblib
import mlx_whisper
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from tqdm import tqdm

from config import AUDIO_DIR, CACHE, MERT_LAYER, MODELS, RESULTS, SEED, WHISPER_MODEL
from dataset import load_all, load_submodel_predictions, score, tier_accuracy
from extract_lyrics import read_lyrics
from features import STAT_COLS, lyric_features

CLIP_SEC = 30.0
TRANSCRIPTS = CACHE / "whisper"


def transcribe(path):
    """Whisper's transcript, one segment per line (the lyric counts split lyrics by line), and its language."""
    r = mlx_whisper.transcribe(str(path), path_or_hf_repo=WHISPER_MODEL)
    return "\n".join(s["text"].strip() for s in r["segments"]), r["language"]


def cached_transcript(song_id):
    path = TRANSCRIPTS / f"{song_id}.json"
    if not path.exists():
        text, language = transcribe(AUDIO_DIR / f"{song_id}.mp3")
        path.write_text(json.dumps({"text": text, "language": language}, ensure_ascii=False))
    return json.loads(path.read_text())


def first_words_unique_ratio(text, n):
    """Share of unique words among the first n words of a text (words split as in lyric_features),
    so that texts of different lengths can be compared fairly."""
    words = re.findall(r"\w+", text.lower())[:n]
    return len(set(words)) / max(len(words), 1)


def main(n_songs):
    TRANSCRIPTS.mkdir(parents=True, exist_ok=True)
    df, mert, lyr = load_all()
    mood, genre, genre_names = load_submodel_predictions(df)
    bundle = joblib.load(MODELS / "popularity_lgbm.joblib")
    assert bundle["layer"] == MERT_LAYER
    layer = mert[:, MERT_LAYER]
    y = df.popularity.to_numpy(float)

    # Test songs with dataset lyrics, picked at random with a fixed seed
    candidates = df.index[(df.split == "test") & (df.has_lyrics == 1)]
    rows = np.sort(np.random.default_rng(SEED).choice(candidates, n_songs, replace=False))
    sub = df.loc[rows].reset_index(drop=True)
    print(f"{n_songs} test songs with lyrics (out of {len(candidates):,})")

    # ---------- Transcribe ----------
    whisper = [cached_transcript(i) for i in tqdm(sub.id, desc="Whisper")]
    w_stats, w_emb = zip(*(lyric_features(w["text"]) for w in whisper))
    w_stats = pd.DataFrame(w_stats)
    w_emb = np.stack(w_emb)
    scale = (sub.length_sec / CLIP_SEC).to_numpy()

    # ---------- Score the model with each lyric input ----------
    def predict(stats, emb):
        d = sub.copy()
        d[STAT_COLS] = stats[STAT_COLS].to_numpy(float)
        X, _, _ = bundle["builder"].transform(d, layer[rows], emb, mood[rows], genre[rows], genre_names)
        return bundle["model"].predict(X)

    scaled = w_stats.copy()
    scaled[["n_words", "n_lines"]] = scaled[["n_words", "n_lines"]].mul(scale, axis=0).round()
    none = pd.DataFrame([lyric_features("")[0]] * n_songs)
    inputs = {
        "Dataset lyrics": (sub[STAT_COLS], lyr[rows]),
        "Whisper lyrics (30-second clip, counts as transcribed)": (w_stats, w_emb),
        "Whisper lyrics (counts scaled to the full song length)": (scaled, w_emb),
        "No lyrics": (none, np.zeros_like(lyr[rows])),
    }
    preds = {name: predict(*args) for name, args in inputs.items()}
    yt = y[rows]
    table = pd.DataFrame([{"lyrics input": name, **score(yt, p),
                           "tier_accuracy": tier_accuracy(yt, p, bundle["tier_cutoffs"]),
                           "average prediction": p.mean(), "songs": n_songs}
                          for name, p in preds.items()])
    table.round(3).to_csv(RESULTS / "whisper_check.csv", index=False)

    # ---------- Compare the lyric counts from the two sources ----------
    words_clip_equiv = sub.n_words / scale            # dataset words expected in 30 seconds
    per_song = pd.DataFrame({
        "id": sub.id, "popularity": yt, "length_sec": sub.length_sec,
        "dataset_language": sub.lang, "whisper_language": [w["language"] for w in whisper],
        "dataset_n_words": sub.n_words, "whisper_n_words": w_stats.n_words,
        "whisper_n_words_scaled": scaled.n_words,
        "dataset_unique_word_ratio": sub.unique_word_ratio, "whisper_unique_word_ratio": w_stats.unique_word_ratio,
        "dataset_unique_word_ratio_same_length": [
            first_words_unique_ratio(read_lyrics(i), max(int(n), 1)) for i, n in zip(sub.id, w_stats.n_words)],
        "whisper_has_lyrics": w_stats.has_lyrics,
        **{f"pred_{k}": preds[name] for k, name in zip(["dataset", "whisper", "whisper_scaled", "none"], inputs)},
    })
    per_song.round(3).to_csv(RESULTS / "whisper_per_song.csv", index=False)

    ratio = per_song.whisper_n_words_scaled / per_song.dataset_n_words
    compare = pd.DataFrame([
        {"measure": "words per song (Whisper scaled to full length)",
         "dataset median": sub.n_words.median(), "Whisper median": per_song.whisper_n_words_scaled.median(),
         "median Whisper / dataset": ratio.median(),
         "Spearman between sources": spearmanr(sub.n_words, per_song.whisper_n_words_scaled).correlation},
        {"measure": "words in 30 seconds (dataset scaled down)",
         "dataset median": words_clip_equiv.median(), "Whisper median": w_stats.n_words.median(),
         "median Whisper / dataset": (w_stats.n_words / words_clip_equiv).median(),
         "Spearman between sources": spearmanr(words_clip_equiv, w_stats.n_words).correlation},
        {"measure": "share of unique words (each source as is)",
         "dataset median": sub.unique_word_ratio.median(), "Whisper median": w_stats.unique_word_ratio.median(),
         "median Whisper / dataset": (w_stats.unique_word_ratio / sub.unique_word_ratio).median(),
         "Spearman between sources": spearmanr(sub.unique_word_ratio, w_stats.unique_word_ratio).correlation},
        {"measure": "share of unique words (dataset cut to the transcript's word count)",
         "dataset median": per_song.dataset_unique_word_ratio_same_length.median(),
         "Whisper median": w_stats.unique_word_ratio.median(),
         "median Whisper / dataset": (w_stats.unique_word_ratio / per_song.dataset_unique_word_ratio_same_length).median(),
         "Spearman between sources": spearmanr(per_song.dataset_unique_word_ratio_same_length,
                                               w_stats.unique_word_ratio).correlation},
    ])
    compare.round(3).to_csv(RESULTS / "whisper_lyric_stats.csv", index=False)

    # ---------- Is lyric length related to popularity? (training songs with lyrics) ----------
    train = df[(df.split == "train") & (df.has_lyrics == 1)]
    words_per_min = train.n_words / (train.length_sec / 60)
    corr = pd.DataFrame([
        {"measure": m, "songs": len(train),
         "Spearman with popularity": spearmanr(v, train.popularity, nan_policy="omit").correlation,
         "Pearson with popularity": pd.Series(v.to_numpy()).corr(train.popularity.reset_index(drop=True))}
        for m, v in [("words in the lyrics", train.n_words), ("lyric lines", train.n_lines),
                     ("words per minute of song", words_per_min), ("share of unique words", train.unique_word_ratio)]])
    corr.round(3).to_csv(RESULTS / "lyrics_popularity_correlation.csv", index=False)

    # ---------- Report ----------
    lang_match = (per_song.dataset_language == per_song.whisper_language).mean()
    print("\nScores on the same songs with each lyric input:")
    print(table.drop(columns="songs").round(3).to_string(index=False))
    print(f"\nTranscripts with 20 words or fewer (counted as no lyrics): {(w_stats.has_lyrics == 0).sum()} of {n_songs}")
    print(f"Whisper's language matches the dataset's for {lang_match:.0%} of songs")
    print("\nLyric counts, dataset vs Whisper (same songs):")
    print(compare.round(3).to_string(index=False))
    print("\nLyric length and popularity (training songs with lyrics):")
    print(corr.round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=200, help="number of test songs to transcribe")
    main(p.parse_args().n)
