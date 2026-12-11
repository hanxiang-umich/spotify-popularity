"""Feature blocks for the model ladder.

Block A  audio       : Spotify audio descriptors + explicit flag
Block B  genre       : primary genre (target-encoded inside each fold) + number of genres
Block C  artist      : non-target artist context (catalogue size, genre breadth, collaborators)
Block D  title text  : character n-gram TF-IDF -> SVD, writing-script flags, version keywords
Artist target encoding (artist's mean popularity) is only meaningful when the artist
was seen in training, so it is used only in the "known artist" scenario.
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import TargetEncoder

from config import AUDIO_FEATURES, SEED

KEYWORDS = ["remix", "live", "remaster", "feat", "version", "edit", "acoustic", "instrumental", "mix"]
SCRIPTS = ["latin", "cjk", "hangul", "kana", "cyrillic", "arabic", "devanagari", "other"]


def _script_of(ch: str) -> str | None:
    if not ch.isalpha():
        return None
    name = unicodedata.name(ch, "")
    if name.startswith("LATIN"):
        return "latin"
    if name.startswith("HANGUL"):
        return "hangul"
    if name.startswith(("HIRAGANA", "KATAKANA")):
        return "kana"
    if name.startswith("CJK"):
        return "cjk"
    if name.startswith("CYRILLIC"):
        return "cyrillic"
    if name.startswith("ARABIC"):
        return "arabic"
    if name.startswith("DEVANAGARI"):
        return "devanagari"
    return "other"


def title_script(title: str) -> str:
    """Dominant writing script of a title (kana beats CJK so Japanese is not read as Chinese)."""
    counts: dict[str, int] = {}
    for ch in str(title):
        s = _script_of(ch)
        if s:
            counts[s] = counts.get(s, 0) + 1
    if not counts:
        return "latin"
    if counts.get("kana"):
        return "kana"
    return max(counts, key=counts.get)


def add_context_features(tracks: pd.DataFrame) -> pd.DataFrame:
    """Artist context (Block C) and hand-made title features (Block D). No target used."""
    df = tracks.copy()
    g = df.groupby("primary_artist")
    df["artist_n_tracks"] = g["track_id"].transform("count")
    df["artist_n_genres"] = g["track_genre"].transform("nunique")
    df["artist_n_albums"] = g["album_name"].transform("nunique")
    df["album_n_tracks"] = df.groupby(["primary_artist", "album_name"])["track_id"].transform("count")
    # How many track_ids carry the same artist + title (single, album, compilation versions)
    song_key = df["artists"].str.lower() + " || " + df["track_name"].str.lower()
    df["n_versions"] = song_key.map(song_key.value_counts())

    title = df["track_name"].astype(str)
    df["title_len"] = title.str.len()
    df["title_words"] = title.str.split().str.len()
    df["title_has_paren"] = title.str.contains(r"[\(\[]").astype(int)
    low = title.str.lower()
    for kw in KEYWORDS:
        df[f"kw_{kw}"] = low.str.contains(rf"\b{re.escape(kw)}", regex=True).astype(int)
    df["title_script"] = title.map(title_script)
    for s in SCRIPTS[1:]:
        df[f"script_{s}"] = (df["title_script"] == s).astype(int)
    return df


BLOCK_B = ["track_genre", "n_genres"]
BLOCK_C = ["n_artists", "artist_n_tracks", "artist_n_genres", "artist_n_albums", "album_n_tracks", "n_versions"]
BLOCK_D_HAND = (["title_len", "title_words", "title_has_paren"]
                + [f"kw_{k}" for k in KEYWORDS] + [f"script_{s}" for s in SCRIPTS[1:]])


def column_sets():
    a = list(AUDIO_FEATURES)
    b = a + BLOCK_B
    c = b + BLOCK_C
    d = c + BLOCK_D_HAND + ["track_name"]
    return {"A: audio": a, "A+B: +genre": b, "A+B+C: +artist context": c, "A+B+C+D: +title text": d}


def make_preprocessor(columns: list[str], artist_te: bool = False) -> ColumnTransformer:
    """Fold-safe preprocessing: every fitted step sees only the training fold."""
    numeric = [c for c in columns if c not in ("track_genre", "track_name", "primary_artist")]
    parts = [("num", "passthrough", numeric)]
    if "track_genre" in columns:
        parts.append(("genre_te", TargetEncoder(random_state=SEED), ["track_genre"]))
    if "track_name" in columns:
        parts.append(("title_svd", make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=5, max_features=50000, sublinear_tf=True),
            TruncatedSVD(n_components=20, random_state=SEED)), "track_name"))
    if artist_te:
        parts.append(("artist_te", TargetEncoder(random_state=SEED), ["primary_artist"]))
    return ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)
