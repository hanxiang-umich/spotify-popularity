"""Loading and cleaning the Hugging Face Spotify Tracks dataset.

The raw file has one row per (track, genre) pair, so the same track_id can
appear several times. Genre-level analyses use the raw rows; every model uses
one row per track so that no song can sit in both a training and a test fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import HF_CSV_URL, RAW_CSV


def load_raw(path=RAW_CSV) -> pd.DataFrame:
    """Read the CSV from disk, downloading it from Hugging Face if missing."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(HF_CSV_URL)
        df.to_csv(path, index=False)
    else:
        df = pd.read_csv(path)
    return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])


def clean_rows(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Basic cleaning shared by all analyses. Returns the frame and an audit log."""
    log = {"raw_rows": len(raw)}
    df = raw.copy()
    log["missing_text_rows"] = int(df[["artists", "album_name", "track_name"]].isna().any(axis=1).sum())
    df = df.dropna(subset=["artists", "album_name", "track_name"])

    # Physically impossible values are treated as missing, not as real zeros.
    log["duration_zero"] = int((df["duration_ms"] == 0).sum())
    log["tempo_zero"] = int((df["tempo"] == 0).sum())
    log["time_signature_zero"] = int((df["time_signature"] == 0).sum())
    df.loc[df["duration_ms"] == 0, "duration_ms"] = np.nan
    df.loc[df["tempo"] == 0, "tempo"] = np.nan
    df.loc[df["time_signature"] == 0, "time_signature"] = np.nan

    df["duration_min"] = df["duration_ms"] / 60000.0
    df["explicit"] = df["explicit"].astype(int)
    df["primary_artist"] = df["artists"].str.split(";").str[0].str.strip()
    df["n_artists"] = df["artists"].str.count(";") + 1
    log["rows_after_cleaning"] = len(df)
    log["n_genres"] = int(df["track_genre"].nunique())
    log["rows_per_genre_min"] = int(df["track_genre"].value_counts().min())
    log["rows_per_genre_max"] = int(df["track_genre"].value_counts().max())
    return df, log


def dedupe_tracks(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One row per track_id; keep the first genre and count how many genres list it."""
    log = {"unique_track_ids": int(rows["track_id"].nunique())}
    n_genres = rows.groupby("track_id")["track_genre"].nunique().rename("n_genres")
    pop_spread = rows.groupby("track_id")["popularity"].agg(lambda s: s.max() - s.min())
    log["track_ids_in_multiple_genres"] = int((n_genres > 1).sum())
    log["duplicate_rows_removed"] = int(len(rows) - rows["track_id"].nunique())
    log["dup_ids_with_inconsistent_popularity"] = int((pop_spread > 0).sum())
    tracks = rows.drop_duplicates("track_id", keep="first").join(n_genres, on="track_id")
    tracks = tracks.reset_index(drop=True)
    # Same song released under several track_ids (single + album versions, etc.)
    key = tracks["artists"].str.lower() + " || " + tracks["track_name"].str.lower()
    log["same_artist_title_extra_ids"] = int(len(key) - key.nunique())
    log["tracks"] = len(tracks)
    return tracks, log
