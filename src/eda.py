"""Step 1 - data audit, EDA and hypothesis tests (RQ1).

Run:  python src/eda.py
Writes results/eda_summary.json, results/genre_popularity.csv and figures/fig1_*.pdf
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config import AUDIO_FEATURES, FIG_DIR, HIT_THRESHOLD, RESULTS_DIR
from data import clean_rows, dedupe_tracks, load_raw
from plotstyle import GREY, BLUE, ORANGE, setup


def kruskal_epsilon2(groups: list[np.ndarray]) -> tuple[float, float, float]:
    h, p = stats.kruskal(*groups)
    n = sum(len(g) for g in groups)
    return float(h), float(p), float(h / ((n ** 2 - 1) / (n + 1)))


def rank_biserial(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
    return float(u), float(p), float(2 * u / (len(x) * len(y)) - 1)


def main():
    setup()
    FIG_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    raw = load_raw()
    rows, log_rows = clean_rows(raw)
    tracks, log_tracks = dedupe_tracks(rows)
    out = {"audit_rows": log_rows, "audit_tracks": log_tracks}

    pop = tracks["popularity"]
    out["popularity_tracks"] = {
        "mean": float(pop.mean()), "median": float(pop.median()), "sd": float(pop.std()),
        "zero_share": float((pop == 0).mean()), "zero_n": int((pop == 0).sum()),
        "hit_share": float((pop >= HIT_THRESHOLD).mean()), "hit_n": int((pop >= HIT_THRESHOLD).sum()),
    }
    out["popularity_raw_rows"] = {"mean": float(raw["popularity"].mean()), "zero_n": int((raw["popularity"] == 0).sum())}

    # Zeros: are they concentrated in particular genres?
    zero_by_genre = rows.groupby("track_genre")["popularity"].apply(lambda s: (s == 0).mean()).sort_values(ascending=False)
    out["zero_share_top_genres"] = zero_by_genre.head(5).round(3).to_dict()

    # RQ1 tests --------------------------------------------------------------
    # Genre: raw rows (a track's genre label is defined per row)
    groups = [g["popularity"].to_numpy() for _, g in rows.groupby("track_genre")]
    h, p, eps2 = kruskal_epsilon2(groups)
    out["kruskal_genre"] = {"H": h, "p": p, "epsilon2": eps2, "k": len(groups)}
    genre_stats = rows.groupby("track_genre")["popularity"].agg(["median", "mean", "count"]).sort_values("median")
    genre_stats.to_csv(RESULTS_DIR / "genre_popularity.csv")

    # Explicit vs clean, on unique tracks
    ex = tracks.loc[tracks["explicit"] == 1, "popularity"].to_numpy()
    cl = tracks.loc[tracks["explicit"] == 0, "popularity"].to_numpy()
    u, p, rb = rank_biserial(ex, cl)
    out["mannwhitney_explicit"] = {"U": u, "p": p, "rank_biserial": rb,
                                   "median_explicit": float(np.median(ex)), "median_clean": float(np.median(cl)),
                                   "n_explicit": len(ex), "n_clean": len(cl)}
    # Duration quartiles
    q = pd.qcut(tracks["duration_min"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    groups = [tracks.loc[q == k, "popularity"].to_numpy() for k in ["Q1", "Q2", "Q3", "Q4"]]
    h, p, eps2 = kruskal_epsilon2(groups)
    out["kruskal_duration_quartiles"] = {"H": h, "p": p, "epsilon2": eps2,
                                         "medians": [float(np.median(g)) for g in groups]}
    # Spearman correlations with popularity (unique tracks)
    rho = {}
    for f in AUDIO_FEATURES:
        sub = tracks[[f, "popularity"]].dropna()
        r, pv = stats.spearmanr(sub[f], sub["popularity"])
        rho[f] = {"rho": float(r), "p": float(pv)}
    out["spearman_audio"] = rho

    # Figure 1: (a) popularity distribution, (b) genre medians ---------------
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    n_zero = int((pop == 0).sum())
    counts, _, _ = ax.hist(pop[pop > 0], bins=np.arange(1, 103, 2), color=GREY, edgecolor="white", linewidth=0.3)
    ax.bar(-0.5, n_zero, width=1.6, color=BLUE)  # exact zeros drawn as their own spike
    ax.axvline(HIT_THRESHOLD, color=ORANGE, lw=0.9, ls="--")
    ax.text(HIT_THRESHOLD + 1.5, n_zero * 0.85, f"hit threshold\n(≥{HIT_THRESHOLD}: {out['popularity_tracks']['hit_share']*100:.1f}%)",
            fontsize=7, color=ORANGE, va="top")
    ax.annotate(f"popularity = 0\n{n_zero:,} tracks ({out['popularity_tracks']['zero_share']*100:.1f}%)",
                xy=(0.5, n_zero), xytext=(12, n_zero * 0.92), fontsize=7, color=BLUE,
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.6))
    ax.set_xlabel("Popularity score")
    ax.set_ylabel("Number of tracks")
    ax.set_title("(a) Popularity of unique tracks", fontsize=8.5)

    ax = axes[1]
    zs = zero_by_genre.to_numpy() * 100
    ax.bar(range(len(zs)), zs, width=1.0, color=[BLUE if v > 50 else GREY for v in zs])
    ax.axhline(50, color="#999999", lw=0.5, ls=":")
    top = zero_by_genre[zero_by_genre > 0.5]
    ax.text(len(top) + 2, 62, ", ".join(top.index), fontsize=6.5, color=BLUE, va="center")
    ax.set_xlim(-1, len(zs))
    ax.set_xticks([])
    ax.set_xlabel(f"{len(zs)} genres, sorted")
    ax.set_ylabel("Tracks with popularity 0 (%)")
    ax.set_title("(b) Zero-popularity share by genre", fontsize=8.5)
    out["genres_zero_over_50pct"] = int((zero_by_genre > 0.5).sum())
    out["genres_zero_over_20pct"] = int((zero_by_genre > 0.2).sum())
    big = zero_by_genre[zero_by_genre > 0.2].index
    out["zero_rows_share_from_over20_genres"] = float(rows.loc[rows["popularity"] == 0, "track_genre"].isin(big).mean())
    key = tracks["artists"].str.lower() + "||" + tracks["track_name"].str.lower()
    max_by_key = tracks.groupby(key)["popularity"].max()
    zero_keys = key[tracks["popularity"] == 0]
    out["zero_tracks_with_nonzero_other_version"] = float((zero_keys.map(max_by_key) > 0).mean())
    nzg = rows[rows["popularity"] > 0].groupby("track_genre")["popularity"].median().sort_values()
    out["nonzero_genre_median_low"] = nzg.head(3).to_dict()
    out["nonzero_genre_median_high"] = nzg.tail(3).to_dict()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_distribution_genres.pdf")
    fig.savefig(FIG_DIR / "fig1_distribution_genres.png", dpi=200)

    with open(RESULTS_DIR / "eda_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
