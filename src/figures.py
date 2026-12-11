"""Step 3 - draw Fig. 2-4 from the saved results (no retraining needed).

Run:  python src/figures.py      (after src/models.py)
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import AUDIO_FEATURES, FIG_DIR, RESULTS_DIR
from plotstyle import BLUE, DARK, GREY, ORANGE, setup

PRETTY = {"track_genre": "genre (target-enc.)", "n_versions": "versions of same song",
          "artist_n_tracks": "artist catalogue size", "artist_n_genres": "artist genre breadth",
          "album_n_tracks": "album size", "artist_n_albums": "artist album count",
          "track_name": "title n-grams (SVD)", "n_genres": "genres per track", "duration_min": "duration",
          "n_artists": "number of artists"}


def _save(fig, name):
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=200)
    plt.close(fig)


def fig2_ladder():
    lad = pd.read_csv(RESULTS_DIR / "model_ladder.csv")
    new = lad[lad["scenario"] == "new artist"]
    known = lad[lad["scenario"] == "known artist"]
    labels = ["Mean", "Ridge\n(A)", "GB\n(A)", "GB\n(A+B)", "GB\n(A+B+C)", "GB\n(A+B+C+D)"]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.3), gridspec_kw={"width_ratios": [2.3, 1]}, sharey=True)
    ax = axes[0]
    vals, errs = new["r2_mean"].clip(lower=0).to_numpy(), new["r2_sd"].to_numpy()
    ax.bar(range(len(vals)), vals, yerr=errs, color=[GREY] * (len(vals) - 1) + [BLUE],
           capsize=2, error_kw={"lw": 0.6, "ecolor": DARK})
    for i, (v, e, rm) in enumerate(zip(vals, errs, new["rmse_mean"])):
        ax.text(i, v + e + 0.015, f"{v:.2f}\n(RMSE {rm:.1f})", ha="center", va="bottom", fontsize=6.3, color=DARK)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_ylabel("Cross-validated R²")
    ax.set_ylim(0, 0.8)
    ax.set_title("(a) Unseen artists (GroupKFold by artist)", fontsize=8.5)
    ax = axes[1]
    kv, ke = known["r2_mean"].to_numpy(), known["r2_sd"].to_numpy()
    ax.bar([0, 1], kv, yerr=ke, color=[GREY, ORANGE], capsize=2, error_kw={"lw": 0.6, "ecolor": DARK})
    for i, (v, e, rm) in enumerate(zip(kv, ke, known["rmse_mean"])):
        ax.text(i, v + e + 0.015, f"{v:.2f}\n(RMSE {rm:.1f})", ha="center", va="bottom", fontsize=6.3, color=DARK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["GB\n(A+B+C+D)", "+ artist\ntarget enc."], fontsize=6.8)
    ax.set_title("(b) Seen artists (random KFold)", fontsize=8.5)
    fig.tight_layout()
    _save(fig, "fig2_model_ladder")


def fig3_importance(xmax=0.045):
    imp = pd.read_csv(RESULTS_DIR / "permutation_importance.csv").head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    colors = [GREY if f in AUDIO_FEATURES else BLUE for f in imp["feature"]]
    shown = imp["drop_r2"].clip(upper=xmax)
    ax.barh(range(len(imp)), shown, color=colors, height=0.7)
    for i, (v, s, raw) in enumerate(zip(shown, imp["sd"], imp["drop_r2"])):
        if raw > xmax:
            ax.text(xmax * 0.97, i, f"{raw:.2f} (truncated)", ha="right", va="center", fontsize=6.3, color="white")
        else:
            ax.errorbar(v, i, xerr=s, color=DARK, lw=0.5, capsize=1.5)
    ax.set_xlim(0, xmax)
    ax.set_yticks(range(len(imp)))
    ax.set_yticklabels([PRETTY.get(f, f) for f in imp["feature"]], fontsize=6.8)
    ax.set_xlabel("Drop in test R² when the feature is permuted")
    ax.text(0.98, 0.05, "grey: audio feature\nblue: context feature", transform=ax.transAxes,
            ha="right", fontsize=6.3, color=DARK)
    fig.tight_layout()
    _save(fig, "fig3_permutation_importance")


def fig4_within_genre():
    corr = pd.read_csv(RESULTS_DIR / "within_genre_spearman.csv", index_col=0)
    pvals = pd.read_csv(RESULTS_DIR / "within_genre_pvalues.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    im = ax.imshow(corr.to_numpy(dtype=float), cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto")
    ax.set_xticks(range(corr.shape[1]))
    ax.set_xticklabels(corr.columns, rotation=60, ha="right", fontsize=6.3)
    ax.set_yticks(range(corr.shape[0]))
    ax.set_yticklabels([f.replace("_min", "") for f in corr.index], fontsize=6.5)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            if pvals.iloc[i, j] < 0.05:
                ax.plot(j, i, marker="o", ms=1.6, color="black")
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.ax.tick_params(labelsize=6)
    cb.set_label("Spearman ρ with popularity", fontsize=6.5)
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    _save(fig, "fig4_within_genre_corr")


def main():
    setup()
    FIG_DIR.mkdir(exist_ok=True)
    fig2_ladder()
    fig3_importance()
    fig4_within_genre()


if __name__ == "__main__":
    main()
