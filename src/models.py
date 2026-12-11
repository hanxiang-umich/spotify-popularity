"""Step 2 - model ladder, zero-popularity classifier and interpretation (RQ2, RQ3).

Run:  python src/models.py
Writes results/*.csv|json and figures/fig2_*, fig3_*, fig4_*.

Design
* Unit of analysis: unique track_id (see data.dedupe_tracks).
* Two-part (hurdle) view of popularity:
    part 1  P(popularity = 0)            -> classifier, ROC-AUC
    part 2  popularity | popularity > 0  -> regression ladder, RMSE / MAE / R^2
* Main scenario "new artist": GroupKFold by primary artist, so every test artist is unseen.
* Secondary scenario "known artist": shuffled KFold + artist target encoding.
"""
from __future__ import annotations

import json
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import AUDIO_FEATURES, FIG_DIR, N_FOLDS, RESULTS_DIR, SEED
from data import clean_rows, dedupe_tracks, load_raw
from features import add_context_features, column_sets, make_preprocessor
import figures
from plotstyle import setup

warnings.filterwarnings("ignore", category=FutureWarning)

HGB_PARAMS = dict(max_iter=400, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40,
                  l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                  n_iter_no_change=20, random_state=SEED)


def hgb_reg(cols, artist_te=False):
    return make_pipeline(make_preprocessor(cols, artist_te), HistGradientBoostingRegressor(**HGB_PARAMS))


def ridge_reg(cols):
    return make_pipeline(make_preprocessor(cols), SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))


def cv_regression(model_fn, X, y, splits):
    fold_scores, oof = [], np.full(len(y), np.nan)
    for tr, te in splits:
        m = model_fn()
        m.fit(X.iloc[tr], y.iloc[tr])
        pred = np.clip(m.predict(X.iloc[te]), 0, 100)
        oof[te] = pred
        fold_scores.append({
            "rmse": mean_squared_error(y.iloc[te], pred) ** 0.5,
            "mae": mean_absolute_error(y.iloc[te], pred),
            "r2": r2_score(y.iloc[te], pred),
        })
    s = pd.DataFrame(fold_scores)
    return {**{f"{k}_mean": float(s[k].mean()) for k in s}, **{f"{k}_sd": float(s[k].std()) for k in s}}, oof


def main():
    setup()
    t0 = time.time()
    rows, _ = clean_rows(load_raw())
    tracks, _ = dedupe_tracks(rows)
    df = add_context_features(tracks)
    sets = column_sets()
    results = {"n_tracks": len(df)}

    # ---------------- Part 1: zero vs non-zero ------------------------------
    y0 = (df["popularity"] == 0).astype(int)
    groups_all = df["primary_artist"]
    gkf = GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    zero_auc = {}
    for name, cols in sets.items():
        oof = np.zeros(len(df))
        for tr, te in gkf.split(df, y0, groups_all):
            m = make_pipeline(make_preprocessor(cols), HistGradientBoostingClassifier(**HGB_PARAMS))
            m.fit(df.iloc[tr], y0.iloc[tr])
            oof[te] = m.predict_proba(df.iloc[te])[:, 1]
        zero_auc[name] = {"roc_auc": float(roc_auc_score(y0, oof)), "pr_auc": float(average_precision_score(y0, oof))}
        print("zero", name, zero_auc[name], f"{time.time()-t0:.0f}s", flush=True)
    results["zero_classifier"] = {"prevalence": float(y0.mean()), "by_block": zero_auc}

    # ---------------- Part 2: regression on non-zero tracks -----------------
    nz = df[df["popularity"] > 0].reset_index(drop=True)
    y = nz["popularity"].astype(float)
    groups = nz["primary_artist"]
    results["n_nonzero"] = len(nz)
    results["n_artists_nonzero"] = int(groups.nunique())
    g_splits = list(GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(nz, y, groups))
    k_splits = list(KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(nz, y))

    ladder = []
    r, _ = cv_regression(lambda: DummyRegressor(), nz[["danceability"]], y, g_splits)
    ladder.append({"scenario": "new artist", "model": "Mean baseline", "features": "-", **r})
    r, _ = cv_regression(lambda: ridge_reg(sets["A: audio"]), nz, y, g_splits)
    ladder.append({"scenario": "new artist", "model": "Ridge", "features": "A: audio", **r})
    print("ridge done", f"{time.time()-t0:.0f}s", flush=True)
    oof_best = None
    for name, cols in sets.items():
        r, oof = cv_regression(lambda c=cols: hgb_reg(c), nz, y, g_splits)
        ladder.append({"scenario": "new artist", "model": "Gradient boosting", "features": name, **r})
        oof_best = oof
        print("reg", name, round(r["r2_mean"], 4), f"{time.time()-t0:.0f}s", flush=True)
    # known-artist scenario: full feature set, with and without artist target encoding
    full = sets["A+B+C+D: +title text"]
    r, _ = cv_regression(lambda: hgb_reg(full), nz, y, k_splits)
    ladder.append({"scenario": "known artist", "model": "Gradient boosting", "features": "A+B+C+D", **r})
    r, _ = cv_regression(lambda: hgb_reg(full + ["primary_artist"], artist_te=True), nz, y, k_splits)
    ladder.append({"scenario": "known artist", "model": "Gradient boosting", "features": "A+B+C+D + artist target enc.", **r})
    print("known artist done", f"{time.time()-t0:.0f}s", flush=True)
    lad = pd.DataFrame(ladder)
    lad.to_csv(RESULTS_DIR / "model_ladder.csv", index=False)
    results["ladder"] = ladder

    # Sensitivity: same full model on ALL tracks (zeros included)
    y_all = df["popularity"].astype(float)
    g_all = list(GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(df, y_all, groups_all))
    r, _ = cv_regression(lambda: hgb_reg(sets["A: audio"]), df, y_all, g_all)
    r_full, _ = cv_regression(lambda: hgb_reg(full), df, y_all, g_all)
    results["sensitivity_all_tracks"] = {"audio": r, "full": r_full}
    print("sensitivity done", f"{time.time()-t0:.0f}s", flush=True)

    # ---------------- Interpretation (RQ3) ---------------------------------
    tr, te = g_splits[0]
    model = hgb_reg(full).fit(nz.iloc[tr], y.iloc[tr])
    te_s = nz.iloc[te].sample(n=min(8000, len(te)), random_state=SEED)
    pi = permutation_importance(model, te_s, y.loc[te_s.index], n_repeats=5, random_state=SEED,
                                scoring="r2", n_jobs=1)
    imp = pd.DataFrame({"feature": te_s.columns, "drop_r2": pi.importances_mean, "sd": pi.importances_std})
    imp = imp[imp["feature"].isin(set(full))].sort_values("drop_r2", ascending=False)
    imp.to_csv(RESULTS_DIR / "permutation_importance.csv", index=False)
    results["permutation_importance_top"] = imp.head(12).to_dict("records")
    print("importance done", f"{time.time()-t0:.0f}s", flush=True)

    # Within-genre Spearman correlations (non-zero raw rows: genre is a row label)
    rows_nz = rows[rows["popularity"] > 0]
    genres = ["pop", "hip-hop", "k-pop", "edm", "rock", "country", "latin", "classical", "jazz", "metal", "ambient", "sleep"]
    feats = ["danceability", "energy", "loudness", "valence", "acousticness", "instrumentalness", "speechiness", "duration_min"]
    corr = pd.DataFrame(index=feats, columns=genres, dtype=float)
    pvals = corr.copy()
    for gname in genres:
        sub = rows_nz[rows_nz["track_genre"] == gname]
        for f in feats:
            s = sub[[f, "popularity"]].dropna()
            rho, p = stats.spearmanr(s[f], s["popularity"])
            corr.loc[f, gname], pvals.loc[f, gname] = rho, p
    corr.to_csv(RESULTS_DIR / "within_genre_spearman.csv")
    pvals.to_csv(RESULTS_DIR / "within_genre_pvalues.csv")
    pooled = {f: float(stats.spearmanr(*rows_nz[[f, "popularity"]].dropna().T.values)[0]) for f in feats}
    results["within_genre"] = {
        "n_cells": int(corr.size), "n_sig_05": int((pvals < 0.05).sum().sum()),
        "sign_flips": {f: int(((corr.loc[f] > 0) & (pvals.loc[f] < 0.05)).sum()) for f in feats},
        "sign_neg": {f: int(((corr.loc[f] < 0) & (pvals.loc[f] < 0.05)).sum()) for f in feats},
        "pooled_rho": pooled, "max_abs_rho": float(corr.abs().max().max()),
        "n_per_genre": {g: int((rows_nz["track_genre"] == g).sum()) for g in genres},
    }

    figures.main()

    results["runtime_s"] = round(time.time() - t0, 1)
    with open(RESULTS_DIR / "model_results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(lad.round(3).to_string())
    print(json.dumps({k: v for k, v in results.items() if k not in ("ladder",)}, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
