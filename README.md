# What Makes a Song Popular?

DATASCI 507 final project (Hanxiang Liu). The project asks how much of a track's Spotify popularity can be predicted from its audio features, genre, artist and catalogue context, and title, using the open [Spotify Tracks dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) on Hugging Face (114,000 rows, 114 genres).

The report is in [`report/main.pdf`](report/main.pdf), written in the IEEE conference format.

## Main results

All numbers come from 5-fold cross-validation grouped by artist, so every test artist is unseen in training. The regression uses the 80,293 tracks with popularity above 0.

| Model | Features | RMSE | MAE | R² |
|---|---|---|---|---|
| Mean baseline | none | 18.13 | 15.13 | 0.000 |
| Ridge | A: audio | 17.46 | 14.35 | 0.072 |
| Gradient boosting | A: audio | 16.55 | 13.20 | 0.165 |
| Gradient boosting | A + B: genre | 13.35 | 9.26 | 0.456 |
| Gradient boosting | A + B + C: artist and catalogue context | 12.57 | 8.83 | 0.518 |
| Gradient boosting | A + B + C + D: title text | **12.36** | **8.66** | **0.535** |
| Gradient boosting, seen artists | A–D + artist target encoding | 10.59 | 6.88 | 0.659 |

- **Zero popularity:** 10.5% of tracks score exactly 0. These tracks are concentrated in 29 genres and are predicted with ROC-AUC 0.917.
- **Audio features:** no single audio feature matters much, and several reverse sign between genres. For example, loudness correlates with popularity at ρ = +0.55 in k-pop and ρ = −0.35 in sleep.

## Repository layout

```
spotify-popularity/
├── run_all.py            # runs the whole pipeline (about 10 min on a laptop CPU)
├── requirements.txt
├── src/
│   ├── config.py         # paths and constants
│   ├── data.py           # download, cleaning, de-duplication
│   ├── features.py       # the four feature blocks and fold-safe preprocessing
│   ├── eda.py            # data audit, hypothesis tests, Fig. 1 (RQ1)
│   ├── models.py         # zero classifier, model ladder, importance (RQ2, RQ3)
│   ├── figures.py        # Fig. 2-4 from saved results
│   └── plotstyle.py      # matplotlib style for IEEE figures
├── results/              # JSON / CSV outputs that the report quotes
├── figures/              # PDF + PNG figures
├── report/               # main.tex, IEEEtran.cls, main.pdf
└── data/                 # dataset.csv (downloaded automatically, not tracked by git)
```

## How to run

```bash
pip install -r requirements.txt
python run_all.py
```

`src/data.py` downloads `dataset.csv` from Hugging Face the first time it runs. You can also put the file in `data/` yourself. Each step can be run on its own:

```bash
python src/eda.py      # ~5 s
python src/models.py   # ~10 min, 2 CPU cores
python src/figures.py  # redraw Fig. 2-4 only
```

To rebuild the report:

```bash
cd report && pdflatex main && pdflatex main
```

Every random step uses the seed `507`. Two full runs produced identical results.

## Method in brief

1. **Cleaning.** One row with missing text is dropped. Zeros in tempo and time signature are treated as missing. The file has one row per (track, genre) pair, so 24,259 duplicate rows are removed, leaving 89,740 unique tracks.
2. **Two-part model.**
   - Part 1 classifies whether popularity is 0.
   - Part 2 regresses popularity for tracks above 0.
3. **Feature blocks**, added one at a time:
   - A: audio features
   - B: genre, target-encoded inside each fold
   - C: artist and catalogue context, which uses no target information
   - D: title character n-grams (TF-IDF reduced with SVD), writing script and version keywords
4. **Validation.**
   - The main protocol is `GroupKFold` by primary artist.
   - The secondary protocol is shuffled `KFold` with the artist's out-of-fold mean popularity added.
   - All preprocessing sits inside scikit-learn pipelines.
5. **Interpretation.** Permutation importance on held-out data, plus within-genre Spearman correlations.

## Use of generative AI

Generative AI (Claude) was used for coding assistance and for editing the English of the report, following the U-M GenAI guidelines. All numbers in the report are produced by the code in this repository. Every reference was checked against its original source.
