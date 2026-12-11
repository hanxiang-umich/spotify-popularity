"""Shared paths and constants for the Spotify popularity project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "dataset.csv"
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"

HF_DATASET = "maharshipandya/spotify-tracks-dataset"
HF_CSV_URL = (
    "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/"
    "resolve/main/dataset.csv"
)

SEED = 507
N_FOLDS = 5
HIT_THRESHOLD = 70

AUDIO_FEATURES = [
    "danceability", "energy", "key", "loudness", "mode", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo",
    "time_signature", "duration_min", "explicit",
]
