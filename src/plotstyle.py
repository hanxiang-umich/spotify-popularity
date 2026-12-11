"""Matplotlib style matched to an IEEE two-column paper (serif, 8 pt)."""
import matplotlib as mpl

GREY = "#A6A6A6"
DARK = "#4D4D4D"
BLUE = "#2E6FD1"
ORANGE = "#D9822B"


def setup():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "TeX Gyre Termes", "Nimbus Roman", "DejaVu Serif"],
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })
