import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# All values are achromatic. Shape and dash encode methods independently of tone.
S0, S1, S2 = "0.40", "0.23", "0.0"
TEXT, MUTED, GRID = "0.0", "0.30", "0.86"
STAGE = {"S0": S0, "S1": S1, "S2": S2}
MARKER = {"S0": "o", "S1": "s", "S2": "^"}
LINE = {"S0": ":", "S1": "--", "S2": "-"}
WIDTH = 7.05

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5,
    "axes.titlesize": 9.5, "axes.labelsize": 8.5, "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0, "legend.fontsize": 8.0,
    "axes.titlelocation": "left", "axes.titleweight": "normal", "axes.titlepad": 5,
    "axes.labelcolor": TEXT, "text.color": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
    "axes.edgecolor": TEXT, "axes.linewidth": .6, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.major.width": .6, "ytick.major.width": .6, "lines.linewidth": 1.15,
    "hatch.linewidth": .45, "pdf.fonttype": 42, "svg.fonttype": "none",
    "svg.hashsalt": "CDC2026-R2-figures", "figure.facecolor": "white", "axes.facecolor": "white",
})


def load_rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def save(fig, out, name):
    out.mkdir(exist_ok=True, parents=True)
    for ext in ("pdf", "svg", "png"):
        meta = {"pdf": {"CreationDate": None, "ModDate": None},
                "svg": {"Date": None}, "png": {}}[ext]
        fig.savefig(out / f"{name}.{ext}", dpi=200, facecolor="white", metadata=meta)
    plt.close(fig)


def grid(ax, axis="x"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, lw=.4, ls=":")


def title(ax, letter, text):
    ax.set_title(f"({letter.lower()})  {text}", loc="left", pad=6)
