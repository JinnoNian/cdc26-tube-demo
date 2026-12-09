"""Plot the flight model-scope diagnostics at the manuscript's two-column width."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


HERE = Path(__file__).resolve().parent
SERIES = (
    ("outer_predictor", "Predictor (24 flights)", "0.30", "-.", "^", "white"),
    ("rigid_guarded", "Rigid, reserves on (8)", "black", "-", "o", "black"),
    ("rigid_unguarded", "Rigid, reserves off (8)", "0.35", "--", "s", "white"),
)


def read_rows(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def ecdf(ax, values, domain, shade, line, marker, face):
    x = np.sort(values.ravel())
    if x[0] < domain[0] or x[-1] > domain[1]:
        raise ValueError("A measured step would fall outside the plotted range.")
    cumulative = np.arange(1, x.size + 1) / x.size
    ax.step(np.r_[domain[0], x, domain[1]], np.r_[0., cumulative, 1.],
            where="post", color=shade, linestyle=line, linewidth=1.)
    # The points sit on observed ECDF steps, including ties near predictor roundoff.
    idx = np.searchsorted(cumulative, [.25, .5, .75])
    ax.plot(x[idx], cumulative[idx], linestyle="none", marker=marker,
            markeredgecolor=shade, markerfacecolor=face, markersize=3.,
            markeredgewidth=.65)


def panel(ax, letter, title):
    ax.set_title(f"({letter})  {title}", loc="left", pad=5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3, width=.6, pad=2.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5,
        "axes.labelsize": 8.5, "axes.titlesize": 9., "xtick.labelsize": 8.,
        "ytick.labelsize": 8., "legend.fontsize": 8., "axes.linewidth": .6,
        "axes.edgecolor": "black", "axes.labelcolor": "black", "text.color": "black",
        "xtick.color": "black", "ytick.color": "black", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "cdc26-r2-flight",
    })
    batches = {}
    for key, *_ in SERIES:
        with np.load(args.results / (key + ".npz")) as source:
            batches[key] = {name: source[name] for name in ("M_norm", "defect_m")}
    rows = read_rows(args.results / "source_summary.csv")
    episodes = read_rows(args.results / "per_flight.csv")
    gate = json.loads((args.results / "terminal_gate.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(7.05, 4.12))
    fig.subplots_adjust(left=.09, right=.982, bottom=.12, top=.86, hspace=.76, wspace=.39)
    a, b, c, d = axes.flatten()
    handles = [Line2D([], [], label=label, color=shade, linestyle=line, linewidth=1.,
                      marker=marker, markerfacecolor=face, markeredgewidth=.65, markersize=3.)
               for _, label, shade, line, marker, face in SERIES]
    fig.legend(handles=handles, frameon=False, loc="upper center",
               bbox_to_anchor=(.52, .996), ncol=3, handlelength=2.8,
               columnspacing=2., handletextpad=.55)

    panel(a, "a", "Residual magnitude")
    panel(b, "b", "Departure from the wind subspace")
    a.axvline(gate["old_wind_M"], color="black", linestyle=":", linewidth=.85, zorder=0)
    a.text(gate["old_wind_M"] * 1.10, .30, "Wind bound", fontsize=8.,
           rotation=90, va="bottom", ha="left")
    for key, _, shade, line, marker, face in SERIES:
        ecdf(a, batches[key]["M_norm"], (.002, .9), shade, line, marker, face)
        ecdf(b, 1000 * batches[key]["defect_m"], (-.9, 27), shade, line, marker, face)
    a.set_xscale("log")
    a.set_xlim(.002, .9)
    a.set_xticks([.003, .01, .03, .1, .3, .8], labels=[".003", ".01", ".03", ".1", ".3", ".8"])
    a.minorticks_off()
    a.set_xlabel(r"One-step residual $\|r\|_M$")
    for ax in (a, b):
        ax.set_yticks([0, .25, .5, .75, 1], labels=["0", ".25", ".5", ".75", "1"])
        ax.set_ylim(-.035, 1.035)
        ax.set_ylabel("Fraction of updates")
    b.set_xlim(-.9, 27)
    b.set_xticks([0, 5, 10, 15, 20, 25])
    b.set_xlabel(r"$\|r_p-(0.1\,\mathrm{s})r_v\|_2$ (mm)")

    panel(c, "c", "Guarded rigid-body residual")
    locations = np.arange(5)[::-1]
    names = ["orientation", "rotor_response", "wind", "translation", "allocation"]
    labels = ["Attitude", "Motor lag", "Wind", "Drag / step", "Allocation"]
    summary = {r["source"]: r for r in rows
               if r["case"] == "rigid_guarded" and r["quantity"] == "vel_mps"}
    for y, name in zip(locations, names):
        row = summary[name]
        q, maximum = float(row["p95"]), float(row["maximum"])
        c.hlines(y, q, maximum, color="0.6", linewidth=.8)
        c.plot(maximum, y, "x", color="black", markersize=4., markeredgewidth=.85, clip_on=False)
        c.plot(q, y, "o", color="black", markersize=3.5, clip_on=False)
    c.set_yticks(locations, labels=labels)
    c.tick_params(axis="y", length=0)
    c.set_ylim(-.55, 4.75)
    c.set_xlim(-.018, .94)
    c.set_xticks([0, .2, .4, .6, .8])
    c.set_xlabel(r"Velocity contribution norm (m s$^{-1}$)")
    c.legend(handles=[
        Line2D([], [], linestyle="none", marker="o", color="black",
               markersize=3.5, label="95th percentile"),
        Line2D([], [], linestyle="none", marker="x", color="black",
               markersize=4., label="Maximum"),
    ], frameon=False, loc="center right", bbox_to_anchor=(1., .33),
             handlelength=1., handletextpad=.35, borderaxespad=0)

    panel(d, "d", "Minimum center clearance")
    paired = {(r["case"], int(r["seed"])): float(r["min_clearance_m"]) for r in episodes
              if r["method"] == "contraction"}
    d.axhline(0., color="black", linestyle=":", linewidth=.85, zorder=0)
    for seed in sorted({seed for _, seed in paired}):
        yy = [paired["rigid_guarded", seed], paired["rigid_unguarded", seed]]
        d.plot([0, 1], yy, color="0.60", linewidth=.8, zorder=1)
        d.plot(0, yy[0], marker="o", color="black", markersize=3., zorder=2)
        d.plot(1, yy[1], marker="s", color="0.35", markerfacecolor="white",
               markeredgewidth=.65, markersize=3., zorder=2)
    d.set_xlim(-.25, 1.25)
    d.set_ylim(min(paired.values()) - .045, max(paired.values()) + .045)
    d.set_xticks([0, 1], labels=["Reserves on", "Reserves off"])
    d.set_yticks([-.4, -.2, 0., .2])
    d.set_ylabel("Nearest wall (m)")

    for ext in ("pdf", "svg", "png"):
        options = {"dpi": 220} if ext == "png" else {}
        if ext == "pdf":
            options["metadata"] = {"CreationDate": None, "ModDate": None,
                                   "Title": "Flight model mismatch and clearance"}
        if ext == "svg":
            options["metadata"] = {"Date": None}
        fig.savefig(args.out / ("flight_mismatch." + ext), **options)
    plt.close(fig)


if __name__ == "__main__":
    main()
