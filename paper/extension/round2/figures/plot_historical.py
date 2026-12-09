"""Redraw the fixed-terminal R1 ablation from the archived masks and paired episodes."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
R1 = HERE.parents[1] / "round1" / "pendulum"
HORIZONS = (2, 4, 6, 10, 15, 20)
# Method names, dash pattern, mark, and fill remain discrete under grayscale printing.
STYLE = {
    "original": ("Original", "-", "o", "black"),
    "control_tuned_single": ("Action-tuned single", "--", "D", "white"),
    "independent": ("Independent", "-.", "s", "white"),
    "cross": ("Cross-metric", "-", "o", "white"),
    "polygon": ("Polygon tube", ":", "^", "black"),
}


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def historical_data():
    rowfiles = [R1 / name / "first_action_summary.csv" for name in ("data", "control_data")]
    statistics = {(int(r["N"]), r["method"]): r for f in rowfiles for r in read_csv(f)}
    widths, starts = {}, {}
    with np.load(R1 / "data/paired_masks.npz") as base, np.load(R1 / "control_data/single_masks.npz") as single:
        grid = base["u_grid"]
        nstates = len(base["state"])
        assert (len(grid), nstates) == (1001, 2000)
        for method in STYLE:
            source = single if method == "control_tuned_single" else base
            imethod = source["methods"].tolist().index(method)
            for n in HORIZONS:
                ihorizon = source["horizons"].tolist().index(n)
                packed = source["packed"][ihorizon]
                packed = packed if source is single else packed[imethod]
                mask = np.unpackbits(packed, axis=1, count=len(grid)).astype(bool)
                # Historical trapezoidal width on the 0.02 grid, retaining half endpoints.
                width = .02 * (mask.sum(axis=1) - .5*mask[:, 0] - .5*mask[:, -1])
                widths[n, method] = width.mean()
                starts[n, method] = int(mask.any(axis=1).sum())
                archived = statistics[n, method]
                assert abs(widths[n, method] - float(archived["width_trapezoid"])) < 1.e-11
                assert starts[n, method] == int(archived["fresh"])

    control = R1 / "control_data"
    intervals = {r["reference"]: r for r in read_csv(control / "intervention_ci.csv")}
    episodes = {(r["method"], int(r["seed"])): float(r["mean_intervention"])
                for r in read_csv(control / "paired_episode.csv") if int(r["steps"]) == 150}
    seeds = range(1000, 1050)
    bootstrap = np.random.default_rng(61328)
    # Replay the same whole-episode resamples in the historical order.
    for ref in ("original", "independent", "polygon", "control_tuned_single"):
        dif = np.array([episodes["cross", s] - episodes[ref, s] for s in seeds])
        assert len(dif) == int(intervals[ref]["n_paired"]) == 50
        low, high = np.percentile(bootstrap.choice(dif, (20000, len(dif))).mean(axis=1), [2.5, 97.5])
        expected = [float(intervals[ref][key]) for key in ("paired_difference", "lower95", "upper95")]
        np.testing.assert_allclose([dif.mean(), low, high], expected, atol=1.e-13, rtol=0)
    return widths, starts, intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    widths, starts, intervals = historical_data()

    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.6,
        "axes.titlesize": 9, "axes.titleweight": "normal", "axes.labelsize": 8.6,
        "xtick.labelsize": 8.1, "ytick.labelsize": 8.1, "legend.fontsize": 8.1,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": .6, "ytick.major.width": .6,
        "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "cdc2026-r2-historical-bw",
    })
    fig = plt.figure(figsize=(7.05, 4.6))
    layout = fig.add_gridspec(2, 2, width_ratios=(1.32, 1), height_ratios=(1, .85),
                              left=.125, right=.975, bottom=.115, top=.855, hspace=.83, wspace=.72)
    width_ax = fig.add_subplot(layout[0, 0])
    count_ax = fig.add_subplot(layout[0, 1])
    forest_ax = fig.add_subplot(layout[1, :])
    box = forest_ax.get_position()
    forest_ax.set_position([.165, box.y0, box.x1-.165, box.height])
    for method in tuple(STYLE)[1:]:
        label, dash, mark, fill = STYLE[method]
        ys = [widths[n, method] - widths[n, "original"] for n in HORIZONS]
        width_ax.plot(HORIZONS, ys, color="black", lw=.95, ls=dash, marker=mark,
                      ms=3.6, mfc=fill, mec="black", mew=.75, label=label)
    width_ax.set(xlabel="Prediction horizon", ylabel="Mean width minus original",
                 xticks=HORIZONS, xlim=(1.25, 20.75))
    width_ax.set_title("(a)  Certified first-input width", loc="left", pad=6)
    fig.legend(*width_ax.get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.52, .995), frameon=False, ncol=4, columnspacing=1.4, handlelength=2.7)
    labels = []
    for i, method in enumerate(STYLE):
        label, _, mark, fill = STYLE[method]
        count = starts[10, method]
        count_ax.plot(count, i, ls="none", marker=mark, mfc=fill, mec="black", mew=.8, ms=4.6)
        count_ax.annotate(f"{count:,}", (count, i), xytext=(4, 0), textcoords="offset points",
                          ha="left", va="center", fontsize=8)
        labels.append(label)
    count_ax.set(yticks=range(len(labels)), yticklabels=labels, ylim=(4.6, -.6),
                 xticks=[1920, 1930, 1940], xlim=(1916, 1951), xlabel="States with a certificate")
    count_ax.set_title(r"(b)  Fresh states ($N=10$, $n=2{,}000$)", loc="left", pad=6)
    count_ax.tick_params(axis="y", length=0, pad=3)
    count_ax.spines["left"].set_visible(False)

    refs = ("original", "control_tuned_single", "independent", "polygon")
    forest_ax.axvline(0, ls="--", color="0.48", lw=.75, zorder=0)
    for i, ref in enumerate(refs):
        r = intervals[ref]
        mean, low, high = [float(r[k]) for k in ("paired_difference", "lower95", "upper95")]
        _, _, mark, fill = STYLE[ref]
        forest_ax.errorbar(mean, i, xerr=[[mean-low], [high-mean]], fmt=mark, mfc=fill,
                           mec="black", color="black", mew=.8, ms=4.4, capsize=2.8, elinewidth=1.0)
    forest_ax.set(yticks=range(len(refs)), yticklabels=[STYLE[m][0] for m in refs],
                  ylim=(3.55, -.6), xlabel="Mean action correction, cross-metric minus comparator")
    forest_ax.tick_params(axis="y", length=0)
    forest_ax.spines["left"].set_visible(False)
    forest_ax.set_title(r"(c)  Paired intervention difference ($N=10$, 50 episodes, 95% bootstrap intervals)",
                        loc="left", pad=7)
    for ext in ("pdf", "svg", "png"):
        metadata = {"pdf": {"CreationDate": None, "ModDate": None}, "svg": {"Date": None}, "png": {}}[ext]
        fig.savefig(args.out / f"historical_ablation.{ext}", dpi=200, facecolor="white", metadata=metadata)
    plt.close(fig)


if __name__ == "__main__":
    main()
