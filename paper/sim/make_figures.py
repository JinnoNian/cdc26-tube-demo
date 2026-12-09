"""Single cross-column figure with three panels (see spec.md)."""

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import psf

HERE = pathlib.Path(__file__).parent
AV = json.loads((HERE / "availability.json").read_text())

plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "lines.linewidth": 1.4,
    "lines.markersize": 3.5,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 200,
    "pdf.fonttype": 42,
})

STYLE = {
    "proposed": dict(color="#1f77b4", marker="o", label="proposed: contraction, $M$"),
    "B1": dict(color="#d62728", marker="s", label="B1: open-loop $L_F$, $M$"),
    "B2": dict(color="#2ca02c", marker="^", label="B2: same feedback, Euclidean"),
}


def main():
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.72))

    # (a) barrier restriction L_h * eps_i along the prediction index
    ax = axs[0]
    imax = 20
    idx = np.arange(imax + 1)
    for name in psf.METHODS:
        Lh = psf.method_data(name)["Lh"]
        eps = psf.margins(name, imax)
        ax.semilogy(idx, np.maximum(Lh * eps, 1e-4), **STYLE[name])
    ax.axhline(1.0, color="k", ls="--", lw=1.0)
    ax.text(0.5, 40.0, "no certificate possible", fontsize=7)
    ax.annotate("", xy=(4.0, 1.8), xytext=(4.0, 25.0),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color="k"))
    Lh = psf.method_data("proposed")["Lh"]
    ax.axhline(Lh * psf.EPS_INF, color=STYLE["proposed"]["color"], ls=":", lw=1.0)
    ax.text(11.6, 0.032, r"$L_h^M\epsilon_\infty$", fontsize=7,
            color=STYLE["proposed"]["color"])
    ax.set_xlabel("prediction index $i$")
    ax.set_ylabel(r"barrier restriction $L_h\,\epsilon_i$")
    ax.set_xlim(0, imax)
    ax.set_ylim(1e-2, 1e3)
    ax.set_title("(a) restriction growth")

    # (b) certificate availability over the fixed state sample
    ax = axs[1]
    Ns = AV["meta"]["horizons"]
    for name in psf.METHODS:
        y = [100.0 * AV["results"][name][str(N)]["availability"] for N in Ns]
        ax.plot(Ns, y, **STYLE[name])
    ax.set_xlabel("horizon $N$")
    ax.set_ylabel("certified states [\\%]")
    ax.set_xlim(min(Ns), max(Ns))
    ax.set_ylim(-3, 103)
    ax.set_title("(b) certificate availability")

    # (c) measure of the certifiable input set
    ax = axs[2]
    for name in psf.METHODS:
        y = [AV["results"][name][str(N)]["width_mean"] for N in Ns]
        ax.plot(Ns, y, **STYLE[name])
    ax.set_xlabel("horizon $N$")
    ax.set_ylabel(r"measure $|\mathcal{U}_{\mathrm{cert}}|$")
    ax.set_xlim(min(Ns), max(Ns))
    ax.set_ylim(-0.5, 20.5)
    ax.set_title("(c) certifiable input set")

    handles, labels = axs[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.84), w_pad=1.2)
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.02), columnspacing=1.4, handlelength=1.6)
    out = HERE.parent / "src" / "fig_psf_results.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    print("written", out)


if __name__ == "__main__":
    main()
