"""Elementwise centered cosine maps, one color scale and leaf order per comparison."""

from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import csv

from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

out = Path(__file__).resolve().parent / "results"
dest = out.parent / "reproduced"
dest.mkdir(exist_ok=True)
datasets = {"kmnist": "KMNIST", "har": "UCI HAR", "news": "20 Newsgroups"}
rates = [80, 85, 90, 95]
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

ink = "#162e44"
mpl.rcParams.update(
    {
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "font.size": 11,
        "pdf.fonttype": 42,
    }
)
with (out / "matrix_metrics.csv").open() as f:
    errors = {
        (r["data"], r["method"] + "_" + r["missing"]): float(r["mse"])
        for r in csv.DictReader(f)
    }
cols = [
    ("truth", "Complete data"),
    ("nocal_90", "NOCAL"),
    ("cyclic40_90", "Li (ACML 2020)"),
    ("ma50_90", "Ma et al. (TKDE 2026)"),
    ("proj10_90", "Ours (10 steps)"),
]
sweep = cols[:1] + [(f"proj10_{r}", f"{r}% missing") for r in (80, 85, 90, 95)]
cmap = LinearSegmentedColormap.from_list(
    "cos",
    ["#083060", "#1a69a7", "#65abce", "#f8f8f4", "#e9875f", "#bb352d", "#700426"],
    N=1025,
)


def plot(file, title, panels, err=False):
    fig, axes = plt.subplots(3, len(panels), figsize=(13.5 if not err else 11.3, 9.45))
    fig.subplots_adjust(
        left=0.061, right=0.920, top=0.84, bottom=0.093, hspace=0.197, wspace=0.071
    )
    fig.text(0.031, 0.937, title, weight="bold", size=18)
    fig.text(
        0.032,
        0.897,
        "Centered features   /   200 × 200 principal submatrices   /   Same samples and order within each row",
        size=11.5,
        color="#4a6277",
    )
    for i, (name, label) in enumerate(datasets.items()):
        with np.load(out / f"matrix_{name}.npz") as arr:
            for j, (key, colname) in enumerate(panels):
                ax = axes[i, j]
                h = arr[key]
                if err:
                    h = np.abs(h - arr["truth"])
                    im = ax.imshow(
                        h, interpolation="nearest", cmap="magma", vmin=0, vmax=1
                    )
                else:
                    im = ax.imshow(
                        h, interpolation="nearest", cmap=cmap, vmin=-1, vmax=1
                    )
                if not i:
                    ax.set_title(colname, size=11.2, weight="bold", pad=8)
                ax.set_xticks([])
                ax.set_yticks([])
                if not j:
                    ax.set_ylabel(label, weight="bold", size=12, labelpad=10)
                for sp in ax.spines.values():
                    sp.set_color("#c6d3dc")
                    sp.set_linewidth(0.5)
                ax.set_xlabel(
                    f"MSE  {errors[name, key]:.5f}" if key != "truth" else "Reference",
                    size=10.5,
                    labelpad=5,
                )
    bar = fig.colorbar(
        im,
        cax=fig.add_axes([0.942, 0.283, 0.012, 0.369]),
        ticks=np.linspace(0 if err else -1, 1, 5),
        extend="max" if err else "both",
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=9, length=2)
    bar.ax.set_title("Abs. error" if err else "Cosine", fontsize=10, pad=9)
    fig.text(
        0.032,
        0.023,
        "Ordering uses complete-data clustering for display only.  MSE covers all off-diagonal pairs among 10,000 samples (mask seed 958).",
        size=10,
    )
    fig.savefig(dest / (file + ".png"), dpi=155)
    fig.savefig(dest / (file + ".pdf"), dpi=200)
    plt.close(fig)


def time_plot():
    with (out / "centered_10steps.csv").open() as f:
        s = {(r["data"], int(r["missing"]), r["method"]): r for r in csv.DictReader(f)}
    mpl.rcParams["pdf.fonttype"] = 42
    ink = "#192f42"
    mpl.rcParams.update(
        {
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.titlecolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#ccd6df",
            "font.size": 10,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.2), sharey="row", sharex=True)
    fig.subplots_adjust(
        left=0.065, right=0.981, top=0.805, bottom=0.141, hspace=0.17, wspace=0.12
    )
    fig.text(
        0.03,
        0.94,
        "Cosine matrix recovery on centered features",
        weight="bold",
        fontsize=18,
    )
    styles = [
        ("nocal", "NOCAL", "#647a8e", "x:"),
        ("cyclic40", "Li (ACML 2020)", "#7c57be", "^--"),
        ("ma50", "Ma et al. (TKDE 2026)", "#c05210", "s-"),
        ("proj10", "Ours (10 steps)", "#00796d", "o-"),
    ]

    for j, (name, title) in enumerate(datasets.items()):
        for i, field in enumerate(("mse", "wall_s")):
            ax = axes[i, j]
            ax.set_yscale("log")
            if not i:
                ax.set_title(title, loc="left", weight="bold", fontsize=12, pad=10)
                ax.set_ylim(0.0055, 0.8)
                ticks = [0.01, 0.03, 0.1, 0.3, 0.6]
            else:
                ax.set_ylim(0.08, 8.5)
                ticks = [0.1, 0.2, 0.5, 1, 2, 5]
                ax.set_xlabel("Missing features")
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(FixedFormatter([str(x) for x in ticks]))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xticks(rates, [f"{x}%" for x in rates])
            ax.grid(axis="y", color="#e1e9ee")
            if not j:
                ax.set_ylabel(
                    ("Median time (s)" if i else "Mean MSE") + "   ·   log scale"
                )
            for k, label, color, fmt in styles:
                ys = [float(s[name, r, k][field]) for r in rates]
                kw = (
                    {
                        "markerfacecolor": "none",
                        "markeredgewidth": 1.35,
                        "markersize": 8,
                        "lw": 1.35,
                    }
                    if k == "proj10"
                    else {
                        "lw": 2.4 if k == "proj10" else 1.9,
                        "markersize": 6 if k == "proj10" else 5,
                    }
                )
                ax.plot(rates, ys, fmt, color=color, label=label, **kw)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.023, 0.915),
        frameon=False,
        ncol=len(styles),
        columnspacing=3.5,
    )
    note = "10,000 samples per dataset, three masks.  Timings include centering and dense output."
    note += "  Lower is better on both rows."
    fig.text(0.03, 0.035, note, fontsize=9.5)
    fig.savefig(dest / "centered_10steps.png", dpi=175)
    fig.savefig(dest / "centered_10steps.pdf")


if __name__ == "__main__":
    time_plot()
    plot("matrices_90", "Cosine similarity matrices at 90% missingness", cols)
    plot(
        "matrices_10steps",
        "Cosine similarity matrices after 10 projection steps",
        sweep,
    )
    plot("matrix_errors_90", "Absolute error at 90% missingness", cols[1:], True)
