"""Plot Figure 6 from the full testset summary.
"""

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

STYLE = Path(__file__).with_name("paper.mplstyle")

# Bands shown in the main Fig. 6; all bands are shown in Fig. B3.
MAIN_BANDS = ("sdssu", "2massks")

# Consistent with Fig. 7.
BAND_COLORS = {
    "sdssu": "slateblue",
    "ps1::g": "tab:green",
    "ps1::r": "tab:red",
    "ps1::i": "#ffbf00",
    "ps1::z": "tab:brown",
    "2massj": "#a63603",
    "2massh": "#6b1f12",
    "2massks": "#3b0f0f",
}
# (name, axis label, reference line, common y-range and y-ticks of all panels of that metric)
METRICS = (
    ("delta_median", r"$\Delta M^{50\%}$ [mag]", 0.0, (-0.75, 0.75), (-0.5, 0.0, 0.5)),
    ("width_ratio", r"$R^{68\%}$", 1.0, (0.65, 1.35), (0.8, 1.0, 1.2)),
)
FIG_WIDTH = 7.10 
MAIN_SIZE = (4.2, 3.8)
# Smaller fonts for the 16 small panels of the appendix figure.
APPENDIX_FONT_SIZES = {
    "font.size": 8.5,
    "axes.labelsize": 9.0,
    "axes.titlesize": 9.0,
    "figure.labelsize": 9.0,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 7.3,
}


def load(in_h5):
    with h5py.File(in_h5, "r") as f:
        time = f["time"][:]
        bands = [b.decode() for b in f["bands"][:]]
        # Percentiles 5/16/50/84/95 across test systems: (5, n_times, n_bands) per metric.
        stats = {metric[0]: f[metric[0]][:] for metric in METRICS}
        n_cases, complete = int(f.attrs["n_cases"]), bool(f.attrs["complete"])
    return time, bands, stats, n_cases, complete


def plot_figure(time, bands, stats, plot_bands, n_cols, figsize, font_sizes, out_path):
    """One column per band in plot_bands"""
    n_band_rows = int(np.ceil(len(plot_bands) / n_cols))
    plt.rcdefaults()
    plt.style.use(STYLE)
    plt.rcParams.update(font_sizes)
    fig, axes = plt.subplots(
        2 * n_band_rows, n_cols, figsize=figsize, sharex=True, layout="constrained",
        squeeze=False,
    )

    for k, band in enumerate(plot_bands):
        b = bands.index(band)
        band_row, col = divmod(k, n_cols)
        color = BAND_COLORS.get(band, "0.3")
        for m, (name, label, reference, ylim, yticks) in enumerate(METRICS):
            ax = axes[2 * band_row + m, col]
            p5, p16, p50, p84, p95 = stats[name][:, :, b]
            ax.fill_between(time, p5, p95, color=color, alpha=0.15, linewidth=0)
            ax.fill_between(time, p16, p84, color=color, alpha=0.35, linewidth=0)
            ax.plot(time, p50, color=color, lw=1.4)
            ax.axhline(reference, color="0.4", lw=0.8, ls="--")
            ax.set_xscale("log")
            ax.set_ylim(*ylim)
            ax.set_yticks(yticks)
            if m == 0:
                ax.set_title(band, loc="left")
            if col == 0:
                ax.set_ylabel(label)

    # Neutral legend in the first panel
    handles = [
        plt.Line2D([], [], color="0.3", lw=1.4),
        plt.Rectangle((0, 0), 1, 1, color="0.3", alpha=0.35, linewidth=0),
        plt.Rectangle((0, 0), 1, 1, color="0.3", alpha=0.15, linewidth=0),
    ]
    labels = ["Median", "16-84%", "5-95%"]
    axes[0, 0].legend(handles, labels, loc="upper left")
    fig.supxlabel("Rest-frame time [day]")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot Fig. 6 (main and appendix).")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    in_h5 = args.output_dir / "paper_products" / "fig06_testset_summary.h5"
    figure_dir = args.output_dir / "figures"

    time, bands, stats, n_cases, complete = load(in_h5)
    note = f"{n_cases} test systems" + ("" if complete else " (partial run)")
    print(f"{note}; lines: median, bands: 16-84% and 5-95% across systems")

    plot_figure(
        time, bands, stats, MAIN_BANDS, n_cols=2, figsize=MAIN_SIZE,
        font_sizes={}, out_path=figure_dir / "fig06_testset_residuals.pdf",
    )
    plot_figure(
        time, bands, stats, bands, n_cols=4, figsize=(FIG_WIDTH, 1.55 * 4),
        font_sizes=APPENDIX_FONT_SIZES,
        out_path=figure_dir / "figB3_testset_residuals_all_bands.pdf",
    )


if __name__ == "__main__":
    main()
