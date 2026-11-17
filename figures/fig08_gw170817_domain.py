"""Fig. 8. GW170817 training-vs-filtered-posterior comparison.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter

STYLE = Path(__file__).with_name("paper.mplstyle")
FONT_SIZES = {
    "font.size": 10.8,
    "axes.labelsize": 11.4,
    "axes.titlesize": 11.4,
    "figure.labelsize": 11.4,
    "xtick.labelsize": 9.7,
    "ytick.labelsize": 9.7,
    "legend.fontsize": 9.2,
}
ANNOTATION_SIZE = 9.2

PLOT_MAX_POINTS = 10000
TRAIN_MAX_POINTS = 120000


def safe_log10(x: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    return np.log10(np.clip(x, floor, None))


def downsample_indices(n: int, max_points: int, seed: int = 0) -> np.ndarray:
    if n <= max_points:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return rng.choice(n, size=max_points, replace=False)


def savefig_pdf(fig, outpath: Path) -> None:
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def load_training_npz(npz_path, train_idx_path) -> dict[str, np.ndarray]:
    """Load binary parameters from the archived training split."""
    train_idx = np.load(train_idx_path)

    with np.load(npz_path) as d:
        samples = d["samples"][train_idx]

    return {
        "m1": samples[:, 0],
        "m2": samples[:, 1],
        "lambda1": samples[:, 2],
        "lambda2": samples[:, 3],
    }


def plot_training_vs_filtered_overlap(
    train: dict[str, np.ndarray],
    df_keep: pd.DataFrame,
    outpath: Path,
    plot_max_points: int = PLOT_MAX_POINTS,
    train_max_points: int = TRAIN_MAX_POINTS,
) -> None:
    plt.rcdefaults()
    plt.style.use(STYLE)
    plt.rcParams.update(FONT_SIZES)
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 7.4), layout="constrained")

    if len(df_keep) == 0:
        for ax in axes.ravel():
            ax.text(0.5, 0.5, "No kept samples", ha="center", va="center",
                     transform=ax.transAxes, fontsize=ANNOTATION_SIZE)
            ax.set_xticks([])
            ax.set_yticks([])
        savefig_pdf(fig, outpath)
        return

    idx_post = downsample_indices(len(df_keep), plot_max_points, seed=123)
    dfp = df_keep.iloc[idx_post]

    n_train = len(train["m1"])
    idx_train = downsample_indices(n_train, min(train_max_points, n_train), seed=456)
    train_plot = {k: v[idx_train] for k, v in train.items()}

    def draw_panel(ax, x_train, y_train, x_post, y_post, xlabel, ylabel, plabel,
                    add_legend=False):
        ax.scatter(x_train, y_train, s=1.5, alpha=0.10, color="0.65",
                    linewidths=0.0, zorder=1, rasterized=True)
        ax.scatter(x_post, y_post, s=8, alpha=0.55, color="tab:red",
                    linewidths=0.0, zorder=3, rasterized=True)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(plabel, loc="left", pad=6)
        ax.grid(False)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
        if add_legend:
            handles = [
                Line2D([0], [0], marker="o", linestyle="None", markersize=5,
                       markerfacecolor="0.65", markeredgewidth=0.0, alpha=0.6,
                       label="Training samples"),
                Line2D([0], [0], marker="o", linestyle="None", markersize=5,
                       markerfacecolor="tab:red", markeredgewidth=0.0, alpha=0.8,
                       label="Filtered GW170817 posteriors"),
            ]
            ax.legend(handles=handles, frameon=False, loc="upper left")

    draw_panel(
        axes[0, 0], train_plot["m1"], train_plot["m2"], dfp["m1"], dfp["m2"],
        r"$m_1\,[M_\odot]$", r"$m_2\,[M_\odot]$", "(a)", add_legend=True,
    )
    draw_panel(
        axes[0, 1], safe_log10(train_plot["lambda1"]), safe_log10(train_plot["lambda2"]),
        safe_log10(dfp["lambda1"]), safe_log10(dfp["lambda2"]),
        r"$\log_{10}\Lambda_1$", r"$\log_{10}\Lambda_2$", "(b)",
    )
    draw_panel(
        axes[1, 0], train_plot["m1"], safe_log10(train_plot["lambda1"]),
        dfp["m1"], safe_log10(dfp["lambda1"]),
        r"$m_1\,[M_\odot]$", r"$\log_{10}\Lambda_1$", "(c)",
    )
    draw_panel(
        axes[1, 1], train_plot["m2"], safe_log10(train_plot["lambda2"]),
        dfp["m2"], safe_log10(dfp["lambda2"]),
        r"$m_2\,[M_\odot]$", r"$\log_{10}\Lambda_2$", "(d)",
    )

    savefig_pdf(fig, outpath)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot the GW170817 training-vs-filtered-posterior comparison figure."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.train_npz = args.data_dir / "pairs_1000000_seed42.npz"
    args.posterior_csv = (
        args.output_dir / "paper_products" / "GW170817_posteriors_in_convex_hull.csv"
    )
    args.outdir = args.output_dir / "figures"
    args.outname = "fig08_gw170817_domain"

    train = load_training_npz(
        args.data_dir / "pairs_1000000_seed42.npz",
        args.data_dir / "splits" / "train_idx.npy",
    )

    df_keep = pd.read_csv(args.posterior_csv)

    plot_training_vs_filtered_overlap(
        train=train,
        df_keep=df_keep,
        outpath=args.outdir / args.outname,
    )
    print(f"Saved: {(args.outdir / args.outname).with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
