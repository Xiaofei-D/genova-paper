"""Fig. 3: Distribution of training spectra in three rest-frame time intervals.

Input: bns_spec_w20_rk24.h5 and train_idx.npy.
"""

import argparse
from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Rest-frame time ranges [t_min, t_max) in days.
TIME_BINS = [
    (0.1, 2.0, "(a) 0.1-2.0 days"),
    (2.0, 5.0, "(b) 2.0-5.0 days"),
    (5.0, 11.0, "(c) 5.0-11.0 days"),
]
Y_FLOOR = 1e-12  # lower clip for the log axis
FIG_WIDTH, FIG_HEIGHT = 11.5, 3.8
COLOR = "tab:orange"

mpl.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.format": "pdf",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 11,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.minor.size": 3,
        "ytick.minor.size": 3,
        "xtick.minor.width": 0.8,
        "ytick.minor.width": 0.8,
        "axes.linewidth": 1.0,
    }
)


def main():
    parser = argparse.ArgumentParser(description="Plot Fig. 3.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    SPECTRA_H5 = args.data_dir / "bns_spec_w20_rk24.h5"
    TRAIN_IDX = args.data_dir / "splits" / "train_idx.npy"
    OUT_PATH = args.output_dir / "figures" / "fig03_training_spectra.pdf"

    with h5py.File(SPECTRA_H5, "r") as f:
        wave = f["wave_rest"][:].astype(np.float64)  # (n_wavelengths,) Angstrom
        flux = f["flux/flux_lambda"][:].astype(np.float64)  # (n_rows, n_wavelengths)
        time = f["time_rest"][:].astype(np.float64)  # (n_rows,) days

    train_idx = np.load(TRAIN_IDX)
    flux, time = flux[train_idx], time[train_idx]

    print(f"Training spectra: {len(time)}")

    fig, axes = plt.subplots(
        1, 3, figsize=(FIG_WIDTH, FIG_HEIGHT), sharey=True, constrained_layout=True
    )

    y_lo, y_hi = [], []
    for ax, (t_min, t_max, label) in zip(axes, TIME_BINS):
        sub = flux[(time >= t_min) & (time < t_max)]
        q05, q16, q84, q95 = np.clip(
            np.percentile(sub, [5, 16, 84, 95], axis=0), Y_FLOOR, None
        )
        y_lo.append(q05.min())
        y_hi.append(q95.max())
        print(f"{label}: N = {len(sub)}")

        ax.fill_between(wave, q05, q95, color=COLOR, alpha=0.18, label="5-95%")
        ax.fill_between(wave, q16, q84, color=COLOR, alpha=0.38, label="16-84%")
        ax.set_title(label, loc="left", pad=6)
        ax.set_xlabel(r"Wavelength, $\lambda\,[\AA]$")
        ax.grid(False)
        ax.text(
            0.97, 0.95, f"N = {len(sub)}", transform=ax.transAxes,
            ha="right", va="top", fontsize=9,
        )

    axes[0].set_ylabel(
        r"$F_\lambda(10\,\mathrm{pc})\,"
        r"[\mathrm{erg}\,\mathrm{s}^{-1}\,\mathrm{cm}^{-2}\,\AA^{-1}]$"
    )
    for ax in axes:
        ax.set_yscale("log")
        ax.set_ylim(min(y_lo), max(y_hi) * 1.15)
    axes[2].legend(frameon=False, loc="lower right")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
