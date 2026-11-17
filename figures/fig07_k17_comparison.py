"""Fig. 7: Comparison of Genova with Kasen et al. (2017).
"""

import argparse
import sys
from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import torch
from genova.photometry import observer_ab_magnitudes_from_rest_spectra
from genova.prediction import load_flow_surrogate, predict_spectra
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import StrMethodFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper_config import BANDS

# Case inside the Genova training domain.
CASE = {
    "m1": 1.36922064480269,
    "m2": 1.2886314898695603,
    "l1": 113.32655958029963,
    "l2": 1662.1696544555555,
    "cos_theta": 0.22143854911000416,
    "kappa_red": 14.408851902956908,
    "kappa_blue": 0.9975122330731351,
    "mtov": 2.1674473409023243,
    "epsilon": 0.19352002589911318,
    "alpha": 0.20810308749820255,
    "cos_theta_open": 0.811236765703609,
    "cos_theta_cocoon": 0.9488712324975246,
    "temperature_floor_1": 3045.649146019315,
    "temperature_floor_2": 3649.859995125018,
    "temperature_floor_3": 3544.4144625664994,
}

# Kasen grid models matched to the case (component: file).
KASEN_FILES = {
    "red": "knova_d1_n10_m0.001_vk0.20_fd1.0_Xlan1e-1.0.h5",
    "blue": "knova_d1_n10_m0.010_vk0.10_fd1.0_Xlan1e-9.0.h5",
    "purple": "knova_d1_n10_m0.030_vk0.10_fd1.0_Xlan1e-2.0.h5",
}

# Light curve settings
T_MIN, T_MAX, N_TIMES = 0.4, 10.0, 100  # rest-frame days
N_DRAW = 500
SEED = 1234
REDSHIFT_LC = 0.0
LUMINOSITY_DISTANCE_MPC_LC = 1.0e-5  # 10 pc: absolute magnitudes

C_LIGHT = 2.99e10  # cm/s
CM_TO_ANGSTROM = 1e8
D_10PC_CM = 10 * 3.08567758e18

# Plot settings
FIG_WIDTH, FIG_HEIGHT = 10.4, 7.4
OFFSET_STEP = 2.5
SHADE_ALPHA = 0.16
LINE_WIDTH = 2.1
BAND_LABEL_FONTSIZE = 12.5
PARAMS_BOX_FONTSIZE = 12

BAND_ORDER = [
    "2massks",
    "2massh",
    "2massj",
    "ps1::z",
    "ps1::i",
    "ps1::r",
    "ps1::g",
    "sdssu",
]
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
BAND_DISPLAY_NAME = {
    "2massks": "K",
    "2massh": "H",
    "2massj": "J",
    "ps1::z": "z",
    "ps1::i": "i",
    "ps1::r": "r",
    "ps1::g": "g",
    "sdssu": "u",
}


def kasen_lightcurve(KASEN_GRID_DIR):
    """Red + blue + purple Kasen L_nu, as absolute AB magnitudes at 10 pc."""
    lnu_total = 0.0
    for name in KASEN_FILES.values():
        with h5py.File(KASEN_GRID_DIR / name, "r") as f:
            nu = np.array(f["nu"], dtype="d")
            time_days = np.array(f["time"], dtype="d") / 86400.0
            lnu_total = lnu_total + np.array(f["Lnu"], dtype="d")

    mask = (time_days >= T_MIN) & (time_days <= T_MAX)
    lam = C_LIGHT / nu * CM_TO_ANGSTROM
    llam = lnu_total[mask] * nu**2 / C_LIGHT / CM_TO_ANGSTROM
    flam_10pc = llam / (4.0 * np.pi * D_10PC_CM**2)
    order = np.argsort(lam)

    mags = observer_ab_magnitudes_from_rest_spectra(
        time_rest=time_days[mask],
        wave_rest=lam[order],
        spectra_rest_at_10pc=flam_10pc[:, order],
        redshift=REDSHIFT_LC,
        luminosity_distance_mpc=LUMINOSITY_DISTANCE_MPC_LC,
        bands=BANDS,
    )
    return time_days[mask], mags


def genova_lightcurve(metadata, flow_model, case):
    """Genova 16/50/84 percentiles, with a fresh cos(theta_obs) per draw and time.
    """
    time_grid = np.geomspace(T_MIN, T_MAX, N_TIMES)
    cos_idx = list(metadata.condition_names).index("cos_theta_obs")
    cos_min = float(metadata.condition_min[cos_idx])
    cos_max = float(metadata.condition_max[cos_idx])
    binary = [case["m1"], case["m2"], case["l1"], case["l2"]]

    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    spectra = np.empty((N_DRAW, N_TIMES, len(metadata.wavelengths)))
    for i, t in enumerate(time_grid):
        cos_theta = rng.uniform(cos_min, cos_max, size=N_DRAW)
        conditions = np.column_stack([np.tile(binary, (N_DRAW, 1)), cos_theta])
        draws = predict_spectra(
            flow_model,
            metadata,
            case_conditions=conditions,
            time_rest=np.array([t]),
            n_samples=1,
        )
        spectra[:, i, :] = draws[:, 0, 0, :]

    mags = observer_ab_magnitudes_from_rest_spectra(
        time_rest=time_grid,
        wave_rest=metadata.wavelengths,
        spectra_rest_at_10pc=spectra,
        redshift=REDSHIFT_LC,
        luminosity_distance_mpc=LUMINOSITY_DISTANCE_MPC_LC,
        bands=BANDS,
    )
    return time_grid, np.percentile(mags, [16, 50, 84], axis=0)


def plot_comparison(case, kasen, genova_q, out_path):
    t_k, mag_k = kasen
    t_f, (p16, p50, p84) = genova_q

    plt.rcdefaults()
    plt.style.use(Path(__file__).with_name("paper.mplstyle"))
    mpl.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 400,
            "axes.linewidth": 1.0,
            "font.size": 14,
            "axes.labelsize": 18,
            "legend.fontsize": 12,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
        }
    )

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))
    fig.subplots_adjust(left=0.10, right=0.80, bottom=0.12, top=0.96)

    ref = BAND_ORDER.index("ps1::r")
    offsets, label_y, all_y = {}, {}, []
    for i, band in enumerate(BAND_ORDER):
        j = BANDS.index(band)
        offset = (i - ref) * OFFSET_STEP
        offsets[band] = offset
        color = BAND_COLORS[band]

        k_mag = mag_k[:, j] + offset
        f16, f50, f84 = p16[:, j] + offset, p50[:, j] + offset, p84[:, j] + offset
        ax.fill_between(
            t_f, f16, f84, color=color, alpha=SHADE_ALPHA, linewidth=0, zorder=1
        )
        ax.plot(t_f, f50, color=color, lw=LINE_WIDTH, zorder=3)
        ax.scatter(
            t_k, k_mag, s=14, marker="o", facecolor=color, edgecolor="black",
            linewidth=0.30, zorder=4,
        )

        label_y[band] = float(np.nanmedian(f50[max(0, len(f50) - 8) :]))
        all_y.extend([f16, f84, k_mag])

    ax.set_xscale("log")
    ax.set_xlim(float(t_f.min()), float(t_f.max()))
    all_y = np.concatenate(all_y)
    ax.set_ylim(np.nanmax(all_y) + 1.6, np.nanmin(all_y) - 1.6)
    ax.set_xlabel("Time since merger (days)")
    ax.set_ylabel("Absolute magnitude + offset")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
    ax.grid(True, which="major", alpha=0.18)
    ax.grid(False, which="minor")

    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    for band in BAND_ORDER:
        ax.text(
            1.015, label_y[band], f"{BAND_DISPLAY_NAME[band]} {offsets[band]:+g}",
            transform=trans, color=BAND_COLORS[band], fontsize=BAND_LABEL_FONTSIZE,
            ha="left", va="center", clip_on=False,
        )

    handles = [
        Line2D([0], [0], color="0.2", lw=LINE_WIDTH, label="Flow median"),
        Patch(facecolor="0.5", alpha=SHADE_ALPHA, edgecolor="none", label="Flow 16-84%"),
        Line2D(
            [0], [0], marker="o", linestyle="None", color="0.2", markerfacecolor="0.2",
            markeredgecolor="black", markeredgewidth=0.30, markersize=5.5, label="K17 test LC",
        ),
    ]
    ax.legend(handles=handles, loc="lower left", frameon=False)

    params_text = (
        rf"$m_1={case['m1']:.3f},\ m_2={case['m2']:.3f}$" + "\n"
        rf"$\Lambda_1={case['l1']:.2f},\ \Lambda_2={case['l2']:.2f}$"
    )
    box = {
        "boxstyle": "round,pad=0.30",
        "facecolor": "white",
        "alpha": 0.92,
        "ec": "0.7",
    }
    ax.text(
        0.01, 0.99, params_text, transform=ax.transAxes, va="top", ha="left",
        fontsize=PARAMS_BOX_FONTSIZE, bbox=box,
    )

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot Fig. 7.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/model"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    KASEN_GRID_DIR = args.data_dir / "kasen"
    OUT_DIR = args.output_dir / "figures"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    kasen = kasen_lightcurve(KASEN_GRID_DIR)
    metadata, flow_model = load_flow_surrogate(surrogate_dir=args.model_dir)
    genova_q = genova_lightcurve(metadata, flow_model, CASE)
    out_path = OUT_DIR / "fig07_k17_comparison.pdf"
    plot_comparison(CASE, kasen, genova_q, out_path)
    print(f"[fig07] wrote {out_path}")


if __name__ == "__main__":
    main()
