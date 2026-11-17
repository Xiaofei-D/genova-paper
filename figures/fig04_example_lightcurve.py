"""Plot Fig. 4 and Fig. B1 for one BNS system as an example.
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from genova.photometry import (
    observer_ab_magnitudes_from_rest_spectra,
    predict_case_lightcurve,
)
from genova.prediction import load_flow_surrogate, predict_spectra
from matplotlib.ticker import StrMethodFormatter
from redback.transient_models.kilonova_models import nicholl_bns_rk24

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper_config import BANDS, REDSHIFT

SINGLE_BAND = "ps1::r"

# Test-split row 921786 of parameter.h5 (splits/test_idx.npy).
CASE_ROW = 921786
CASE = {
    "m1": 1.4946524229108178,
    "m2": 1.2486943392338559,
    "l1": 367.41510025447195,
    "l2": 1980.1437946272194,
    "cos_theta": 0.6778892659764645,
    "kappa_red": 17.438848110340434,
    "kappa_blue": 0.8287605415068334,
    "mtov": 2.12212875086017,
    "epsilon": 0.3487727695289672,
    "alpha": 0.3345459861484466,
    "cos_theta_open": 0.7297218709819459,
    "cos_theta_cocoon": 0.9297659592722285,
    "temperature_floor_1": 1121.9430133258784,
    "temperature_floor_2": 2287.341981797732,
    "temperature_floor_3": 2814.3715718965454,
}

T_MIN, T_MAX, N_TIMES = 0.4, 10.0, 100  # rest-frame days, log-spaced
N_SAMPLES = 500
FLOW_SEED = 1234
QUANTILES = np.array([0.05, 0.16, 0.50, 0.84, 0.95])
REDSHIFT_LC = 0.0
LUMINOSITY_DISTANCE_MPC_LC = 1.0e-5  # 10 pc: absolute magnitudes
LEGEND_LABELS = ["N21 model", "Flow 50%", "Flow 16-84%", "Flow 5-95%"]

STYLE = Path(__file__).with_name("paper.mplstyle")


def theory_lightcurve(time_rest, wave_rest):
    """nicholl_bns_rk24 light curve at CASE, (n_times, n_bands)."""
    out = nicholl_bns_rk24(
        time_rest * (1.0 + REDSHIFT),
        redshift=REDSHIFT,
        mass_1=CASE["m1"],
        mass_2=CASE["m2"],
        lambda_1=CASE["l1"],
        lambda_2=CASE["l2"],
        kappa_red=CASE["kappa_red"],
        kappa_blue=CASE["kappa_blue"],
        mtov=CASE["mtov"],
        epsilon=CASE["epsilon"],
        alpha=CASE["alpha"],
        cos_theta=CASE["cos_theta"],
        cos_theta_open=CASE["cos_theta_open"],
        cos_theta_cocoon=CASE["cos_theta_cocoon"],
        temperature_floor_1=CASE["temperature_floor_1"],
        temperature_floor_2=CASE["temperature_floor_2"],
        temperature_floor_3=CASE["temperature_floor_3"],
        output_format="spectra",
        lambda_array=wave_rest * (1.0 + REDSHIFT),
        spectra_at_input_times=True,
    )
    # Observer -> rest frame, as for the training spectra.
    spectra_rest = np.asarray(out.spectra, dtype=np.float64) * (1.0 + REDSHIFT)
    lc = observer_ab_magnitudes_from_rest_spectra(
        time_rest=time_rest,
        wave_rest=wave_rest,
        spectra_rest_at_10pc=spectra_rest,
        redshift=REDSHIFT_LC,
        luminosity_distance_mpc=LUMINOSITY_DISTANCE_MPC_LC,
        bands=BANDS,
    )
    if not np.all(np.isfinite(lc)):
        raise ValueError("Theory light curve contains non-finite values.")
    return lc


def genova_quantiles(time_rest, model_dir):
    """Genova light-curve quantiles at CASE, (n_quantiles, n_times, n_bands)."""
    metadata, flow_model = load_flow_surrogate(surrogate_dir=model_dir)
    conditions = np.array(
        [[CASE["m1"], CASE["m2"], CASE["l1"], CASE["l2"], CASE["cos_theta"]]]
    )
    torch.manual_seed(FLOW_SEED)
    spectra = predict_spectra(
        flow_model,
        metadata,
        case_conditions=conditions,
        time_rest=time_rest,
        n_samples=N_SAMPLES,
    )[0]  # (n_samples, n_times, n_wavelengths)
    _, lc_q = predict_case_lightcurve(
        time_rest=time_rest,
        wave_rest=metadata.wavelengths,
        spectra_rest_at_10pc=spectra,
        redshift=REDSHIFT_LC,
        luminosity_distance_mpc=LUMINOSITY_DISTANCE_MPC_LC,
        bands=BANDS,
        quantiles=QUANTILES,
    )
    if not np.all(np.isfinite(lc_q)):
        raise ValueError("Genova light-curve quantiles contain non-finite values.")
    return metadata.wavelengths.astype(np.float64), lc_q


def build_param_text():
    return "\n".join(
        [
            rf"$m_1={CASE['m1']:.3f},\ m_2={CASE['m2']:.3f}$",
            rf"$\Lambda_1={CASE['l1']:.1f},\ \Lambda_2={CASE['l2']:.1f}$",
            rf"$\mu_{{\rm obs}}={CASE['cos_theta']:.3f}$",
        ]
    )


def get_ylim(theory_y, q, frac_pad=0.15, min_pad=0.6, bright_pad=0.2):
    """Ylim covering the N21 curve and Genova 5-95% interval."""

    p5, p84 = q[0], q[3]
    y_min, y_max = np.nanmin(theory_y), np.nanmax(theory_y)
    bright_edge = min(y_min, np.nanmin(p5))
    faint_edge = max(y_max, np.nanmax(p84))
    yr = y_max - y_min
    faint_pad = max(frac_pad * yr, min_pad) if yr > 0 else min_pad
    return bright_edge - bright_pad, faint_edge + faint_pad


def choose_text_position(x, y, avoid_legend):
    xn = (np.log10(x) - np.log10(x).min()) / max(np.ptp(np.log10(x)), 1e-12)
    yn = 1.0 - (y - y.min()) / max(np.ptp(y), 1e-12)
    corners = [
        (0.03, 0.97, "left", "top"),
        (0.97, 0.97, "right", "top"),
        (0.03, 0.03, "left", "bottom"),
        (0.97, 0.03, "right", "bottom"),
    ]
    scores = []
    for xp, yp, _, _ in corners:
        score = np.min((xn - xp) ** 2 + (yn - yp) ** 2)
        if avoid_legend and 0.50 <= xp <= 0.98 and 0.78 <= yp <= 0.98:
            score -= 0.20
        scores.append(score)
    return corners[int(np.argmax(scores))]


def plot_bands(ax, time_rest, theory_y, q):
    """rk24 points and Genova median, 16-84% and 5-95% bands on one axis."""
    p5, p16, p50, p84, p95 = q
    h_theory = ax.plot(
        time_rest, theory_y, marker="o", ms=3.5, lw=0.8,
        color="tab:orange", linestyle="none",
    )[0]
    h90 = ax.fill_between(time_rest, p5, p95, alpha=0.12, color="tab:blue")
    h68 = ax.fill_between(time_rest, p16, p84, alpha=0.24, color="tab:blue")
    h50 = ax.plot(time_rest, p50, lw=1.6, color="tab:blue")[0]
    return [h_theory, h50, h68, h90]


def plot_figure(time_rest, theory, flow_q, out_path):
    plt.rcdefaults()
    plt.style.use(STYLE)
    title_fs, tick_fs, legend_fs, text_fs, sup_fs = 14, 12, 15, 13, 16

    fig, axes = plt.subplots(3, 3, figsize=(5.0 * 3, 4.0 * 3), squeeze=False)
    axes = axes.ravel()

    for i, band in enumerate(BANDS):
        ax = axes[i]
        handles = plot_bands(ax, time_rest, theory[:, i], flow_q[:, :, i])

        ax.set_title(band, loc="left", pad=4, fontsize=title_fs)
        ax.tick_params(labelsize=tick_fs)
        ax.grid(False)
        ax.set_ylim(*get_ylim(theory[:, i], flow_q[:, :, i]))
        ax.invert_yaxis()
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
        ax.set_xscale("log")

    fig.supxlabel("Time [days]", fontsize=sup_fs, y=0.012)
    fig.supylabel("Absolute Magnitude", fontsize=sup_fs, x=0.010)

    xp, yp, ha, va = choose_text_position(time_rest, theory[:, 0], avoid_legend=False)
    axes[0].text(
        xp, yp, build_param_text(), transform=axes[0].transAxes, fontsize=text_fs,
        va=va, ha=ha,
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "alpha": 0.68,
              "edgecolor": "0.78", "linewidth": 0.8},
    )

    legend_ax = axes[len(BANDS)]
    legend_ax.axis("off")
    legend_ax.legend(handles, LEGEND_LABELS, loc="center", fontsize=legend_fs)

    fig.subplots_adjust(
        left=0.065, right=0.99, top=0.97, bottom=0.05, wspace=0.12, hspace=0.16
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_single_band(time_rest, theory, flow_q, band, out_path):
    """One band on its own axis, at the base font sizes."""
    plt.rcdefaults()  # undo rcParams changed by importing redback
    plt.style.use(STYLE)
    i = BANDS.index(band)

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    handles = plot_bands(ax, time_rest, theory[:, i], flow_q[:, :, i])
    ax.set_xlabel("Time [days]")
    ax.set_ylabel("Absolute Magnitude")
    ax.grid(False)
    ax.legend(handles, LEGEND_LABELS, loc="lower center")
    ax.set_ylim(*get_ylim(theory[:, i], flow_q[:, :, i]))
    ax.invert_yaxis()
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
    ax.set_xscale("log")

    xp, yp, ha, va = choose_text_position(time_rest, theory[:, i], avoid_legend=True)
    ax.text(
        xp, yp, build_param_text(), transform=ax.transAxes, fontsize=9, va=va, ha=ha,
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "alpha": 0.68,
              "edgecolor": "0.78", "linewidth": 0.8},
    )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot Fig. 4 and Fig. B1.")
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/model"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    OUT_PATH = args.output_dir / "figures" / "figB1_example_lightcurve.pdf"
    OUT_PATH_SINGLE = args.output_dir / "figures" / "fig04_example_lightcurve_ps1r.pdf"

    time_rest = np.geomspace(T_MIN, T_MAX, N_TIMES)
    wave_rest, flow_q = genova_quantiles(time_rest, args.model_dir)
    theory = theory_lightcurve(time_rest, wave_rest)
    plot_figure(time_rest, theory, flow_q, OUT_PATH)
    print(f"[row {CASE_ROW}] wrote {OUT_PATH}")
    plot_single_band(time_rest, theory, flow_q, SINGLE_BAND, OUT_PATH_SINGLE)
    print(f"[row {CASE_ROW}] wrote {OUT_PATH_SINGLE}")


if __name__ == "__main__":
    main()
