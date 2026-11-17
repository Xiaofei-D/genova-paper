"""Fig. 5 and Fig. B2: N21 vs Genova light-curve distributions.
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from genova.photometry import observer_ab_magnitudes_from_rest_spectra
from genova.prediction import load_flow_surrogate, predict_spectra
from matplotlib.ticker import StrMethodFormatter
from redback.transient_models.kilonova_models import nicholl_bns_rk24

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper_config import BANDS, NUISANCE_PRIOR, REDSHIFT

SINGLE_BAND = "ps1::r"

# Test case in parameter.h5.
CASE_ROW = 910
CASE = {
    "m1": 1.3563462204929686,
    "m2": 1.239679958108261,
    "l1": 887.7139601281003,
    "l2": 1476.10311471247,
    "cos_theta": 0.004950674062496829,
    "mtov_max": 2.9743760629045735,
}

BAND_LABELS = {
    "sdssu": "u",
    "ps1::g": "g",
    "ps1::r": "r",
    "ps1::i": "i",
    "ps1::z": "z",
    "2massj": "J",
    "2massh": "H",
    "2massks": "Ks",
}
T_MIN, T_MAX, N_TIMES = 0.4, 10.0, 100  # rest-frame days, log-spaced
N_DRAW = 500  # numebr of N21 nuisance draws and Genova draws
SEED = 1234
PERCENTILES = (5, 16, 50, 84, 95)
REDSHIFT_LC = 0.0
LUMINOSITY_DISTANCE_MPC_LC = 1.0e-5  # 10 pc: absolute magnitudes

THEORY_COLOR = "tab:orange"
FLOW_COLOR = "tab:blue"
RESID_COLOR = "tab:red"
RATIO_COLOR = "tab:purple"
LEGEND_LABELS = ["N21 50%", "N21 16-84%", "Flow 50%", "Flow 16-84%"]


def to_magnitudes(time_rest, wave_rest, spectra):
    return observer_ab_magnitudes_from_rest_spectra(
        time_rest=time_rest,
        wave_rest=wave_rest,
        spectra_rest_at_10pc=spectra,
        redshift=REDSHIFT_LC,
        luminosity_distance_mpc=LUMINOSITY_DISTANCE_MPC_LC,
        bands=BANDS,
    )


def rk24_samples(time_rest, wave_rest):
    """(N_DRAW, n_times, n_bands) magnitudes over nuisance draws, cos_theta fixed."""
    rng = np.random.default_rng(SEED)
    mtov_min, mtov_max = NUISANCE_PRIOR["mtov"]
    bounds = dict(
        NUISANCE_PRIOR,
        mtov=(mtov_min, min(mtov_max, CASE["mtov_max"]))
    )
    draws = {
        name: rng.uniform(lo, hi, size=N_DRAW) for name, (lo, hi) in bounds.items()
    }

    spectra = np.empty((N_DRAW, len(time_rest), len(wave_rest)))
    for i in range(N_DRAW):
        out = nicholl_bns_rk24(
            time_rest * (1.0 + REDSHIFT),
            redshift=REDSHIFT,
            mass_1=CASE["m1"],
            mass_2=CASE["m2"],
            lambda_1=CASE["l1"],
            lambda_2=CASE["l2"],
            cos_theta=CASE["cos_theta"],
            **{name: float(values[i]) for name, values in draws.items()},
            output_format="spectra",
            lambda_array=wave_rest * (1.0 + REDSHIFT),
            spectra_at_input_times=True,
        )
        # Observer -> rest frame, as for the training spectra.
        spectra[i] = np.asarray(out.spectra, dtype=np.float64) * (1.0 + REDSHIFT)
    return to_magnitudes(time_rest, wave_rest, spectra)


def genova_samples(metadata, flow_model, time_rest):
    """(N_DRAW, n_times, n_bands) magnitudes from Genova at the case conditions."""
    torch.manual_seed(SEED)
    conditions = np.array(
        [[CASE["m1"], CASE["m2"], CASE["l1"], CASE["l2"], CASE["cos_theta"]]]
    )
    spectra = predict_spectra(
        flow_model,
        metadata,
        case_conditions=conditions,
        time_rest=time_rest,
        n_samples=N_DRAW,
    )[0]
    return to_magnitudes(time_rest, metadata.wavelengths, spectra)


def build_param_text():
    return "\n".join(
        [
            rf"$m_1={CASE['m1']:.3f},\ m_2={CASE['m2']:.3f}$",
            rf"$\Lambda_1={CASE['l1']:.0f},\ \Lambda_2={CASE['l2']:.0f}$",
            rf"$\cos\theta_{{\rm obs}}={CASE['cos_theta']:.3f}$",
        ]
    )


def plot_quantiles(ax, time_rest, th_q, fl_q, b, lw):
    """rk24 and Genova median and 16-84% band; returns legend handles."""
    h_th_band = ax.fill_between(
        time_rest, th_q[1, :, b], th_q[3, :, b], alpha=0.20, color=THEORY_COLOR
    )
    (h_th_med,) = ax.plot(time_rest, th_q[2, :, b], lw=lw, color=THEORY_COLOR)
    h_fl_band = ax.fill_between(
        time_rest, fl_q[1, :, b], fl_q[3, :, b], alpha=0.20, color=FLOW_COLOR
    )
    (h_fl_med,) = ax.plot(time_rest, fl_q[2, :, b], lw=lw, color=FLOW_COLOR)
    return [h_th_med, h_th_band, h_fl_med, h_fl_band]


def plot_grid(time_rest, th_q, fl_q, resid, ratio, out_path):
    """All bands, 3x3 grid with the legend in the spare panel."""
    ncols = 3
    nrows = int(np.ceil(len(BANDS) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(ncols * 3.7, nrows * 3.1),
        sharex=True, sharey=False, constrained_layout=True,
    )
    axes = axes.ravel()

    for b, band in enumerate(BANDS):
        ax = axes[b]
        handles = plot_quantiles(ax, time_rest, th_q, fl_q, b, lw=1.8)
        ax.set_title(BAND_LABELS[band], fontsize=12)
        ax.grid(True, alpha=0.25)
        ax.invert_yaxis()
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
        ax.text(
            0.03, 0.05,
            rf"median $\Delta M^{{50\%}}$ = {np.nanmedian(resid[:, b]):.3g}" + "\n"
            + rf"median $R^{{68\%}}$ = {np.nanmedian(ratio[:, b]):.3g}",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8,
        )
        if b == 1:
            ax.text(
                0.97, 0.97, build_param_text(),
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
                bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "none", "alpha": 0.55},
            )
        ax.set_xscale("log")

    legend_ax = axes[len(BANDS)]
    legend_ax.axis("off")
    legend_ax.legend(
        handles,
        LEGEND_LABELS,
        loc="center",
        frameon=False,
        fontsize=9,
        handlelength=2.4,
    )
    for ax in axes[len(BANDS) + 1 :]:
        ax.axis("off")

    fig.supxlabel("Time (days)")
    fig.supylabel("Absolute Magnitude")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"wrote {out_path}")


def plot_single_band(time_rest, th_q, fl_q, resid, ratio, band, out_path):
    """One band: light curves, median residual and 68% width ratio."""
    b = BANDS.index(band)
    fig, (ax0, ax1, ax2) = plt.subplots(
        3, 1, figsize=(6.0, 7.2), sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.2, 1.2]}, constrained_layout=True,
    )

    handles = plot_quantiles(ax0, time_rest, th_q, fl_q, b, lw=1.9)
    ax0.invert_yaxis()
    ax0.grid(True, alpha=0.25)
    ax0.set_ylabel("Absolute Magnitude")
    ax0.set_title(f"{BAND_LABELS[band]} band", fontsize=11)
    ax0.legend(
        handles, LEGEND_LABELS, loc="lower left", frameon=False, fontsize=9,
        handlelength=2.2, borderaxespad=0.3,
    )
    ax0.text(
        0.93, 0.96, build_param_text(),
        transform=ax0.transAxes, ha="right", va="top", fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "none", "alpha": 0.55},
    )

    ax1.axhline(0.0, color="0.4", lw=1.0, ls="--")
    ax1.plot(time_rest, resid[:, b], color=RESID_COLOR, lw=1.6)
    ax1.grid(True, alpha=0.25)
    ax1.set_ylabel(r"$\Delta M^{50\%}$")

    ax2.axhline(1.0, color="0.4", lw=1.0, ls="--")
    ax2.plot(time_rest, ratio[:, b], color=RATIO_COLOR, lw=1.6)
    ax2.grid(True, alpha=0.25)
    ax2.set_ylabel(r"$R^{68\%}$")
    ax2.set_xlabel("Time (days)")

    for ax in (ax0, ax1, ax2):
        ax.set_xscale("log")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))

    fig.savefig(out_path)
    plt.close(fig)
    print(f"wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot Fig. 5 and Fig. B2.")
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/model"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    OUT_PATH = args.output_dir / "figures" / "figB2_case_comparison.pdf"
    OUT_PATH_SINGLE = args.output_dir / "figures" / "fig05_case_comparison_ps1r.pdf"

    metadata, flow_model = load_flow_surrogate(surrogate_dir=args.model_dir)
    time_rest = np.geomspace(T_MIN, T_MAX, N_TIMES)
    wave_rest = metadata.wavelengths.astype(np.float64)

    th_q = np.percentile(rk24_samples(time_rest, wave_rest), PERCENTILES, axis=0)
    fl_q = np.percentile(
        genova_samples(metadata, flow_model, time_rest), PERCENTILES, axis=0
    )
    if not (np.all(np.isfinite(th_q)) and np.all(np.isfinite(fl_q))):
        raise ValueError("Light-curve quantiles contain non-finite values.")

    resid = fl_q[2] - th_q[2]
    th_w, fl_w = th_q[3] - th_q[1], fl_q[3] - fl_q[1]
    ratio = np.full_like(th_w, np.nan)
    np.divide(fl_w, th_w, out=ratio, where=th_w > 0)

    print(f"test row {CASE_ROW}: median over time per band")
    for b, band in enumerate(BANDS):
        print(
            f"  {band:8s} dM50 = {np.nanmedian(resid[:, b]):+.3f} mag"
            f"   R68 = {np.nanmedian(ratio[:, b]):.3f}"
        )

    # Importing redback changes matplotlib rcParams: reset, then apply
    # the shared paper style.
    plt.rcdefaults()
    plt.style.use(Path(__file__).with_name("paper.mplstyle"))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plot_grid(time_rest, th_q, fl_q, resid, ratio, OUT_PATH)
    plot_single_band(time_rest, th_q, fl_q, resid, ratio, SINGLE_BAND, OUT_PATH_SINGLE)


if __name__ == "__main__":
    main()
