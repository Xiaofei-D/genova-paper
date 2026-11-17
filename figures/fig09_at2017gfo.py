"""Fig. 9. GW170817 posterior prediction compared with AT2017gfo photometry.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import StrMethodFormatter

from genova.constants import QUANTILES
from genova.photometry import register_bandpass
from genova.workflows import EventLightcurveModel

# Configuration

REPO_ROOT = Path(__file__).resolve().parents[1]

EVENT = "GW170817"
PHOTOMETRY_CSV = REPO_ROOT / "data" / "AT2017gfo" / "at2017gfo_photometry.csv"

PREDICTION_NPZ_NAME = "obs_lightcurve_prediction.npz"
FIGURE_STEM = "fig09_at2017gfo"

# VISTA bands are registered from the SVO transmission curves in <data-dir>/filters/.
VISTA_BANDS = ("vista_y", "vista_j", "vista_ks")
BANDS = ("ps1::r", "ps1::i", "ps1::z", *VISTA_BANDS)

TIME_REST = np.geomspace(0.4, 10.0, 100).astype(np.float32)

USE_QUANTILES = np.asarray(QUANTILES, dtype=float)
Q_LOW, Q_INNER_LOW, Q_MEDIAN, Q_INNER_HIGH, Q_HIGH = range(len(QUANTILES))

# Flow draws per posterior sample. 
N_SAMPLES = 1
SEED = 1234

MODEL_COLOR = "tab:blue"
DATA_COLOR = "black"

FIGURE_SIZE = (8.5, 4.5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot-only", action="store_true",
                        help="Rebuild the figure from the saved prediction, no inference.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/external"),
                        help="Directory containing filters/vista_{y,j,ks}.dat.")
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/model"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", type=str, default=None,
                        help="Torch device. Default: CUDA if available, else CPU.")
    args = parser.parse_args()
    args.posterior_csv = (
        args.output_dir / "paper_products" / "GW170817_posteriors_in_convex_hull.csv"
    )
    args.photometry_csv = PHOTOMETRY_CSV
    figure_dir = args.output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    prediction_npz = args.output_dir / "paper_products" / PREDICTION_NPZ_NAME

    print(
        f"[config] {len(BANDS)} bands, "
        f"{TIME_REST.size} times ({TIME_REST[0]:.2f}-{TIME_REST[-1]:.2f} d), "
        f"{N_SAMPLES} draws/posterior"
    )
    print(f"[model] {args.model_dir}")

    # prediction
    if args.plot_only:
        with np.load(prediction_npz, allow_pickle=False) as saved:
            prediction = {key: saved[key] for key in saved.files}
        print(f"[reload] {prediction_npz} "
              f"({int(prediction['n_posterior_cases'])} posterior cases, "
              f"{int(prediction['n_samples_per_case'])} draw(s) each)")
    else:
        # register the VISTA bandpasses from the transmission curves
        for band in VISTA_BANDS:
            curve = np.loadtxt(args.data_dir / "filters" / f"{band}.dat")
            register_bandpass(curve[:, 0], curve[:, 1], band, force=True)

        torch.manual_seed(SEED)

        model = EventLightcurveModel.from_csv(
            posterior_csv=args.posterior_csv,
            event=EVENT,
            surrogate_dir=args.model_dir,
            device=args.device,
            time_rest=TIME_REST,
            bands=BANDS,
            quantiles=USE_QUANTILES,
            n_samples=N_SAMPLES,
        )
        print(f"[posterior] {len(model.posterior)} samples from {args.posterior_csv}")
        print(f"[surrogate] {model.metadata.path}")

        prediction = model.predict_lightcurve_quantiles(
            frame="obs", save_npz=True, output_path=prediction_npz,
        )
        print(f"[predict] valid draws per time/band: "
              f"{prediction['valid_draws'].min()}-{prediction['valid_draws'].max()}")
        print(f"[predict] saved {prediction['saved_npz']}")

    time_obs = np.asarray(prediction["time_obs"], dtype=float)
    magnitude_quantiles = np.asarray(prediction["magnitude_quantiles"], dtype=float)
    bands = [str(band) for band in prediction["bands"]]
    if tuple(bands) != BANDS:
        raise ValueError(f"Saved prediction covers {bands}, expected {list(BANDS)}.")

    # AT2017gfo photometry
    observations = pd.read_csv(args.photometry_csv)
    print(f"[observations] {len(observations)} points from {args.photometry_csv}")

    in_window = observations["time"].between(time_obs[0], time_obs[-1])
    print(f"[observations] plotted time {time_obs[0]:.2f}-{time_obs[-1]:.2f} d "
          f"(observer frame)")
    observations = observations.loc[in_window]

    # figure: one panel per band 
    n_columns = 3
    n_rows = 2
    plt.rcdefaults()
    plt.style.use(Path(__file__).with_name("paper.mplstyle"))

    fig, axes = plt.subplots(
        n_rows, n_columns,
        figsize=FIGURE_SIZE,
        sharex=True, sharey=False, layout="constrained",
    )
    axes = axes.ravel()

    for band_index, (ax, band) in enumerate(zip(axes, BANDS)):
        ax.fill_between(
            time_obs,
            magnitude_quantiles[Q_LOW, :, band_index],
            magnitude_quantiles[Q_HIGH, :, band_index],
            color=MODEL_COLOR, alpha=0.12, linewidth=0.0, label="Flow 5%-95%",
        )
        ax.fill_between(
            time_obs,
            magnitude_quantiles[Q_INNER_LOW, :, band_index],
            magnitude_quantiles[Q_INNER_HIGH, :, band_index],
            color=MODEL_COLOR, alpha=0.28, linewidth=0.0, label="Flow 16%-84%",
        )
        ax.plot(
            time_obs, magnitude_quantiles[Q_MEDIAN, :, band_index],
            color=MODEL_COLOR, linewidth=1.6, label="Flow median",
        )

        rows = observations.loc[observations["band"] == band]
        ax.errorbar(
            rows["time"], rows["magnitude"], yerr=rows["magnitude_error"],
            fmt=".", ms=3.5, linewidth=0.0, elinewidth=0.9, capsize=1.0,
            color=DATA_COLOR, label="AT2017gfo",
        )

        ax.set_title(band, loc="left", pad=4)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
        ax.invert_yaxis()

    axes[0].set_xscale("log")
    axes[0].set_xlim(time_obs[0], time_obs[-1])
    axes[0].legend(loc="lower left", frameon=False)

    fig.supxlabel(r"Time since merger $(\mathrm{day})$")
    fig.supylabel(r"Apparent magnitude")

    figure_path = figure_dir / f"{FIGURE_STEM}.pdf"
    fig.savefig(figure_path)
    print(f"[figure] saved {figure_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
