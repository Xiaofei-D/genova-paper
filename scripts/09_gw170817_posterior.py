"""Prepare GW170817 low-spin posteriors for Genova (Figs. 8 and 9).
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from astropy import units as uu
from astropy.cosmology import Planck18 as cosmo
from astropy.cosmology import z_at_value
from genova.constants import POSTERIOR_REQUIRED_COLUMNS
from genova.validation import find_convex_hull_file, posterior_in_convex_hull


def load_posterior_group(h5_path: Path, group: str) -> pd.DataFrame:
    with h5py.File(h5_path, "r") as f:
        return pd.DataFrame.from_records(np.array(f[group]))


def convert_posteriors(raw: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop non-finite rows, and apply Planck18/source-frame conversions."""
    m1_det = raw["m1_detector_frame_Msun"].to_numpy()
    m2_det = raw["m2_detector_frame_Msun"].to_numpy()
    l1 = raw["lambda1"].to_numpy()
    l2 = raw["lambda2"].to_numpy()
    costheta_jn_raw = raw["costheta_jn"].to_numpy()
    dl_mpc = raw["luminosity_distance_Mpc"].to_numpy()

    finite_mask = np.isfinite(m1_det) & np.isfinite(m2_det) & np.isfinite(l1) & \
        np.isfinite(l2) & np.isfinite(costheta_jn_raw) & np.isfinite(dl_mpc)
    n_dropped = int((~finite_mask).sum())
    if n_dropped:
        m1_det, m2_det, l1, l2, costheta_jn_raw, dl_mpc = (
            arr[finite_mask] for arr in (m1_det, m2_det, l1, l2, costheta_jn_raw, dl_mpc)
        )

    # Low-spin approximation: theta_JN ~ iota; fold to the axisymmetric viewing angle.
    cos_theta_obs = np.abs(costheta_jn_raw)

    z_post = np.array([
        z_at_value(cosmo.luminosity_distance, d * uu.Mpc).value
        for d in dl_mpc
    ])

    m1_src = m1_det / (1.0 + z_post)
    m2_src = m2_det / (1.0 + z_post)

    # Column names follow Genova's canonical posterior name. The extra
    # m1_detector/m2_detector/costheta_jn_raw columns are carried through for
    # provenance
    df = pd.DataFrame({
        "m1": m1_src,
        "m2": m2_src,
        "m1_detector": m1_det,
        "m2_detector": m2_det,
        "lambda1": l1,
        "lambda2": l2,
        "cos_theta_obs": cos_theta_obs,
        "costheta_jn_raw": costheta_jn_raw,
        "luminosity_distance_Mpc": dl_mpc,
        "redshift": z_post,
    })
    return df, n_dropped


POSTERIOR_GROUP = "IMRPhenomPv2NRT_lowSpin_posterior"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Convert the GW170817 GWTC-1 posterior HDF5 to source-frame "
            "parameters and filter with the public Genova convex-hull API."
        )
    )
    parser.add_argument("--data-dir", type=Path, required=True,
                         help="Directory containing GW170817_GWTC-1.hdf5")
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/model"),
                         help="Model bundle directory containing *_convex_hull.npz.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--no-summary", action="store_true",
                         help="Skip writing the JSON summary.")
    args = parser.parse_args()
    args.hdf5 = args.data_dir / "GW170817_GWTC-1.hdf5"
    args.posterior_group = POSTERIOR_GROUP
    args.hull_dir = args.model_dir
    args.outdir = args.output_dir / "paper_products"
    args.outdir.mkdir(parents=True, exist_ok=True)

    raw = load_posterior_group(args.hdf5, args.posterior_group)
    n_raw = len(raw)
    print(f"Read {n_raw} raw posterior samples from '{args.posterior_group}'.")

    df, n_dropped = convert_posteriors(raw)
    print(f"Dropped {n_dropped} non-finite rows.")

    unfiltered_csv = args.outdir / "GW170817_lowspin_posteriors_sourceframe.csv"
    df.to_csv(unfiltered_csv, index=False)
    print(f"Saved unfiltered posterior CSV: {unfiltered_csv}")

    filtered_csv = args.outdir / "GW170817_posteriors_in_convex_hull.csv"
    posterior_in_convex_hull(
        unfiltered_csv,
        filtered_csv,
        hull_dir=args.hull_dir,
    )
    df_filtered = pd.read_csv(filtered_csv)
    print(f"Kept {len(df_filtered)}/{len(df)} posterior samples inside the convex hull.")
    print(f"Saved filtered posterior CSV: {filtered_csv}")

    if not args.no_summary:
        hull_path = find_convex_hull_file(args.hull_dir)
        with np.load(hull_path, allow_pickle=False) as hull_data:
            hull_info = {
                "hull_path": str(args.hull_dir / hull_path.name),
                "feature_names": hull_data["feature_names"].tolist(),
                "max_hull_points": int(hull_data["max_hull_points"]),
                "random_seed": int(hull_data["random_seed"]),
                "log_floor": float(hull_data["log_floor"]),
            }

        summary = {
            "source_hdf5": str(args.hdf5),
            "posterior_group": args.posterior_group,
            "cosmology": "Planck18",
            "column_mapping": {
                "m1_detector_frame_Msun": "m1_detector",
                "m2_detector_frame_Msun": "m2_detector",
                "lambda1": "lambda1",
                "lambda2": "lambda2",
                "costheta_jn": "costheta_jn_raw -> cos_theta_obs = abs(costheta_jn)",
                "luminosity_distance_Mpc": "luminosity_distance_Mpc",
                "derived": "redshift, m1 (source), m2 (source)",
            },
            "genova_posterior_columns": list(POSTERIOR_REQUIRED_COLUMNS),
            "n_raw": n_raw,
            "n_dropped_nonfinite": n_dropped,
            "n_unfiltered": len(df),
            "n_kept_convex_hull": len(df_filtered),
            "hull_asset": hull_info,
            "outputs": {
                "unfiltered_csv": str(unfiltered_csv),
                "filtered_csv": str(filtered_csv),
            },
        }
        summary_path = args.outdir / "GW170817_posteriors_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
