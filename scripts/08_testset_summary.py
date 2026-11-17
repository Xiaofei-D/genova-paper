"""Summarise Figure 6 metrics across the full testset.

Computes the 5/16/50/84/95 percentiles of delta_median
and width_ratio at each time and band.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np

PERCENTILES = (5, 16, 50, 84, 95)
METRICS = ("delta_median", "width_ratio")


def main():
    parser = argparse.ArgumentParser(description="Summarise the full test-set result.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    in_h5 = args.output_dir / "full_results" / "testset_full.h5"
    out_dir = args.output_dir / "paper_products"
    out_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(in_h5, "r") as f:
        time = f["time"][:]
        bands = f["bands"][:]
        n_cases, complete = int(f.attrs["n_cases"]), bool(f.attrs["complete"])

        stats = {
            name: np.empty((len(PERCENTILES), len(time), len(bands)))
            for name in METRICS
        }
        for b in range(len(bands)):
            valid = f["valid"][:, :, b]
            for name in METRICS:
                values = f[name][:, :, b]
                stats[name][:, :, b] = np.nanpercentile(
                    np.where(valid, values, np.nan), PERCENTILES, axis=0
                )

    with h5py.File(out_dir / "fig06_testset_summary.h5", "w") as out:
        out["time"] = time
        out["bands"] = bands
        out["percentiles"] = np.array(PERCENTILES)
        for name in METRICS:
            out[name] = stats[name]
        out.attrs["n_cases"] = n_cases
        out.attrs["complete"] = complete

    print(f"[summary] {n_cases} test systems -> {out_dir / 'fig06_testset_summary.h5'}")


if __name__ == "__main__":
    main()
