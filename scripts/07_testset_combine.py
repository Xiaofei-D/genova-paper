"""Merge Figure 6 test-set chunks in archived test order.

Output: <output-dir>/full_results/testset_full.h5
"""

import argparse
from pathlib import Path

import h5py
import numpy as np

PER_CASE = (
    "case_index", "case_position", "m1", "m2", "lambda1", "lambda2", "cos_theta_obs",
    "theory_quantiles", "flow_quantiles", "delta_median", "width_ratio", "valid",
)
SHARED = ("time", "bands", "quantile_levels")
SHARED_ATTRS = ("chunk_size", "n_draw", "seed", "device", "genova_version",
                "redback_version", "surrogate_md5")


def check_chunks(paths, test_idx):
    """Validate shared settings and test positions."""
    
    shared = attrs = None
    ranges = []
    for path in paths:
        with h5py.File(path, "r") as f:
            this_shared = {k: f[k][:] for k in SHARED}
            this_attrs = {k: f.attrs[k] for k in SHARED_ATTRS}
            if shared is None:
                shared, attrs = this_shared, this_attrs
            elif not all(
                np.array_equal(shared[k], this_shared[k]) for k in SHARED
            ) or any(attrs[k] != this_attrs[k] for k in SHARED_ATTRS):
                raise SystemExit(f"{path.name} has different grid or settings")

            positions = f["case_position"][:]
            start, stop = int(positions[0]), int(positions[-1]) + 1
            if not np.array_equal(positions, np.arange(start, stop)):
                raise SystemExit(f"{path.name}: test positions are not contiguous")
            if not np.array_equal(f["case_index"][:], test_idx[start:stop]):
                raise SystemExit(f"{path.name}: case_index does not match test_idx.npy")
            ranges.append((start, stop, path))

    ranges.sort(key=lambda r: r[0])
    expected = 0
    for start, stop, path in ranges:
        if start != expected:
            raise SystemExit(
                f"Chunks are not disjoint and contiguous from position 0 (at {path.name})"
            )
        expected = stop
    return shared, attrs, ranges, expected


def main():
    parser = argparse.ArgumentParser(description="Merge the test-set chunks.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    chunk_dir = args.output_dir / "scratch" / "testset"
    out_h5 = args.output_dir / "full_results" / "testset_full.h5"

    paths = sorted(chunk_dir.glob("chunk_*.h5"))
    if not paths:
        raise SystemExit(f"No chunk files in {chunk_dir}")
    test_idx = np.load(args.data_dir / "splits" / "test_idx.npy")
    shared, attrs, ranges, n = check_chunks(paths, test_idx)

    out_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_h5, "w") as out:
        for k in SHARED:
            out[k] = shared[k]
        with h5py.File(ranges[0][2], "r") as first:
            for k in PER_CASE:
                ds = first[k]
                out.create_dataset(
                    k, shape=(n, *ds.shape[1:]), dtype=ds.dtype, compression="gzip"
                )

        for start, stop, path in ranges:
            with h5py.File(path, "r") as f:
                for k in PER_CASE:
                    out[k][start:stop] = f[k][:]

        for k, v in attrs.items():
            out.attrs[k] = v
        out.attrs["n_chunks"] = len(paths)
        out.attrs["n_cases"] = n
        out.attrs["complete"] = n == len(test_idx)
    print(
        f"[combine] {len(paths)} chunks, {n}/{len(test_idx)} test systems -> {out_h5}"
    )


if __name__ == "__main__":
    main()
