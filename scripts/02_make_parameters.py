#!/usr/bin/env python3
"""
Sample nuisance parameters and rest-frame times for each BNS pair.

Output: parameter.h5
"""

import argparse
import os
import sys
from pathlib import Path

import h5py
import numpy as np

from redback.transient_models.kilonova_models import _nicholl_bns_get_quantities_from_tides as model_q

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper_config import NUISANCE_PRIOR


### Settings

INPUT_NPZ = "pairs_1000000_seed42.npz"

OUTFILE = "parameter.h5"

SEED = 42
BATCH_SIZE = 5000


# One log-uniform rest-frame time per BNS pair.
T_MIN_REST = 0.1
T_MAX_REST = 11.0

# ----------------------------
# nicholl_bns_rk24 nuisance parameters
# ----------------------------

KAPPA_BLUE_RANGE = NUISANCE_PRIOR["kappa_blue"]
KAPPA_RED_RANGE = NUISANCE_PRIOR["kappa_red"]

MTOV_RANGE = NUISANCE_PRIOR["mtov"]
EPSILON_RANGE = NUISANCE_PRIOR["epsilon"]
ALPHA_RANGE = NUISANCE_PRIOR["alpha"]

COS_THETA_RANGE = (0.0, 1.0)
COS_THETA_OPEN_RANGE = NUISANCE_PRIOR["cos_theta_open"]
COS_THETA_COCOON_RANGE = NUISANCE_PRIOR["cos_theta_cocoon"]

TF1_RANGE = NUISANCE_PRIOR["temperature_floor_1"]
TF2_RANGE = NUISANCE_PRIOR["temperature_floor_2"]
TF3_RANGE = NUISANCE_PRIOR["temperature_floor_3"]


### Helpers

def sample_range(rng, low, high, size):
    if low == high:
        return np.full(size, low, dtype=float)
    return rng.uniform(low, high, size)


def sample_bns_free_params(rng, n):
    return {
        "kappa_blue": sample_range(rng, *KAPPA_BLUE_RANGE, n),
        "kappa_red": sample_range(rng, *KAPPA_RED_RANGE, n),
        "epsilon": sample_range(rng, *EPSILON_RANGE, n),
        "alpha": sample_range(rng, *ALPHA_RANGE, n),
        "cos_theta": sample_range(rng, *COS_THETA_RANGE, n),
        "cos_theta_open": sample_range(rng, *COS_THETA_OPEN_RANGE, n),
        "cos_theta_cocoon": sample_range(rng, *COS_THETA_COCOON_RANGE, n),
        "Tf1": sample_range(rng, *TF1_RANGE, n),
        "Tf2": sample_range(rng, *TF2_RANGE, n),
        "Tf3": sample_range(rng, *TF3_RANGE, n),
    }


def create_dataset(group, name, n, dtype="f8"):
    return group.create_dataset(
        name,
        shape=(n,),
        dtype=dtype,
        chunks=True,
        compression="gzip",
    )


### Main

def main():
    parser = argparse.ArgumentParser(description="Make the physical parameter table.")
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/data"))
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    outpath = os.path.join(args.output_dir, OUTFILE)

    with np.load(args.data_dir / INPUT_NPZ) as data:
        samples = np.asarray(data["samples"], dtype=float)

        pair_data = {
            key: np.asarray(data[key], dtype=float)
            for key in data.files
            if key != "samples"
        }

        mtov_max_allowed = pair_data["mtov_max_allowed"]

    m1 = samples[:, 0]
    m2 = samples[:, 1]
    l1 = samples[:, 2]
    l2 = samples[:, 3]

    n_samples = len(samples)

    print(f"Loaded {n_samples:,} intrinsic BNS pairs from {INPUT_NPZ}")

    if not np.all(mtov_max_allowed > MTOV_RANGE[0]):
        raise ValueError("Input pair file contains systems with no valid MTOV support.")

    rng = np.random.default_rng(SEED)

    with h5py.File(outpath, "w") as h5:
        h5.attrs["source_file"] = INPUT_NPZ
        h5.attrs["seed"] = SEED
        h5.attrs["n_samples"] = n_samples
        h5.attrs["time_min_rest_day"] = T_MIN_REST
        h5.attrs["time_max_rest_day"] = T_MAX_REST
        h5.attrs["time_sampling"] = "log-uniform in rest-frame"
        h5.attrs["model_q"] = "_nicholl_bns_get_quantities_from_tides"

        inputs = h5.create_group("inputs")
        derived = h5.create_group("derived")
        modelq = h5.create_group("model_q")
        shared = h5.create_group("shared")

        inputs.create_dataset("sample_id", data=np.arange(n_samples, dtype="i8"), compression="gzip")
        inputs.create_dataset("m1", data=m1, compression="gzip")
        inputs.create_dataset("m2", data=m2, compression="gzip")
        inputs.create_dataset("l1", data=l1, compression="gzip")
        inputs.create_dataset("l2", data=l2, compression="gzip")

        for key, values in pair_data.items():
            if values.shape == (n_samples,):
                derived.create_dataset(key, data=values, compression="gzip")

        nuisance_keys = [
            "kappa_blue",
            "kappa_red",
            "mtov",
            "epsilon",
            "alpha",
            "cos_theta",
            "cos_theta_open",
            "cos_theta_cocoon",
            "Tf1",
            "Tf2",
            "Tf3",
        ]

        for key in nuisance_keys:
            create_dataset(inputs, key, n_samples)

        create_dataset(shared, "time_rest", n_samples)

        modelq_datasets = None

        for start in range(0, n_samples, BATCH_SIZE):
            stop = min(start + BATCH_SIZE, n_samples)
            n_batch = stop - start

            free = sample_bns_free_params(rng, n_batch)

            mtov_upper = np.minimum(MTOV_RANGE[1], mtov_max_allowed[start:stop])

            free["mtov"] = rng.uniform(MTOV_RANGE[0], mtov_upper)

            time_rest = np.exp(rng.uniform(np.log(T_MIN_REST), np.log(T_MAX_REST), n_batch))

            for key in nuisance_keys:
                inputs[key][start:stop] = free[key]

            shared["time_rest"][start:stop] = time_rest

            mid_rows = []

            for i in range(n_batch):
                mid_out = model_q(
                    mass_1=float(m1[start + i]),
                    mass_2=float(m2[start + i]),
                    lambda_1=float(l1[start + i]),
                    lambda_2=float(l2[start + i]),
                    kappa_red=float(free["kappa_red"][i]),
                    kappa_blue=float(free["kappa_blue"][i]),
                    mtov=float(free["mtov"][i]),
                    epsilon=float(free["epsilon"][i]),
                    alpha=float(free["alpha"][i]),
                    cos_theta=float(free["cos_theta"][i]),
                    cos_theta_open=float(free["cos_theta_open"][i]),
                    use_corrected_prompt_threshold=True,
                )

                mid_dic = {f: float(getattr(mid_out, f)) for f in mid_out._fields}

                if modelq_datasets is None:
                    modelq_datasets = {
                        key: create_dataset(modelq, key, n_samples)
                        for key in mid_dic.keys()
                    }
                mid_rows.append(mid_dic)

            for key, dataset in modelq_datasets.items():
                values = np.array([row[key] for row in mid_rows], dtype=float)
                dataset[start:stop] = values

            print(f"[saved] {stop:,}/{n_samples:,} rows")

    print()
    print(f"Done. Saved parameter table to: {outpath}")


if __name__ == "__main__":
    main()
