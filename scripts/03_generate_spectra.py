#!/usr/bin/env python3
"""Generate rest-frame BNS spectra at 10 pc from parameter.h5.

Output: bns_spec_w20_rk24.h5
"""

import argparse
import concurrent.futures
import gc
import os
import sys
from pathlib import Path
from time import time

import h5py
import numpy as np

from redback.transient_models.kilonova_models import nicholl_bns_rk24

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper_config import REDSHIFT  # Planck18 redshift of 10 pc


### Settings

PARAM_FILE = "parameter.h5"
OUT_FILE = "bns_spec_w20_rk24.h5"

N_WAVE = 20
WAVE_MIN_REST = 2800.0
WAVE_MAX_REST = 25000.0

FLUX_DTYPE = "f4"

TASK_BATCH_SIZE = 2000


### Helpers

def observed_to_rest_frame(wave_obs, time_obs, flux_lambda_obs, redshift):
    """
    Convert observed-frame F_lambda spectra to rest-frame quantities.
    """
    fac = 1.0 + float(redshift)

    wave_rest = np.asarray(wave_obs, dtype=float) / fac
    time_rest = np.asarray(time_obs, dtype=float) / fac
    flux_lambda_rest = np.asarray(flux_lambda_obs, dtype=float) * fac

    return wave_rest, time_rest, flux_lambda_rest


def read_parameters(path):
    """
    Read all rows from parameter.h5.
    """
    with h5py.File(path, "r") as h5:
        sl = slice(None)

        data = {
            "sample_id": h5["inputs/sample_id"][sl],

            "m1": h5["inputs/m1"][sl],
            "m2": h5["inputs/m2"][sl],
            "l1": h5["inputs/l1"][sl],
            "l2": h5["inputs/l2"][sl],

            "kappa_blue": h5["inputs/kappa_blue"][sl],
            "kappa_red": h5["inputs/kappa_red"][sl],

            "mtov": h5["inputs/mtov"][sl],
            "epsilon": h5["inputs/epsilon"][sl],
            "alpha": h5["inputs/alpha"][sl],

            "cos_theta": h5["inputs/cos_theta"][sl],
            "cos_theta_open": h5["inputs/cos_theta_open"][sl],
            "cos_theta_cocoon": h5["inputs/cos_theta_cocoon"][sl],

            "Tf1": h5["inputs/Tf1"][sl],
            "Tf2": h5["inputs/Tf2"][sl],
            "Tf3": h5["inputs/Tf3"][sl],

            "time_rest": h5["shared/time_rest"][sl],
        }

    return data


def worker_generate_one(row, wave_rest):
    """
    Generate one rest-frame BNS spectrum for one row.
    """
    time_rest = float(row["time_rest"])

    time_obs = time_rest * (1.0 + REDSHIFT)
    wave_obs = wave_rest * (1.0 + REDSHIFT)

    spec_out = nicholl_bns_rk24(
        np.asarray([time_obs], dtype=float),
        redshift=REDSHIFT,

        mass_1=float(row["m1"]),
        mass_2=float(row["m2"]),
        lambda_1=float(row["l1"]),
        lambda_2=float(row["l2"]),

        kappa_red=float(row["kappa_red"]),
        kappa_blue=float(row["kappa_blue"]),
        mtov=float(row["mtov"]),
        epsilon=float(row["epsilon"]),
        alpha=float(row["alpha"]),

        cos_theta=float(row["cos_theta"]),
        cos_theta_open=float(row["cos_theta_open"]),
        cos_theta_cocoon=float(row["cos_theta_cocoon"]),

        temperature_floor_1=float(row["Tf1"]),
        temperature_floor_2=float(row["Tf2"]),
        temperature_floor_3=float(row["Tf3"]),

        output_format="spectra",
        lambda_array=wave_obs,
        spectra_at_input_times=True,
        use_corrected_prompt_threshold=True,
    )

    out_time_obs = np.asarray(spec_out.time, dtype=float)
    out_wave_obs = np.asarray(spec_out.lambdas, dtype=float)
    out_flux_obs = np.asarray(spec_out.spectra, dtype=float)

    out_wave_rest, out_time_rest, out_flux_rest = observed_to_rest_frame(
        out_wave_obs,
        out_time_obs,
        out_flux_obs,
        REDSHIFT,
    )

    if not np.allclose(out_wave_rest, wave_rest, rtol=1e-10, atol=0):
        raise RuntimeError("Returned rest-frame wavelength grid does not match the requested grid.")

    if not np.allclose(out_time_rest[0], time_rest, rtol=1e-10, atol=0):
        raise RuntimeError("Returned rest-frame time does not match the requested time.")

    if not np.all(np.isfinite(out_flux_rest[0])):
        raise RuntimeError(f"Non-finite spectrum for sample_id={int(row['sample_id'])}")

    return (
        int(row["sample_id"]),
        np.asarray(out_flux_rest[0], dtype=FLUX_DTYPE),
    )


def create_output_file(path, data, wave_rest, n_samples):
    """
    Create one output HDF5 file and preallocate all datasets.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with h5py.File(path, "w") as h5:
        h5.attrs["source_param_file"] = PARAM_FILE
        h5.attrs["model"] = "nicholl_bns_rk24"
        h5.attrs["flux_unit"] = "erg s^-1 cm^-2 Angstrom^-1 (rest-frame, 10 pc)"
        h5.attrs["flux_dtype"] = FLUX_DTYPE
        h5.attrs["n_written"] = 0

        h5.create_dataset(
            "wave_rest",
            data=wave_rest.astype("f8"),
        )

        h5.create_dataset(
            "time_rest",
            data=data["time_rest"].astype("f8"),
            compression="gzip",
        )

        h5.create_dataset(
            "sample_id",
            data=data["sample_id"].astype("i8"),
            compression="gzip",
        )

        flux_group = h5.create_group("flux")
        flux_group.create_dataset(
            "flux_lambda",
            shape=(n_samples, len(wave_rest)),
            dtype=FLUX_DTYPE,
            chunks=(min(1024, n_samples), len(wave_rest)),
            compression="gzip",
        )


def write_result_batch(path, result_batch):
    """
    Write one completed internal task batch into the preallocated HDF5 file.

    Each result_batch item is:
        (row_index, sample_id, flux_lambda)
    """
    if len(result_batch) == 0:
        return

    result_batch = sorted(result_batch, key=lambda x: x[0])

    row_indices = np.array([x[0] for x in result_batch], dtype=int)
    row_start = int(row_indices[0])
    row_stop = int(row_indices[-1]) + 1

    expected = np.arange(row_start, row_stop)
    if not np.all(row_indices == expected):
        raise RuntimeError("Result batch row indices are not contiguous.")

    sample_id_output = np.array([x[1] for x in result_batch], dtype="i8")
    flux = np.stack([x[2] for x in result_batch]).astype(FLUX_DTYPE)

    with h5py.File(path, "a") as h5:
        sample_id_input = h5["sample_id"][row_start:row_stop]

        if not np.all(sample_id_input == sample_id_output):
            raise RuntimeError("sample_id mismatch while writing spectra.")

        h5["flux/flux_lambda"][row_start:row_stop, :] = flux
        h5.attrs["n_written"] = int(h5.attrs["n_written"]) + len(result_batch)


### Main

def main():
    parser = argparse.ArgumentParser(description="Generate the physical rk24 spectra.")
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/data"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    param_h5 = os.path.join(args.data_dir, PARAM_FILE)
    out_h5 = os.path.join(args.output_dir, OUT_FILE)

    os.makedirs(args.output_dir, exist_ok=True)

    data = read_parameters(param_h5)
    n_samples = len(data["sample_id"])

    wave_rest = np.geomspace(
        WAVE_MIN_REST,
        WAVE_MAX_REST,
        N_WAVE,
    ).astype("f8")

    print(f"Loaded {n_samples:,} samples from {param_h5}")
    print(f"Generating BNS spectra with {N_WAVE} wavelength points")
    print(f"Output: {out_h5}")
    print(f"TASK_BATCH_SIZE = {TASK_BATCH_SIZE}")


    create_output_file(
        out_h5,
        data,
        wave_rest,
        n_samples,
    )

    n_done = 0
    t_start = time()

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
        for batch_start in range(0, n_samples, TASK_BATCH_SIZE):
            batch_stop = min(batch_start + TASK_BATCH_SIZE, n_samples)

            futures = {}

            for i in range(batch_start, batch_stop):
                row = {key: values[i] for key, values in data.items()}
                fut = executor.submit(worker_generate_one, row, wave_rest)
                futures[fut] = i

            result_batch = []

            for fut in concurrent.futures.as_completed(futures):
                i = futures[fut]

                sample_id_i, flux_i = fut.result()

                result_batch.append(
                    (
                        i,
                        sample_id_i,
                        flux_i,
                    )
                )

                n_done += 1

                if n_done % 100 == 0 or n_done == n_samples:
                    rate = n_done / max(time() - t_start, 1e-9)
                    print(
                        f"[BNS] {n_done:,}/{n_samples:,} done | "
                        f"rate={rate:.3f} spectra/s | "
                        f"last sample_id={sample_id_i}"
                    )

            write_result_batch(out_h5, result_batch)

            print(
                f"[write] rows {batch_start}:{batch_stop} written to {out_h5}"
            )

            gc.collect()

    with h5py.File(out_h5, "r") as h5:
        n_written = int(h5.attrs["n_written"])
        flux = h5["flux/flux_lambda"][:]

    print()
    print(f"Saved: {out_h5}")
    print(f"n_written = {n_written}")
    print(f"flux shape = {flux.shape}")
    print(f"all flux finite = {np.all(np.isfinite(flux))}")

    gc.collect()


if __name__ == "__main__":
    t0 = time()
    main()
    print(f"Total runtime: {time() - t0:.3f} s")
