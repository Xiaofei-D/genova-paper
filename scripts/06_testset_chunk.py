"""Compare Genova against N21 on one testset.

Each system uses 500 theory nuisance draws and 500 Genova draws.
Stores magnitude quantiles and distribution-level metrics for Figure 6.
"""

import argparse
import hashlib
import sys
from pathlib import Path

import genova
import h5py
import numpy as np
import redback
import torch
from genova.photometry import observer_ab_magnitudes_from_rest_spectra
from genova.prediction import load_flow_surrogate, predict_spectra
from redback.transient_models.kilonova_models import nicholl_bns_rk24

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper_config import BANDS, NUISANCE_PRIOR, REDSHIFT

CHUNK_SIZE = 250
T_MIN, T_MAX, N_TIMES = 0.4, 10.0, 20  # rest-frame days, log-spaced
N_DRAW = 500
QUANTILES = (0.05, 0.16, 0.50, 0.84, 0.95)
SEED = 1234
REDSHIFT_LC = 0.0
LUMINOSITY_DISTANCE_MPC_LC = 1.0e-5  # 10 pc: absolute magnitudes
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def to_magnitudes(time_rest, wave_rest, spectra):
    return observer_ab_magnitudes_from_rest_spectra(
        time_rest=time_rest,
        wave_rest=wave_rest,
        spectra_rest_at_10pc=spectra,
        redshift=REDSHIFT_LC,
        luminosity_distance_mpc=LUMINOSITY_DISTANCE_MPC_LC,
        bands=BANDS,
    )


def rk24_magnitudes(case, case_pos, time_rest, wave_rest):
    """(N_DRAW, n_times, n_bands) magnitudes over nuisance draws."""
    rng = np.random.default_rng(SEED + 100_000 * N_DRAW + case_pos)
    mtov_lo, mtov_hi = NUISANCE_PRIOR["mtov"]

    bounds = dict(NUISANCE_PRIOR, mtov=(mtov_lo, min(mtov_hi, case["mtov_max"])))    
    
    draws = {name: rng.uniform(lo, hi, size=N_DRAW) for name, (lo, hi) in bounds.items()}

    spectra = np.empty((N_DRAW, len(time_rest), len(wave_rest)))
    for i in range(N_DRAW):
        out = nicholl_bns_rk24(
            time_rest * (1.0 + REDSHIFT),
            redshift=REDSHIFT,
            mass_1=case["m1"],
            mass_2=case["m2"],
            lambda_1=case["l1"],
            lambda_2=case["l2"],
            cos_theta=case["cos_theta"],
            **{name: float(values[i]) for name, values in draws.items()},
            output_format="spectra",
            lambda_array=wave_rest * (1.0 + REDSHIFT),
            spectra_at_input_times=True,
            use_corrected_prompt_threshold=True,
        )
        # Observer -> rest frame, as for the training spectra.
        spectra[i] = np.asarray(out.spectra, dtype=np.float64) * (1.0 + REDSHIFT)
    return to_magnitudes(time_rest, wave_rest, spectra)


def genova_magnitudes(metadata, flow_model, case, case_pos, time_rest):
    """(N_DRAW, n_times, n_bands) magnitudes from Genova."""
    torch.manual_seed(SEED + case_pos)
    conditions = np.array(
        [[case["m1"], case["m2"], case["l1"], case["l2"], case["cos_theta"]]]
    )
    spectra = predict_spectra(
        flow_model,
        metadata,
        case_conditions=conditions,
        time_rest=time_rest,
        n_samples=N_DRAW,
        device=DEVICE,
    )[0]
    return to_magnitudes(time_rest, metadata.wavelengths, spectra)


def main(chunk_id, data_dir, model_dir, output_dir):
    test_idx = np.load(data_dir / "splits" / "test_idx.npy")
    start = chunk_id * CHUNK_SIZE
    stop = min(start + CHUNK_SIZE, len(test_idx))
    if start >= stop:
        raise SystemExit(
            f"chunk {chunk_id} is empty (test split has {len(test_idx)} rows)"
        )
    rows = test_idx[start:stop]

    with h5py.File(data_dir / "parameter.h5", "r") as f:
        cols = {k: f["inputs"][k][:] for k in ("m1", "m2", "l1", "l2", "cos_theta")}
        cols["mtov_max"] = f["derived"]["mtov_max_allowed"][:]
    cases = [{k: float(v[r]) for k, v in cols.items()} for r in rows]

    metadata, flow_model = load_flow_surrogate(surrogate_dir=model_dir, device=DEVICE)
    time_rest = np.geomspace(T_MIN, T_MAX, N_TIMES)
    wave_rest = metadata.wavelengths.astype(np.float64)

    n = len(rows)
    shape = (n, N_TIMES, len(BANDS), len(QUANTILES))
    theory_q = np.empty(shape, dtype=np.float32)
    flow_q = np.empty(shape, dtype=np.float32)
    for k, case in enumerate(cases):
        case_pos = start + k
        th = rk24_magnitudes(case, case_pos, time_rest, wave_rest)
        fl = genova_magnitudes(metadata, flow_model, case, case_pos, time_rest)
        assert not (np.isnan(th).any() or np.isnan(fl).any()), f"NaN magnitude in case {case_pos}"
        theory_q[k] = np.moveaxis(np.quantile(th, QUANTILES, axis=0), 0, -1)
        flow_q[k] = np.moveaxis(np.quantile(fl, QUANTILES, axis=0), 0, -1)
        print(f"[chunk {chunk_id}] case {case_pos} (row {rows[k]}) done", flush=True)

    # Exact-zero flux gives +inf magnitudes, and np.quantile returns NaN between two +inf draws.
    theory_q[np.isnan(theory_q)] = np.inf
    flow_q[np.isnan(flow_q)] = np.inf

    i16, i50, i84 = QUANTILES.index(0.16), QUANTILES.index(0.50), QUANTILES.index(0.84)
    delta_median = flow_q[..., i50] - theory_q[..., i50]
    th_w = theory_q[..., i84] - theory_q[..., i16]
    fl_w = flow_q[..., i84] - flow_q[..., i16]
    valid = np.isfinite(delta_median) & np.isfinite(fl_w) & np.isfinite(th_w) & (th_w > 0)
    width_ratio = np.where(valid, fl_w / np.where(th_w > 0, th_w, 1.0), np.nan)

    out_dir = output_dir / "scratch" / "testset"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"chunk_{chunk_id:04d}.h5"
    tmp_path = out_path.with_suffix(".h5.tmp")
    with h5py.File(tmp_path, "w") as f:
        f["case_index"] = rows.astype(np.int64)
        f["case_position"] = np.arange(start, stop, dtype=np.int64)
        f["m1"] = cols["m1"][rows]
        f["m2"] = cols["m2"][rows]
        f["lambda1"] = cols["l1"][rows]
        f["lambda2"] = cols["l2"][rows]
        f["cos_theta_obs"] = cols["cos_theta"][rows]
        f["time"] = time_rest
        f["bands"] = np.array(BANDS, dtype="S")
        f["quantile_levels"] = np.array(QUANTILES)
        f.create_dataset("theory_quantiles", data=theory_q, compression="gzip")
        f.create_dataset("flow_quantiles", data=flow_q, compression="gzip")
        f.create_dataset(
            "delta_median", data=delta_median.astype(np.float32), compression="gzip"
        )
        f.create_dataset(
            "width_ratio", data=width_ratio.astype(np.float32), compression="gzip"
        )
        f.create_dataset("valid", data=valid, compression="gzip")
        # Settings that 07_testset_combine.py requires to be equal across chunks.
        f.attrs["chunk_id"] = chunk_id
        f.attrs["chunk_size"] = CHUNK_SIZE
        f.attrs["n_draw"] = N_DRAW
        f.attrs["seed"] = SEED
        f.attrs["device"] = DEVICE
        f.attrs["genova_version"] = genova.__version__
        f.attrs["redback_version"] = redback.__version__
        f.attrs["surrogate_md5"] = hashlib.md5(
            Path(metadata.path)
            .with_name(Path(metadata.path).name.replace("_config.json", ".pt"))
            .read_bytes()
        ).hexdigest()
    tmp_path.rename(out_path)
    print(f"[chunk {chunk_id}] wrote {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate one test-set chunk.")
    parser.add_argument("chunk_id", type=int)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/model"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    main(args.chunk_id, args.data_dir, args.model_dir, args.output_dir)
