"""Train the Genova conditional RealNVP on the archived spectra dataset.

Output: N21_flow.pt and N21_flow_config.json.
"""

import argparse
import hashlib
import json
import os
import platform
import signal
import sys
import time
import uuid
from pathlib import Path
from typing import List, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from glasflow import RealNVP
from glasflow.nflows.transforms.normalization import BatchNorm
from scipy.stats import entropy, gaussian_kde, norm
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper_config import ASINH_SCALE, FLUX_FLOOR, SIGMA_Y

# Fixed evaluation grid for the latent-Gaussian KDE/KL diagnostic.
LATENT_GRID = np.linspace(-4, 4, 800)

# Condition name in parameter.h5 -> Genova-facing condition name, in flow order.
CONDITION_NAME_MAP = {
    "time": "time_rest",
    "m1": "m1",
    "m2": "m2",
    "l1": "lambda1",
    "l2": "lambda2",
    "cos_theta": "cos_theta_obs",
}
CONDITION_PARAMS = tuple(CONDITION_NAME_MAP)
GROUP_BY_PARAMS = ("m1", "m2", "l1", "l2")

PHYSICAL_CONVENTION = {
    "time_unit": "day",
    "wavelength_unit": "Angstrom",
    "spectra_quantity": "F_lambda",
    "spectra_unit": "erg s^-1 cm^-2 Angstrom^-1",
    "distance_normalisation": "10 pc",
    "frame": "rest",
}

# ===========
# Training 
# ===========
# (6x64, AdamW, lr=2e-3 with cosine decay to 1e-5 over 1000 epochs).

MODEL_NAME = "N21"
SEED = 42
VAL_FRAC = 0.10
TEST_FRAC = 0.10

N_TRANSFORMS = 6
N_NEURONS = 64
BATCH_NORM_BETWEEN_TRANSFORMS = True

BATCH_SIZE = 4000
EPOCHS = 1000
LEARNING_RATE = 2e-3
LR_ETA_MIN = 1e-5

MONITOR_INTERVAL = 50
KL_SUBSAMPLE = 1000
CKPT_INTERVAL = 500


# ========
# Helpers
# ========

def make_condition_ids(params: np.ndarray, round_decimals: int = 8) -> np.ndarray:
    """Group id from the conditional parameters, so rows of the same system share one split."""
    p = np.round(params.astype(np.float64), round_decimals)
    return np.array([hashlib.md5(row.tobytes()).hexdigest() for row in p])

# Easy to resume
def atomic_torch_save(obj, path: Path):
    """Write to a temp file then os.replace, to avoid half-written checkpoints."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_ckpt(path: Path, model, optimizer, scheduler, epoch: int, step: int,
              best_val_loss: float, extra: dict = None):
    model_cpu = {k: v.detach().to("cpu") for k, v in model.state_dict().items()}
    state = {
        "epoch": int(epoch),
        "step": int(step),
        "best_val_loss": float(best_val_loss),
        "model": model_cpu,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler else None,
        "meta": {"time": time.time(), "host": platform.node(), **(extra or {})},
    }
    atomic_torch_save(state, path)


def load_ckpt(path: Path, model, optimizer=None, scheduler=None,
              map_location="cpu") -> Tuple[int, int, float]:
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model"], strict=True)
    if optimizer and ckpt.get("optimizer"):
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler and ckpt.get("scheduler"):
        scheduler.load_state_dict(ckpt["scheduler"])
    return (int(ckpt.get("epoch", 0)), int(ckpt.get("step", 0)),
            float(ckpt.get("best_val_loss", float("inf"))))


def install_eviction_handlers(ckpt_path: Path, model, optimizer, scheduler,
                               epoch_ref, step_ref, best_ref, run_id: str):
    """Condor-like eviction handler: save latest.pt then exit immediately."""
    def _handler(sig, frame):
        try:
            e = int(epoch_ref())
            s = int(step_ref())
            b = float(best_ref())
            print(f"[signal {sig}] eviction -> checkpoint epoch={e}, step={s}")
            save_ckpt(ckpt_path, model, optimizer, scheduler, e, s, b,
                      extra={"signal": int(sig), "run_id": run_id})
        finally:
            os._exit(0)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1, signal.SIGUSR2):
        try:
            signal.signal(sig, _handler)
        except Exception:
            pass


# ===========================================
# Data: build conditions, split, transform
# ===========================================

def load_and_prepare(data_dir: Path) -> dict:
    with h5py.File(data_dir / "bns_spec_w20_rk24.h5", "r") as f:
        wavelengths = f["wave_rest"][:].astype(np.float32)
        all_spectra = f["flux/flux_lambda"][:].astype(np.float32)
        sample_id = f["sample_id"][:].astype(np.int64)

    # Physical conditions, rows aligned to the spectra by sample_id.
    with h5py.File(data_dir / "parameter.h5", "r") as f:
        cols = []
        for name in CONDITION_PARAMS:
            values = f["shared/time_rest"] if name == "time" else f["inputs"][name]
            cols.append(values[:].astype(np.float32)[sample_id])
    conditions = np.stack(cols, axis=1).astype(np.float32)

    # Min-max scaling with the float32 min/max over all generated rows.
    param_min = np.nanmin(conditions, axis=0).astype(np.float32)
    param_max = np.nanmax(conditions, axis=0).astype(np.float32)
    all_params = (conditions - param_min) / (param_max - param_min)
    all_params = np.nan_to_num(all_params, nan=1.0).astype(np.float32)

    group_cols = [CONDITION_PARAMS.index(p) for p in GROUP_BY_PARAMS]
    group_ids = make_condition_ids(all_params[:, group_cols])

    N = all_spectra.shape[0]
    idx = np.arange(N)

    holdout = VAL_FRAC + TEST_FRAC
    gss1 = GroupShuffleSplit(n_splits=1, test_size=holdout, random_state=SEED)
    (train_rel, holdout_rel), = gss1.split(idx, groups=group_ids)
    train_idx = idx[train_rel]
    holdout_idx = idx[holdout_rel]

    holdout_groups = group_ids[holdout_rel]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=TEST_FRAC / holdout,
                              random_state=SEED + 1)
    (val_rel, test_rel), = gss2.split(holdout_idx, groups=holdout_groups)
    val_idx = holdout_idx[val_rel]
    test_idx = holdout_idx[test_rel]

    for name, rebuilt in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        archived = np.load(data_dir / "splits" / f"{name}_idx.npy")
        if not np.array_equal(rebuilt, archived):
            raise RuntimeError(f"Rebuilt {name} split differs from the archived split.")

    # x = asinh(max(F, FLUX_FLOOR) / ASINH_SCALE)
    def to_asinh(spectra):
        f = np.maximum(spectra, np.float32(FLUX_FLOOR)).astype(np.float64)
        return np.arcsinh(f / ASINH_SCALE).astype(np.float32)

    X_train = to_asinh(all_spectra[train_idx])
    X_val = to_asinh(all_spectra[val_idx])

    x_min, x_max = float(X_train.min()), float(X_train.max())

    def to_minmax(x):
        return ((x.astype(np.float64) - x_min) / (x_max - x_min)).astype(np.float32)

    X_train = to_minmax(X_train)
    X_val = to_minmax(X_val)

    # One fixed jitter draw in y, train rows first, then val rows.
    rng = np.random.default_rng(SEED)
    X_train += SIGMA_Y * rng.standard_normal(X_train.shape).astype(np.float32)
    X_val += SIGMA_Y * rng.standard_normal(X_val.shape).astype(np.float32)

    C_train = np.ascontiguousarray(all_params[train_idx], dtype=np.float32)
    C_val = np.ascontiguousarray(all_params[val_idx], dtype=np.float32)

    return dict(
        wavelengths=wavelengths,
        X_train=X_train, X_val=X_val,
        C_train=C_train, C_val=C_val,
        train_idx=train_idx.astype(np.int64),
        val_idx=val_idx.astype(np.int64),
        test_idx=test_idx.astype(np.int64),
        param_min=param_min, param_max=param_max,
        x_min=x_min, x_max=x_max,
    )


def build_loaders(data: dict, batch_size: int):
    train_ds = torch.utils.data.TensorDataset(
        torch.from_numpy(data["X_train"]), torch.from_numpy(data["C_train"])
    )
    val_ds = torch.utils.data.TensorDataset(
        torch.from_numpy(data["X_val"]), torch.from_numpy(data["C_val"])
    )
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, pin_memory=True, drop_last=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, pin_memory=True
    )
    return train_loader, val_loader


# ================================
# Latent diagnostic (KDE / KL)
# ================================

def kl_marginal_gaussian(latent: np.ndarray, grid: np.ndarray = LATENT_GRID) -> Tuple[float, np.ndarray]:
    """
    Approximate KL(P(z_d) || N(0,1)) per latent dimension using KDE on a
    fixed grid, averaged over dimensions.
    """
    q = norm.pdf(grid)
    kl_dims = np.zeros(latent.shape[1], dtype=float)
    for d in range(latent.shape[1]):
        kde = gaussian_kde(latent[:, d])
        p = np.clip(kde.pdf(grid), 1e-30, None)
        kl_dims[d] = entropy(p, q)
    return float(np.mean(kl_dims)), kl_dims


# ================
# config export
# ================

def build_config(data: dict, n_inputs: int) -> dict:
    return {
        "model_name": MODEL_NAME,
        "model_type": "glasflow.RealNVP",
        "model_config": {
            "n_inputs": int(n_inputs),
            "n_conditional_inputs": len(CONDITION_PARAMS),
            "n_transforms": N_TRANSFORMS,
            "n_neurons": N_NEURONS,
            "batch_norm_between_transforms": BATCH_NORM_BETWEEN_TRANSFORMS,
        },
        "prediction_metadata": {
            "condition_names": [CONDITION_NAME_MAP[p] for p in CONDITION_PARAMS],
            "condition_min": [float(v) for v in data["param_min"]],
            "condition_max": [float(v) for v in data["param_max"]],
            "wavelengths": [float(w) for w in data["wavelengths"]],
            "asinh_scale": ASINH_SCALE,
            "x_min": data["x_min"],
            "x_max": data["x_max"],
        },
        "physical_convention": PHYSICAL_CONVENTION,
    }


# ========
# Metrics 
# ========

def init_metrics_csv(path: Path, columns: List[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        pd.DataFrame(columns=columns).to_csv(path, index=False)


def append_metrics_csv(path: Path, row: dict, columns: List[str]):
    pd.DataFrame([{k: row.get(k, None) for k in columns}]).to_csv(
        path, mode="a", header=False, index=False
    )


def save_latent_monitor(path: Path, monitored_epochs: list, latent_samples_list: list,
                         kl_dims_list: list, kl_avg_list: list, sample_count: int):
    """
    Atomically (over)write the cumulative latent/KL diagnostic, so it
    can be inspected during a running training job.
    """
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "wb") as fh:
        np.savez(
            fh,
            monitored_epochs=np.array(monitored_epochs, dtype=np.int64),
            latent_samples=np.stack(latent_samples_list, axis=0) if latent_samples_list else np.empty((0, 0, 0)),
            kl_dims=np.stack(kl_dims_list, axis=0) if kl_dims_list else np.empty((0, 0)),
            kl_avg=np.array(kl_avg_list, dtype=np.float64),
            grid=LATENT_GRID,
            diagnostic_seed=SEED,
            monitor_interval=MONITOR_INTERVAL,
            sample_count=sample_count,
        )
    os.replace(tmp_path, path)


### Main

def main():
    p = argparse.ArgumentParser(description="Train the N21 flow.")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/model"))
    args = p.parse_args()

    torch.manual_seed(SEED)

    out_dir = args.output_dir
    artifacts_dir = out_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = artifacts_dir / "metrics.csv"
    metrics_cols = [
        "epoch", "global_step", "train_loss", "val_loss", "kl_avg", "gen_gap", "grad_norm", "lr",
        "epoch_total_time", "train_time", "val_loss_time", "monitor_time", "ckpt_time",
    ]
    init_metrics_csv(metrics_path, metrics_cols)

    # Data
    data = load_and_prepare(args.data_dir)
    np.save(artifacts_dir / "train_idx.npy", data["train_idx"])
    np.save(artifacts_dir / "val_idx.npy", data["val_idx"])
    np.save(artifacts_dir / "test_idx.npy", data["test_idx"])

    n_inputs = data["X_train"].shape[1]
    n_cond = data["C_train"].shape[1]
    n_val = data["X_val"].shape[0]
    sample_count = min(KL_SUBSAMPLE, n_val)

    train_loader, val_loader = build_loaders(data, BATCH_SIZE)

    # Model / optimiser / scheduler
    gpu_name = None
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        gpu_name = torch.cuda.get_device_name(device)
        gpu_props = torch.cuda.get_device_properties(device)
        print(f"[device] Using {device} ({gpu_name}, "
              f"{gpu_props.total_memory / 1e9:.1f} GB, "
              f"compute capability {gpu_props.major}.{gpu_props.minor})")
    else:
        device = torch.device("cpu")
        print("[device] CUDA not available; using CPU.")

    flow = RealNVP(
        n_inputs=n_inputs,
        n_transforms=N_TRANSFORMS,
        n_conditional_inputs=n_cond,
        n_neurons=N_NEURONS,
        batch_norm_between_transforms=BATCH_NORM_BETWEEN_TRANSFORMS,
    ).to(device)
    bn_layers = [m for m in flow.modules() if isinstance(m, BatchNorm)]
    assert len(bn_layers) == N_TRANSFORMS
    print(f"[model] BatchNorm momentum {[m.momentum for m in bn_layers]} (nflows default)")

    optimizer = torch.optim.AdamW(flow.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=LR_ETA_MIN)

    # Resume
    latest_ckpt_path = artifacts_dir / "latest.pt"
    best_ckpt_path = artifacts_dir / "best_model_state.pt"
    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    if latest_ckpt_path.exists():
        print(f"[resume] {latest_ckpt_path}")
        start_epoch, global_step, best_val_loss = load_ckpt(
            latest_ckpt_path, flow, optimizer, scheduler, map_location="cpu"
        )
        flow.to(device)

    run_id = os.environ.get("RUN_ID", uuid.uuid4().hex[:8])
    current_epoch = start_epoch

    def _best_ref():
        return best_val_loss

    install_eviction_handlers(
        latest_ckpt_path, flow, optimizer, scheduler,
        epoch_ref=lambda: current_epoch, step_ref=lambda: global_step,
        best_ref=_best_ref, run_id=run_id,
    )

    # Latent monitoring
    monitored_epochs = []
    latent_samples_list = []
    kl_dims_list = []
    kl_avg_list = []

    # Timing
    run_start = time.perf_counter()
    epoch_total_times = []
    train_times = []
    val_loss_times = []
    monitor_times = []
    ckpt_times = []

    # Training loop
    for epoch in range(start_epoch, EPOCHS):
        current_epoch = epoch
        epoch_start = time.perf_counter()

        # is_monitor_epoch gates both the latent/KL diagnostic and the
        # grad-norm diagnostic below
        is_monitor_epoch = (epoch % MONITOR_INTERVAL == 0) or (epoch == EPOCHS - 1)

        # ---- train ----
        train_start = time.perf_counter()
        flow.train()
        train_loss_sum = 0.0
        grad_norm_sum = 0.0

        for x, c in train_loader:
            x = x.to(device, non_blocking=True)
            c = c.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            loss = -flow.log_prob(x, conditional=c).mean()
            loss.backward()

            optimizer.step()

            train_loss_sum += float(loss.item())

            # grad_norm is diagnostic-only
            if is_monitor_epoch:
                param_norms = [p.grad.data.norm(2) for p in flow.parameters() if p.grad is not None]
                grad_norm_sum += torch.norm(torch.stack(param_norms), 2).item() if param_norms else 0.0

            global_step += 1

        train_loss = train_loss_sum / max(1, len(train_loader))
        grad_norm = (grad_norm_sum / max(1, len(train_loader))) if is_monitor_epoch else None
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_time = time.perf_counter() - train_start

        # ---- val loss (every epoch) ----
        val_start = time.perf_counter()
        flow.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for x, c in val_loader:
                x = x.to(device, non_blocking=True)
                c = c.to(device, non_blocking=True)
                vl = -flow.log_prob(x, conditional=c).mean()
                val_loss_sum += float(vl.item())
        val_loss = val_loss_sum / max(1, len(val_loader))
        if device.type == "cuda":
            torch.cuda.synchronize()
        val_loss_time = time.perf_counter() - val_start

        # ---- latent KL monitor (MONITOR_INTERVAL only) ----
        monitor_time = 0.0
        kl_avg_epoch = None
        if is_monitor_epoch:
            monitor_start = time.perf_counter()
            latent_chunks = []
            with torch.no_grad():
                for x, c in val_loader:
                    x = x.to(device, non_blocking=True)
                    c = c.to(device, non_blocking=True)
                    z, _ = flow.forward(x, conditional=c)
                    latent_chunks.append(z.detach().cpu())
            latent_full = torch.cat(latent_chunks, dim=0).numpy()

            rng_epoch = np.random.default_rng(SEED + epoch)
            if latent_full.shape[0] > sample_count:
                sel = rng_epoch.choice(latent_full.shape[0], sample_count, replace=False)
            else:
                sel = np.arange(latent_full.shape[0])
            latent_sub = latent_full[sel]

            kl_avg_epoch, kl_dims_epoch = kl_marginal_gaussian(latent_sub)

            monitored_epochs.append(epoch)
            latent_samples_list.append(latent_sub)
            kl_dims_list.append(kl_dims_epoch)
            kl_avg_list.append(kl_avg_epoch)

            save_latent_monitor(
                artifacts_dir / "latent_monitor.npz", monitored_epochs,
                latent_samples_list, kl_dims_list, kl_avg_list, sample_count,
            )

            if device.type == "cuda":
                torch.cuda.synchronize()
            monitor_time = time.perf_counter() - monitor_start

        # ---- scheduler ----
        scheduler.step()
        lr = float(optimizer.param_groups[0]["lr"])

        # ---- best-val-loss snapshot ----
        ckpt_start = time.perf_counter()
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            atomic_torch_save(flow.state_dict(), best_ckpt_path)

        # ---- resumable checkpoint (CKPT_INTERVAL only) ----
        if (epoch % CKPT_INTERVAL == 0) or (epoch == EPOCHS - 1):
            save_ckpt(latest_ckpt_path, flow, optimizer, scheduler,
                      epoch=epoch + 1, step=global_step, best_val_loss=best_val_loss,
                      extra={"run_id": run_id})
        ckpt_time = time.perf_counter() - ckpt_start

        epoch_total_time = time.perf_counter() - epoch_start

        epoch_total_times.append(epoch_total_time)
        train_times.append(train_time)
        val_loss_times.append(val_loss_time)
        if is_monitor_epoch:
            monitor_times.append(monitor_time)
        ckpt_times.append(ckpt_time)

        row = {
            "epoch": epoch, "global_step": global_step,
            "train_loss": train_loss, "val_loss": val_loss, "kl_avg": kl_avg_epoch,
            "gen_gap": (val_loss - train_loss), "grad_norm": grad_norm, "lr": lr,
            "epoch_total_time": epoch_total_time, "train_time": train_time,
            "val_loss_time": val_loss_time, "monitor_time": monitor_time,
            "ckpt_time": ckpt_time,
        }
        append_metrics_csv(metrics_path, row, metrics_cols)

        if epoch % 10 == 0:
            msg = f"Epoch {epoch:4d} | train {train_loss:.4f} | val {val_loss:.4f} | lr {lr:.2e}"
            if is_monitor_epoch:
                msg += f" | KL {kl_avg_epoch:.3g}"
            print(msg)

    # Final model export 
    export_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    best_state = torch.load(best_ckpt_path, map_location="cpu")
    atomic_torch_save(best_state, out_dir / f"{MODEL_NAME}_flow.pt")

    genova_config = build_config(data, n_inputs)
    with open(out_dir / f"{MODEL_NAME}_flow_config.json", "w") as f:
        json.dump(genova_config, f, indent=2)
    export_time = time.perf_counter() - export_start

    # Timing summary
    timing_summary = {
        "total_wall_time_sec": time.perf_counter() - run_start,
        "epochs": EPOCHS,
        "device": str(device),
        "gpu_name": gpu_name,
        "mean_epoch_total_time_sec": float(np.mean(epoch_total_times)) if epoch_total_times else None,
        "mean_train_time_sec": float(np.mean(train_times)) if train_times else None,
        "mean_val_loss_time_sec": float(np.mean(val_loss_times)) if val_loss_times else None,
        "mean_monitor_time_sec": float(np.mean(monitor_times)) if monitor_times else None,
        "mean_ckpt_time_sec": float(np.mean(ckpt_times)) if ckpt_times else None,
        "export_time_sec": export_time,
        "best_val_loss": best_val_loss,
    }
    with open(artifacts_dir / "timing_summary.json", "w") as f:
        json.dump(timing_summary, f, indent=2)

    print(f"[done] best_val_loss={best_val_loss:.6f}  out_dir={out_dir}")


if __name__ == "__main__":
    main()
