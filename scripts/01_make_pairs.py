"""
Generate EOS-agnostic (m1, m2, Lambda1, Lambda2) samples
for the Genova training dataset.

Usage:
    python scripts/01_make_pairs.py --output-dir outputs/data
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from redback.constants import graviational_constant, solar_mass, speed_of_light

N_ACCEPT = 1_000_000
SEED = 42


@dataclass
class SampleConfig:
    """Sampling bounds and physical consistency filters."""

    # Mass(solar masses)
    m_min: float = 1.0
    m_max: float = 2.0

    # Mass ratio cut (m2/m1)
    q_min: float = 0.6
    q_max: float = 1.0

    # Tidal deformability (dimensionless)
    lambda_min: float = 10.0
    lambda_max: float = 5000.0

    # Compactness (dimensionless)
    # Gao+19
    C_min: float = 0.10
    C_max: float = 0.23

    # Radius (km): broad, EOS-agnostic region
    R_min_km: float = 8.5
    R_max_km: float = 15.0

    # MTOV lower limit
    mtov_min: float = 2.0

    # Require the prompt-collapse threshold to remain above the 1.2 * MTOV 
    mthr_ratio_min: float = 1.2

    # Enforce "heavier star has smaller Lambda"
    enforce_lambda_monotonic: bool = True

    # Enforce "heavier star is more compact"
    enforce_compactness_monotonic: bool = True

    apply_qur_scatter: bool = False
    qur_scatter_frac: float = 0.065  # ~6.5% typical error

    lambda_prior: str = "uniform"  # "uniform" or "log_uniform"


def lambda_to_compactness_qur(lam: np.ndarray) -> np.ndarray:
    """Lambda-to-compactness quasi-universal relation (Nicholl et al. 2021, Eq. 7)."""
    lnL = np.log(lam)
    return 0.360 - 0.0355 * lnL + 0.000705 * (lnL ** 2)


def compactness_to_radius_km(m_solar: np.ndarray, C: np.ndarray,
                              G_cgs: float = graviational_constant, c_cgs: float = speed_of_light,
                              M_sun_cgs: float = solar_mass) -> np.ndarray:
    """Compute radius in km from gravitational mass and compactness."""
    M_cgs = m_solar * M_sun_cgs
    R_cm = (G_cgs * M_cgs) / (C * (c_cgs ** 2))
    return R_cm / 1.0e5


def compute_chirp_mass(m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
    """Compute chirp mass (solar masses)"""
    mt = m1 + m2
    return (m1 * m2) ** (3.0 / 5.0) / (mt ** (1.0 / 5.0))


def compute_tilde_lambda(m1: np.ndarray, m2: np.ndarray,
                          L1: np.ndarray, L2: np.ndarray) -> np.ndarray:
    """Compute effective tidal deformability"""

    mt = m1 + m2
    num = (m1 + 12.0 * m2) * (m1 ** 4) * L1 + (m2 + 12.0 * m1) * (m2 ** 4) * L2
    return (16.0 / 13.0) * num / (mt ** 5)

def compute_mtov_max_allowed(m1: np.ndarray, m2: np.ndarray,
                            L1: np.ndarray, L2: np.ndarray,
                            mthr_ratio_min=1.2) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the MTOV upper bound from the prompt-collapse relation."""

    mchirp = compute_chirp_mass(m1, m2)
    binary_lambda = compute_tilde_lambda(m1, m2, L1, L2)

    remnant_radius = (
        11.2
        * mchirp
        * (binary_lambda / 800.0) ** (1.0 / 6.0)
    )

    gm_sun_c2_km = (
        graviational_constant
        * solar_mass
        / speed_of_light ** 2
        / 1.0e5
    )

    mtov_max_allowed = (
        (2.38 - mthr_ratio_min)
        * remnant_radius
        / (3.606 * gm_sun_c2_km)
    )

    return remnant_radius, mtov_max_allowed

def compute_baryonic_mass_gao2019(m: np.ndarray) -> np.ndarray:
    """Baryonic mass approximation (Gao et al. 2019)."""
    return m + 0.08 * (m ** 2)


def sample_physical_mass_lambda_pairs(
    n_accept: int,
    seed: int = 0,
    cfg: Optional[SampleConfig] = None,
    hard_max_trials: int = 100_000_000,
    return_derived: bool = True,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, int]]:
    """
    Generate n_accept samples.

    Returns:
      samples: (n_accept, 4) columns [m1, m2, l1, l2]
      derived: dict of useful derived quantities (empty if return_derived=False)
      reject_stats: counts of rejection
    """
    if cfg is None:
        cfg = SampleConfig()
    rng = np.random.default_rng(seed)

    reject_stats = {
        "q_out_of_range": 0,
        "lambda_monotonic": 0,
        "compactness_range": 0,
        "radius_range": 0,
        "compactness_monotonic": 0,
        "mtov_consistency": 0,
    }

    accepted: List[List[float]] = []
    trials = 0

    while len(accepted) < n_accept:
        trials += 1
        if trials > hard_max_trials:
            msg = (
                f"Failed to reach n_accept={n_accept} within hard_max_trials={hard_max_trials}.\n"
                f"Accepted so far: {len(accepted)}\n"
                f"Reject stats: {reject_stats}\n"
            )
            raise RuntimeError(msg)

        m1 = rng.uniform(cfg.m_min, cfg.m_max)
        m2 = rng.uniform(cfg.m_min, cfg.m_max)

        # enforce ordering m1 >= m2
        if m2 > m1:
            m1, m2 = m2, m1

        q = m2 / m1
        if not (cfg.q_min <= q <= cfg.q_max):
            reject_stats["q_out_of_range"] += 1
            continue

        if cfg.lambda_prior == "uniform":
            L1 = rng.uniform(cfg.lambda_min, cfg.lambda_max)
            L2 = rng.uniform(cfg.lambda_min, cfg.lambda_max)
        elif cfg.lambda_prior == "log_uniform":
            logL1 = rng.uniform(np.log(cfg.lambda_min), np.log(cfg.lambda_max))
            logL2 = rng.uniform(np.log(cfg.lambda_min), np.log(cfg.lambda_max))
            L1, L2 = np.exp(logL1), np.exp(logL2)
        else:
            raise ValueError(f"Unknown lambda_prior: {cfg.lambda_prior}")

        # With m1 >= m2, expect L1 <= L2
        if cfg.enforce_lambda_monotonic and (L1 > L2):
            reject_stats["lambda_monotonic"] += 1
            continue

        C1 = lambda_to_compactness_qur(np.array([L1]))[0]
        C2 = lambda_to_compactness_qur(np.array([L2]))[0]

        if cfg.apply_qur_scatter:
            C1 = max(1e-6, C1 * rng.normal(loc=1.0, scale=cfg.qur_scatter_frac))
            C2 = max(1e-6, C2 * rng.normal(loc=1.0, scale=cfg.qur_scatter_frac))

        if not (cfg.C_min <= C1 <= cfg.C_max and cfg.C_min <= C2 <= cfg.C_max):
            reject_stats["compactness_range"] += 1
            continue

        R1 = compactness_to_radius_km(np.array([m1]), np.array([C1]))[0]
        R2 = compactness_to_radius_km(np.array([m2]), np.array([C2]))[0]

        if not (cfg.R_min_km <= R1 <= cfg.R_max_km and cfg.R_min_km <= R2 <= cfg.R_max_km):
            reject_stats["radius_range"] += 1
            continue

        if cfg.enforce_compactness_monotonic:
            # Enforce compactness ordering
            if not C1 >= C2:
                reject_stats["compactness_monotonic"] += 1
                continue

        # Require a non-empty allowed MTOV range
        _, mtov_max_allowed = compute_mtov_max_allowed(m1, m2, L1, L2, mthr_ratio_min=cfg.mthr_ratio_min)

        if mtov_max_allowed <= cfg.mtov_min:
            reject_stats["mtov_consistency"] += 1
            continue

        accepted.append([m1, m2, L1, L2])

    samples = np.array(accepted, dtype=float)

    derived: Dict[str, np.ndarray] = {}
    if return_derived:
        m1, m2, L1, L2 = samples[:, 0], samples[:, 1], samples[:, 2], samples[:, 3]
        C1 = lambda_to_compactness_qur(L1)
        C2 = lambda_to_compactness_qur(L2)

        R1 = compactness_to_radius_km(m1, C1)
        R2 = compactness_to_radius_km(m2, C2)

        mchirp = compute_chirp_mass(m1, m2)
        tilde_lambda = compute_tilde_lambda(m1, m2, L1, L2)
        remnant_radius, mtov_max_allowed = compute_mtov_max_allowed(m1, m2, L1, L2, mthr_ratio_min=cfg.mthr_ratio_min)

        derived = {
            "q": m2 / m1,
            "m_total": m1 + m2,
            "mchirp": mchirp,
            "tilde_lambda": tilde_lambda,
            "C1": C1,
            "C2": C2,
            "R1_km": R1,
            "R2_km": R2,
            "Mb1": compute_baryonic_mass_gao2019(m1),
            "Mb2": compute_baryonic_mass_gao2019(m2),
            "remnant_radius": remnant_radius,
            "mtov_max_allowed": mtov_max_allowed,
        }

    return samples, derived, reject_stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the EOS-agnostic (m1, m2, Lambda1, Lambda2) training sample."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/data"))
    args = parser.parse_args()

    cfg = SampleConfig(
        m_min=1.1, m_max=1.8,
        q_min=0.6, q_max=1.0,
        lambda_min=10.0, lambda_max=3000.0,
        C_min=0.10, C_max=0.23,
        R_min_km=8.5, R_max_km=15.0,
        enforce_lambda_monotonic=True,
        enforce_compactness_monotonic=True,
        apply_qur_scatter=False,
        lambda_prior="uniform",
    )

    samples, derived, reject_stats = sample_physical_mass_lambda_pairs(
        n_accept=N_ACCEPT, seed=SEED, cfg=cfg, return_derived=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_npz = args.output_dir / f"pairs_{N_ACCEPT}_seed{SEED}.npz"
    np.savez_compressed(out_npz, samples=samples, **derived)

    reject_path = args.output_dir / f"pairs_{N_ACCEPT}_seed{SEED}_reject_stats.txt"
    with open(reject_path, "w") as f:
        f.write(f"n_accept = {N_ACCEPT}\nseed = {SEED}\n\n")
        for k, v in reject_stats.items():
            f.write(f"{k}: {v}\n")

    print(f"Samples shape: {samples.shape}")
    print(f"First row [m1,m2,L1,L2]: {samples[0]}")
    print(f"Reject stats: {reject_stats}")
    print(f"Saved: {out_npz}")
    print(f"Saved: {reject_path}")


if __name__ == "__main__":
    main()
