"""Export the 4D convex hull of the generated BNS parameter samples.

Coordinates: (m1, m2, log10 Lambda1, log10 Lambda2).
Output: N21_convex_hull.npz.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

parser = argparse.ArgumentParser(description="Export the training-domain convex hull.")
parser.add_argument("--data-dir", type=Path, default=Path("outputs/data"))
parser.add_argument("--output-dir", type=Path, default=Path("outputs/model"))
args = parser.parse_args()

TRAIN_NPZ = args.data_dir / "pairs_1000000_seed42.npz"

OUTPUT_PATH = args.output_dir / "N21_convex_hull.npz"

MAX_HULL_POINTS = 1_000_000
RANDOM_SEED = 42
LOG_FLOOR = 1.0e-12


def safe_log10(x: np.ndarray, floor: float = LOG_FLOOR) -> np.ndarray:
    return np.log10(np.clip(x, floor, None))

train_idx = np.load(args.data_dir / "splits" / "train_idx.npy")

with np.load(TRAIN_NPZ) as data:
    samples = data["samples"][train_idx]

x_train = np.column_stack(
    [
        samples[:, 0],
        samples[:, 1],
        safe_log10(samples[:, 2]),
        safe_log10(samples[:, 3]),
    ]
)

if x_train.shape[0] > MAX_HULL_POINTS:
    rng = np.random.default_rng(RANDOM_SEED)
    indices = rng.choice(
        x_train.shape[0],
        size=MAX_HULL_POINTS,
        replace=False,
    )
    x_hull = x_train[indices]
else:
    x_hull = x_train

mean = np.mean(x_hull, axis=0)
std = np.std(x_hull, axis=0)
std = np.where(std > 0.0, std, 1.0)

x_hull_std = (x_hull - mean) / std

hull = ConvexHull(x_hull_std)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

np.savez(
    OUTPUT_PATH,
    equations=hull.equations,
    mean=mean,
    std=std,
    feature_names=np.asarray(["m1", "m2", "log10_l1", "log10_l2"]),
    log_floor=np.asarray(LOG_FLOOR),
    max_hull_points=np.asarray(MAX_HULL_POINTS),
    random_seed=np.asarray(RANDOM_SEED),
)

print("saved:", OUTPUT_PATH)
print("equations shape:", hull.equations.shape)
