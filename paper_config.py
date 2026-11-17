"""Shared constants for the Genova paper scripts."""

# Planck18, 10 pc.
REDSHIFT = 2.25689466421e-9

# Uniform nuisance priors for the training set.
# MTOV is additionally capped per binary in 02_make_parameters.py.
NUISANCE_PRIOR = {
    "kappa_red": (1.0, 30.0),
    "kappa_blue": (0.01, 1.0),
    "mtov": (2.0, 2.5),
    "epsilon": (0.1, 0.5),
    "alpha": (0.1, 1.0),
    "cos_theta_open": (0.5, 0.866),
    "cos_theta_cocoon": (0.866, 1.0),
    "temperature_floor_1": (1000.0, 4000.0),
    "temperature_floor_2": (1000.0, 4000.0),
    "temperature_floor_3": (1000.0, 4000.0),
}

# Flux preprocessing
FLUX_FLOOR = 1e-8
ASINH_SCALE = 1e-7

# Gaussian training noise level in min-max scaled asinh space (training only).
SIGMA_Y = 1e-3

# Bands used for testset evaluation and light curve figures.
BANDS = (
    "sdssu",
    "ps1::g",
    "ps1::r",
    "ps1::i",
    "ps1::z",
    "2massj",
    "2massh",
    "2massks",
)