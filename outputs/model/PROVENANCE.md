# Provenance of the published Genova model

## Release

- Genova **v0.1.0**, commit `5ea3d4ff06968a9ab881c988b06dc2cd13ff413d`
  (https://github.com/Xiaofei-D/Genova)

All model-dependent results in the paper were produced with this release.

## Model bundle

The files in this directory are identical to the reference surrogate distributed with Genova v0.1.0
(`src/genova/models/reference_surrogates/`):

- `N21_flow.pt`: the trained flow weights;
- `N21_flow_config.json`: the architecture, condition scaling, wavelength grid, flux preprocessing and
  physical units;
- `N21_convex_hull.npz`: the convex hull of the training binaries, which defines the model's domain.

## Training provenance

- The flow was trained with `scripts/04_train_flow.py` using `paper_config.py`.
- Training inputs: `parameter.h5`, `bns_spec_w20_rk24.h5` and the archived train/validation/test splits
  (`splits/`), all from the paper Zenodo record (doi:10.5281/zenodo.24320348).
- The convex hull was produced with `scripts/05_export_convex_hull.py`.
- The training spectra come from redback's `nicholl_bns_rk24` model, redback commit
  `678587111237093ee52759127425ca7a4c1f0bc6`.
- The architecture and training settings are documented in the paper, in `N21_flow_config.json` and in
  the scripts. The full software environment is recorded in `environment.yml`.

## Reproducibility

Retraining on different hardware or software environments is not expected to reproduce the trained
weights bitwise.
