# Analysis scripts

Run all commands from the repository root. Each step can be run as a plain Python command.

| Step | Script | Output | Notes |
|---|---|---|---|
| 01 | `01_make_pairs.py` | `pairs_1000000_seed42.npz` | binary (m1, m2, Λ1, Λ2) samples |
| 02 | `02_make_parameters.py` | `parameter.h5` | nuisance parameters and times |
| 03 | `03_generate_spectra.py` | `bns_spec_w20_rk24.h5` | N21 spectra, multiprocessing |
| 04 | `04_train_flow.py` | `N21_flow.pt`, `N21_flow_config.json` | GPU recommended |
| 05 | `05_export_convex_hull.py` | `N21_convex_hull.npz` | training-domain hull |
| 06 | `06_testset_chunk.py` | `outputs/scratch/testset/chunk_*.h5` | 400 independent chunks |
| 07 | `07_testset_combine.py` | `outputs/full_results/testset_full.h5` | merges the chunks |
| 08 | `08_testset_summary.py` | `outputs/paper_products/fig06_testset_summary.h5` | Fig. 6 quantiles |
| 09 | `09_gw170817_posterior.py` | `outputs/paper_products/GW170817_*` | source frame, convex-hull filter |

## Commands

The inputs are read from `data/external/` (see `README.md`). Steps 01–03 regenerate the Zenodo
training data. Write a retrained model to a new directory, here `outputs/model_retrained` as an example. The following commands are examples. 

```bash
python scripts/01_make_pairs.py         --output-dir your/output_dir
python scripts/02_make_parameters.py    --data-dir data/external --output-dir your/output_dir
python scripts/03_generate_spectra.py   --data-dir data/external --output-dir your/output_dir
python scripts/04_train_flow.py         --data-dir data/external --output-dir outputs/model_retrained
python scripts/05_export_convex_hull.py --data-dir data/external --output-dir outputs/model_retrained
seq 0 399 | xargs -P 8 -I{} python scripts/06_testset_chunk.py {} --data-dir data/external --model-dir your/model_dir
python scripts/07_testset_combine.py    --data-dir data/external
python scripts/08_testset_summary.py
python scripts/09_gw170817_posterior.py --data-dir data/external --model-dir your/model_dir
```

## Computational requirements

Some steps can be computationally demanding:

- **03** generates the N21 spectra using multiprocessing. The number of workers can be controlled with `--workers`.
- **04** trains the normalising flow and is intended to be run with a CUDA-capable GPU. CPU execution is possible but slower.
- **06** evaluates the test set in independent chunks and is designed to be run in parallel. Running many chunks simultaneously will increase the CPU and memory usage.
