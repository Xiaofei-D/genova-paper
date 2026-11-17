# Genova paper: analysis and figure reproduction

This repository contains the reproduction code for

> Dong et al. (2026), *Probabilistic kilonova prediction from gravitational wave inferred binary neutron star parameters*, [arXiv:2608.20262](https://arxiv.org/abs/2608.20262)

The paper presents [Genova](https://github.com/Xiaofei-D/Genova), a conditional normalising-flow surrogate for probabilistic kilonova spectra and light curves from binary neutron star parameters.

This repository contains the scripts used to generate the paper training data, train and evaluate the published surrogate, and reproduce the paper figures.

- **Paper reproduction and data:** DOI `10.5281/zenodo.24320348`
- **Genova v0.1.0:** DOI `10.5281/zenodo.23811087`

## Repository structure

```
environment.yml       Environment used for the paper
paper_config.py       shared priors, preprocessing settings and bands
CITATION.cff          citation metadata
LICENSE               licence of the code (MIT)

scripts/              analysis pipeline
figures/              scripts used to make the paper figures

data/
  AT2017gfo/          photometry used
  README.md           description of the included photometry

outputs/
  model/              published Genova surrogate
  paper_products/     outputs used for figure generation
  figures/            reproduced paper figures
```

See `scripts/README.md` for the analysis pipeline and command-line usage.

## Environment

```
conda env create -f environment.yml
conda activate genova-paper
```

The environment records the package versions used for the paper, including Genova v0.1.0 and the Redback version providing the `nicholl_bns_rk24` model.

## Data and external inputs

Downloaded files should be placed under `data/external/` by default. If you are puting them in another directory, you may need to change the `--data-dir` settings in corresponding scripts that call those datasets.

| Data / product                | Expected location                        | Source                                                       | Main use                           |
| ----------------------------- | ---------------------------------------- | ------------------------------------------------------------ | ---------------------------------- |
| AT2017gfo photometry          | `data/AT2017gfo/`                        | repository                                                   | Fig. 9, Table 2                    |
| Binary training sample        | `data/external/pairs_1000000_seed42.npz` | Zenodo                                                       | parameter generation, domain plots |
| Training parameters           | `data/external/parameter.h5`             | Zenodo                                                       | spectra, training, test set        |
| Training spectra              | `data/external/bns_spec_w20_rk24.h5`     | Zenodo                                                       | training, Fig. 3                   |
| Train/validation/test splits  | `data/external/splits/`                  | Zenodo (`splits.zip`)                                        | training and evaluation            |
| Full test-set evaluation      | `outputs/full_results/testset_full.h5`   | Zenodo                                                       | Fig. 6 summary (step 08)           |
| GW170817 posterior            | `data/external/GW170817_GWTC-1.hdf5`     | [GWTC-1](https://dcc.ligo.org/public/0157/P1800370/005/GW170817_GWTC-1.hdf5) | Figs. 8–9                          |
| Kasen et al. (2017) models    | `data/external/kasen/` (3 files listed in `figures/fig07_k17_comparison.py`) | [Kasen model grid](https://github.com/dnkasen/Kasen_Kilonova_Models_2017/tree/master/systematic_kilonova_model_grid) | Fig. 7                             |
| VISTA Y/J/Ks system responses | `data/external/filters/vista_{y,j,ks}.dat` | SVO: [Y](https://svo2.cab.inta-csic.es/theory/fps/getdata.php?format=ascii&id=Paranal/VISTA.Y), [J](https://svo2.cab.inta-csic.es/theory/fps/getdata.php?format=ascii&id=Paranal/VISTA.J), [Ks](https://svo2.cab.inta-csic.es/theory/fps/getdata.php?format=ascii&id=Paranal/VISTA.Ks) | Fig. 9                             |
| Published Genova surrogate    | `outputs/model/`                         | repository                                                   | Figs. 4–9                          |
| Compact figure products       | `outputs/paper_products/`                | repository                                                   | direct figure reproduction         |

## Reproducing the figures

With the published surrogate and required external inputs in place:

```
python scripts/09_gw170817_posterior.py   --data-dir data/external

python figures/fig03_training_spectra.py  --data-dir data/external
python figures/fig04_example_lightcurve.py
python figures/fig05_case_comparison.py
python figures/fig06_testset_residuals.py
python figures/fig07_k17_comparison.py    --data-dir data/external
python figures/fig08_gw170817_domain.py   --data-dir data/external
python figures/fig09_at2017gfo.py         --data-dir data/external
```

Figures are written to:

```
outputs/figures/
```

Fig. 6 can be reproduced from the included summary output (fig06_testset_summary.h5). Fig. 9 can be replotted from its included prediction results using:

```
python figures/fig09_at2017gfo.py --plot-only
```

## Full analysis pipeline

The full training and evaluation pipeline can also be rerun from the archived Zenodo data:

```
01  generate binary sample
02  generate physical and nuisance parameters
03  generate training spectra
04  train the Genova flow
05  export the training-domain convex hull
06  evaluate test-set chunks
07  combine test-set outputs
08  summarise the full test set
09  prepare the GW170817 posterior
```

See `scripts/README.md` for the commands, inputs and outputs of each step.

