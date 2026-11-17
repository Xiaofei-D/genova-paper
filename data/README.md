# Data

This directory contains the photometric data used for the AT2017gfo analysis.

## AT2017gfo

`AT2017gfo/` contains:

- `at2017gfo_vista_photometry.csv`: the newly reduced VISTA/VIRCAM Y, J and Ks photometry (Table 2).
  - Columns: `date`, `band`, `time`, `magnitude`, `magnitude_error`.
  - Bands: `vista_y`, `vista_j`, `vista_ks`.
  - Notes: Magnitudes are in the AB system and corrected for Galactic extinction using E(B−V) = 0.105.

- `at2017gfo_photometry.csv`: the photometry shown in Fig. 9, combining the VISTA data above with published optical observations in r-, i-, and z-band (Tanvir et al., 2017). 
  - Columns: `time`, `magnitude`, `magnitude_error`, `band`
  - Bands: `ps1::r`, `ps1::i`, `ps1::z`, `vista_y`, `vista_j`, `vista_ks` 
  - Notes: Only observations within 0.4 ≤ t ≤ 10 days are used in the comparison.

For both files, `time` (days) is measured in observer-frame relative to the GW170817 trigger.