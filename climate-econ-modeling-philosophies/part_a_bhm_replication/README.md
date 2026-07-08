# Part A: BHM Replication and Sensitivity

Replicates Burke, Hsiang & Miguel (2015) and runs the DFBETA influential-observation
sensitivity analysis from Curtin & Burgess (2026).

## Files

- `generate_synthetic_data.py` — Creates a synthetic dataset mirroring BHM's structure.
  Run this first if you don't have the real BHM data. Generates `data/synthetic_bhm.csv`.
- `01_replicate_bhm.py` — Fits BHM's headline fixed-effects regression. Uses the real
  data at `data/GrowthClimateDataset.csv` if present, otherwise falls back to synthetic.
- `02_dfbeta_sensitivity.py` — Computes DFBETA for the temp² coefficient using the
  hat-matrix shortcut, then re-fits the regression after dropping the top-N most
  influential observations.
- `03_visualize.py` — Produces the three headline figures.

## Run

```bash
python generate_synthetic_data.py
python 01_replicate_bhm.py
python 02_dfbeta_sensitivity.py
python 03_visualize.py
```

## Note on the synthetic data

The synthetic dataset is calibrated to roughly reproduce BHM's headline result
(temperature optimum near 13°C) with a few injected "influential observations"
mimicking the role of Rwanda 1994, Soviet collapse 1992, etc. in the real data.
The sensitivity is smaller than in real BHM (~8% attenuation vs. ~25%) because
the synthetic data lacks the full heterogeneity of country-specific time trends.

For the real result, download from https://purl.stanford.edu/wb587wt4560.
