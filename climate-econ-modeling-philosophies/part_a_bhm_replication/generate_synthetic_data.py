"""
generate_synthetic_data.py

Creates a synthetic dataset that mirrors the structure of Burke, Hsiang & Miguel
(2015) so the rest of the pipeline can be developed and tested without the real
data file. The real data is at https://purl.stanford.edu/wb587wt4560 -- download
it and place GrowthClimateDataset.csv in the data/ folder for the real run.

The synthetic data has:
- Same column names as BHM
- Roughly the same shape (~165 countries, 1960-2010)
- A built-in nonlinear temperature effect, plus noise
- A few "influential observations" with extreme growth shocks paired with
  temperature anomalies -- so the DFBETA analysis has something to find

This lets you develop the pipeline end-to-end. Replace with the real CSV when ready.
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
N_COUNTRIES = 165
YEARS = np.arange(1960, 2011)
OUT = Path(__file__).resolve().parent.parent / "data" / "synthetic_bhm.csv"


def generate():
    rows = []
    # Give each country a mean temperature and base growth rate
    country_mean_temps = RNG.uniform(-2, 28, size=N_COUNTRIES)
    country_base_growth = RNG.normal(0.02, 0.015, size=N_COUNTRIES)

    for i in range(N_COUNTRIES):
        cmean = country_mean_temps[i]
        base = country_base_growth[i]
        for year in YEARS:
            # Annual temperature fluctuates around country mean
            temp = cmean + RNG.normal(0, 0.6)
            precip = RNG.normal(1.5, 0.5)

            # True data-generating process: inverted-U in temperature
            # Optimum at ~13C, similar to BHM's headline result
            temp_effect = 0.013 * temp - 0.0005 * temp**2
            precip_effect = 0.014 * precip - 0.005 * precip**2
            noise = RNG.normal(0, 0.04)

            growth = base + temp_effect + precip_effect + noise

            rows.append({
                "iso": f"C{i:03d}",
                "year": year,
                "growthWDI": growth,
                "UDel_temp_popweight": temp,
                "UDel_precip_popweight": precip,
            })

    df = pd.DataFrame(rows)

    # Inject a few "influential observations" to mimic the events Curtin & Burgess
    # identify in real BHM (Rwandan genocide 1994, Soviet collapse 1992, etc.).
    # For these to be genuinely influential on the temp^2 coefficient in a
    # quadratic fixed-effects regression, they need to be in countries at
    # temperature extremes (cold or hot) -- because those countries get the
    # most weight in identifying the curvature of the global quadratic.
    #
    # We place the shocks in the 6 hottest and 6 coldest countries.
    hottest = np.argsort(country_mean_temps)[-6:]
    coldest = np.argsort(country_mean_temps)[:6]
    shock_specs = [
        (hottest[0], 1994, -0.55, +2.5),  # hot country, hot-year crash
        (hottest[1], 1998, -0.35, +2.2),
        (hottest[2], 2004, +0.45, -1.8),  # hot country, cold-year boom
        (coldest[0], 1992, -0.50, -2.5),  # cold country, cold-year crash
        (coldest[1], 1992, -0.55, -2.2),
        (coldest[2], 1968, +0.55, +2.0),  # cold country, hot-year boom
    ]
    for ci, year, growth, temp_anom in shock_specs:
        iso = f"C{ci:03d}"
        mask = (df["iso"] == iso) & (df["year"] == year)
        cmean = country_mean_temps[ci]
        df.loc[mask, "growthWDI"] = growth
        df.loc[mask, "UDel_temp_popweight"] = cmean + temp_anom

    df.to_csv(OUT, index=False)
    print(f"Wrote synthetic dataset: {OUT}")
    print(f"Shape: {df.shape}")
    print(f"Countries: {df['iso'].nunique()}")
    print(f"Years: {df['year'].min()}-{df['year'].max()}")
    print(df.head())


if __name__ == "__main__":
    generate()
