"""
01_replicate_bhm.py

Replicates the headline regression from Burke, Hsiang & Miguel (2015):

  growth_it = alpha + beta_0 * T_it + beta_1 * T_it^2
                    + beta_2 * P_it + beta_3 * P_it^2
                    + mu_i  (country FE)
                    + nu_t  (year FE)
                    + theta_i1 * t + theta_i2 * t^2  (country-specific quadratic trend)
                    + epsilon_it

This is BHM's Equation (10) in Curtin & Burgess (2026). The dependent variable is
real GDP per capita growth. The temperature variables are population-weighted
annual averages.

By default, this script looks for the real BHM data at data/GrowthClimateDataset.csv.
If not found, it falls back to the synthetic dataset for testing the pipeline.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from pathlib import Path
import pickle

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
REAL_DATA = DATA_DIR / "GrowthClimateDataset.csv"
SYNTHETIC_DATA = DATA_DIR / "synthetic_bhm.csv"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "figures"
RESULTS_DIR.mkdir(exist_ok=True)


def load_data():
    """Load real BHM data if available, else fall back to synthetic."""
    if REAL_DATA.exists():
        print(f"Loading real BHM data from {REAL_DATA}")
        df = pd.read_csv(REAL_DATA)
        source = "real"
    else:
        print(f"Real data not found; using synthetic at {SYNTHETIC_DATA}")
        print("To use real data: download from https://purl.stanford.edu/wb587wt4560")
        df = pd.read_csv(SYNTHETIC_DATA)
        source = "synthetic"

    # Keep only the variables we need
    cols = ["iso", "year", "growthWDI", "UDel_temp_popweight", "UDel_precip_popweight"]
    df = df[cols].dropna()
    return df, source


def build_design_matrix(df):
    """
    Build the X matrix (regressors + fixed effects + trends) and y vector.

    We do this manually rather than using a panel package because it keeps the
    DFBETA calculation in the next script transparent. The cost is some matrix
    bookkeeping; the benefit is full control and no black boxes.
    """
    df = df.sort_values(["iso", "year"]).reset_index(drop=True)

    # Core regressors: temp, temp^2, precip, precip^2
    df["temp"] = df["UDel_temp_popweight"]
    df["temp_sq"] = df["temp"] ** 2
    df["precip"] = df["UDel_precip_popweight"]
    df["precip_sq"] = df["precip"] ** 2

    # Country and year dummies (drop one of each to avoid collinearity with intercept)
    country_dummies = pd.get_dummies(df["iso"], prefix="cy", drop_first=True, dtype=float)
    year_dummies = pd.get_dummies(df["year"], prefix="yr", drop_first=True, dtype=float)

    # Country-specific linear and quadratic time trends
    df["t"] = df["year"] - df["year"].min()
    df["t_sq"] = df["t"] ** 2
    trend_lin = pd.get_dummies(df["iso"], prefix="trL", dtype=float).mul(df["t"], axis=0)
    trend_qua = pd.get_dummies(df["iso"], prefix="trQ", dtype=float).mul(df["t_sq"], axis=0)

    X = pd.concat([
        df[["temp", "temp_sq", "precip", "precip_sq"]],
        country_dummies,
        year_dummies,
        trend_lin,
        trend_qua,
    ], axis=1)
    X = sm.add_constant(X)
    y = df["growthWDI"]

    return X, y, df


def fit(X, y, cluster_on):
    """Fit OLS with cluster-robust standard errors clustered at country level."""
    model = sm.OLS(y, X)
    # Cluster-robust SEs at country level, the standard for this kind of panel
    results = model.fit(cov_type="cluster", cov_kwds={"groups": cluster_on})
    return results


def main():
    df, source = load_data()
    print(f"\nDataset: {source}")
    print(f"Observations: {len(df)}")
    print(f"Countries: {df['iso'].nunique()}")
    print(f"Year range: {df['year'].min()}-{df['year'].max()}\n")

    X, y, df_full = build_design_matrix(df)
    cluster_on = df_full["iso"]

    print("Fitting BHM headline regression...")
    results = fit(X, y, cluster_on)

    # Extract just the coefficients on the climate variables
    climate_vars = ["temp", "temp_sq", "precip", "precip_sq"]
    print("\n--- Climate coefficients ---")
    for v in climate_vars:
        coef = results.params[v]
        se = results.bse[v]
        t = coef / se
        print(f"  {v:10s}  coef={coef: .6f}  se={se:.6f}  t={t: .3f}")

    print(f"\nR-squared: {results.rsquared:.3f}")
    print(f"N: {int(results.nobs)}")

    # Compute the implied temperature optimum: -b1 / (2*b2)
    b1 = results.params["temp"]
    b2 = results.params["temp_sq"]
    optimum = -b1 / (2 * b2)
    print(f"\nImplied temperature optimum: {optimum:.2f} C")
    print("(BHM's headline result is approximately 13 C)")

    # Save results so the next script can use them
    out = {
        "params": results.params,
        "bse": results.bse,
        "rsquared": results.rsquared,
        "nobs": results.nobs,
        "source": source,
    }
    out_path = RESULTS_DIR / "bhm_baseline_results.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(out, f)
    print(f"\nSaved baseline results to {out_path}")


if __name__ == "__main__":
    main()
