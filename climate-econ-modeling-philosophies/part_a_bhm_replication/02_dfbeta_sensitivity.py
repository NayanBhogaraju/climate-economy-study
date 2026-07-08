"""
02_dfbeta_sensitivity.py

Compute DFBETA for each observation, focused on the temperature^2 coefficient.

DFBETA_i measures how much a coefficient estimate changes when observation i is
dropped. Curtin & Burgess (2026) use this to show that 6-10 observations
(corresponding to events like the Rwandan genocide, the collapse of the Soviet
Union, etc.) account for ~25% of BHM's headline temperature^2 effect.

The formal definition (Cook 1977, Belsley/Kuh/Welsch 1980):

    DFBETA_i = (beta_full - beta_minus_i) / se(beta_minus_i)

Computing this naively means re-fitting the regression N times. For BHM that's
~6,500 fits, each with ~700+ regressors after fixed effects. That's slow but
tractable. We do it that way here for clarity. A faster route uses the
leave-one-out matrix identity (the "hat matrix" approach), which we leave as a
TODO comment for a future optimization pass.

Output: a CSV with one row per observation, containing the original data,
the DFBETA for temp^2, and a normalized version for ranking.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from pathlib import Path
import pickle
import sys

sys.path.append(str(Path(__file__).resolve().parent))
from importlib import import_module
rep = import_module("01_replicate_bhm")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "figures"
RESULTS_DIR.mkdir(exist_ok=True)


def compute_dfbeta_temp_sq(X, y, cluster_on, df_full, target_coef="temp_sq"):
    """
    Compute DFBETA for the target coefficient using the hat-matrix shortcut.

    The leave-one-out coefficient change can be derived analytically from a
    single full-sample fit, avoiding N refits. For OLS:

        beta_(i) - beta = -(X'X)^-1 x_i e_i / (1 - h_i)

    where h_i is the leverage (i-th diagonal of the hat matrix) and e_i is the
    i-th residual.

    We use this shortcut because N refits with ~700 regressors is genuinely slow.

    Returns a Series of DFBETAs (raw change), and a Series of normalized DFBETAs
    (change divided by leave-one-out SE).
    """
    # Full sample fit
    model = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": cluster_on})
    beta_full = model.params

    # We need X'X inverse for the shortcut. statsmodels exposes this as
    # normalized_cov_params (after scaling).
    XtX_inv = np.linalg.inv(X.T @ X)

    # Get the column index of our target coefficient
    target_idx = list(X.columns).index(target_coef)

    # Residuals and leverages
    resid = model.resid.values
    # Hat matrix diagonal: h_i = x_i (X'X)^-1 x_i'
    # Computing the full N x N hat matrix would be huge. Just get the diagonal.
    X_np = X.values
    # Diagonal of X (X'X)^-1 X' = sum over j,k of X_ij * (XtX_inv)_jk * X_ik
    # = einsum('ij,jk,ik->i', X, XtX_inv, X)
    h_diag = np.einsum("ij,jk,ik->i", X_np, XtX_inv, X_np)

    # x_i (X'X)^-1 e_target for each i, where e_target is the unit vector
    # for the target coefficient. This is just the target_idx-th column of
    # X (X'X)^-1, evaluated at row i.
    # X @ XtX_inv has shape (N, K). The column for target is what we want.
    leave_one_out_factor = (X_np @ XtX_inv)[:, target_idx]

    # Change in beta_target when observation i is dropped:
    # Guard against leverage-1 observations (perfectly fit by fixed effects).
    # These have h_diag ~= 1, making 1 - h_diag ~= 0 and the formula blow up.
    # Such observations are "essentially their own data point" -- dropping them
    # is not a meaningful sensitivity check, so we mark them as NaN.
    safe_mask = (1 - h_diag) > 1e-6
    dfbeta_raw = np.full_like(resid, np.nan)
    dfbeta_raw[safe_mask] = (
        -leave_one_out_factor[safe_mask] * resid[safe_mask] / (1 - h_diag[safe_mask])
    )

    # Normalize by the SE of the target coefficient
    se_target = model.bse[target_coef]
    dfbeta_norm = dfbeta_raw / se_target

    n_dropped = (~safe_mask).sum()
    if n_dropped > 0:
        print(f"  Warning: {n_dropped} observation(s) have leverage ~ 1 "
              f"(perfectly identified by FE). Setting DFBETA to NaN for these.")

    return pd.Series(dfbeta_raw, index=X.index), pd.Series(dfbeta_norm, index=X.index), beta_full


def main():
    df, source = rep.load_data()
    print(f"Dataset: {source}, N={len(df)}\n")

    X, y, df_full = rep.build_design_matrix(df)
    cluster_on = df_full["iso"]

    print("Computing DFBETA for temp_sq coefficient (hat-matrix shortcut)...")
    dfbeta_raw, dfbeta_norm, beta_full = compute_dfbeta_temp_sq(
        X, y, cluster_on, df_full, target_coef="temp_sq"
    )

    # Attach to the full data for easy ranking
    df_full = df_full.copy()
    df_full["dfbeta_raw"] = dfbeta_raw.values
    df_full["dfbeta_norm"] = dfbeta_norm.values
    df_full["abs_dfbeta_norm"] = df_full["dfbeta_norm"].abs()

    print(f"\nFull-sample temp_sq coefficient: {beta_full['temp_sq']: .6f}")
    print(f"Full-sample temp coefficient:    {beta_full['temp']: .6f}")

    # Rank by |DFBETA|
    top = df_full.sort_values("abs_dfbeta_norm", ascending=False).head(10)
    print("\n--- Top 10 most influential observations (temp_sq coefficient) ---")
    print(top[["iso", "year", "growthWDI", "UDel_temp_popweight",
               "dfbeta_norm"]].to_string(index=False))

    # Save full DFBETA results
    out_path = DATA_DIR / "dfbeta_results.csv"
    df_full.to_csv(out_path, index=False)
    print(f"\nSaved DFBETA results to {out_path}")

    # Sensitivity exercise: drop top-N influential observations, re-fit
    print("\n--- Sensitivity: dropping top-N influential observations ---")
    print(f"{'N dropped':>10} {'beta_temp':>12} {'beta_temp_sq':>14} {'optimum (C)':>12}")
    print(f"{0:>10d} {beta_full['temp']:>12.6f} {beta_full['temp_sq']:>14.6f} "
          f"{-beta_full['temp']/(2*beta_full['temp_sq']):>12.2f}")

    sensitivity_records = []
    for n_drop in [1, 3, 6, 10]:
        drop_idx = df_full.sort_values("abs_dfbeta_norm", ascending=False).head(n_drop).index
        keep_mask = ~df_full.index.isin(drop_idx)

        X_drop = X.loc[keep_mask]
        y_drop = y.loc[keep_mask]
        cluster_drop = cluster_on.loc[keep_mask]

        m = sm.OLS(y_drop, X_drop).fit(
            cov_type="cluster", cov_kwds={"groups": cluster_drop}
        )
        b_t = m.params["temp"]
        b_t2 = m.params["temp_sq"]
        opt = -b_t / (2 * b_t2) if b_t2 != 0 else float("nan")
        print(f"{n_drop:>10d} {b_t:>12.6f} {b_t2:>14.6f} {opt:>12.2f}")
        sensitivity_records.append({
            "n_dropped": n_drop,
            "beta_temp": b_t,
            "beta_temp_sq": b_t2,
            "optimum_C": opt,
        })

    sens_df = pd.DataFrame([{
        "n_dropped": 0,
        "beta_temp": beta_full["temp"],
        "beta_temp_sq": beta_full["temp_sq"],
        "optimum_C": -beta_full["temp"] / (2 * beta_full["temp_sq"]),
    }] + sensitivity_records)
    sens_df.to_csv(DATA_DIR / "sensitivity_results.csv", index=False)
    print(f"\nSaved sensitivity table to {DATA_DIR / 'sensitivity_results.csv'}")

    # Save the top-10 table separately for the writeup
    top.to_csv(DATA_DIR / "top10_influential.csv", index=False)


if __name__ == "__main__":
    main()
