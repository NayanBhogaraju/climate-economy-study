"""
03_visualize.py

Produce the headline plots for the BHM replication + sensitivity analysis:

1. The fitted BHM temperature-growth curve, overlaid with the curve after
   dropping influential observations. This is the project's "money plot."
2. The DFBETA ranking: a horizontal bar chart of the top-10 most influential
   observations.
3. The leverage plot: country-year observations in temperature-residual space,
   with the influential ones highlighted.

All figures save as PNG and PDF (PDF for LaTeX embedding).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import pickle

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 110,
})


def load():
    with open(FIG_DIR / "bhm_baseline_results.pkl", "rb") as f:
        baseline = pickle.load(f)
    dfbeta = pd.read_csv(DATA_DIR / "dfbeta_results.csv")
    sens = pd.read_csv(DATA_DIR / "sensitivity_results.csv")
    top10 = pd.read_csv(DATA_DIR / "top10_influential.csv")
    return baseline, dfbeta, sens, top10


def plot_response_curves(baseline, sens, savepath):
    """Plot the fitted temperature-growth curve under baseline vs. dropping
    top-N influential observations. The center of attention is how the curve
    changes shape as you peel off the most influential points."""
    temps = np.linspace(-5, 32, 200)

    fig, ax = plt.subplots(figsize=(7, 4.3))

    # Color from dark to light as we drop more observations
    colors = ["#1f1f1f", "#3a6db5", "#4c8fb5", "#8fb5b5", "#c0c0c0"]
    for (i, row), color in zip(sens.iterrows(), colors):
        b1 = row["beta_temp"]
        b2 = row["beta_temp_sq"]
        # Plot relative to optimum so all curves are comparable
        y = b1 * temps + b2 * temps**2
        y = y - y.max()  # normalize peak to zero
        label = "Baseline (full sample)" if row["n_dropped"] == 0 else f"Drop top {int(row['n_dropped'])}"
        ax.plot(temps, y, color=color, label=label, lw=2 if row["n_dropped"] == 0 else 1.5,
                alpha=1.0 if row["n_dropped"] == 0 else 0.8)

    ax.set_xlabel("Annual mean temperature (°C)")
    ax.set_ylabel("Effect on GDP per capita growth\n(relative to optimum)")
    ax.set_title("How the BHM temperature–growth curve changes\nwhen influential observations are removed",
                 loc="left", fontsize=12)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    ax.axhline(0, color="gray", lw=0.5, alpha=0.5)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(savepath.with_suffix(".png"), dpi=160, bbox_inches="tight")
    fig.savefig(savepath.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {savepath}")


def plot_dfbeta_ranking(top10, savepath):
    """Horizontal bar chart of the top-10 |DFBETA| observations."""
    df = top10.copy().sort_values("dfbeta_norm")
    labels = [f"{row['iso']} {int(row['year'])}" for _, row in df.iterrows()]
    values = df["dfbeta_norm"].values

    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = ["#c0392b" if v < 0 else "#2980b9" for v in values]
    ax.barh(labels, values, color=colors, edgecolor="black", lw=0.5)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("DFBETA (standardized) for temp² coefficient")
    ax.set_title("Top 10 most influential observations\nfor BHM's quadratic temperature effect",
                 loc="left", fontsize=12)
    ax.grid(True, alpha=0.2, axis="x")
    fig.tight_layout()
    fig.savefig(savepath.with_suffix(".png"), dpi=160, bbox_inches="tight")
    fig.savefig(savepath.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {savepath}")


def plot_leverage(dfbeta, savepath, top_n=10):
    """Scatter of growth vs temperature, highlighting the most influential
    observations. This is the kind of figure that makes the result visceral."""
    fig, ax = plt.subplots(figsize=(7, 4.5))

    # Background: all observations
    ax.scatter(
        dfbeta["UDel_temp_popweight"], dfbeta["growthWDI"],
        s=4, alpha=0.15, color="gray", edgecolor="none", label="All obs",
    )

    # Highlight the top-N
    df_ranked = dfbeta.dropna(subset=["abs_dfbeta_norm"]).sort_values("abs_dfbeta_norm", ascending=False)
    top = df_ranked.head(top_n)
    ax.scatter(
        top["UDel_temp_popweight"], top["growthWDI"],
        s=60, color="#c0392b", edgecolor="black", lw=0.5, zorder=5,
        label=f"Top {top_n} most influential",
    )
    # Label each highlighted point
    for _, row in top.iterrows():
        ax.annotate(
            f"{row['iso']} {int(row['year'])}",
            (row["UDel_temp_popweight"], row["growthWDI"]),
            xytext=(5, 5), textcoords="offset points",
            fontsize=8, alpha=0.9,
        )

    ax.axhline(0, color="black", lw=0.5, alpha=0.5)
    ax.set_xlabel("Annual mean temperature (°C)")
    ax.set_ylabel("GDP per capita growth")
    ax.set_title("Which observations drive BHM's quadratic estimate?\nInfluential points often coincide with growth shocks",
                 loc="left", fontsize=12)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(savepath.with_suffix(".png"), dpi=160, bbox_inches="tight")
    fig.savefig(savepath.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {savepath}")


def main():
    baseline, dfbeta, sens, top10 = load()

    print("\n--- Sensitivity table ---")
    print(sens.to_string(index=False))

    plot_response_curves(baseline, sens, FIG_DIR / "fig1_response_curves")
    plot_dfbeta_ranking(top10, FIG_DIR / "fig2_dfbeta_ranking")
    plot_leverage(dfbeta, FIG_DIR / "fig3_leverage_scatter")

    print("\nAll figures saved to:", FIG_DIR)


if __name__ == "__main__":
    main()
