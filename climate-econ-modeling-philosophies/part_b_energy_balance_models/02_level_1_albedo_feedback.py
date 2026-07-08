"""
02_level_1_albedo_feedback.py

Level 1: Energy balance with ice-albedo feedback.

The extension from Level 0 is one idea: albedo depends on temperature.
- Cold Earth (frozen) → ice covers more of the surface → high albedo → reflects
  more sunlight → stays cold.
- Warm Earth → less ice → lower albedo → absorbs more sunlight → stays warm.

This nonlinear feedback creates a phenomenon that does not exist in Level 0:
MULTIPLE STABLE EQUILIBRIA. For some values of solar input, there are TWO stable
states: a warm Earth and a Snowball Earth, both consistent with the same physics.
Which one you're in depends on history.

Energy balance with temperature-dependent albedo:

    (1 - alpha(T)) * S / 4  =  epsilon * sigma * T^4

We model albedo as a smooth function of temperature:
    alpha(T) = alpha_ice + (alpha_warm - alpha_ice) * sigmoid((T - T_crit)/width)

This is a sigmoid that transitions from high albedo (ice) at low T to low albedo
(ocean/land) at high T, with a sharp transition around T_crit.

The script does two things:
1. Plots the "balance functions" -- incoming vs outgoing radiation as a function
   of T -- and shows that for a range of S values, they intersect in THREE points
   (two stable, one unstable). This is the bistability.
2. Sweeps S from low to high and back, integrating to equilibrium each step.
   This generates the classic hysteresis curve: the system "jumps" between
   states at different S values depending on direction.

Why this is the intellectually interesting model: NO REDUCED-FORM REGRESSION
on historical T-and-S data could recover the bistability. The Snowball Earth
state is empirically inscrutable in the same sense Curtin & Burgess describe --
you cannot see it in any observational record post-Cryogenian. But the
structural model predicts it from physics.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import brentq

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

# Physical constants
SIGMA = 5.670374419e-8
S_NOMINAL = 1361.0
K_TO_C = 273.15

# Albedo function parameters
# Note: these are TEACHING parameters, chosen so that today's solar constant
# (1361 W/m^2) sits inside the bistable region. Real Earth's bistable region
# was crossed long ago and we are now uniquely on the warm branch. We widen
# the bistable region here so the bifurcation diagram visibly contains
# today's S, which makes the conceptual point clearer.
ALPHA_ICE = 0.65      # high reflectivity when frozen
ALPHA_WARM = 0.20     # low reflectivity when unfrozen
T_CRIT = 273.0        # K, ~0 C. Transition temperature.
WIDTH = 4.0           # K, how sharp the transition is. Sharper -> wider bistable region.

# Emissivity (the greenhouse parameter). Fix at Earth's value.
EPSILON = 0.62


def albedo(T):
    """Smooth temperature-dependent albedo. Hot Earth = low albedo, cold = high."""
    s = 1.0 / (1.0 + np.exp(-(T - T_CRIT) / WIDTH))
    return ALPHA_ICE + (ALPHA_WARM - ALPHA_ICE) * s


def absorbed_radiation(T, S):
    """Energy absorbed by Earth: (1 - alpha(T)) * S / 4."""
    return (1 - albedo(T)) * S / 4


def emitted_radiation(T):
    """Energy emitted by Earth: epsilon * sigma * T^4."""
    return EPSILON * SIGMA * T**4


def imbalance(T, S):
    """Net imbalance (absorbed - emitted). Equals 0 at equilibrium."""
    return absorbed_radiation(T, S) - emitted_radiation(T)


def find_equilibria(S, T_grid=None):
    """
    Find all equilibrium temperatures for a given S.

    Looks for sign changes of imbalance(T, S) along T_grid, then refines
    each root with brentq. Returns a list of (T, stability) tuples where
    stability is +1 (stable) or -1 (unstable).
    """
    if T_grid is None:
        T_grid = np.linspace(200, 320, 600)
    f = imbalance(T_grid, S)
    roots = []
    for i in range(len(T_grid) - 1):
        if f[i] * f[i + 1] < 0:
            T_root = brentq(lambda T: imbalance(T, S), T_grid[i], T_grid[i + 1])
            # Stability: stable if d(imbalance)/dT < 0 (warming reduces imbalance)
            eps = 0.01
            slope = (imbalance(T_root + eps, S) - imbalance(T_root - eps, S)) / (2 * eps)
            stability = -1 if slope > 0 else +1
            roots.append((T_root, stability))
    return roots


def plot_balance_functions():
    """Show absorbed vs emitted radiation as functions of T, for a few S values.
    Intersections are equilibria. For a range of S, there are three of them."""
    T = np.linspace(220, 320, 400)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))

    S_values = [1100, 1361, 1500]  # different solar input levels
    colors = ["#2980b9", "#27ae60", "#c0392b"]
    for S, c in zip(S_values, colors):
        ax.plot(T - K_TO_C, absorbed_radiation(T, S), color=c, lw=2,
                label=f"Absorbed at S={S}")
        # Mark equilibria
        for T_eq, stab in find_equilibria(S):
            marker = "o" if stab == 1 else "x"
            ax.plot(T_eq - K_TO_C, emitted_radiation(T_eq), marker=marker,
                    color=c, markersize=10, mew=2,
                    markeredgecolor="black" if stab == 1 else c)

    ax.plot(T - K_TO_C, emitted_radiation(T), color="black", lw=2,
            label="Emitted (Stefan-Boltzmann)")

    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Radiation (W/m²)")
    ax.set_title("Level 1: Where the curves cross is an equilibrium\n"
                 "● = stable, × = unstable", loc="left", fontsize=12)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    out = FIG_DIR / "fig5_level1_balance_curves"
    fig.savefig(out.with_suffix(".png"), dpi=160, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}.png/.pdf")


def plot_bifurcation():
    """The money plot: equilibrium temperature as a function of solar input S.
    Shows the classic S-curve / fold bifurcation with two stable branches and
    one unstable branch in the middle. Hysteresis is built in."""
    S_range = np.linspace(900, 1700, 200)
    stable_warm = []
    stable_cold = []
    unstable = []

    for S in S_range:
        roots = find_equilibria(S)
        warm_branch = [T for T, stab in roots if stab == 1 and T > 270]
        cold_branch = [T for T, stab in roots if stab == 1 and T <= 270]
        unstab_branch = [T for T, stab in roots if stab == -1]
        stable_warm.append(max(warm_branch) if warm_branch else np.nan)
        stable_cold.append(min(cold_branch) if cold_branch else np.nan)
        unstable.append(unstab_branch[0] if unstab_branch else np.nan)

    fig, ax = plt.subplots(figsize=(7.5, 4.7))
    ax.plot(S_range, np.array(stable_warm) - K_TO_C, color="#c0392b", lw=2.5,
            label="Stable: warm Earth")
    ax.plot(S_range, np.array(stable_cold) - K_TO_C, color="#2980b9", lw=2.5,
            label="Stable: snowball Earth")
    ax.plot(S_range, np.array(unstable) - K_TO_C, color="gray", lw=1.5,
            ls="--", label="Unstable equilibrium")

    ax.axvline(S_NOMINAL, color="black", ls=":", lw=1, alpha=0.6)
    ax.annotate("Today's S\n(1361 W/m²)", xy=(S_NOMINAL, -40),
                xytext=(1450, -45), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="gray", lw=0.8))

    ax.set_xlabel("Solar constant S (W/m²)")
    ax.set_ylabel("Equilibrium temperature (°C)")
    ax.set_title("Level 1: Bistability and the Snowball Earth\n"
                 "For a range of solar inputs, TWO stable Earths coexist",
                 loc="left", fontsize=12)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    out = FIG_DIR / "fig6_level1_bifurcation"
    fig.savefig(out.with_suffix(".png"), dpi=160, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}.png/.pdf")


def main():
    print("--- Level 1: Ice-albedo feedback ---")
    print(f"At today's S = {S_NOMINAL} W/m^2:")
    for T_eq, stab in find_equilibria(S_NOMINAL):
        label = "STABLE" if stab == 1 else "unstable"
        print(f"  T = {T_eq:.1f} K = {T_eq - K_TO_C:+6.1f} °C   ({label})")
    print()
    print("Two stable equilibria coexist. The same planet, same physics,")
    print("same solar input -- can be in two different stable states.")
    print("This is bistability. It is a structural property of the model,")
    print("not something estimated. No regression on historical T data could")
    print("recover the snowball branch, because we have not been in it.")

    plot_balance_functions()
    plot_bifurcation()


if __name__ == "__main__":
    main()
