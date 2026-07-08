"""
03_level_2_latitude_model.py

Level 2: 1-D energy balance with latitude and heat transport.

The extension from Level 1: add one spatial dimension. Divide Earth into
latitude bands. Each band has:
  - Absorbed solar radiation, which depends on latitude (more at equator).
  - Emitted blackbody radiation.
  - Heat exchange with the global mean, representing atmospheric/oceanic transport.

The energy balance for latitude band at angle phi is:

    Q(phi) * (1 - alpha(T_phi)) - I(T_phi) - D * (T_phi - T_mean) = 0

Where:
    Q(phi)      = annual mean insolation at latitude phi, W/m^2
    alpha(T)    = ice-albedo function, same as Level 1
    I(T)        = outgoing longwave radiation. Often linearized: I(T) = A + B*T.
                  This is the Budyko parameterization, calibrated to capture
                  greenhouse + radiative feedbacks.
    D           = transport coefficient. Higher D = more heat flow from
                  equator to poles.
    T_mean      = global mean temperature (area-weighted).

We solve this as a coupled system: T at each latitude must satisfy the balance,
with T_mean defined self-consistently. We iterate to convergence.

What the model demonstrates:
  1. Spatial structure (equator hot, poles cold) emerges from PHYSICS, not from
     fitting curves to data.
  2. The ice-line latitude is a state variable -- it can be in different stable
     positions for the same forcing (a 1-D version of bistability).
  3. Transport coefficient D matters enormously. Set D too low and the poles
     freeze faster.

The intellectual connection back to Curtin & Burgess: their critique notes
that real BHM uses one number for "global temperature" and assumes spatial
homogeneity. In a physical model, spatial heterogeneity is BUILT IN as a
structural feature -- not a "problem" to be assumed away.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

# Physical constants
SIGMA = 5.670374419e-8
S_NOMINAL = 1361.0
K_TO_C = 273.15

# Budyko outgoing-longwave parameterization (linearized)
# I(T) = A + B * T_celsius
# Tuned slightly looser than standard textbook values so the warm-state global
# mean lands near observed Earth (~15 C) and mid-latitudes are temperate.
A_OLR = 203.0   # W/m^2 at T = 0 C
B_OLR = 2.09    # W/m^2/K

# Ice-albedo function (same as Level 1, but operating on T in Celsius)
# Slightly lower ice albedo so the feedback isn't quite so dominant.
ALPHA_ICE = 0.55
ALPHA_WARM = 0.28
T_CRIT_C = -10.0   # ice-line temperature in Celsius
WIDTH_C = 5.0


def albedo(T_C):
    """Temperature-dependent albedo. T in Celsius."""
    s = 1.0 / (1.0 + np.exp(-(T_C - T_CRIT_C) / WIDTH_C))
    return ALPHA_ICE + (ALPHA_WARM - ALPHA_ICE) * s


def insolation(phi_deg, S=S_NOMINAL):
    """
    Annual mean insolation at latitude phi (degrees).

    A standard approximation:
        Q(phi) = (S/4) * (1 - 0.482 * P_2(sin(phi)))
    where P_2(x) = (3x^2 - 1)/2 is the second Legendre polynomial.
    This is the annual-mean insolation distribution -- equator gets most,
    poles get least.
    """
    phi = np.deg2rad(phi_deg)
    P2 = 0.5 * (3 * np.sin(phi)**2 - 1)
    return (S / 4) * (1 - 0.482 * P2)


def solve_steady_state(S=S_NOMINAL, D=0.5, n_lat=37, T_init=None,
                       max_iter=2000, tol=1e-4):
    """
    Solve for steady-state temperature profile by iteration.

    Parameters
    ----------
    S       : solar constant.
    D       : transport coefficient, W/m^2/K. Larger -> more efficient
              equator-to-pole heat transport.
    n_lat   : number of latitude bands (uses 5° steps if 37).
    T_init  : initial temperature profile. If None, starts from a warm Earth.
    max_iter: iteration cap.
    tol     : convergence tolerance on T_mean.

    Returns
    -------
    phi : latitude grid in degrees, shape (n_lat,).
    T   : steady-state temperature in Celsius, shape (n_lat,).
    """
    phi = np.linspace(-90, 90, n_lat)
    # Area weight by cos(phi) for global mean
    weights = np.cos(np.deg2rad(phi))
    weights = weights / weights.sum()

    Q = insolation(phi, S=S)

    if T_init is None:
        T = np.full(n_lat, 15.0)  # start warm
    else:
        T = T_init.copy()

    for it in range(max_iter):
        T_mean = float(np.sum(T * weights))
        alpha_T = albedo(T)
        absorbed = Q * (1 - alpha_T)
        # Solve A_OLR + B_OLR * T_new + D * (T_new - T_mean) = absorbed
        #   => T_new = (absorbed - A_OLR + D * T_mean) / (B_OLR + D)
        T_new = (absorbed - A_OLR + D * T_mean) / (B_OLR + D)

        # Damped update for stability
        delta = T_new - T
        T = T + 0.6 * delta

        if np.max(np.abs(delta)) < tol:
            break

    return phi, T


def find_ice_line(phi, T):
    """Find the latitude where T crosses the ice-line temperature.
    Returns the latitude in degrees (positive side, since symmetric)."""
    above = T > T_CRIT_C
    if above.all():
        return 90.0  # no ice anywhere
    if (~above).all():
        return 0.0   # ice everywhere (snowball)
    # Find the northern hemisphere transition
    nh = phi >= 0
    phi_nh = phi[nh]
    T_nh = T[nh]
    # Linear interpolate
    for i in range(len(phi_nh) - 1):
        if (T_nh[i] - T_CRIT_C) * (T_nh[i + 1] - T_CRIT_C) < 0:
            frac = (T_CRIT_C - T_nh[i]) / (T_nh[i + 1] - T_nh[i])
            return phi_nh[i] + frac * (phi_nh[i + 1] - phi_nh[i])
    return np.nan


def plot_profile():
    """Plot the temperature-vs-latitude profile."""
    phi, T_warm = solve_steady_state(S=S_NOMINAL, D=0.5)
    phi, T_cold = solve_steady_state(
        S=S_NOMINAL, D=0.5, T_init=np.full_like(phi, -40.0)
    )
    phi, T_low_D = solve_steady_state(S=S_NOMINAL, D=0.1)
    phi, T_high_D = solve_steady_state(S=S_NOMINAL, D=2.0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))

    # Left: starting from warm vs. starting from cold (bistability)
    axes[0].plot(phi, T_warm, color="#c0392b", lw=2.5, label="Warm initial state")
    axes[0].plot(phi, T_cold, color="#2980b9", lw=2.5, label="Cold initial state")
    axes[0].axhline(T_CRIT_C, color="gray", ls="--", lw=1,
                    label=f"Ice-line ({T_CRIT_C:.0f}°C)")
    axes[0].fill_between(phi, T_warm, T_cold, color="gray", alpha=0.10)
    axes[0].set_xlabel("Latitude (°)")
    axes[0].set_ylabel("Steady-state temperature (°C)")
    axes[0].set_title("Same physics, two stable states\n(depending on history)",
                      loc="left", fontsize=12)
    axes[0].legend(loc="lower center", frameon=False, fontsize=9)
    axes[0].grid(alpha=0.2)
    axes[0].set_xlim(-90, 90)

    # Right: how transport coefficient affects the profile
    axes[1].plot(phi, T_low_D, color="#2980b9", lw=2,
                 label="D = 0.1 (weak transport)")
    axes[1].plot(phi, T_warm, color="black", lw=2,
                 label="D = 0.5 (standard)")
    axes[1].plot(phi, T_high_D, color="#c0392b", lw=2,
                 label="D = 2.0 (strong transport)")
    axes[1].axhline(T_CRIT_C, color="gray", ls="--", lw=1)
    axes[1].set_xlabel("Latitude (°)")
    axes[1].set_ylabel("Steady-state temperature (°C)")
    axes[1].set_title("Role of heat transport D\n(equator-to-pole heat flow)",
                      loc="left", fontsize=12)
    axes[1].legend(loc="lower center", frameon=False, fontsize=9)
    axes[1].grid(alpha=0.2)
    axes[1].set_xlim(-90, 90)

    fig.suptitle(
        "Level 2: 1-D latitude model with heat transport",
        fontsize=13, x=0.02, ha="left", y=1.02,
    )
    fig.tight_layout()
    out = FIG_DIR / "fig7_level2_latitude_profile"
    fig.savefig(out.with_suffix(".png"), dpi=160, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}.png/.pdf")


def plot_ice_line_vs_S():
    """How the ice-line latitude shifts as solar constant varies.

    Hysteresis protocol:
    - Warm branch: start at high S (today's value), sweep DOWN. Each step uses
      the previous solution as initial condition, so we trace the warm branch
      as far as it remains stable.
    - Cold branch: start at low S, sweep UP. Each step continues the snowball
      branch as far as it remains stable.

    Where the two curves diverge is the bistable region.
    """
    S_down = np.linspace(1500, 1100, 30)  # high to low
    S_up = np.linspace(1100, 1500, 30)    # low to high
    ice_lines_warm = []
    ice_lines_cold = []

    # Warm sweep: start warm, sweep S downward
    T_init = np.full(37, 15.0)
    for S in S_down:
        phi, T = solve_steady_state(S=S, D=0.5, T_init=T_init)
        ice_lines_warm.append(find_ice_line(phi, T))
        T_init = T

    # Cold sweep: start frozen, sweep S upward
    T_init = np.full(37, -45.0)
    for S in S_up:
        phi, T = solve_steady_state(S=S, D=0.5, T_init=T_init)
        ice_lines_cold.append(find_ice_line(phi, T))
        T_init = T

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(S_down, ice_lines_warm, color="#c0392b", lw=2.5, marker="o",
            markersize=4, label="Sweep down from warm state")
    ax.plot(S_up, ice_lines_cold, color="#2980b9", lw=2.5, marker="s",
            markersize=4, label="Sweep up from snowball state")
    ax.axvline(S_NOMINAL, color="black", ls=":", lw=1, alpha=0.6)
    ax.annotate("Today's S", xy=(S_NOMINAL, 5), xytext=(1400, 8),
                fontsize=9,
                arrowprops=dict(arrowstyle="->", color="gray", lw=0.8))
    ax.set_xlabel("Solar constant S (W/m²)")
    ax.set_ylabel("Ice-line latitude (°)")
    ax.set_title("Hysteresis in the ice-line position\n"
                 "Same S, different ice-line depending on history",
                 loc="left", fontsize=12)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.grid(alpha=0.2)
    ax.set_ylim(-5, 95)
    fig.tight_layout()
    out = FIG_DIR / "fig8_level2_hysteresis"
    fig.savefig(out.with_suffix(".png"), dpi=160, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}.png/.pdf")


def main():
    print("--- Level 2: 1-D latitude model ---")
    phi, T = solve_steady_state(S=S_NOMINAL, D=0.5)
    print(f"At S={S_NOMINAL}, D=0.5:")
    print(f"  Equator (φ=0°):     T = {T[len(T)//2]:+.1f} °C")
    print(f"  Mid-latitude (45°): T = {T[(3*len(T))//4]:+.1f} °C")
    print(f"  Pole (90°):         T = {T[-1]:+.1f} °C")
    weights = np.cos(np.deg2rad(phi))
    weights /= weights.sum()
    T_mean = float(np.sum(T * weights))
    print(f"  Global mean:        T = {T_mean:+.1f} °C")
    print(f"  Ice-line latitude:  φ = {find_ice_line(phi, T):.1f}°")
    print()
    print("Spatial structure (warm equator, cold poles) emerges from the model.")
    print("BHM-style econometrics treats temperature as a single per-country number.")
    print("In Curtin & Burgess's framing, this is the 'spatial homogeneity' assumption")
    print("that is necessary for estimation but qualitatively wrong.")

    plot_profile()
    plot_ice_line_vs_S()


if __name__ == "__main__":
    main()
