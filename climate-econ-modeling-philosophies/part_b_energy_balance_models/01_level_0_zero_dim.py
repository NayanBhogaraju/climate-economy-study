"""
01_level_0_zero_dim.py

Level 0: Zero-dimensional energy balance model.

The simplest possible climate model. Treat the Earth as a single point that:
  - Absorbs energy from the sun
  - Radiates energy back to space as a blackbody (Stefan-Boltzmann)

At equilibrium, energy in = energy out. Solve for the equilibrium temperature.

The energy balance equation:

    (1 - alpha) * S / 4  =  epsilon * sigma * T^4

Where:
    alpha   = planetary albedo (fraction of sunlight reflected). ~0.30 for Earth.
    S       = solar constant at Earth's distance (~1361 W/m^2)
    The /4  comes from: cross-sectional area pi*R^2 catches the sunlight,
            but it's distributed over the full surface area 4*pi*R^2.
    epsilon = effective emissivity. 1.0 for a perfect blackbody; lower with
              greenhouse gases trapping outgoing radiation.
    sigma   = Stefan-Boltzmann constant = 5.67e-8 W/m^2/K^4
    T       = equilibrium surface temperature (Kelvin)

Solving for T:
    T = ( (1 - alpha) * S / (4 * epsilon * sigma) ) ** 0.25

This is the entire model. ~3 lines of physics. And it gets the answer
approximately right: ~255 K (-18 C) for a blackbody Earth without greenhouse
effect. Earth's actual surface temperature (~288 K, 15 C) requires emissivity
~0.62, which captures the greenhouse effect implicitly.

The point of this script: demonstrate that the simplest physical model is a
single equation derived from first principles (Stefan-Boltzmann law +
conservation of energy). Compare to BHM's reduced-form regression in Part A,
where the temperature-growth relationship is fitted to data with no underlying
mechanism.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

# Physical constants
SIGMA = 5.670374419e-8   # Stefan-Boltzmann constant, W/m^2/K^4
S_SOLAR = 1361.0         # Solar constant, W/m^2
K_TO_C = 273.15          # Kelvin to Celsius offset


def equilibrium_temperature(alpha=0.30, epsilon=1.0, S=S_SOLAR):
    """
    Equilibrium surface temperature from zero-dimensional energy balance.

    Parameters
    ----------
    alpha   : planetary albedo (0-1). Earth ~0.30.
    epsilon : effective emissivity (0-1). 1 = no greenhouse, lower = more greenhouse.
    S       : solar constant in W/m^2.

    Returns
    -------
    T : equilibrium temperature in Kelvin.
    """
    return ((1 - alpha) * S / (4 * epsilon * SIGMA)) ** 0.25


def plot_sensitivity():
    """Show how equilibrium temperature depends on emissivity and albedo."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # Left panel: sensitivity to emissivity (the "greenhouse" knob)
    emissivities = np.linspace(0.5, 1.0, 200)
    T_eps = equilibrium_temperature(alpha=0.30, epsilon=emissivities) - K_TO_C
    axes[0].plot(emissivities, T_eps, color="#c0392b", lw=2)
    axes[0].axhline(15.0, color="gray", ls="--", lw=1,
                    label="Earth's observed surface temp (~15°C)")
    axes[0].axvline(0.62, color="gray", ls=":", lw=1, alpha=0.7)
    axes[0].annotate("ε ≈ 0.62\nreproduces Earth", xy=(0.62, 15),
                     xytext=(0.70, -5), fontsize=9,
                     arrowprops=dict(arrowstyle="->", color="gray", lw=0.8))
    axes[0].set_xlabel("Effective emissivity ε\n(lower = stronger greenhouse effect)")
    axes[0].set_ylabel("Equilibrium surface T (°C)")
    axes[0].set_title("Sensitivity to greenhouse strength", loc="left", fontsize=12)
    axes[0].legend(loc="upper right", frameon=False, fontsize=9)
    axes[0].grid(alpha=0.2)
    axes[0].invert_xaxis()  # higher greenhouse on the right

    # Right panel: sensitivity to albedo (the "reflectivity" knob)
    albedos = np.linspace(0.0, 0.8, 200)
    T_alb = equilibrium_temperature(alpha=albedos, epsilon=0.62) - K_TO_C
    axes[1].plot(albedos, T_alb, color="#2980b9", lw=2)
    axes[1].axhline(15.0, color="gray", ls="--", lw=1)
    axes[1].axvline(0.30, color="gray", ls=":", lw=1, alpha=0.7)
    axes[1].annotate("α ≈ 0.30\n(Earth)", xy=(0.30, 15),
                     xytext=(0.40, 40), fontsize=9,
                     arrowprops=dict(arrowstyle="->", color="gray", lw=0.8))
    axes[1].set_xlabel("Planetary albedo α\n(fraction of sunlight reflected)")
    axes[1].set_ylabel("Equilibrium surface T (°C)")
    axes[1].set_title("Sensitivity to albedo", loc="left", fontsize=12)
    axes[1].grid(alpha=0.2)

    fig.suptitle(
        "Level 0: Zero-dimensional energy balance",
        fontsize=13, x=0.02, ha="left", y=1.02,
    )
    fig.tight_layout()
    out = FIG_DIR / "fig4_level0_energy_balance"
    fig.savefig(out.with_suffix(".png"), dpi=160, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}.png/.pdf")


def main():
    # The headline numbers
    T_no_greenhouse = equilibrium_temperature(alpha=0.30, epsilon=1.0)
    T_earth = equilibrium_temperature(alpha=0.30, epsilon=0.62)

    print("--- Level 0: Zero-dimensional energy balance ---")
    print(f"Without greenhouse (ε=1.0): T = {T_no_greenhouse:.1f} K = "
          f"{T_no_greenhouse - K_TO_C:+.1f} °C")
    print(f"With Earth's greenhouse (ε=0.62): T = {T_earth:.1f} K = "
          f"{T_earth - K_TO_C:+.1f} °C")
    print(f"Observed Earth surface temperature: ~288 K = +15 °C")
    print()
    print("The model has ZERO fitted parameters. Every input is a physical")
    print("constant or measurable quantity. Compare to BHM in Part A, which")
    print("fits a curve to 8000+ observations and produces an optimum at 13°C")
    print("with no mechanism explaining why 13°C and not 12 or 14.")

    plot_sensitivity()


if __name__ == "__main__":
    main()
