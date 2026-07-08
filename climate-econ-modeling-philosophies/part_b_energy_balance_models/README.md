# Part B: Energy Balance Models

A pedagogical implementation of three levels of physical climate models,
following the hierarchy in Trefor Bazett's "Math Behind Climate Models (in 4
levels of complexity)" video.

The point is NOT to build a serious climate model. It's to contrast first-
principles physical modeling with the reduced-form regression in Part A.
Each level is derived from physical laws (Stefan-Boltzmann, conservation of
energy) rather than fitted to data.

## Files

- `01_level_0_zero_dim.py` — Single-equation energy balance. Derives the
  "no-greenhouse" Earth temperature (-19 °C) and the greenhouse-modified Earth
  temperature (+15 °C with ε ≈ 0.62). Plots sensitivity to emissivity and albedo.

- `02_level_1_albedo_feedback.py` — Adds temperature-dependent (ice-)albedo.
  Generates the Snowball Earth bifurcation: for a range of solar inputs, two
  stable equilibria coexist (warm Earth and snowball Earth). Plots the balance
  curves and the full bifurcation diagram.

- `03_level_2_latitude_model.py` — Adds one spatial dimension. Latitude bands
  with insolation that depends on φ, plus heat transport between bands. Plots
  the temperature profile and demonstrates hysteresis in the ice-line position.

## What each model demonstrates that BHM can't

| Model        | Phenomenon                                | BHM equivalent             |
|--------------|-------------------------------------------|----------------------------|
| Level 0      | Equilibrium temperature from physics      | Has no notion of "equilibrium" |
| Level 1      | Bistability, multiple stable states       | Can only fit a single curve |
| Level 2      | Spatial structure as a state variable     | Assumes spatial homogeneity |

These are not bugs in BHM. They are structural choices that make BHM estimable
from data. The cost of those choices is what Curtin & Burgess (2026) document.

## Run

```bash
python 01_level_0_zero_dim.py
python 02_level_1_albedo_feedback.py
python 03_level_2_latitude_model.py
```

## Note on parameter tuning

Parameters in Levels 1 and 2 are tuned for pedagogical clarity (so that today's
solar constant falls inside the visible bistable region), not for quantitative
agreement with observed Earth. Real Earth's bistable region was crossed long
ago and we are uniquely on the warm branch.

Calibrated versions of these models exist in the climate science literature
(Budyko 1969, Sellers 1969, North 1975). This implementation is for learning,
not for use.
