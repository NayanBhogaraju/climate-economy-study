# Climate Econ Modeling Philosophies

A learning project where I compare two ways of modeling the relationship between climate and the economy.

Part A is a replication of a sensitivity critique that Curtin and Burgess (2026) make against a famous paper by Burke, Hsiang, and Miguel (2015). The critique uses a tool called DFBETA to show that a handful of observations in BHM's panel regression are doing most of the work in producing the headline result.

Part B is something I built on my own to compare with Part A: three simple physics based climate models, following Trefor Bazett's "Math Behind Climate Models (in 4 levels of complexity)" video. The point is to see what a first principles approach actually looks like, and how it differs from fitting curves to data.

The writeup in `writeup/modeling_philosophies.pdf` ties the two parts together and ends with some open questions I would want to ask an advisor.

**This is a learning project, not a research contribution.**

## Structure

- `part_a_bhm_replication/`. The BHM replication and the DFBETA sensitivity check.
- `part_b_energy_balance_models/`. Three energy balance models in Python. See the README in this folder for a longer explanation of the Snowball Earth bistability result, which I think is the most interesting thing in the project.
- `writeup/`. A short LaTeX writeup (two pages) that summarizes both parts.
- `data/`. The synthetic dataset I built to match BHM's structure, plus the computed results. To use the real BHM data, download from the [Stanford Digital Repository](https://purl.stanford.edu/wb587wt4560) and place it at `data/GrowthClimateDataset.csv`.
- `figures/`. All plots, in PNG and PDF.

## Quick start

```bash
pip install pandas numpy statsmodels linearmodels matplotlib scipy

# Part A
python part_a_bhm_replication/generate_synthetic_data.py
python part_a_bhm_replication/01_replicate_bhm.py
python part_a_bhm_replication/02_dfbeta_sensitivity.py
python part_a_bhm_replication/03_visualize.py

# Part B
python part_b_energy_balance_models/01_level_0_zero_dim.py
python part_b_energy_balance_models/02_level_1_albedo_feedback.py
python part_b_energy_balance_models/03_level_2_latitude_model.py

# Writeup (requires pdflatex)
cd writeup && pdflatex modeling_philosophies.tex && pdflatex modeling_philosophies.tex
```

## References

- Burke, M., Hsiang, S., & Miguel, E. (2015). *Global non-linear effect of temperature on economic production.* Nature 527, 235&ndash;239.
- Curtin, F. & Burgess, M. G. (2026). *The empirically inscrutable climate-economy relationship.* Working paper.
- Bazett, T. (2025). *The Math Behind Climate Models (in 4 levels of complexity).* YouTube.

## What this is not

This is not an attempt to solve the inscrutability problem Curtin and Burgess raise. The Part B models are tuned so the bistable region is visible at today's solar constant, which is not where real Earth actually sits. The Part A replication uses synthetic data calibrated to match BHM's structure, so the pipeline runs out of the box. The sensitivity I get is smaller than what the published critique gets on the real data. To get the published numbers, swap in the real data file.