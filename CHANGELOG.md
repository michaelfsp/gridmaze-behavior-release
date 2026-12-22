# Changelog

## v1.0.2

Added Figure S5 (`figS5_path_efficiency.*`), the four path-efficiency
benchmark macros (`path_efficiency_maxima.tex`), and numerical parity checks
against the manuscript exports. The within-day and pilot HBI outputs are now
`figS6_within_day_excess_steps` and `figS7_hbi_pilot_parameters`.
Dataset v1.0.0, `mazex@v1.0.0-gridmaze`, and `pycbm@v1.0.1-gridmaze` are
unchanged.

## v1.0.1

Figure 5b now shows marginal group-mean posterior densities, whiskers of one
hierarchical error on either side of the means, and individual posterior means
for the eight mice in the main experiment. Component labels include their beta
symbols and subscripts in semibold italic. The panel uses the same archived Stage-1 HBI fit,
winning model, and significance tests as v1.0.0. The figure outputs
retain the name `fig5b_hbi_winning_parameters`. See the
[reproduction guide](REPRODUCIBILITY.md#figure-5b-group-mean-posteriors-and-individual-weights).

Stage-1 HBI refitting (`--refit-hbi`) now pins `pycbm` to `v1.0.1-gridmaze` and
configures separate SciPy `L-BFGS-B` tolerances (`ftol=1e-12`, `gtol=1e-4`) in
`src/gridmaze_release/modeling.py`. This eliminates the 16 warm-start
line-search exits seen under `v1.0.0-gridmaze` (`tol=1e-12`) while reproducing
Table S1 exactly and matching the archived Model 6 group means within
$3.4 \times 10^{-13}$ ($\text{PXP} = 0.989177$).

The pilot-only sensitivity analysis reproduces the component-weight plot in
Figure S6 and the seven-model comparison in Table S3 from the bundled fit.
The experience subscripts match the tables. Orange identifies the main
experiment in Figure 5b, and teal identifies the pilot in Figure S6.
Full mode can refit the pilot data from the same published dataset.

Within-cohort directional posterior contrasts for Model 6 (`Structure > Vector`
and `Structure × experience > Vector × experience`), reported inline in Results,
are computed separately from the main and pilot marginal Student-$t$ group-mean
posteriors via `summarize_hbi_directional_posteriors` in
`src/gridmaze_release/modeling.py` and exported by `scripts/reproduce_all.py`
to `outputs/stats/hbi_directional_posteriors.csv`, with automated parity checks
in `scripts/verify_parity.py`.

This code release uses [dataset v1.0.0](https://doi.org/10.5281/zenodo.24752098),
keeps `mazex` pinned to `v1.0.0-gridmaze`, and updates `pycbm` to
`v1.0.1-gridmaze`.
