# Reproducibility Guide

## Pinning Companion Libraries (`mazex` and `pycbm`)

Both `mazex` (<https://github.com/michaelfsp/mazeX>) and `pycbm` (<https://github.com/michaelfsp/pycbm>) are active research libraries that may continue to evolve after publication. To guarantee that the manuscript analyses remain reproducible regardless of future library refactoring:

1. `pyproject.toml` and `pixi.toml` pin both libraries to immutable release tags (`mazex@v1.0.0-gridmaze` and `pycbm@v1.0.1-gridmaze`) rather than floating branches (`main`/`master`).
2. `pixi.lock` pins exact resolved package versions for reproducible installation via `pixi install --frozen`.
3. `data/CHECKSUMS.sha256` records SHA-256 digests for all published datasets and derived caches.
4. `scripts/verify_parity.py` checks every regenerated statistical table, JSON summary, and LaTeX macro against the published manuscript outputs.

## Fast Mode vs. Full Mode

- **`--mode fast`** (`pixi run reproduce-fast`) recomputes all empirical behavioral metrics, dataset totals, repeated-measures ANOVAs, optimal-choice tests, empirical strategy indices, within-day local-linear curves, and Holm-adjusted slope tests (Table S2) directly from `data/`, and uses the bundled derived caches in `data/derived/` for the four computationally expensive stages (GP path-efficiency surfaces, 7-model Stage-1 HBI fits, 1,000×8 posterior-predictive trajectories, and 200×5,000 strategy-index KDE contours).
- **`--mode full`** (`pixi run reproduce-full`) recomputes all four expensive stages from scratch. Individual stages can also be recomputed selectively using `--recompute-gp`, `--refit-hbi`, `--resimulate-indices`, and `--resimulate-posterior`.

### Figure 5b Group-Mean Posteriors and Individual Weights

Code v1.0.1 draws the revised panel using `plot_hbi_parameters` in
[`src/gridmaze_release/plotting.py`](src/gridmaze_release/plotting.py). Run
`pixi run reproduce-fast` to regenerate the SVG and PNG under `outputs/figures/`.
Fast mode reads the [archived Stage-1 fit](data/derived/hbi_stage1/provenance.json)
in `data/derived/hbi_stage1/hbi__model_comparison_empirical_sds_optimal_sd`.
Full mode uses the refit through the same plotting function.

The archived winner (Model 6) was fitted to the eight mice in the main experiment.
The y-axis labels pair each component name with its coefficient symbol
($\beta_b$, $\beta_v$, $\beta_{ve}$, $\beta_s$, or $\beta_{se}$). The beta
symbols and their subscripts use the bundled Open Sans Semibold Italic face.
Each shaded curve shows the central 99.8% of a marginal Student's $t$ posterior
for a group-mean component weight, scaled to a common display height.
The dot shows the posterior mean and the whisker extends one hierarchical error
on each side. The Student's $t$ scale is the hierarchical error and its degrees
of freedom are taken from the fitted `qmutau` parameters. Each orange tick is
the mean of one mouse's approximate posterior under the winning model.
Significance symbols use the same HBI tests as the manuscript.
Use Arimo to match the manuscript typography. To render the editable SVG in an
external viewer, install the bundled Open Sans face as well.

### Note on Figure 5c Posterior Predictive Resimulation

In `--mode fast`, Figure 5c loads the archived 1,000-draw × 8-subject posterior-predictive excess-step trajectories (`data/derived/posterior_predictive/subject_draw_excess_steps.csv.gz`), reproducing the exact curves and 95% predictive intervals in the manuscript. When running `--resimulate-posterior`, a Numba-accelerated kernel resimulates all 1,000 × 8 uncapped trajectories from the fitted winning model (accumulating experience per maze with canonical Maze B and matching the archived parameter draws and seeds); minor differences in graph neighbor-iteration ordering between the JSON graph reconstruction and the original in-memory NetworkX graphs can shift individual trajectory realizations on non-`fully` mazes by tiny Monte Carlo sampling noise (~0.01 excess steps across 1,000 replicates) while reproducing the same group curves and 95% intervals.

### Note on Stage-1 HBI Optimizer Tolerances (`--refit-hbi`)

In v1.0.0 (`pycbm@v1.0.0-gridmaze` with `tol=1e-12`), running `--refit-hbi` printed `1 / 2 initializations failed.` 16 times during HBI iterations because SciPy `L-BFGS-B` applied `tol=1e-12` to both `ftol` and `gtol`, causing warm starts (the previous subject estimate, tried second) to stall at step 0 where the remaining objective reduction was below one float64 increment at the ~25,000 objective scale. Even in v1.0.0, tracing the audited fit confirmed that the alternate start (the group-prior mean, tried first) passed all gradient and Hessian checks in all 16 affected updates and all 448 HBI updates completed with zero prior substitutions.

In v1.0.1, `pycbm` is updated to `v1.0.1-gridmaze` and `src/gridmaze_release/modeling.py` sets separate tolerances (`ftol=1e-12`, `gtol=1e-4`), eliminating all failed starts (0 / 1,400 failed starts across Laplace, HBI, and null HBI; zero prior substitutions) while reproducing Table S1 exactly (Model 6 group means within $3.4 \times 10^{-13}$, $\text{PXP} = 0.989177$).

## Expected Runtimes (CPU-only, 8 cores)

| Command | Scope | Typical runtime |
|---|---|---|
| `pixi run test` | Integrity, checksums, maze decoding, unit tests | ~5 s |
| `pixi run reproduce-fast` | All empirical stats, ANOVAs, within-day slopes, and all numerical figures | ~2–3 min |
| `pixi run verify-parity` | Full checksum + exact numerical parity audit | ~3 s |
| `python scripts/reproduce_all.py --recompute-gp` | Recompute Figure 3c exact Markov-chain GP surfaces | ~2–4 min |
| `python scripts/reproduce_all.py --refit-hbi` | Refit all 7 Stage-1 Laplace + HBI models from scratch | ~10–25 min |
| `python scripts/reproduce_all.py --resimulate-indices` | Re-run 200 × 5,000 Numba index simulations + KDE contours | ~3–6 min |
| `python scripts/reproduce_all.py --resimulate-posterior` | Re-run 1,000 × 8 Numba uncapped posterior-predictive trajectories | ~1–2 min |
