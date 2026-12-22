# Reproducibility Guide

## Manuscript revision

The numerical results in the current manuscript use code tag `v1.0.2`
and dataset v1.0.0 (tag `v1.0.1` predates Figure S5 and uses the previous
numbering for Figures S6 and S7).
Check the tagged commit in the code checkout with `git rev-parse 'v1.0.2^{commit}'`.
[Dataset archive](https://doi.org/10.5281/zenodo.24752098)

| Manuscript output | Source analysis revision | Release inputs |
|---|---|---|
| Figure 5b | `eb447c57999824e4d30b8424cbf93f98440ac5ad` archives the approved panel and Figure 5 assembly | Corrected Stage-1 fit in `data/derived/hbi_stage1/` |
| Figure 5c | `7b6ca1dd745121a37cface3513979482d2e26a13` archives 1,000 draw sets across eight mice | `data/derived/posterior_predictive/subject_draw_excess_steps.csv.gz` |
| Figure S7 and Table S3 | `b000bc485a5ea39c5f5a93494a4ef68f216297d5` archives the pilot fit, its export and Table S3 | [Pilot fit reference](src/gridmaze_release/pilot_hbi_reference.json) and [manuscript statistics references](scripts/reference_manuscript_stats/) |
| Directional posterior contrasts | `4c56f70c535eebc9213e0cbd27aece2839bce7ac` exports the within-cohort Model 6 pairwise contrasts | [hbi_directional_posteriors.csv](scripts/reference_manuscript_stats/hbi_directional_posteriors.csv) |

These are commits in the original `behavior-manuscript` analysis checkout.
The public code runs with this package and the dataset. The LaTeX repository
holds the artwork for Figure 5a and the final assembly of Figure 5, with the
assembly recipe in its `docs/figure-provenance.yml`.

## Pinning Companion Libraries (`mazex` and `pycbm`)

Both `mazex` (<https://github.com/michaelfsp/mazeX>) and `pycbm` (<https://github.com/michaelfsp/pycbm>) are active research libraries that may continue to evolve after publication. To guarantee that the manuscript analyses remain reproducible regardless of future library refactoring:

1. `pyproject.toml` and `pixi.toml` pin both libraries to immutable release tags (`mazex@v1.0.0-gridmaze` and `pycbm@v1.0.1-gridmaze`) rather than floating branches (`main`/`master`).
2. `pixi.lock` pins exact resolved package versions for reproducible installation via `pixi install --frozen`.
3. `data/CHECKSUMS.sha256` records SHA-256 digests for all published datasets and derived caches.
4. `scripts/verify_parity.py` checks reference CSV values within numeric
   tolerances and requires exact matches for the checked LaTeX macros and
   generated table rows. The Table S3 and directional-contrast reference files bundled in the
   code tag are byte-identical to the approved manuscript exports, and the Figure S5
   reference files match the corrected manuscript exports.

## Fast Mode vs. Full Mode

- **`--mode fast`** (`pixi run reproduce-fast`) recomputes all empirical behavioral metrics, dataset totals, repeated-measures ANOVAs, optimal-choice tests, empirical strategy indices, within-day local-linear curves, and Holm-adjusted slope tests (Table S2) directly from `data/`, and uses the bundled derived caches in `data/derived/` for the four computationally expensive stages (GP path-efficiency surfaces, 7-model Stage-1 HBI fits, 1,000×8 posterior-predictive trajectories, and 200×5,000 strategy-index KDE contours).
- **`--mode full`** (`pixi run reproduce-full`) recomputes the four cached stages and the Figure S5 policy searches from scratch. Individual stages can also be recomputed selectively using `--recompute-efficiency`, `--recompute-gp`, `--refit-hbi`, `--resimulate-indices`, and `--resimulate-posterior`.

### Figure 5b Group-Mean Posteriors and Individual Weights

Code v1.0.1 and later draw the revised panel using `plot_hbi_parameters` in
[`src/gridmaze_release/plotting.py`](src/gridmaze_release/plotting.py). Run
`pixi run reproduce-fast` to regenerate the SVG and PNG under `outputs/figures/`.
Fast mode reads the [archived Stage-1 fit](data/derived/hbi_stage1/provenance.json)
in `data/derived/hbi_stage1/hbi__model_comparison_empirical_sds_optimal_sd`.
Full mode uses the refit through the same plotting function.

The archived winner (Model 6) was fitted to the eight mice in the main experiment.
The y-axis labels pair each component name with its coefficient symbol
($\beta_b$, $\beta_v$, $\beta_{vx}$, $\beta_s$, or $\beta_{sx}$). The beta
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
The archived analysis export supplies the exact SVG for composite assembly.
Matplotlib can change timestamps and generated element IDs on each render of
Figures 5b and S7, even when the PNG pixels are identical.

### Figure S5 path efficiency

Run `pixi run reproduce-fast` for `outputs/figures/figS5_path_efficiency` in
PDF, SVG and PNG. To repeat the policy search without refitting HBI, run

```bash
pixi run python scripts/reproduce_all.py --mode fast --recompute-efficiency
pixi run verify-parity
```

[efficiency.py](src/gridmaze_release/efficiency.py) pools all main-experiment
steps, including forced moves and steps without a known heading. For each
mouse and day it divides the sum of shortest distances from trial starts
to goals by the total steps taken. Distances use the physical maze before
pooling the modified Maze B sessions with Maze B. Each day has eight equally
weighted mice. The band is a pointwise 95% percentile interval from 10,000
bootstrap resamples of mice (NumPy seed 0).

Dashed lines use the four canonical graphs. Each distinct ordered start–goal
pair has equal weight and the first move has no U-turn penalty. Fast mode
evaluates the archived coefficient pairs with the Figure 3c Markov solver.
Full mode and `--recompute-efficiency` maximise the ratio of summed shortest
distances to summed expected hitting times using sparse linear solves.
Both nonnegative weights have upper bounds 8, 16, 32 and 64 in successive
searches. Each uses differential evolution (seeds 0, 1, 2) and bounded
Nelder–Mead refinement. The winning policy is evaluated independently with
the Figure 3c solver. The best efficiencies found can exceed the values
on the plotted Figure 3c grid. These are numerical estimates.

Under `outputs/stats/`, `path_efficiency_subject_day.csv` contains 336 mouse-days,
`path_efficiency_daily.csv` contains all 42 plotted means, intervals and benchmarks,
and `path_efficiency_policies.csv` gives the weights and efficiencies.
Parity checks compare the first two files and `path_efficiency_maxima.tex`
with [manuscript exports](scripts/reference_manuscript_stats/) from the corrected
Figure S5 analysis. Several weights can yield the same efficiency to numerical
precision, so the checks compare performance rather than requiring identical weights.

The manuscript panel used Matplotlib 3.10.3. The locked environment uses
3.11.2, which can change text extents and the tight crop by a pixel. Use
the numerical checks above when comparing across rendering environments.

### Pilot-Only HBI Sensitivity Analysis (Figure S7 and Table S3)

The pilot-only fit uses the same seven candidate models, feature scaling, and
priors as the main analysis. Fast mode reads the packaged results for eight
pilot mice at `src/gridmaze_release/pilot_hbi_reference.json`, which records
the archive checksum and subject order. It writes the group and individual
weights in `figS7_hbi_pilot_parameters` and exports the model comparison and
LaTeX rows under `outputs/stats/`. Figure S7 labels the pilot mice with teal
ticks. Table S3 follows Table S1's three-decimal display.

The figure and table use `all_r_1` initialization, as in the main analysis.
Full mode and `--refit-hbi` refit both the pilot and main data using this
initialization and the optimizer tolerances described below.
The reference records the separate `cluster_r` check, which converged to a
Model 4 solution with a variational bound 6.55 log units below the primary
Model 6 solution. The analysis archive holds the subject order and validation
for this check.
From the published trajectories, the primary refit matched all seven
protected exceedance probabilities and the group means within
$3.44 \times 10^{-8}$. The portable initialization check also reproduced
the Model 4 solution and the 6.55 log-unit difference.

### Directional Posterior Contrasts

`summarize_hbi_directional_posteriors` in
[`src/gridmaze_release/modeling.py`](src/gridmaze_release/modeling.py) (called
via `reproduce_hbi_directional_posteriors` in
[`scripts/reproduce_all.py`](scripts/reproduce_all.py)) evaluates within-cohort
pairwise directional posterior contrasts separately from the independent
main-experiment and pilot-experiment Model 6 HBI posteriors without pooling the
two cohorts into a single group distribution. For each cohort
$c \in \{\mathrm{main}, \mathrm{pilot}\}$, it evaluates the pairwise contrasts
(`Structure > Vector` and `Structure × experience > Vector × experience`) from
the marginal Student-$t$ group-mean posteriors (`nk = 9`, location `a`, scale
`he`) via deterministic one-dimensional numerical quadrature
(`scipy.integrate.quad`, absolute error $< 10^{-9}$) under HBI's factorised
group posterior. Both fast mode and `--refit-hbi` / full mode export
`outputs/stats/hbi_directional_posteriors.csv`, which backs the values reported
inline in Results and is verified by `scripts/verify_parity.py`.

### Note on Figure 5c Posterior Predictive Resimulation

In `--mode fast`, Figure 5c reads the archived posterior-predictive excess-step
summaries for 1,000 draw sets across eight mice. The archive is byte-identical
to the pinned analysis copy and reproduces the manuscript curves and 95%
predictive intervals. Its checksum is recorded in
[`data/CHECKSUMS.sha256`](data/CHECKSUMS.sha256).

With `--resimulate-posterior`, a Numba kernel generates uncapped trajectories
from the winning model with experience accumulated within each maze, using
canonical Maze B and matching the archived parameter draws and seeds.
Neighbor iteration order can differ between the JSON reconstruction and the
original NetworkX graphs. This produced differences of about 0.01 excess
steps across 1,000 replicates on mazes other than the fully connected maze.

### Note on Stage-1 HBI Optimizer Tolerances (`--refit-hbi`)

In v1.0.0 (`pycbm@v1.0.0-gridmaze` with `tol=1e-12`), running `--refit-hbi` printed `1 / 2 initializations failed.` 16 times during HBI iterations because SciPy `L-BFGS-B` applied `tol=1e-12` to both `ftol` and `gtol`, causing warm starts (the previous subject estimate, tried second) to stall at step 0 where the remaining objective reduction was below one float64 increment at the ~25,000 objective scale. Even in v1.0.0, tracing the audited fit confirmed that the alternate start (the group-prior mean, tried first) passed all gradient and Hessian checks in all 16 affected updates and all 448 HBI updates completed with zero prior substitutions.

In v1.0.1, `pycbm` is updated to `v1.0.1-gridmaze` and `src/gridmaze_release/modeling.py` sets separate tolerances (`ftol=1e-12`, `gtol=1e-4`), eliminating all failed starts (0 / 1,400 failed starts across Laplace, HBI, and null HBI; zero prior substitutions) while reproducing Table S1 exactly (Model 6 group means within $3.4 \times 10^{-13}$, $\text{PXP} = 0.989177$).

## Expected Runtimes (CPU-only, 8 cores)

| Command | Scope | Typical runtime |
|---|---|---|
| `pixi run test` | Integrity, checksums, maze decoding, unit tests | ~5 s |
| `pixi run reproduce-fast` | All empirical stats, ANOVAs, within-day slopes, and all numerical figures | ~2–3 min |
| `pixi run verify-parity` | Full checksum + exact numerical parity audit | ~3 s |
| `python scripts/reproduce_all.py --recompute-efficiency` | Re-run the four Figure S5 policy searches | ~2 min |
| `python scripts/reproduce_all.py --recompute-gp` | Recompute Figure 3c exact Markov-chain GP surfaces | ~2–4 min |
| `python scripts/reproduce_all.py --refit-hbi` | Refit both sets of seven Stage-1 Laplace and HBI models | Varies with CPU |
| `python scripts/reproduce_all.py --resimulate-indices` | Re-run 200 × 5,000 Numba index simulations + KDE contours | ~3–6 min |
| `python scripts/reproduce_all.py --resimulate-posterior` | Re-run 1,000 × 8 Numba uncapped posterior-predictive trajectories | ~1–2 min |
