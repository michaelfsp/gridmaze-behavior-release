# Flexible route planning and rapid structure learning by mice in complex environments — Public Data and Analysis Code

This repository contains the FAIR public behavioral dataset, maze-optimisation dataset, and portable analysis code accompanying the manuscript:

> **Flexible route planning and rapid structure learning by mice in complex environments**
> Michael Pereira, Beatriz S. Godinho, Christian K. Machens, Rui M. Costa, and Thomas Akam

Code version **v1.0.2** adds Figure S5 (path efficiency) and the four benchmark
macros, renumbering within-day excess steps and pilot HBI to Figures S6 and S7.
For this manuscript revision, use tag `v1.0.2` with dataset v1.0.0 (tag `v1.0.1`
reproduces the previous revision, before the path-efficiency panel was added).
See the [changelog](CHANGELOG.md) and [reproduction guide](REPRODUCIBILITY.md).

## Companion Repositories and Data Archive

- **Curated FAIR dataset (Zenodo, CC BY 4.0)**: <https://doi.org/10.5281/zenodo.24752098>
- **Maze graph & analysis library (`mazex`)**: <https://github.com/michaelfsp/mazeX> (pinned to tag `v1.0.0-gridmaze`)
- **Hierarchical Bayesian Inference library (`pycbm`)**: <https://github.com/michaelfsp/pycbm> (pinned to tag `v1.0.1-gridmaze`)
- **Grid-maze open-source hardware designs**: <https://github.com/pyControl/hardware/tree/master/GridMaze>

## Repository Layout

- `data/` — Open, non-proprietary FAIR datasets (`behavior_steps.csv.gz`, `pretraining_sessions.csv`, `maze_graphs.json`, `maze_search_ensemble.csv.gz`), SHA-256 integrity manifest (`data/CHECKSUMS.sha256`), and precomputed derived caches (`data/derived/`) for fast reproduction. See [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md).
- `src/gridmaze_release/` — Portable Python package implementing data loading, feature standardization, statistical testing, HBI conditional-logit model fitting, posterior predictive simulation, strategy-index simulation, maze-optimisation analysis, and figure generation.
- `scripts/reproduce_all.py` — Master CLI to reproduce all manuscript statistics, tables, and numerical figure panels in either `--mode fast` or `--mode full`.
- `scripts/verify_parity.py` — Checks dataset SHA-256 digests, numerical parity for the reference CSVs, and exact values for the checked LaTeX macros and table rows.
- `tests/` — Automated integrity, unit, and parity-checker test suite.

## Quickstart

### Option 1: Using Pixi (recommended)

```bash
pixi install --frozen
pixi run test
pixi run reproduce-fast
pixi run verify-parity
```

### Option 2: Using Python (`venv` / `conda` + `pip`)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
pytest -q
python scripts/reproduce_all.py --mode fast
python scripts/verify_parity.py
```

If you downloaded the `data/` archive separately from Zenodo (<https://doi.org/10.5281/zenodo.24752098>), unpack `gridmaze-behavior-dataset-v1.0.0.tar.gz` and set `GRIDMAZE_DATA_DIR=/path/to/unpacked/data` before running any script.

## Reproduction Modes

- **Fast mode** (`python scripts/reproduce_all.py --mode fast`, a few minutes on CPU): recomputes all empirical behavioral summaries, dataset counts, repeated-measures ANOVAs, optimal-choice tests, empirical strategy indices, within-day local-linear curves and Holm-adjusted slope tests (Table S2), re-evaluates the four archived Figure S5 policies on the public graphs, and renders all numerical figure panels using the bundled derived HBI fits, GP surfaces, posterior-predictive draws, and dense KDE contours.
- **Full mode** (`python scripts/reproduce_all.py --mode full`): recomputes everything from scratch, including the 7-model Laplace + HBI fits for the main and pilot analyses (Tables S1 and S3; Figures 5b and S7; inline Model 6 directional posterior contrasts), 1,000×8 posterior-predictive trajectory simulations (Figure 5c), 4×128 Sobol exact Markov-chain GP path-efficiency surfaces (Figure 3c), the four Figure S5 policy searches, and 200×5,000 fixed-anti-backward strategy-index KDE simulations (Figures 2d, 4d). Individual stages can also be recomputed selectively via `--recompute-efficiency`, `--refit-hbi`, `--recompute-gp`, `--resimulate-indices`, and `--resimulate-posterior`.

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for exact figure/table mapping and runtime notes.

## Manuscript Figure and Table Mapping

| Manuscript item | Generated output(s) |
|---|---|
| Figure 2a–d (Pilot experiment) | `outputs/figures/fig2a_exp1_trial_counts.*`, `fig2b_exp1_excess_steps.*`, `fig2c_exp1_optimal_choice_rate.*`, `fig2d_exp1_strategy_indices.*` |
| Figure 3a–c (Maze optimisation) | `outputs/figures/fig3a_maze_search_pointcloud.*`, `fig3b_maze_layouts_centrality.*`, `fig3c_gp_path_efficiency_row.*` |
| Figure 4a–d (Main experiment) | `outputs/figures/fig4a_exp2_trial_counts.*`, `fig4b_exp2_excess_steps.*`, `fig4c_exp2_optimal_choice_rate.*`, `fig4d_exp2_strategy_indices.*` |
| Figure 5b (Group-mean posteriors and individual weights) | `outputs/figures/fig5b_hbi_winning_parameters.*` |
| Figure 5c (Posterior predictive learning curves) | `outputs/figures/fig5c_posterior_predictive_excess_steps.*` |
| Figure S1 (Pretraining) | `outputs/figures/figS1_pretraining.*` |
| Figure S2 (Top informative mazes) | `outputs/figures/figS2_top_informative_mazes.*` |
| Figure S3 (Egocentric turning / U-turns) | `outputs/figures/figS3_egocentric_polar_summary.*` |
| Figure S5 (Path efficiency) | `outputs/figures/figS5_path_efficiency.*`, `outputs/stats/path_efficiency_{subject_day,daily,policies}.csv`, `outputs/stats/path_efficiency_maxima.tex` |
| Figure S6 (Within-day excess steps) | `outputs/figures/figS6_within_day_excess_steps.*` |
| Figure S7 (Pilot-only HBI component weights) | `outputs/figures/figS7_hbi_pilot_parameters.*` |
| Table S1 (Stage-1 HBI model comparison) | `outputs/stats/model_comparison_stage1.csv`, `model_comparison_stage1_rows.tex` |
| Table S2 (Within-day slope tests) | `outputs/stats/exp2_within_day_raw_slopes_panel_tests.csv`, `exp2_within_day_raw_slopes_macros.tex` |
| Table S3 (Pilot-only HBI model comparison) | `outputs/stats/model_comparison_pilot.csv`, `model_comparison_pilot_rows.tex` |
| Model 6 directional posterior contrasts (inline in Results) | `outputs/stats/hbi_directional_posteriors.csv` |
| Inline Results statistics & ANOVAs | `outputs/stats/results_claim_stats.tex` and accompanying CSVs in `outputs/stats/` |

Apparatus photographs and schematic panels (Figure 1, Figure 5a, Figure S4)
are in the manuscript repository alongside the final multi-panel SVGs and
LaTeX source. The release generates the numerical panels. The manuscript
provenance records the templates, approved exports, and assembly commands.

## Licenses

- **Code** (`src/`, `scripts/`, `tests/`): [GNU General Public License v3.0 (GPL-3.0)](LICENSE) (matching the external companion dependencies `mazex` and `pycbm`).
- **Data** (`data/`): [CC-BY-4.0](DATA_LICENSE).
- Figure 5b bundles Open Sans Semibold Italic under the Apache 2.0 license. [Font license](src/gridmaze_release/fonts/OpenSans-LICENSE.txt)
