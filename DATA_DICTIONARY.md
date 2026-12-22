# Data Dictionary

All primary datasets are stored in non-proprietary, open formats (CSV / gzipped CSV, JSON, and NumPy NPZ) under `data/` and verified by SHA-256 checksums in `data/CHECKSUMS.sha256`.

## 1. `data/behavior_steps.csv.gz`

Step-by-step goal-directed navigation trajectories for all 16 mice across Experiment 1 (Pilot, 8 mice, 9 sessions on `original`) and Experiment 2 (Main, 8 mice, 42 sessions across `fully`, `original`, `maze1`, and `maze2`). Contains **558,175** rows (all unfiltered transitions; **557,934** transitions with known incoming heading `heading != 'o'`).

| Column | Type | Description |
|---|---|---|
| `row_id` | int64 | Unique sequential row identifier (0-indexed). |
| `exp_iter` | int8 | Experiment identifier: `1` = Pilot experiment (2014), `2` = Main experiment (2019). |
| `subject` | string | Animal identifier (`4I`–`5IV` in Exp 1; `10I`–`12III` in Exp 2). |
| `date` | string | Session calendar date (`YYYY-MM-DD`). |
| `experiment_day` | int16 | Chronological day within the experiment (`1`–`9` in Exp 1; `1`–`42` in Exp 2). |
| `maze_day` | int16 | Day index within the current maze topology (`1`–`9` Exp 1; `1`–`10` or `1`–`12` Exp 2). |
| `physical_maze_name` | string | Exact physical maze topology encountered during recording (`fully`, `original`, `maze1`, `maze2`, or `maze2_mod`). Used for all graph-distance, choice-feature, and strategy-index calculations. |
| `maze_name` | string | Reporting maze label (`maze2_mod` pooled under `maze2`). |
| `session_trial_count` | int32 | Zero-indexed completed trial number within the session. |
| `trial_step_count` | int32 | Zero-indexed step number within the trial. |
| `session_step_count` | int32 | Zero-indexed step number within the session. |
| `time_ms` | float64 | Step start timestamp (milliseconds from session clock origin). |
| `time_next_step_ms` | float64 | Arrival timestamp at the chosen next tower (milliseconds). |
| `step_duration_ms` | float64 | Step duration (`time_next_step_ms - time_ms`, milliseconds). |
| `trial_delay_period_ms` | float64 | Inter-trial / cue-delay duration preceding trial start (milliseconds). |
| `location_x`, `location_y` | int8 | Current tower grid coordinates on the 6×6 grid (`0`–`5`). |
| `goal_x`, `goal_y` | int8 | Visually cued goal tower grid coordinates (`0`–`5`). |
| `choice_x`, `choice_y` | int8 | Next tower chosen by the mouse (`0`–`5`, cardinally adjacent to `location`). |
| `heading` | string | Incoming movement heading into `location`: `^` (+y), `v` (-y), `>` (+x), `<` (-x), or `o` (unknown/undefined at trial start). |
| `cardinal_choice` | string | Cardinal direction of chosen transition: `N` (+y), `S` (-y), `E` (+x), `W` (-x). |
| `maze_trial_count` | int32 | Cumulative trial count experienced by the subject on this physical maze prior to this step. |
| `maze_step_count` | int32 | Cumulative step count experienced by the subject on this physical maze prior to this step. |
| `maze_loc_count` | int32 | Cumulative visits to `location` on this physical maze prior to this step. |
| `maze_goal_count` | int32 | Cumulative trials with `goal` on this physical maze prior to this step. |
| `maze_loc_goal_count` | int32 | Cumulative visits to `(location, goal)` on this physical maze prior to this step. |
| `trial_loc_count` | int32 | Prior visits to `location` within the current trial. |

## 2. `data/pretraining_sessions.csv`

Subject-day pretraining metrics derived from microcontroller poke logs (224 session rows across Pilot days 1–11 and Main days 1–17; reproduces Figure S1 and pretraining statistics in Results).

| Column | Type | Description |
|---|---|---|
| `exp_iter` | int | Experiment identifier (`1` = Pilot, `2` = Main). |
| `controller` | string | Hardware controller (`arduino` in Pilot, `pycontrol` in Main). |
| `subject` | string | Animal identifier. |
| `date` | string | Calendar date (`YYYY-MM-DD`). |
| `pretraining_day` | int | Sequential pretraining session day index. |
| `calendar_pretraining_day` | int | Calendar day offset from first pretraining day (reveals rest-day gaps in Main). |
| `n_trials` | int | Completed rewarded trials in the session. |
| `n_wrong_pokes` | float | Collapsed non-goal port entries (consecutive pokes at the same port collapsed; leading reward-consumption run and terminal rewarded run excluded). |
| `wrong_pokes_per_trial` | float | `n_wrong_pokes / n_trials`. |
| `n_goal_ports` | int | Number of distinct goal ports visited during the session. |
| `n_active_ports` | float | Number of active ports in the pretraining maze (`4` or `7` in Pilot; `6` in Main). |

## 3. `data/maze_graphs.json`

Complete specification of all five physical 6×6 maze graphs (`fully`, `original`, `maze1`, `maze2`, `maze2_mod`), canonical node/edge orderings, prior-maze mapping, canonical 60-edge grid bit-ordering for `maze_search_ensemble.csv.gz`, and experiment day schedules.

## 4. `data/maze_search_ensemble.csv.gz`

All **170,000** connected 6×6 random maze layouts sampled across 17 edge counts (`35`–`50`, `55`; 10,000 mazes per edge count) for maze optimisation (Figure 3a and Supplementary Figure S2).

| Column | Type | Description |
|---|---|---|
| `maze_id` | int32 | Sequential index (`0`–`169999`). |
| `n_edges` | int16 | Number of walkways (edges) in the maze. |
| `edge_mask` | uint64 | 60-bit mask encoding exact maze edges against `canonical_grid_edges` in `maze_graphs.json`. |
| `fraction_informative_states` | float64 | Fraction of informative states under the Euclidean-reduction vector-navigation rule. |
| `betweenness_inv_vmr` | float64 | Betweenness centrality flatness (`mean / variance` across the 36 nodes). |

## 5. `data/derived/`

Precomputed inputs used by `--mode fast`. Full mode recomputes the underlying
analyses. Reference tables preserve the approved manuscript values for parity
checks.

- `gp_path_efficiency_surfaces.npz` + `gp_path_efficiency_meta.json` — Figure 3c GP path-efficiency grids (`120 × 120` per maze).
- `hbi_stage1/` — Stage-1 7-model Laplace and HBI fits (Table S1, Figure 5b). The winning model's stored group and subject posteriors supply the revised panel starting in code v1.0.1. See the [Figure 5b reproduction guide](REPRODUCIBILITY.md#figure-5b-group-mean-posteriors-and-individual-weights).
- `posterior_predictive/` — Posterior-predictive excess-step summaries from uncapped simulations for 1,000 draw sets across eight mice (Figure 5c). The simulations use the canonical graph for Maze B.
- `strategy_indices/` — Settings, reference session totals, and 200-weight × 5,000-session full-plane 95% KDE contour geometry (Figures 2d, 4d).
- `reference_manuscript_stats/` — Published manuscript CSV tables and LaTeX macro files checked by `scripts/verify_parity.py`.

Code v1.0.2 also bundles the
[pilot HBI fit reference](src/gridmaze_release/pilot_hbi_reference.json) and
[Table S3, directional-contrast, and Figure S5 references](scripts/reference_manuscript_stats/).
These supplement the v1.0.0 dataset. The
[reproduction guide](REPRODUCIBILITY.md#manuscript-revision) records their
source analysis revisions.
