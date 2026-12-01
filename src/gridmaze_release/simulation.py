"""Posterior predictive simulations for the winning HBI choice model (Figure 5c)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from numba import njit
import numpy as np
import pandas as pd

from .data import LoadedStudyData, MAZE_ORDER
from .features import (
    empirical_choice_set_feature_std,
    euclidean_advantage_fun,
    idx,
    native_feature_assembly,
    retrieve_single_features,
)
from .modeling import STAGE1_SUBSETS, load_or_fit_stage1_hbi
from .paths import derived_dir

N_DRAW_SETS = 1000
BASE_N_DRAW_SETS = 16
RANDOM_SEED = 7
DIRECTIONS = (">", "^", "<", "v")
PARAMETERS = [
    "antibackward",
    "euclidean",
    "maze_step_log_count*euclidean",
    "optimal",
    "maze_step_log_count*optimal",
]


@dataclass
class _Schedule:
    trials: np.ndarray
    maze_days: pd.DataFrame
    trial_day_index: np.ndarray
    experience: np.ndarray


def _cardinal_direction(loc: tuple[int, int], next_loc: tuple[int, int]) -> str:
    dx, dy = next_loc[0] - loc[0], next_loc[1] - loc[1]
    if dx == -1 and dy == 0:
        return "<"
    if dx == 1 and dy == 0:
        return ">"
    if dx == 0 and dy == -1:
        return "v"
    if dx == 0 and dy == 1:
        return "^"
    raise ValueError(f"Non-adjacent transition: {loc} -> {next_loc}")


def _subject_posterior_draws(
    cbm: dict, model_index: int, n_subjects: int, n_params: int, rng
) -> np.ndarray:
    qh = cbm["math"]["qhquad"]
    theta = np.asarray(qh["theta"][model_index], dtype=float)
    if theta.shape == (n_params, n_subjects):
        theta = theta.T
    var = np.asarray(qh["Ainvdiag"][model_index], dtype=float)
    if var.shape == (n_params, n_subjects):
        var = var.T
    return theta + rng.normal(size=theta.shape) * np.sqrt(np.maximum(var, 0.0))


def _subject_multiplier_stats(subject_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    choice_df = subject_df[subject_df["n_available_nodes"] > 1]
    vals = np.log(choice_df["maze_step_count"].astype(float) + 1.0)
    stats_by_maze = {}
    for maze_name, group in pd.DataFrame(
        {
            "maze_name": choice_df["maze_name"].astype(str).to_numpy(),
            "val": vals.to_numpy(),
        }
    ).groupby("maze_name", sort=False):
        uniq = np.sort(np.unique(group["val"].to_numpy(dtype=float)))
        std = float(uniq.std()) or 1.0
        stats_by_maze[str(maze_name)] = {"mean": float(uniq.mean()), "std": std}
    return stats_by_maze


def _subject_choice_feature_stats(
    subject_df: pd.DataFrame, study: LoadedStudyData
) -> dict[str, float]:
    with native_feature_assembly():
        feat_df = retrieve_single_features(
            subject_df, ["euclidean", "optimal"], study.mazes_dic, study.prior_dict
        )
    return {
        name: empirical_choice_set_feature_std(feat_df.loc[:, idx["vals", name, :]])
        for name in ("euclidean", "optimal")
    }


def _build_geometry_arrays(
    mazes_dic: dict, mazes: list[str], node_index: dict[tuple[int, int], int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute unit-scale centered choice features and graph topology arrays."""
    n_mazes, n_nodes = len(mazes), len(node_index)
    degree = np.zeros((n_mazes, n_nodes), dtype=np.int64)
    neighbors = np.zeros((n_mazes, n_nodes, 4), dtype=np.int64)
    headings = np.zeros_like(neighbors)
    distances = np.zeros((n_mazes, n_nodes, n_nodes), dtype=np.int64)
    features = np.zeros((n_mazes, n_nodes, n_nodes, 4, 2), dtype=np.float64)

    for maze_id, name in enumerate(mazes):
        maze = mazes_dic[name]
        for location, loc_id in node_index.items():
            adjacent = list(maze.neighbors(location))
            degree[maze_id, loc_id] = len(adjacent)
            for col, node in enumerate(adjacent):
                neighbors[maze_id, loc_id, col] = node_index[node]
                headings[maze_id, loc_id, col] = DIRECTIONS.index(
                    _cardinal_direction(location, node)
                )
            for goal, goal_id in node_index.items():
                distances[maze_id, loc_id, goal_id] = maze.distances_dictionary[location][goal]
                if goal == location or len(adjacent) < 2:
                    continue
                euc_raw = euclidean_advantage_fun(location, goal, maze)
                euc_centered = euc_raw - euc_raw.mean()
                opt_set = set(maze.optimal_choice_dic[location][goal])
                opt_raw = np.array([1.0 if n in opt_set else 0.0 for n in adjacent], dtype=float)
                opt_centered = opt_raw - opt_raw.mean()
                features[maze_id, loc_id, goal_id, : len(adjacent), 0] = euc_centered
                features[maze_id, loc_id, goal_id, : len(adjacent), 1] = opt_centered

    return degree, neighbors, headings, distances, features


def _prepare_schedule(
    subject_df: pd.DataFrame,
    mazes: list[str],
    node_index: dict[tuple[int, int], int],
) -> _Schedule:
    sort_cols = ["maze_name", "maze_day", "session_trial_count", "trial_step_count"]
    rows = []
    for (maze_name, maze_day, stc), grp in subject_df.sort_values(sort_cols).groupby(
        ["maze_name", "maze_day", "session_trial_count"], sort=False
    ):
        first = grp.iloc[0]
        rows.append(
            {
                "maze_name": str(maze_name),
                "maze_day": int(maze_day),
                "session_trial_count": int(stc),
                "experiment_day": int(first["experiment_day"]),
                "goal": tuple(first["goal"]),
                "start_location": tuple(first["location"]),
                "start_heading": str(first["heading"]),
            }
        )
    trials = pd.DataFrame(rows)
    trials = trials.loc[trials["start_location"].ne(trials["goal"])].reset_index(drop=True)

    stats = _subject_multiplier_stats(subject_df)
    experience = np.zeros((len(mazes), 2), dtype=np.float64)
    for maze_name, values in stats.items():
        experience[mazes.index(maze_name)] = (values["mean"], 2.0 * values["std"])

    heading_index = {heading: i for i, heading in enumerate(DIRECTIONS)}
    trial_states = np.array(
        [
            (
                mazes.index(row.maze_name),
                node_index[row.start_location],
                node_index[row.goal],
                heading_index.get(row.start_heading, 4),
            )
            for row in trials.itertuples(index=False)
        ],
        dtype=np.int64,
    )
    keys = trials[["maze_name", "experiment_day"]].assign(
        maze_name=trials["maze_name"].replace({"maze2_mod": "maze2"})
    )
    day_index, days = pd.factorize(pd.MultiIndex.from_frame(keys))
    day_labels = days.to_frame(index=False, name=["maze_name", "experiment_day"])
    return _Schedule(trial_states, day_labels, day_index, experience)


@njit(nogil=True)
def _simulate_excess_steps(
    trials: np.ndarray,
    experience: np.ndarray,
    degree: np.ndarray,
    neighbors: np.ndarray,
    headings: np.ndarray,
    distances: np.ndarray,
    features: np.ndarray,
    params: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Roll out the five-term winning policy and return excess steps per trial."""
    maze_steps = np.zeros(len(degree), dtype=np.int64)
    excess = np.empty(len(trials), dtype=np.int64)
    scores = np.empty(4, dtype=np.float64)
    for trial_index in range(len(trials)):
        maze, start, goal, heading = trials[trial_index]
        location = start
        start_count = maze_steps[maze]
        while location != goal:
            count = degree[maze, location]
            chosen = 0
            if count > 1:
                log_steps = np.log(float(maze_steps[maze]) + 1.0)
                step_z = (log_steps - experience[maze, 0]) / experience[maze, 1]
                backward = (heading + 2) % 4 if heading < 4 else -1
                largest = -np.inf
                for action in range(count):
                    euclidean = features[maze, location, goal, action, 0]
                    optimal = features[maze, location, goal, action, 1]
                    anti = 0.0 if headings[maze, location, action] == backward else 1.0
                    score = (
                        anti * params[0]
                        + euclidean * params[1]
                        + step_z * euclidean * params[2]
                        + optimal * params[3]
                        + step_z * optimal * params[4]
                    )
                    scores[action] = score
                    if score > largest:
                        largest = score
                total = 0.0
                for action in range(count):
                    total += np.exp(scores[action] - largest)
                    scores[action] = total
                threshold = rng.random() * total
                while chosen < count - 1 and threshold >= scores[chosen]:
                    chosen += 1
            heading = headings[maze, location, chosen]
            location = neighbors[maze, location, chosen]
            maze_steps[maze] += 1
        excess[trial_index] = maze_steps[maze] - start_count - distances[maze, start, goal]
    return excess


def _summarize_trials(schedule: _Schedule, excess: np.ndarray) -> pd.DataFrame:
    counts = np.bincount(schedule.trial_day_index)
    sums = np.bincount(schedule.trial_day_index, weights=excess)
    return schedule.maze_days.assign(excess_steps=sums / counts)


def _draw_parameters_and_seeds(
    cbm: dict,
    winner: int,
    subject_names: list[str],
    n_replicates: int,
) -> list[tuple[int, str, np.ndarray, int]]:
    """Draw subject posterior parameters and RNG seeds matching the archived 1,000-replicate run."""
    rng = np.random.default_rng(RANDOM_SEED)
    n_subjects = len(subject_names)
    n_params = len(PARAMETERS)
    n_base = min(BASE_N_DRAW_SETS, n_replicates)

    base_values = np.concatenate(
        [
            _subject_posterior_draws(cbm, winner, n_subjects, n_params, rng)
            for _ in range(n_base)
        ]
    )
    base_seeds = rng.integers(
        0, np.iinfo(np.uint32).max, size=len(base_values), dtype=np.uint32
    )
    rows: list[tuple[int, str, np.ndarray, int]] = []
    for idx_row, (vals, seed) in enumerate(zip(base_values, base_seeds)):
        draw_id = idx_row // n_subjects
        name = subject_names[idx_row % n_subjects]
        rows.append((draw_id, name, vals, int(seed)))

    for draw_id in range(n_base, n_replicates):
        vals_mat = _subject_posterior_draws(cbm, winner, n_subjects, n_params, rng)
        seeds = rng.integers(
            0, np.iinfo(np.uint64).max, size=n_subjects, dtype=np.uint64
        )
        for name, vals, seed in zip(subject_names, vals_mat, seeds):
            rows.append((draw_id, name, vals, int(seed)))

    return rows


def load_or_run_posterior_predictive(
    study: LoadedStudyData,
    resimulate: bool = False,
    workers: int = 8,
    hbi_task_dir: Path | None = None,
    n_replicates: int = N_DRAW_SETS,
) -> pd.DataFrame:
    """Load precomputed Figure 5c posterior-predictive excess steps or resimulate from scratch."""
    cache_path = derived_dir() / "posterior_predictive/subject_draw_excess_steps.csv.gz"
    if not resimulate and cache_path.exists():
        return pd.read_csv(cache_path, float_precision="round_trip")

    cbm, _ = load_or_fit_stage1_hbi(study, task_dir=hbi_task_dir, refit=False)
    pep = np.asarray(cbm["output"]["protected_exceedance_prob"], dtype=float).reshape(-1)
    winner = int(np.nanargmax(pep))
    param_names = STAGE1_SUBSETS[winner]
    if param_names != PARAMETERS:
        raise ValueError(f"Unexpected winning parameter set: {param_names}")

    subjects = study.super_dfs_exp2
    subject_names = [str(s["subject"].iloc[0]) for s in subjects]
    mazes = sorted(
        study.steps_filtered.loc[study.steps_filtered["exp_iter"].eq(2), "physical_maze_name"]
        .astype(str)
        .unique()
    )
    nodes = sorted(study.mazes_dic[mazes[0]].nodes())
    node_index = {node: i for i, node in enumerate(nodes)}
    degree, neighbors, headings, distances, base_features = _build_geometry_arrays(
        study.mazes_dic, mazes, node_index
    )

    prepared: dict[str, tuple[tuple[_Schedule, tuple], tuple[_Schedule, tuple]]] = {}
    for name, subject in zip(subject_names, subjects):
        stats = _subject_choice_feature_stats(subject, study)
        scales = np.array([2.0 * stats["euclidean"], 2.0 * stats["optimal"]], dtype=np.float64)
        arrays = (degree, neighbors, headings, distances, base_features / scales)
        canonical_subject = subject.assign(
            maze_name=subject["maze_name"].astype(str).replace({"maze2_mod": "maze2"})
        )
        prepared[name] = (
            (_prepare_schedule(subject, mazes, node_index), arrays),
            (_prepare_schedule(canonical_subject, mazes, node_index), arrays),
        )

    draw_rows = _draw_parameters_and_seeds(cbm, winner, subject_names, n_replicates)

    def _run_subject_draw(item: tuple[int, str, np.ndarray, int]) -> pd.DataFrame:
        draw_id, name, params, seed = item
        day_summaries = []
        for schedule, arrays in prepared[name]:
            excess = _simulate_excess_steps(
                schedule.trials,
                schedule.experience,
                *arrays,
                params,
                np.random.default_rng(seed),
            )
            day_summaries.append(_summarize_trials(schedule, excess))
        reference, canonical = day_summaries
        combined = pd.concat(
            [
                reference.loc[reference["maze_name"].ne("maze2")],
                canonical.loc[canonical["maze_name"].eq("maze2")],
            ],
            ignore_index=True,
        )
        return combined.assign(
            source="posterior_predictive",
            draw_id=int(draw_id),
            exp_iter=2,
            subject=f"sim_exp2_{draw_id:02d}_{name}",
        )

    # Trigger Numba JIT compilation on the main thread before fanning out.
    outputs = [_run_subject_draw(draw_rows[0])]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        outputs.extend(pool.map(_run_subject_draw, draw_rows[1:]))
    sim_df = pd.concat(outputs, ignore_index=True)

    # Empirical overlay (known-heading steps, matching the fitted dataset)
    emp = study.steps_filtered.loc[study.steps_filtered["exp_iter"].eq(2)].copy()
    emp["maze_name"] = emp["maze_name"].astype(str)
    exp_day_offset = {}
    cum = 0
    for m in MAZE_ORDER:
        exp_day_offset[m] = cum
        cum += len(study.experiment_days[m])
    emp["experiment_day"] = emp["maze_day"] + emp["maze_name"].map(exp_day_offset)
    emp_trials = (
        emp.groupby(
            ["maze_name", "subject", "experiment_day", "session_trial_count"],
            observed=True,
        )
        .agg(n_steps=("choice_was_optimal", "count"), d0=("geodesic_dist_goal", "first"))
        .reset_index()
    )
    emp_trials["excess_steps"] = emp_trials["n_steps"] - emp_trials["d0"]
    emp_summary = (
        emp_trials.groupby(["maze_name", "subject", "experiment_day"], observed=True)[
            "excess_steps"
        ]
        .mean()
        .reset_index()
        .assign(source="empirical", draw_id=0, exp_iter=2)
    )
    cols = [
        "source",
        "draw_id",
        "exp_iter",
        "maze_name",
        "subject",
        "experiment_day",
        "excess_steps",
    ]
    return pd.concat([emp_summary[cols], sim_df[cols]], ignore_index=True)
