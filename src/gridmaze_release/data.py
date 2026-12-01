"""Load the public FAIR datasets and reconstruct canonical maze & step tables."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import mazex as mx
import networkx as nx
import numpy as np
import pandas as pd

from .paths import data_dir

MAZE_ORDER = ["fully", "original", "maze1", "maze2"]
MAZE_DISPLAY_NAMES = {
    "fully": "fully",
    "original": "original",
    "maze1": "maze A",
    "maze2": "maze B",
}
DEFAULT_COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
]
MAZE_PALETTE = {name: DEFAULT_COLORS[i] for i, name in enumerate(MAZE_ORDER)}


@dataclass
class LoadedStudyData:
    """Container holding the canonical maze graphs, schedules, and step tables."""

    metadata: dict[str, Any]
    mazes_dic: dict[str, mx.SquareMaze]
    prior_dict: dict[str, mx.SquareMaze | None]
    experiment_days: dict[str, list[list[str]]]
    mice_exp1: list[str]
    mice_exp2: list[str]
    steps_unfiltered: pd.DataFrame
    steps_filtered: pd.DataFrame
    super_dfs_exp2: list[pd.DataFrame]
    infodf: pd.DataFrame


def load_maze_metadata(root: Path | None = None) -> dict[str, Any]:
    path = (root or data_dir()) / "maze_graphs.json"
    return json.loads(path.read_text())


def build_mazes_from_metadata(
    meta: dict[str, Any],
) -> tuple[dict[str, mx.SquareMaze], dict[str, mx.SquareMaze | None]]:
    """Construct mazex SquareMaze graphs with canonical node and edge ordering."""
    grid_size = int(meta.get("grid_size", 6))
    mazes_dic: dict[str, mx.SquareMaze] = {}
    for name, graph in meta["graphs"].items():
        maze = mx.SquareMaze(grid_size)
        edges = [(tuple(u), tuple(v)) for u, v in graph["edges"]]
        maze.add_edges_from(edges)
        maze.name = name
        mazes_dic[name] = maze

    prior_dict: dict[str, mx.SquareMaze | None] = {
        name: (mazes_dic[prior] if prior is not None else None)
        for name, prior in meta["prior_maze"].items()
    }
    return mazes_dic, prior_dict


def decode_maze_bitmask(edge_mask: int, canonical_edges: list[tuple[tuple[int, int], tuple[int, int]]]) -> mx.SquareMaze:
    """Decode a 60-bit canonical grid edge mask back into a mazex SquareMaze."""
    maze = mx.SquareMaze(6)
    mask = int(edge_mask)
    edges = [edge for bit, edge in enumerate(canonical_edges) if (mask >> bit) & 1]
    maze.add_edges_from(edges)
    return maze


def load_pretraining_sessions(root: Path | None = None) -> pd.DataFrame:
    path = (root or data_dir()) / "pretraining_sessions.csv"
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_maze_search_ensemble(root: Path | None = None) -> pd.DataFrame:
    path = (root or data_dir()) / "maze_search_ensemble.csv.gz"
    return pd.read_csv(path, dtype={"edge_mask": "uint64"})


def _compute_choice_is_revisit(group: pd.DataFrame) -> pd.Series:
    locations = group["location"].values
    choices = group["choice"].values
    result = np.zeros(len(group), dtype=np.uint8)
    visited = {locations[0]}
    for i in range(len(choices)):
        if choices[i] in visited:
            result[i] = 1
        visited.add(choices[i])
    return pd.Series(result, index=group.index)


def load_study_data(root: Path | None = None) -> LoadedStudyData:
    """Load behavior_steps.csv.gz and reconstruct exact step/graph features."""
    base = root or data_dir()
    meta = load_maze_metadata(base)
    mazes_dic, prior_dict = build_mazes_from_metadata(meta)

    exp2_days = {
        maze: [d.split("-") for d in days]
        for maze, days in meta["experiments"]["2"]["days_by_maze"].items()
    }
    mice_exp1 = list(meta["experiments"]["1"]["subjects"])
    mice_exp2 = list(meta["experiments"]["2"]["subjects"])

    raw = pd.read_csv(base / "behavior_steps.csv.gz")
    raw["date"] = pd.to_datetime(raw["date"])

    # Precompute neighbor lists, distances, optimal choices, and degrees per physical maze
    neighbors_map = {
        name: {node: list(maze.neighbors(node)) for node in maze.nodes()}
        for name, maze in mazes_dic.items()
    }
    dist_map = {name: maze.distances_dictionary for name, maze in mazes_dic.items()}
    opt_map = {name: maze.optimal_choice_dic for name, maze in mazes_dic.items()}
    deg_map = {name: dict(maze.degree) for name, maze in mazes_dic.items()}
    btwn_endp = {
        name: nx.betweenness_centrality(maze, endpoints=True)
        for name, maze in mazes_dic.items()
    }
    btwn_no_endp = {
        name: nx.betweenness_centrality(maze) for name, maze in mazes_dic.items()
    }

    @lru_cache(maxsize=None)
    def _step_geom(maze_name: str, loc: tuple[int, int], goal: tuple[int, int], heading: str, choice: tuple[int, int]):
        avail = neighbors_map[maze_name][loc]
        opt = opt_map[maze_name][loc][goal]
        g_dist = float(dist_map[maze_name][loc][goal])
        c_opt = 1 if choice in opt else 0
        g_delta = -1 if c_opt else 1
        all_g_deltas = [-1 if n in opt else 1 for n in avail]
        all_deg = [deg_map[maze_name][n] for n in avail]

        m_dist = mx.utils.manhattan_distance(loc, goal)
        e_dist = mx.utils.euclidian_distance(loc, goal)
        m_delta = mx.utils.manhattan_distance(choice, goal) - m_dist
        e_delta = mx.utils.euclidian_distance(choice, goal) - e_dist
        a_goal = mx.utils.angle_between_nodes(loc, choice, goal)
        a_head = mx.utils.angle_between_node_and_heading(loc, choice, heading)
        sa_head = mx.utils.signed_angle_between_node_and_heading(loc, choice, heading)

        all_m = [mx.utils.manhattan_distance(n, goal) - m_dist for n in avail]
        all_e = [mx.utils.euclidian_distance(n, goal) - e_dist for n in avail]
        all_ag = [mx.utils.angle_between_nodes(loc, n, goal) for n in avail]
        all_ah = [mx.utils.angle_between_node_and_heading(loc, n, heading) for n in avail]
        all_sah = [
            mx.utils.signed_angle_between_node_and_heading(loc, n, heading)
            for n in avail
        ]
        return (
            avail,
            opt,
            len(avail),
            g_dist,
            c_opt,
            g_delta,
            all_g_deltas,
            all_deg,
            m_dist,
            e_dist,
            m_delta,
            e_delta,
            a_goal,
            a_head,
            sa_head,
            all_m,
            all_e,
            all_ag,
            all_ah,
            all_sah,
        )

    locs = list(zip(raw["location_x"].to_numpy(int), raw["location_y"].to_numpy(int)))
    goals = list(zip(raw["goal_x"].to_numpy(int), raw["goal_y"].to_numpy(int)))
    choices = list(zip(raw["choice_x"].to_numpy(int), raw["choice_y"].to_numpy(int)))
    phys_names = raw["physical_maze_name"].astype(str).tolist()
    headings = raw["heading"].astype(str).tolist()

    computed = [
        _step_geom(m, loc, g, h, c)
        for m, loc, g, h, c in zip(phys_names, locs, goals, headings, choices)
    ]
    cols = list(zip(*computed))

    unfiltered = pd.DataFrame(
        {
            "date": raw["date"],
            "experiment_day": raw["experiment_day"].astype(np.int64),
            "maze_day": raw["maze_day"].astype(np.int64),
            "subject": raw["subject"].astype("string"),
            "time": raw["time_ms"].astype(np.float64),
            "time_next_step": raw["time_next_step_ms"].astype(np.float64),
            "maze_name": raw["physical_maze_name"].astype("string"),
            "location": locs,
            "goal": goals,
            "available_nodes": list(cols[0]),
            "choice": choices,
            "cardinal_choice": raw["cardinal_choice"].astype("string"),
            "optimal_choice": list(cols[1]),
            "heading": raw["heading"].astype("string"),
            "trial_step_count": raw["trial_step_count"].astype(np.int64),
            "session_step_count": raw["session_step_count"].astype(np.int64),
            "session_trial_count": raw["session_trial_count"].astype(np.int64),
            "step_duration": raw["step_duration_ms"].astype(np.float64),
            "geodesic_dist_goal": np.asarray(cols[3], dtype=np.float64),
            "choice_was_optimal": np.asarray(cols[4], dtype=np.int64),
            "geodesic_delta": np.asarray(cols[5], dtype=np.int64),
            "all_geodesic_deltas": list(cols[6]),
            "all_degree": list(cols[7]),
            "trial_delay_period": raw["trial_delay_period_ms"].astype(np.float64),
            "manhattan_delta": np.asarray(cols[10], dtype=np.int64),
            "euclidean_delta": np.asarray(cols[11], dtype=np.float64),
            "angle_to_goal": np.asarray(cols[12], dtype=np.float64),
            "angle_to_heading": np.asarray(cols[13], dtype=np.float64),
            "signed_angle_to_heading": np.asarray(cols[14], dtype=np.float64),
            "n_available_nodes": np.asarray(cols[2], dtype=np.int64),
            "manhattan_dist_goal": np.asarray(cols[8], dtype=np.int64),
            "euclidean_dist_goal": np.asarray(cols[9], dtype=np.float64),
            "all_manhattan_delta": list(cols[15]),
            "all_euclidean_delta": list(cols[16]),
            "all_angle_to_goal": list(cols[17]),
            "all_angle_to_heading": list(cols[18]),
            "all_signed_angle_to_heading": list(cols[19]),
            "trial_loc_count": raw["trial_loc_count"].astype(np.int64),
            "maze_loc_count": raw["maze_loc_count"].astype(np.int64),
            "maze_loc_goal_count": raw["maze_loc_goal_count"].astype(np.int64),
            "maze_goal_count": raw["maze_goal_count"].astype(np.int64),
            "maze_trial_count": raw["maze_trial_count"].astype(np.int64),
            "maze_step_count": raw["maze_step_count"].astype(np.int64),
            "exp_iter": raw["exp_iter"].astype(np.int64),
            "row_id": raw["row_id"].astype(np.int64),
        }
    )

    # Filtered table excludes unknown-heading steps ('o'), matching notebooks/_methods.py
    filtered = unfiltered.loc[unfiltered["heading"] != "o"].reset_index(drop=True).copy()
    filtered["row_id"] = np.arange(len(filtered), dtype=np.int64)
    filtered["X"] = [loc[0] for loc in filtered["location"]]
    filtered["Y"] = [loc[1] for loc in filtered["location"]]
    filtered["edge"] = (
        filtered["X"].isin([0, 5]) | filtered["Y"].isin([0, 5])
    ).astype(int)
    filtered["loc_betweenness_centr_endp"] = [
        btwn_endp[str(m)][loc]
        for m, loc in zip(filtered["maze_name"], filtered["location"])
    ]
    filtered["weight"] = 1.0 / filtered["loc_betweenness_centr_endp"]
    filtered["is_revisit"] = (
        filtered.groupby(
            ["maze_name", "subject", "maze_day", "session_trial_count", "location"]
        )
        .cumcount()
        .gt(0)
        .astype("uint8")
    )
    filtered["choice_is_revisit"] = (
        filtered.groupby(
            ["maze_name", "subject", "maze_day", "session_trial_count"],
            sort=False,
        )[["location", "choice"]]
        .apply(_compute_choice_is_revisit)
        .droplevel(list(range(4)))
    )
    filtered["degree"] = filtered["n_available_nodes"]
    filtered["choice_degree"] = [
        deg_map[str(m)][c] for m, c in zip(filtered["maze_name"], filtered["choice"])
    ]
    filtered["choice_betweenness"] = [
        btwn_no_endp[str(m)][c]
        for m, c in zip(filtered["maze_name"], filtered["choice"])
    ]

    # Build per-subject Experiment 2 frames BEFORE pooling maze2_mod -> maze2 so
    # model fitting evaluates maze2_mod trials on their physical graph.
    super_dfs_exp2 = [
        group.copy()
        for _, group in filtered.loc[filtered["exp_iter"].eq(2)].groupby("subject")
    ]

    physical_col = filtered["maze_name"].astype(str).copy()
    filtered["maze_name"] = physical_col.replace({"maze2_mod": "maze2"})
    filtered["physical_maze_name"] = physical_col
    filtered["maze_name"] = pd.Categorical(
        filtered["maze_name"], categories=MAZE_ORDER, ordered=True
    )
    infodf = filtered.loc[filtered["n_available_nodes"] > 1].copy()

    return LoadedStudyData(
        metadata=meta,
        mazes_dic=mazes_dic,
        prior_dict=prior_dict,
        experiment_days=exp2_days,
        mice_exp1=mice_exp1,
        mice_exp2=mice_exp2,
        steps_unfiltered=unfiltered,
        steps_filtered=filtered,
        super_dfs_exp2=super_dfs_exp2,
        infodf=infodf,
    )
