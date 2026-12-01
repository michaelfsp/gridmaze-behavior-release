"""Choice-feature extraction, Gelman standardization, and conditional choice scoring."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from typing import Iterable

import mazex as mx
import numpy as np
import pandas as pd

idx = pd.IndexSlice

DIRECTIONS = ("W", "S", "N", "E")
DELTA_INDEX = {(-1, 0): 0, (0, -1): 1, (0, 1): 2, (1, 0): 3}
COUNT_MULTIPLIER_STANDARDIZATION_MODE = "subject_maze"
FEATURE_NAME_ALIASES = {"session_trial_log_count": "session_log_trial_count"}


def euclidean_advantage_fun(loc, goal, maze) -> np.ndarray:
    d0 = mx.utils.euclidian_distance(loc, goal)
    return np.array(
        [d0 - mx.utils.euclidian_distance(alt, goal) for alt in maze.neighbors(loc)],
        dtype=float,
    )


def geodesic_advantage_fun(loc, goal, maze) -> np.ndarray:
    d0 = maze.distances_dictionary[loc][goal]
    return np.array(
        [d0 - maze.distances_dictionary[alt][goal] for alt in maze.neighbors(loc)],
        dtype=float,
    )


def degree_fun(loc, goal, maze) -> np.ndarray:
    return np.array([maze.degree[alt] for alt in maze.neighbors(loc)], dtype=float)


def feature_std_mazes_structural(
    mazes: Iterable[mx.SquareMaze],
    feature_eval_fun,
    choice_set_ddof: int = 1,
) -> float:
    """Square root of equal-maze-weighted mean within-choice-set variance."""
    maze_list = [mazes] if isinstance(mazes, mx.mazes.SquareMaze) else list(mazes)
    maze_variances = []
    for maze in maze_list:
        vals_var = []
        for goal in maze.nodes():
            for loc in maze.nodes():
                if goal == loc or maze.degree[loc] <= 1:
                    continue
                vals = np.asarray(feature_eval_fun(loc, goal, maze), dtype=float)
                vals_var.append(np.var(vals, ddof=choice_set_ddof))
        maze_variances.append(float(np.mean(vals_var)))
    return float(np.sqrt(np.mean(maze_variances)))


def _ensure_three_level_columns(df: pd.DataFrame) -> pd.DataFrame:
    new_cols = []
    for col in df.columns:
        if not isinstance(col, tuple):
            col = (col, "", "")
        elif len(col) == 2:
            col = (col[0], col[1], "")
        new_cols.append(col)
    df = df.copy()
    df.columns = pd.MultiIndex.from_tuples(
        new_cols, names=["level0", "feature", "cardinal_direction"]
    )
    return df


def list_to_cardinal_columns(df, column, mazes_dict, new_column_name=None):
    name = new_column_name or column
    values = np.empty(
        (len(df), 4), dtype=object if column == "available_nodes" else float
    )
    values[:] = np.nan
    validated = set()
    for index, (maze_name, location, nodes, entries) in enumerate(
        zip(df.maze_name, df.location, df.available_nodes, df[column])
    ):
        key = (str(maze_name), location, tuple(nodes))
        if key not in validated:
            if set(nodes) != set(mazes_dict[str(maze_name)].neighbors(location)):
                raise ValueError("Available nodes disagree with the physical graph")
            validated.add(key)
        if len(entries) != len(nodes):
            raise ValueError("Feature entries and available nodes have different lengths")
        for node, value in zip(nodes, entries):
            delta = (node[0] - location[0], node[1] - location[1])
            values[index, DELTA_INDEX[delta]] = value
    columns = pd.MultiIndex.from_product([[name], DIRECTIONS])
    return pd.DataFrame(values, index=df.index, columns=columns)


def get_chosen_vals_from_vals(vals, session_df, label):
    assert vals.index.equals(session_df.index)
    indices = session_df.cardinal_choice.map(dict(zip(DIRECTIONS, range(4))))
    if indices.isna().any():
        raise ValueError("Unknown cardinal choice")
    values = vals.to_numpy()[np.arange(len(vals)), indices.to_numpy(dtype=int)]
    return pd.Series(values, index=session_df.index, name=label)


def antibackward_vals(session_df, mazes_dict):
    values = list_to_cardinal_columns(
        session_df,
        "all_angle_to_heading",
        mazes_dict,
        new_column_name="antibackward",
    )
    values[values == np.pi] = -1.0
    values[values >= 0] = 0.0
    return get_chosen_vals_from_vals(values, session_df, "antibackward"), values


@contextmanager
def native_feature_assembly():
    """Temporarily replace slow DataFrame-loop helpers in mazex.fitting."""
    namespace = mx.fitting.vals_retriever.__globals__
    replacements = dict(
        list_to_cardinal_columns=list_to_cardinal_columns,
        get_chosen_vals_from_vals=get_chosen_vals_from_vals,
        antibackward_vals=antibackward_vals,
    )
    previous = {name: namespace[name] for name in replacements}
    namespace.update(replacements)
    try:
        yield
    finally:
        namespace.update(previous)


def _rename_feature_result(obj, original_feature, requested_feature):
    if isinstance(obj, pd.Series):
        return obj.rename(requested_feature)
    if isinstance(obj, pd.DataFrame):
        if isinstance(obj.columns, pd.MultiIndex):
            return obj.rename(columns={original_feature: requested_feature}, level=0)
        return obj.rename(columns={original_feature: requested_feature})
    return obj


def retrieve_single_features(
    subject_df: pd.DataFrame,
    single_feature_list: list[str],
    mazes_dic: dict[str, mx.SquareMaze],
    prior_dict: dict[str, mx.SquareMaze | None],
) -> pd.DataFrame:
    subject_df = subject_df[subject_df["n_available_nodes"] > 1]
    all_subjects_df = []

    for _, subject_maze_df in subject_df.groupby("maze_name", sort=False):
        chosen_vals_list = []
        vals_list = []
        for feature in single_feature_list:
            requested_feature = feature
            resolved = FEATURE_NAME_ALIASES.get(feature, feature)
            cvs, vs = mx.fitting.vals_retriever(
                df=subject_maze_df,
                feature=resolved,
                mazes_dict=mazes_dic,
                prior_dict=prior_dict,
            )
            if resolved != requested_feature:
                cvs = _rename_feature_result(cvs, resolved, requested_feature)
                vs = _rename_feature_result(vs, resolved, requested_feature)
            chosen_vals_list.append(cvs)
            vals_list.append(vs)

        chosen_vals = pd.concat(chosen_vals_list, axis=1)
        chosen_vals.columns = pd.MultiIndex.from_product(
            [["chosen_vals"], chosen_vals.columns.tolist()]
        )
        vals = pd.concat({"vals": pd.concat(vals_list, axis=1)}, axis=1)
        merged_df = pd.concat(
            [
                subject_maze_df["maze_day"],
                subject_maze_df["maze_name"],
                subject_maze_df["subject"],
                subject_maze_df["cardinal_choice"],
                chosen_vals,
                vals,
            ],
            axis=1,
        )
        all_subjects_df.append(_ensure_three_level_columns(merged_df))

    super_df = pd.concat(all_subjects_df)
    super_df.replace("maze2_mod", "maze2", inplace=True)
    super_df["maze_name"] = pd.Categorical(
        super_df["maze_name"],
        categories=["fully", "original", "maze1", "maze2"],
        ordered=True,
    )

    for feature in single_feature_list:
        feature_sub_df = super_df.xs(("vals", feature), axis=1, level=[0, 1])
        if feature_sub_df.stack().nunique() == 2:
            lo, hi = sorted(feature_sub_df.stack().unique())
            super_df.loc[:, idx["vals", feature, :]] = super_df.loc[
                :, idx["vals", feature, :]
            ].replace({lo: 0.0, hi: 1.0})
            super_df.loc[:, idx["chosen_vals", feature, :]] = super_df.loc[
                :, idx["chosen_vals", feature, :]
            ].replace({lo: 0.0, hi: 1.0})

    return super_df


def empirical_choice_set_feature_std(feature_vals) -> float:
    return float(np.sqrt(np.nanmean(np.nanvar(feature_vals, axis=1, ddof=1))))


def standardize_single_features(
    super_df: pd.DataFrame,
    mazes_dic: dict[str, mx.SquareMaze],
    feature_scale: str = "empirical_choice_set",
    force_numeric_features: set[str] | None = None,
) -> pd.DataFrame:
    super_df = super_df.copy()
    force_numeric = set(force_numeric_features or ())
    ids = super_df.columns
    mask = ids.get_level_values("level0").isin(["chosen_vals", "vals"])
    features = ids[mask].get_level_values("feature").unique().tolist()

    feature_funs = {
        "euclidean": euclidean_advantage_fun,
        "optimal": geodesic_advantage_fun,
        "degree": degree_fun,
    }
    maze_names = [m for m in super_df["maze_name"].unique() if m != "maze2_mod"]
    mazes = [mazes_dic[str(m)] for m in maze_names]

    for feature in features:
        feature_sub_df = super_df.xs(("vals", feature), axis=1, level=[0, 1])
        is_binary = (
            feature_sub_df.stack().nunique() == 2 and feature not in force_numeric
        )
        if is_binary:
            lo, hi = sorted(feature_sub_df.stack().unique())
            super_df.loc[:, idx["vals", feature, :]] = super_df.loc[
                :, idx["vals", feature, :]
            ].replace({lo: 0.0, hi: 1.0})
            super_df.loc[:, idx["chosen_vals", feature, :]] = super_df.loc[
                :, idx["chosen_vals", feature, :]
            ].replace({lo: 0.0, hi: 1.0})
        else:
            if feature_scale == "structural":
                feature_std = feature_std_mazes_structural(mazes, feature_funs[feature])
            elif feature_scale == "empirical_choice_set":
                feature_std = empirical_choice_set_feature_std(
                    super_df.loc[:, idx["vals", feature, :]]
                )
            else:
                raise ValueError(f"Unsupported feature_scale: {feature_scale!r}")
            feature_mean = np.nanmean(super_df.loc[:, idx["vals", feature, :]], axis=1)
            super_df.loc[:, idx["vals", feature, :]] = (
                super_df.loc[:, idx["vals", feature, :]].sub(feature_mean, axis=0)
                / (2.0 * feature_std)
            )
            super_df.loc[:, idx["chosen_vals", feature, :]] = (
                super_df.loc[:, idx["chosen_vals", feature, :]].sub(feature_mean, axis=0)
                / (2.0 * feature_std)
            )
    return super_df


def _standardize_multiplier_feature(
    multiplier_df: pd.DataFrame,
    subject_df: pd.DataFrame,
    multiplier: str,
) -> pd.DataFrame:
    multiplier_df = multiplier_df.copy()
    exp_iter = int(subject_df["exp_iter"].iloc[0])
    maze_names = multiplier_df[("maze_name", "", "")].to_numpy()
    raw_vals = np.nanmax(
        multiplier_df.loc[:, idx["vals", multiplier, :]].to_numpy(dtype=float),
        axis=1,
    )
    standardized = np.full(len(multiplier_df), np.nan, dtype=float)
    keys = [(exp_iter, str(m)) for m in maze_names]
    key_series = pd.Series(keys, index=multiplier_df.index, dtype=object)

    for key in dict.fromkeys(keys):
        mask = (key_series == key).to_numpy()
        observed = np.unique(raw_vals[mask & ~np.isnan(raw_vals)])
        if observed.size == 0:
            continue
        mean = float(np.mean(observed))
        std = float(np.std(observed))
        if std == 0.0:
            std = 1.0
        standardized[mask] = (raw_vals[mask] - mean) / (2.0 * std)

    for field in ("chosen_vals", "vals"):
        field_df = multiplier_df.loc[:, idx[field, multiplier, :]]
        multiplier_df.loc[:, idx[field, multiplier, :]] = pd.DataFrame(
            np.where(field_df.notna().to_numpy(), standardized[:, np.newaxis], np.nan),
            index=field_df.index,
            columns=field_df.columns,
        )
    return multiplier_df


def standardized_glm_data(
    subject_df: pd.DataFrame,
    features_list: list[str],
    mazes_dic: dict[str, mx.SquareMaze],
    prior_dict: dict[str, mx.SquareMaze | None],
    feature_scale: str = "empirical_choice_set",
    force_numeric_features: set[str] | None = None,
) -> pd.DataFrame:
    """Assemble and standardize choice features for one subject."""
    single_features: list[str] = []
    multiplied_features: list[str] = []
    for feature in features_list:
        if "*" in feature:
            _, base = feature.split("*")
            multiplied_features.append(feature)
            single_features.append(base)
        else:
            single_features.append(feature)
    single_features = list(dict.fromkeys(single_features))

    with native_feature_assembly():
        super_df = retrieve_single_features(
            subject_df, single_features, mazes_dic, prior_dict
        )
        super_df = standardize_single_features(
            super_df,
            mazes_dic=mazes_dic,
            feature_scale=feature_scale,
            force_numeric_features=force_numeric_features,
        )
        for feature in multiplied_features:
            multiplier, base = feature.split("*")
            mult_df = retrieve_single_features(
                subject_df, [multiplier], mazes_dic, prior_dict
            )
            mult_df = _standardize_multiplier_feature(mult_df, subject_df, multiplier)
            for field in ("chosen_vals", "vals"):
                prod = pd.DataFrame(
                    mult_df.loc[:, idx[field, multiplier, :]].values
                    * super_df.loc[:, idx[field, base, :]].values,
                    index=super_df.loc[:, idx[field, base, :]].index,
                    columns=pd.MultiIndex.from_tuples(
                        [
                            (lvl0, feature, lvl2)
                            for lvl0, _, lvl2 in super_df.loc[
                                :, idx[field, base, :]
                            ].columns
                        ]
                    ),
                )
                super_df = pd.concat([super_df, prod], axis=1)

    super_df["chosen_idx"] = super_df["cardinal_choice"].map(
        {"W": 0, "S": 1, "N": 2, "E": 3}
    )
    return super_df


def prepare_data_arrays_nkd(
    super_dfs: list[pd.DataFrame],
    features_list: list[str],
    mazes_dic: dict[str, mx.SquareMaze],
    prior_dict: dict[str, mx.SquareMaze | None],
    feature_scale: str = "empirical_choice_set",
    force_numeric_features: set[str] | None = None,
    n_alternatives: int = 4,
) -> tuple[list[dict[str, np.ndarray]], list[pd.DataFrame]]:
    """Build (N, K, D) feature arrays per subject for conditional logit / HBI."""
    frames = [
        standardized_glm_data(
            subject_df,
            features_list,
            mazes_dic=mazes_dic,
            prior_dict=prior_dict,
            feature_scale=feature_scale,
            force_numeric_features=force_numeric_features,
        )
        for subject_df in super_dfs
    ]
    n_features = len(features_list)
    arrays = []
    for df in frames:
        X = df.loc[:, idx["vals", features_list, :]].to_numpy(dtype=float)
        Xr = X.reshape((X.shape[0], n_features, n_alternatives)).transpose(0, 2, 1)
        avail = np.any(np.isfinite(Xr), axis=-1)
        X_filled = np.where(
            avail[..., None],
            np.nan_to_num(Xr, nan=0.0, posinf=0.0, neginf=0.0),
            0.0,
        )
        y = df.loc[:, "chosen_idx"].to_numpy(dtype=np.int64)
        arrays.append({"X": X_filled, "y": y, "avail": avail})
    return arrays, frames


def conditional_unique_choice(
    nodes,
    geodesic_distances,
    euclidean_distances,
    backward_node,
    choice,
) -> dict:
    """Compare two unique, disjoint non-backward recommendations (reference = 0.5)."""
    nodes = [tuple(node) for node in nodes]
    choice = tuple(choice)
    backward_node = tuple(backward_node)
    geo = np.asarray(geodesic_distances, dtype=float)
    euclidean = np.asarray(euclidean_distances, dtype=float)
    if (
        len(set(nodes)) != len(nodes)
        or choice not in nodes
        or backward_node not in nodes
        or geo.shape != (len(nodes),)
        or euclidean.shape != geo.shape
        or not np.isfinite(geo).all()
        or not np.isfinite(euclidean).all()
    ):
        raise ValueError("Expected valid actions, distances, incoming edge, and choice")

    non_backward = np.array([node != backward_node for node in nodes])
    structure = np.zeros(len(nodes), dtype=bool)
    vector = np.zeros(len(nodes), dtype=bool)
    if non_backward.sum() >= 2:
        structure = non_backward & np.isclose(geo, geo[non_backward].min())
        vector = non_backward & np.isclose(euclidean, euclidean[non_backward].min())
    disjoint = bool(structure.any() and vector.any() and not (structure & vector).any())
    unique = bool(disjoint and structure.sum() == vector.sum() == 1)
    chosen = nodes.index(choice)
    eligible = unique and bool((structure | vector)[chosen])
    return dict(
        eligible=eligible,
        disjoint=disjoint,
        unique_recommendations=unique,
        choice_was_backward=choice == backward_node,
        n_structure=int(structure.sum()),
        n_vector=int(vector.sum()),
        structure_node=nodes[int(structure.argmax())] if structure.sum() == 1 else None,
        vector_node=nodes[int(vector.argmax())] if vector.sum() == 1 else None,
        optimal=int(structure[chosen]),
        chance=0.5 if eligible else np.nan,
    )


def conditional_unique_choice_rates(
    data: pd.DataFrame,
    maze_graphs: dict[str, mx.SquareMaze],
    exp_iter: int,
    first_visit_only: bool = True,
    aggregate: bool = True,
    trial_history: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute the manuscript's conditional unique-recommendation optimal-choice rates."""
    groups = ["exp_iter", "maze_name", "subject", "maze_day"]
    trial_keys = [
        "exp_iter",
        "subject",
        "physical_maze_name",
        "maze_day",
        "session_trial_count",
    ]
    moves = {"^": (0, 1), "v": (0, -1), ">": (1, 0), "<": (-1, 0)}

    frame = data.loc[data["exp_iter"].eq(exp_iter)].copy()
    if "physical_maze_name" not in frame:
        frame["physical_maze_name"] = frame["maze_name"].astype(str)
    frame["maze_name"] = frame["maze_name"].astype(str).replace({"maze2_mod": "maze2"})

    if trial_history is not None:
        history = trial_history.loc[trial_history["exp_iter"].eq(exp_iter)].copy()
        if "physical_maze_name" not in history:
            history["physical_maze_name"] = history["maze_name"].astype(str)
        starts = (
            history.groupby(trial_keys, observed=True, sort=False)["geodesic_dist_goal"]
            .first()
        )
        valid = starts.loc[starts.gt(0)].reset_index()[trial_keys]
        frame = frame.merge(valid, on=trial_keys, how="inner", validate="many_to_one")

    if first_visit_only:
        frame = frame.loc[frame["is_revisit"].eq(0)]
    frame = frame.loc[
        frame["n_available_nodes"].isin([3, 4]) & frame["heading"].isin(moves)
    ]

    @lru_cache(maxsize=None)
    def score(name, location, goal, nodes, heading, choice):
        graph = maze_graphs[name]
        if set(nodes) != set(graph.neighbors(location)) or not graph.has_edge(
            location, choice
        ):
            raise ValueError("Choice or available actions disagree with physical maze")
        dx, dy = moves[heading]
        backward = (location[0] - dx, location[1] - dy)
        geo = [graph.distances_dictionary[node][goal] for node in nodes]
        euclidean = np.linalg.norm(np.asarray(nodes) - np.asarray(goal), axis=1)
        return conditional_unique_choice(nodes, geo, euclidean, backward, choice)

    rows = []
    for row in frame.itertuples(index=False):
        location, goal, choice = map(tuple, (row.location, row.goal, row.choice))
        nodes = tuple(map(tuple, row.available_nodes))
        result = score(
            str(row.physical_maze_name), location, goal, nodes, row.heading, choice
        )
        if not result["eligible"]:
            continue
        rows.append(
            dict(
                row_id=int(row.row_id),
                exp_iter=int(exp_iter),
                maze_name=str(row.maze_name),
                physical_maze_name=str(row.physical_maze_name),
                subject=str(row.subject),
                maze_day=int(row.maze_day),
                session_trial_count=int(row.session_trial_count),
                trial_step_count=int(row.trial_step_count),
                location=location,
                goal=goal,
                choice=choice,
                heading=row.heading,
                structure_node=result["structure_node"],
                vector_node=result["vector_node"],
                optimal_choice_rate=float(result["optimal"]),
                chance_rate=0.5,
            )
        )
    columns = [
        "row_id",
        "exp_iter",
        "maze_name",
        "physical_maze_name",
        "subject",
        "maze_day",
        "session_trial_count",
        "trial_step_count",
        "location",
        "goal",
        "choice",
        "heading",
        "structure_node",
        "vector_node",
        "optimal_choice_rate",
        "chance_rate",
    ]
    choices = pd.DataFrame(rows, columns=columns)
    if not aggregate:
        return choices
    return (
        choices.groupby(groups, observed=True)
        .agg(
            optimal_choice_rate=("optimal_choice_rate", "mean"),
            chance_rate=("chance_rate", "mean"),
            n_choices=("row_id", "size"),
        )
        .reset_index()
    )
