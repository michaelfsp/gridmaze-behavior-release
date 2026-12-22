"""Figure S5 and the four Vector + Anti-backward benchmark maxima."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
from scipy.sparse import csr_matrix, eye
from scipy.sparse.linalg import MatrixRankWarning, spsolve
from scipy.special import softmax

from .data import MAZE_ORDER, LoadedStudyData
from .features import euclidean_advantage_fun, feature_std_mazes_structural
from .optimization import _evaluate_markov_path_efficiency

# Best coefficients from the manuscript search. Fast mode re-evaluates
# these on the public graphs, independently of the sparse search solver.
WEIGHTS = {
    "fully": (61.709634929966654, 19.13247819677261),
    "original": (60.17069828458298, 64.0),
    "maze1": (0.7002305018216113, 40.63905978206815),
    "maze2": (2.8574126481523585, 51.56561479935724),
}


class EfficiencyEvaluator:
    """Solve (I-Q)t=1 for all goals and reject invalid solutions."""

    def __init__(self, maze, nav_scale):
        self.distance_sum = float(np.asarray(maze.distances_matrix).sum())
        systems = []
        max_degree = max(dict(maze.degree).values())
        for goal in maze:
            states = [(loc, prev) for loc in maze if loc != goal
                      for prev in [None, *maze.neighbors(loc)]]
            indices = {state: i for i, state in enumerate(states)}
            features = np.full((len(states), max_degree, 2), -np.inf)
            rows, cols, actions = [], [], []
            for i, (loc, prev) in enumerate(states):
                alternatives = list(maze.neighbors(loc))
                nav = euclidean_advantage_fun(loc, goal, maze) * nav_scale
                for j, alt in enumerate(alternatives):
                    features[i, j] = [nav[j], -float(alt == prev)]
                    if alt != goal:
                        rows.append(i)
                        cols.append(indices[(alt, loc)])
                        actions.append(j)
            valid = np.isfinite(features[:, :, 0])
            features[~valid] = 0
            starts = [indices[(loc, None)] for loc in maze if loc != goal]
            systems.append((features, valid, np.array(rows), np.array(cols),
                                 np.array(actions), starts))

        # All goals form independent diagonal blocks of the same linear system.
        blocks = list(zip(*systems))
        self.features, self.valid = map(np.concatenate, blocks[:2])
        offsets = np.cumsum([0] + [len(f) for f in blocks[0][:-1]])
        self.rows, self.cols, self.starts = [
            np.concatenate([np.asarray(a) + b for a, b in zip(blocks[j], offsets)])
            for j in (2, 3, 5)
        ]
        self.actions = np.concatenate(blocks[4])
        self.identity = eye(len(self.features), format="csr")

    def __call__(self, params):
        logits = self.features @ np.asarray(params)
        logits[~self.valid] = -np.inf
        probs = softmax(logits, axis=1)
        q = csr_matrix((probs[self.rows, self.actions], (self.rows, self.cols)),
                       shape=self.identity.shape)
        a = self.identity - q
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            try:
                t = spsolve(a, np.ones(len(logits)))
            except (MatrixRankWarning, RuntimeError):
                return 0.0
        if (not np.isfinite(t).all() or t.min() < 1 - 1e-7
                or np.max(np.abs(a @ t - 1)) > 1e-6):
            return 0.0
        value = self.distance_sum / t[self.starts].sum()
        return float(value) if 0 < value <= 1 + 1e-10 else 0.0


def search_weights(maze, scale):
    """Optimise expected efficiency directly, independently of Figure 3c's GP."""
    evaluator = EfficiencyEvaluator(maze, scale)
    best_value, best_params = 0.0, None
    for bound in (8, 16, 32, 64):
        for seed in (0, 1, 2):
            result = differential_evolution(
                lambda x: -evaluator(x), [(0, bound)] * 2,
                seed=seed, popsize=10, maxiter=70, tol=1e-5,
                polish=False,
            )
            local = minimize(
                lambda x: -evaluator(x), result.x, method="Nelder-Mead",
                bounds=[(0, bound)] * 2,
                options={"maxfev": 250, "xatol": 1e-5, "fatol": 1e-8},
            )
            value = evaluator(local.x)
            if value > best_value:
                best_value, best_params = value, local.x.copy()
    if best_params is None:
        raise RuntimeError("No valid policy found")
    return best_params


def benchmarks(mazes, recompute=False):
    scale = 0.5 / feature_std_mazes_structural(
        [mazes[name] for name in MAZE_ORDER], euclidean_advantage_fun
    )
    rows = []
    for name in MAZE_ORDER:
        maze = mazes[name]
        weights = search_weights(maze, scale) if recompute else WEIGHTS[name]
        value = _evaluate_markov_path_efficiency(weights, maze, np.array([scale, 1.0]))
        rows.append((name, *weights, value))
    return pd.DataFrame(rows, columns=["maze_name", "vector", "anti_backward", "efficiency"])


def mouse_days(steps: pd.DataFrame) -> pd.DataFrame:
    """Pool distances and all steps per mouse-day, including unknown headings."""
    main = steps.loc[steps.exp_iter.eq(2)]
    keys = ["maze_name", "subject", "maze_day"]
    # Distances already use each physical graph. Merge layouts after trial pooling.
    trials = main.groupby(keys + ["session_trial_count"], observed=True).agg(
        distance=("geodesic_dist_goal", "first"), steps=("trial_step_count", "size")
    ).reset_index()
    trials["maze_name"] = trials.maze_name.replace({"maze2_mod": "maze2"})
    pooled = trials.groupby(keys, observed=True)[["distance", "steps"]].sum()
    return (pooled.distance / pooled.steps).reset_index(name="efficiency")


def daily_summary(data, best):
    rng = np.random.default_rng(0)
    offset = 0
    frames = []
    for maze in MAZE_ORDER:
        values = data.loc[data.maze_name == maze].pivot(
            index="maze_day", columns="subject", values="efficiency"
        )
        if values.shape[1] != 8 or values.isna().any().any():
            raise ValueError(f"Incomplete mouse-day coverage for {maze}")
        days = values.index.to_numpy() + offset
        offset = days[-1]
        samples = values.to_numpy()[:, rng.integers(8, size=(10000, 8))]
        lo, hi = np.percentile(samples.mean(axis=2), [2.5, 97.5], axis=1)
        frames.append(pd.DataFrame({
            "maze_name": maze, "experiment_day": days,
            "mean": values.mean(axis=1).to_numpy(), "lower": lo, "upper": hi,
            "benchmark": best[maze],
        }))
    return pd.concat(frames, ignore_index=True)


def export_efficiency(study: LoadedStudyData, out_dir: Path, recompute=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    data = mouse_days(study.steps_unfiltered)
    policies = benchmarks(study.mazes_dic, recompute)
    best = policies.set_index("maze_name").efficiency
    daily = daily_summary(data, best)
    data.to_csv(out_dir / "path_efficiency_subject_day.csv", index=False)
    policies.to_csv(out_dir / "path_efficiency_policies.csv", index=False)
    daily.to_csv(out_dir / "path_efficiency_daily.csv", index=False)
    suffixes = dict(zip(MAZE_ORDER, ["Fully", "Original", "MazeA", "MazeB"]))
    macros = [
        rf"\newcommand{{\MaxPathEfficiency{suffix}}}{{{best[name]:.3f}}}"
        for name, suffix in suffixes.items()
    ]
    (out_dir / "path_efficiency_maxima.tex").write_text("\n".join(macros) + "\n")
    return daily
