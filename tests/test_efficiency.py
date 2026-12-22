"""Regression checks for pooled mouse-day efficiencies and Figure S5 policies."""

import numpy as np
import pandas as pd

from gridmaze_release.data import MAZE_ORDER, build_mazes_from_metadata, load_maze_metadata
from gridmaze_release.efficiency import EfficiencyEvaluator, benchmarks, mouse_days
from gridmaze_release.features import euclidean_advantage_fun, feature_std_mazes_structural


def test_mouse_days_pool_all_steps_on_physical_layouts():
    steps = pd.DataFrame({
        "exp_iter": [2] * 6 + [1], "subject": ["a"] * 7, "maze_day": [1] * 7,
        "maze_name": ["maze2"] * 2 + ["maze2_mod"] * 4 + ["original"],
        "session_trial_count": [0] * 7, "trial_step_count": [0, 1, 0, 1, 2, 3, 0],
        "geodesic_dist_goal": [2, 1, 2, 3, 2, 1, 1],
    })
    result = mouse_days(steps)
    assert result.maze_name.tolist() == ["maze2"]
    np.testing.assert_allclose(result.efficiency, [4 / 6])


def test_benchmark_solvers_agree():
    mazes, _ = build_mazes_from_metadata(load_maze_metadata())
    scale = 0.5 / feature_std_mazes_structural(
        [mazes[name] for name in MAZE_ORDER], euclidean_advantage_fun
    )
    policies = benchmarks(mazes)
    np.testing.assert_allclose(
        policies.efficiency, [1, 0.7812223618, 0.1403442465, 0.4268046692], atol=1e-9, rtol=0
    )
    for row in policies.itertuples():
        solver = EfficiencyEvaluator(mazes[row.maze_name], scale)
        np.testing.assert_allclose(
            solver([row.vector, row.anti_backward]), row.efficiency, atol=1e-10, rtol=0
        )


def test_s5_render(tmp_path):
    from pathlib import Path
    from gridmaze_release.plotting import plot_path_efficiency

    ref = Path(__file__).resolve().parents[1] / "scripts/reference_manuscript_stats"
    plot_path_efficiency(pd.read_csv(ref / "path_efficiency_daily.csv"), tmp_path)
    for ext in ("svg", "png", "pdf"):
        assert (tmp_path / f"figS5_path_efficiency.{ext}").stat().st_size > 0
    svg = (tmp_path / "figS5_path_efficiency.svg").read_text()
    for text in ("Path efficiency", "Experiment day", "fully", "original", "maze A", "maze B"):
        assert text in svg
