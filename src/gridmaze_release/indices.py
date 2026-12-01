"""Fixed-anti-backward strategy-index simulations and full-plane 95% KDE contours (Figs 2d, 4d)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import contourpy
import networkx as nx
import numpy as np
from mazex.agents import navigation_action_values
from mazex.analysis.probs import _kde_mass_threshold
from numba import njit, prange
from scipy.stats import gaussian_kde

from .data import LoadedStudyData
from .paths import derived_dir

PANELS = [
    (1, "original", "original-exp1"),
    (2, "fully", "fully"),
    (2, "original", "original-exp2"),
    (2, "maze1", "maze1"),
    (2, "maze2", "maze2"),
]
DENSE_WEIGHTS = np.exp(np.linspace(-2.5, 2.5, 200))
DENSE_SESSIONS = 5000
ANTI_BACKWARD_WEIGHT = 2.2
GRID = np.linspace(0.0, 1.02, 200)
STEP = float(GRID[1])


def _tables(graph: dict):
    nodes = list(map(tuple, graph["nodes"]))
    start = nodes.index((0, 0))
    maze = nx.Graph()
    maze.add_nodes_from(nodes)
    maze.add_edges_from((tuple(a), tuple(b)) for a, b in graph["edges"])
    neighbors = np.full((36, 4), -1)
    features = np.zeros((36, 36, 4, 2))
    variances = []
    for loc, xy in enumerate(nodes):
        adj = list(maze[xy])
        n = len(adj)
        neighbors[loc, :n] = [nodes.index(a) for a in adj]
        for goal, dest in enumerate(nodes):
            dist = nx.single_source_shortest_path_length(maze, dest)
            f = features[loc, goal, :n]
            f[:, 0] = [dist[xy] - dist[a] for a in adj]
            f[:, 1] = np.linalg.norm(np.subtract(xy, dest)) - np.linalg.norm(
                np.subtract(adj, dest), axis=1
            )
            if goal != loc and n > 1:
                variances.append(f.var(axis=0, ddof=1))
    return neighbors, features, np.mean(variances, axis=0), start


def _decision_tables(neighbors, features, scales, strategy: int, betas: np.ndarray):
    cdf = np.zeros((len(betas), 36, 36, 5, 4))
    scores = np.zeros((36, 36, 5, 4, 4))
    reverse = np.full_like(neighbors, 4)
    for loc, row in enumerate(neighbors):
        adj = row[row >= 0]
        for j, dest in enumerate(adj):
            reverse[loc, j] = np.flatnonzero(neighbors[dest] == loc)[0]
        for incoming in [*range(len(adj)), 4]:
            back = np.arange(len(adj)) == incoming
            raw = features[loc, :, : len(adj), strategy]
            logits = navigation_action_values(
                raw, betas[:, None, None] / scales[strategy], ANTI_BACKWARD_WEIGHT * back
            )
            weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
            cdf[:, loc, :, incoming, : len(adj)] = np.cumsum(
                weights / weights.sum(axis=-1, keepdims=True), axis=-1
            )
            for k in range(2):
                if (~back).sum() < 2:
                    continue
                f = features[loc, :, : len(adj), k]
                preferred = np.isclose(f, f[:, ~back].max(axis=1)[:, None]) & ~back
                chance = preferred.sum(axis=1) / (~back).sum()
                valid = (chance < 1)[:, None] & ~back
                scores[loc, :, incoming, : len(adj), 2 * k] = valid * (
                    preferred - chance[:, None]
                )
                scores[loc, :, incoming, : len(adj), 2 * k + 1] = valid * (
                    1 - chance[:, None]
                )
    return cdf, scores, reverse


@njit(parallel=True)
def _simulate_numba(cdf, scores, reverse, neighbors, goals, target, start, seed_offsets):
    result = np.empty((len(cdf), len(goals), 2))
    for b in prange(len(cdf)):
        offset = seed_offsets[b]
        for session in range(len(goals)):
            seed = offset + session + 20240515
            if session >= 1000:
                seed += 1000000
            np.random.seed(seed)
            loc = start
            total = 0
            sums = np.zeros(4)
            for goal in goals[session]:
                seen = 0
                incoming = 4
                for _ in range(44):
                    if loc == goal:
                        break
                    draw = np.random.random()
                    action = 0
                    while (
                        draw > cdf[b, loc, goal, incoming, action]
                        and action < 3
                        and neighbors[loc, action + 1] >= 0
                    ):
                        action += 1
                    if not (seen & (1 << loc)):
                        for i in range(4):
                            sums[i] += scores[loc, goal, incoming, action, i]
                    seen |= 1 << loc
                    incoming = reverse[loc, action]
                    loc = neighbors[loc, action]
                    total += 1
                loc = goal
                if total >= target:
                    break
            result[b, session, 0] = sums[0] / sums[1] if sums[1] else np.nan
            result[b, session, 1] = sums[2] / sums[3] if sums[3] else np.nan
    return result


@njit(parallel=True)
def _density_grid(points, cov, grid, step):
    sy = np.sqrt(cov[1, 1])
    slope = cov[0, 1] / cov[1, 1]
    sx = np.sqrt(cov[0, 0] - cov[0, 1] * slope)
    z = np.zeros((len(grid), len(grid)))
    for row in prange(len(grid)):
        for px, py in points:
            dy = grid[row] - py
            if abs(dy) > 9 * sy:
                continue
            center = px + slope * dy
            weight = np.exp(-0.5 * (dy / sy) ** 2)
            lo = max(0, int(np.ceil((center - 9 * sx) / step)))
            hi = min(len(grid), int(np.floor((center + 9 * sx) / step)) + 1)
            for j in range(lo, hi):
                z[row, j] += weight * np.exp(-0.5 * ((grid[j] - center) / sx) ** 2)
    return z / (2 * np.pi * sx * sy * len(points))


def _goal_sequences(length: int, sessions: int) -> np.ndarray:
    rng = random.Random(20240515)
    goals = np.empty((sessions, length), dtype=np.int32)
    for seq in goals:
        last = -1
        for i in range(length):
            if i % 36 == 0:
                block = list(range(36))
                rng.shuffle(block)
            goal = block.pop()
            if goal == last:
                block.append(goal)
                goal = block.pop(0)
            seq[i] = last = goal
    return goals


def load_or_simulate_strategy_index_contours(
    study: LoadedStudyData,
    resimulate: bool = False,
    n_sessions: int = DENSE_SESSIONS,
) -> dict:
    """Load precomputed dense KDE contours or simulate 200 weights x 5,000 sessions."""
    cache_path = derived_dir() / "strategy_indices/dense_contours.json"
    if not resimulate and cache_path.exists():
        return json.loads(cache_path.read_text())

    settings = json.loads((derived_dir() / "strategy_indices/settings.json").read_text())
    graphs = study.metadata["graphs"]
    offsets = n_sessions * np.arange(len(DENSE_WEIGHTS))
    payload: dict = {}
    for _, maze, panel in PANELS:
        cfg = settings["panels"][panel]
        goals = _goal_sequences(cfg["goal_list_length"], sessions=n_sessions)
        neighbors, features, _, start = _tables(graphs[maze])
        payload[panel] = {}
        for k, agent in enumerate(("structure", "vector")):
            cdf, scores, reverse = _decision_tables(
                neighbors,
                features,
                settings["two_sd_structure_vector"],
                k,
                DENSE_WEIGHTS,
            )
            draws = _simulate_numba(
                cdf, scores, reverse, neighbors, goals, cfg["target_steps"], start, offsets
            )
            mean_curve = draws.mean(axis=1)
            points = np.ascontiguousarray(draws.reshape(-1, 2))
            kde = gaussian_kde(points.T)
            threshold = float(_kde_mass_threshold(kde, 0.95, 200))
            density = _density_grid(points, kde.covariance, GRID, STEP)
            polygons, offs_list = contourpy.contour_generator(
                x=GRID, y=GRID, z=density, fill_type="OuterOffset"
            ).filled(threshold, density.max() + 1)
            rings = []
            for poly, offs in zip(polygons, offs_list):
                for a, b in zip(offs[:-1], offs[1:]):
                    rings.append(np.round(poly[a:b], 6).tolist())
            payload[panel][agent] = {
                "beta": DENSE_WEIGHTS.tolist(),
                "mean_curve": np.round(mean_curve, 6).tolist(),
                "kde_threshold_95": threshold,
                "contour_polygons": rings,
            }
    return payload
