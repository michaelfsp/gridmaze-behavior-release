"""Maze-optimisation analyses and figures (Figure 3a-c and Supplementary Figure S2)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import mazex as mx
import networkx as nx
import numpy as np
import seaborn as sns
from matplotlib.patches import Rectangle
from scipy.special import softmax
from scipy.stats.qmc import Sobol
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

from .data import (
    LoadedStudyData,
    MAZE_ORDER,
    MAZE_PALETTE,
    decode_maze_bitmask,
    load_maze_search_ensemble,
)
from .features import euclidean_advantage_fun, feature_std_mazes_structural
from .paths import derived_dir

MARKOV_BOUNDS = np.array([[0.0, 8.0], [0.0, 8.0]], dtype=float)


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str, dpi: int = 300) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("svg", "png"):
        path = out_dir / f"{stem}.{ext}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def plot_maze_search_pointcloud(study: LoadedStudyData, out_dir: Path) -> list[Path]:
    """Reproduce Figure 3a: 170,000-maze search point cloud and experimental layouts."""
    ensemble = load_maze_search_ensemble()
    metric_arr = ensemble["fraction_informative_states"].to_numpy(dtype=float)
    inv_vmr_arr = ensemble["betweenness_inv_vmr"].to_numpy(dtype=float)
    n_edges_arr = ensemble["n_edges"].to_numpy(dtype=float)

    cubehelix_cmap = sns.cubehelix_palette(
        256, rot=-1.5, start=0.5, hue=1.0, reverse=True, light=0.80, dark=0.10, as_cmap=True
    )

    exp_metrics = {}
    for name in MAZE_ORDER:
        maze = study.mazes_dic[name]
        inf_states = mx.search.strict_topology_optimization_euclidean_reduction(maze)
        bc = np.asarray(list(nx.centrality.betweenness_centrality(maze).values()), dtype=float)
        exp_metrics[name] = (float(inf_states), float(np.mean(bc) / np.var(bc)))

    with sns.axes_style("darkgrid", {"axes.facecolor": "#EAEAF2", "grid.color": "white"}):
        fig = plt.figure(figsize=(8, 8))
        gs = fig.add_gridspec(
            3, 2,
            width_ratios=(4, 1),
            height_ratios=(1, 4, 0.15),
            wspace=0.05,
            hspace=0.05,
            top=0.98, right=0.98, bottom=0.13, left=0.10,
        )
        ax_main = fig.add_subplot(gs[1, 0])
        ax_kde_x = fig.add_subplot(gs[0, 0], sharex=ax_main)
        ax_kde_y = fig.add_subplot(gs[1, 1], sharey=ax_main)
        ax_cbar = fig.add_subplot(gs[2, 0])

        hb = ax_main.hexbin(
            metric_arr, inv_vmr_arr, C=n_edges_arr, reduce_C_function=np.mean,
            gridsize=50, cmap=cubehelix_cmap, vmin=35, vmax=55, mincnt=1,
            linewidths=0.1, edgecolors="face",
        )
        sns.kdeplot(x=metric_arr, ax=ax_kde_x, fill=True, color="0.5", alpha=0.4, clip=(0, None))
        sns.kdeplot(y=inv_vmr_arr, ax=ax_kde_y, fill=True, color="0.5", alpha=0.4, clip=(np.min(inv_vmr_arr), None))
        ax_kde_x.tick_params(labelbottom=False, labelleft=False)
        ax_kde_y.tick_params(labelleft=False, labelbottom=False)
        ax_kde_x.set(xlabel="", ylabel="")
        ax_kde_y.set(xlabel="", ylabel="")

        text_offset = 0.01 * np.array([ax_main.get_xlim()[1], ax_main.get_ylim()[1]])
        ax_main.set_xlabel("Fraction of informative states", fontsize=12)
        ax_main.set_ylabel("Betweenness centrality flatness", fontsize=12)

        for name, (inf_states, inv_vmr) in exp_metrics.items():
            color = MAZE_PALETTE[name]
            ax_main.plot(
                inf_states, inv_vmr, linewidth=0, marker="o", markeredgewidth=1.5,
                markeredgecolor=color, color=color, markersize=10, fillstyle="none", zorder=2,
            )
            ha = "right" if name == "maze1" else "left"
            x_label = inf_states - text_offset[0] if name == "maze1" else inf_states + text_offset[0]
            label = {"maze1": "maze A", "maze2": "maze B"}.get(name, name)
            ax_main.text(
                x_label, inv_vmr + text_offset[1], label, color=color,
                fontsize=11, fontweight="bold", ha=ha,
                path_effects=[pe.withStroke(linewidth=3, foreground="white")],
            )
            ax_kde_x.axvline(inf_states, color=color, linewidth=1, alpha=0.6, linestyle="--")
            ax_kde_y.axhline(inv_vmr, color=color, linewidth=1, alpha=0.6, linestyle="--")

        pos = ax_cbar.get_position()
        ax_cbar.set_position([pos.x0, pos.y0 - 0.06, pos.width, pos.height])
        cb = fig.colorbar(hb, cax=ax_cbar, orientation="horizontal")
        cb.ax.xaxis.set_major_locator(mticker.FixedLocator([35, 40, 45, 50, 55]))
        cb.set_label("Number of edges", fontsize=11)

    return _save_fig(fig, out_dir, "fig3a_maze_search_pointcloud")


def plot_maze_layouts_centrality(study: LoadedStudyData, out_dir: Path) -> list[Path]:
    """Reproduce Figure 3b: four canonical mazes with shared node/edge betweenness scale."""
    mazes = [study.mazes_dic[m] for m in MAZE_ORDER]
    titles = ["Fully", "Original", "Maze A", "Maze B"]
    all_vals = []
    for m in mazes:
        all_vals.extend(m.betweenness_centrality.values())
        all_vals.extend(m.edge_betweenness_centrality.values())
    vmin, vmax = min(all_vals), max(all_vals)
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    cmap = sns.cubehelix_palette(
        60, start=0.5, rot=-0.75, gamma=1, hue=1, reverse=False, light=0.85, dark=0.15, as_cmap=True
    )

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for ax, m, title in zip(axes, mazes, titles):
        nv = m.betweenness_centrality
        ev = m.edge_betweenness_centrality
        nx.draw(
            m, pos=m.pos,
            node_color=[cmap(norm(nv[n])) for n in m.nodes()],
            edge_color=[cmap(norm(ev[e])) for e in m.edges()],
            node_size=800, linewidths=0, width=6.0, ax=ax,
        )
        bounds = (-0.5, m.maze_size - 0.5)
        ax.set(xlim=bounds, ylim=bounds, aspect="equal")
        ax.set_title(title, fontsize=14)
    fig.subplots_adjust(right=0.90, wspace=0.10)
    cbar_ax = fig.add_axes([0.92, 0.20, 0.015, 0.60])
    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cbar_ax, label="Betweenness centrality")
    return _save_fig(fig, out_dir, "fig3b_maze_layouts_centrality")


def _fundamental_matrix(Q: np.ndarray, tol: float = 1e-14, max_iter: int = 60) -> np.ndarray:
    S = np.eye(Q.shape[0])
    Qk = Q.copy()
    for _ in range(max_iter):
        if np.max(np.abs(Qk)) < tol:
            break
        S = S + S @ Qk
        Qk = Qk @ Qk
    return S


def _evaluate_markov_path_efficiency(
    model_params: np.ndarray, maze: mx.SquareMaze, scale_factors: np.ndarray
) -> float:
    beta_nav, beta_nut = np.asarray(model_params, dtype=float) * scale_factors
    nodes = list(maze.nodes())
    degrees = np.diag(maze.degree_matrix).astype(int)
    node_offsets = {}
    offset = 0
    for node, deg in zip(nodes, degrees):
        node_offsets[node] = offset
        offset += deg + 1
    prev_offsets = {
        node: {None: 0, **{p: i for i, p in enumerate(maze.neighbors(node), start=1)}}
        for node in nodes
    }
    n_states = offset
    total_path_length = 0.0

    for goal in nodes:
        T = np.zeros((n_states, n_states), dtype=float)
        locs = [n for n in nodes if n != goal]
        for loc in locs:
            alts = list(maze.neighbors(loc))
            nav_vals = beta_nav * euclidean_advantage_fun(loc, goal, maze)
            for prev in [None, *alts]:
                vals = nav_vals.copy()
                if prev is not None and beta_nut != 0.0:
                    vals += beta_nut * np.array([-1.0 if prev == a else 0.0 for a in alts])
                probs = softmax(vals)
                s_i = node_offsets[loc] + prev_offsets[loc][prev]
                for p, alt in zip(probs, alts):
                    s_prime = node_offsets[alt] + prev_offsets[alt][loc]
                    T[s_i, s_prime] = p
        goal_start = node_offsets[goal]
        goal_idxs = set(range(goal_start, goal_start + maze.degree[goal] + 1))
        transient = [i for i in range(n_states) if i not in goal_idxs]
        full_to_q = {f: q for q, f in enumerate(transient)}
        Q = T[np.ix_(transient, transient)]
        N = _fundamental_matrix(Q)
        start_rows = [full_to_q[node_offsets[loc]] for loc in locs]
        total_path_length += float(N[start_rows, :].sum())

    return float(np.asarray(maze.distances_matrix).sum() / total_path_length)


def load_or_compute_gp_surfaces(
    study: LoadedStudyData,
    recompute: bool = False,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], np.ndarray]:
    """Load precomputed Figure 3c GP surfaces or recompute from exact Markov chains."""
    cache_npz = derived_dir() / "gp_path_efficiency_surfaces.npz"
    cache_meta = derived_dir() / "gp_path_efficiency_meta.json"
    if not recompute and cache_npz.exists() and cache_meta.exists():
        meta = json.loads(cache_meta.read_text())
        with np.load(cache_npz) as f:
            results = {
                name: (f[f"{name}_gx"], f[f"{name}_gy"], f[f"{name}_mu"])
                for name in MAZE_ORDER
            }
        return results, np.asarray(meta["bounds"], dtype=float)

    mazes = {name: study.mazes_dic[name] for name in MAZE_ORDER}
    nav_scale = 1.0 / (
        2.0 * feature_std_mazes_structural(list(mazes.values()), euclidean_advantage_fun)
    )
    scale_factors = np.array([nav_scale, 1.0], dtype=float)
    n_init, n_grid = 2**7, 120
    results = {}
    for name, maze in mazes.items():
        X = Sobol(d=2, scramble=True, seed=0).random(n_init)
        X = MARKOV_BOUNDS[:, 0] + X * (MARKOV_BOUNDS[:, 1] - MARKOV_BOUNDS[:, 0])
        y = np.array(
            [_evaluate_markov_path_efficiency(xi, maze, scale_factors) for xi in X],
            dtype=float,
        )
        kernel = ConstantKernel(1.0, (1e-3, 1e6)) * Matern(
            length_scale=[1.0, 1.0], length_scale_bounds=(1e-2, 1e3), nu=2.5
        )
        gp = GaussianProcessRegressor(
            kernel=kernel, alpha=1e-10, normalize_y=True, n_restarts_optimizer=5, random_state=0
        )
        gp.fit(X, y)
        gx = np.linspace(MARKOV_BOUNDS[0, 0], MARKOV_BOUNDS[0, 1], n_grid)
        gy = np.linspace(MARKOV_BOUNDS[1, 0], MARKOV_BOUNDS[1, 1], n_grid)
        GX, GY = np.meshgrid(gx, gy)
        MU = gp.predict(np.column_stack([GX.ravel(), GY.ravel()])).reshape(n_grid, n_grid)
        results[name] = (GX, GY, MU)
    return results, MARKOV_BOUNDS


def plot_gp_path_efficiency_row(
    study: LoadedStudyData, out_dir: Path, recompute: bool = False
) -> list[Path]:
    """Reproduce Figure 3c: GP path-efficiency heatmaps for vector + anti-backward agents."""
    results, bounds = load_or_compute_gp_surfaces(study, recompute=recompute)
    titles = ["Fully", "Original", "Maze A", "Maze B"]
    observed_min = min(results[name][2].min() for name in MAZE_ORDER)
    observed_max = max(results[name][2].max() for name in MAZE_ORDER)
    levels = 0.05 * (np.arange(round(observed_max / 0.05)) + 1)
    levels = levels[levels >= observed_min]

    fig = plt.figure(figsize=(15, 3.5), layout="constrained")
    grid = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.07])
    im = None
    for col, (name, title) in enumerate(zip(MAZE_ORDER, titles)):
        ax = fig.add_subplot(grid[0, col])
        gx, gy, surface = results[name]
        im = ax.imshow(
            surface, origin="lower", extent=bounds.ravel(), aspect="auto",
            vmin=0.0, vmax=1.0, cmap="viridis",
        )
        contours = ax.contour(gx, gy, surface, levels=levels, colors="k", linewidths=0.8)
        ax.clabel(contours, contours.levels[::2], inline=True, fmt="%.2f", fontsize=7)
        ax.set_title(title, fontsize=13)
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_yticks([0, 2, 4, 6, 8])
        ax.set_xlabel(r"$\beta_{\mathrm{vector}}$")
        if col == 0:
            ax.set_ylabel(r"$\beta_{\mathrm{anti-backward}}$")
        else:
            ax.set_yticklabels([])
    fig.colorbar(
        im, cax=fig.add_subplot(grid[0, 4]), ticks=[0, 0.5, 1],
        label="Path efficiency\n(pooled geodesic / pooled total steps)",
    )
    return _save_fig(fig, out_dir, "fig3c_gp_path_efficiency_row")


def plot_top_informative_mazes(study: LoadedStudyData, out_dir: Path) -> list[Path]:
    """Reproduce Supplementary Figure S2: top 6 mazes ranked by informative-state fraction."""
    ensemble = load_maze_search_ensemble()
    canonical_edges = [
        (tuple(u), tuple(v)) for u, v in study.metadata["canonical_grid_edges"]
    ]
    top6 = ensemble.nlargest(6, "fraction_informative_states")
    top_mazes = [decode_maze_bitmask(int(m), canonical_edges) for m in top6["edge_mask"]]

    all_vals = []
    for maze in top_mazes:
        all_vals.extend(maze.betweenness_centrality.values())
        all_vals.extend(maze.edge_betweenness_centrality.values())
    vmin, vmax = min(all_vals), max(all_vals)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    for ax, maze in zip(axes.flat, top_mazes):
        mx.draw(
            maze, centrality="betweenness", colorbars=False,
            nvmin=vmin, nvmax=vmax, evmin=vmin, evmax=vmax, ax=ax,
        )

    cmap = sns.cubehelix_palette(
        60, start=0.5, rot=-0.75, gamma=1, hue=1, reverse=False, light=0.85, dark=0.15, as_cmap=True
    )
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    fig.subplots_adjust(left=0.01, right=0.90, bottom=0.02, top=0.98, wspace=0.02, hspace=0.06)
    cbar_ax = fig.add_axes([0.92, 0.044, 0.0225, 0.912])
    for i in range(60):
        y0 = max(0.0, i / 60 - 0.002)
        h = min(1.0, (i + 1) / 60 + 0.002) - y0
        cbar_ax.add_patch(
            Rectangle((0, y0), 1, h, facecolor=cmap(i / 59), edgecolor="none", linewidth=0)
        )
    cbar_ax.set_xlim(0, 1)
    cbar_ax.set_ylim(0, 1)
    cbar_ax.set_xticks([])
    ticks = np.arange(0.0, 0.51, 0.1)
    cbar_ax.set_yticks(norm(ticks))
    cbar_ax.set_yticklabels([f"{v:.1f}" for v in ticks])
    cbar_ax.yaxis.tick_right()
    cbar_ax.yaxis.set_label_position("right")
    cbar_ax.tick_params(axis="y", labelsize=16)
    cbar_ax.set_ylabel("Betweenness centrality", rotation=90, labelpad=20, fontsize=16)
    return _save_fig(fig, out_dir, "figS2_top_informative_mazes")
