#!/usr/bin/env python3
"""Export clean, FAIR, machine-independent datasets from lab sources.

This script documents and executes the one-time export from the internal lab
analysis workspace into the portable public release package (data/). End users
of the public release do NOT need to run this script; they start directly from
data/.

Pass ``--lab-repo`` and ``--manuscript-repo`` (or set ``GRIDMAZE_LAB_REPO`` and
``GRIDMAZE_MANUSCRIPT_REPO``) if re-running the export from lab archives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import runpy
import shutil
import warnings
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

LAB_REPO = Path(os.environ.get("GRIDMAZE_LAB_REPO", "../behavior-manuscript")).resolve()
MANUSCRIPT_REPO = Path(
    os.environ.get("GRIDMAZE_MANUSCRIPT_REPO", "../Gridmaze_manuscript")
).resolve()
RELEASE_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = RELEASE_ROOT / "data"
DERIVED_DIR = DATA_DIR / "derived"

CANONICAL_GRID_EDGES: list[tuple[tuple[int, int], tuple[int, int]]] = (
    [((x, y), (x + 1, y)) for x in range(5) for y in range(6)]
    + [((x, y), (x, y + 1)) for x in range(6) for y in range(5)]
)
EDGE_TO_BIT = {
    (min(u, v), max(u, v)): i for i, (u, v) in enumerate(CANONICAL_GRID_EDGES)
}


def encode_maze_bitmask(maze: nx.Graph) -> int:
    mask = 0
    for u, v in maze.edges():
        key = (min(tuple(u), tuple(v)), max(tuple(u), tuple(v)))
        mask |= 1 << EDGE_TO_BIT[key]
    return mask


def restore_legacy_square_maze(maze):
    legacy_adj = maze.__dict__.pop("adj", None)
    legacy_node = maze.__dict__.pop("node", None)
    legacy_size = maze.__dict__.pop("size", None)
    if legacy_adj is not None:
        maze._adj = legacy_adj
    if legacy_node is not None:
        maze._node = legacy_node
    if legacy_size is not None and not hasattr(maze, "_maze_size"):
        maze._maze_size = legacy_size
    return maze


def export_maze_graphs(ns: dict) -> None:
    print("Exporting maze_graphs.json ...", flush=True)
    # Preserve the exact canonical node/edge ordering from the validated graph file
    # and augment with maze2_mod plus experimental schedules.
    ref_graphs = json.loads(
        (
            LAB_REPO
            / "results/manuscript_stats/conditional_unique_compatibility/maze_graphs.json"
        ).read_text()
    )
    mazes_dic = ns["mazes_dic"]
    graphs: dict[str, dict] = {}
    for name in ["fully", "original", "maze1", "maze2", "maze2_mod"]:
        if name in ref_graphs:
            graphs[name] = ref_graphs[name]
        else:
            g = mazes_dic[name]
            nodes = [[int(x), int(y)] for x, y in g.nodes()]
            edges = [
                [[int(u[0]), int(u[1])], [int(v[0]), int(v[1])]] for u, v in g.edges()
            ]
            graphs[name] = {"nodes": nodes, "edges": edges}

    exp1_days = [
        f"2014-12-{int(d):02d}" for d in ns["smallmaze"].experiment_days
    ]
    exp2_days = {
        maze: [f"{y}-{m}-{d}" for y, m, d in days]
        for maze, days in ns["experiment_days"].items()
    }
    payload = {
        "grid_size": 6,
        "maze_order": ["fully", "original", "maze1", "maze2"],
        "physical_mazes": list(graphs.keys()),
        "reporting_label_map": {"maze2_mod": "maze2"},
        "prior_maze": {
            "fully": None,
            "original": None,
            "maze1": "original",
            "maze2": "maze1",
            "maze2_mod": "maze1",
        },
        "canonical_grid_edges": [
            [[u[0], u[1]], [v[0], v[1]]] for u, v in CANONICAL_GRID_EDGES
        ],
        "graphs": graphs,
        "experiments": {
            "1": {
                "name": "pilot",
                "subjects": list(ns["smallmaze"].mice),
                "maze_order": ["original"],
                "days_by_maze": {"original": exp1_days},
            },
            "2": {
                "name": "main",
                "subjects": list(ns["mice"]),
                "maze_order": ["fully", "original", "maze1", "maze2"],
                "days_by_maze": exp2_days,
            },
        },
    }
    (DATA_DIR / "maze_graphs.json").write_text(json.dumps(payload, indent=2) + "\n")


def export_behavior_steps(ns: dict) -> None:
    print("Exporting behavior_steps.csv.gz ...", flush=True)
    df = ns["mega_df_features_unfiltered"].copy()
    locs = np.array(df["location"].tolist(), dtype=np.int8)
    goals = np.array(df["goal"].tolist(), dtype=np.int8)
    choices = np.array(df["choice"].tolist(), dtype=np.int8)

    physical = df["maze_name"].astype(str)
    pooled = physical.replace({"maze2_mod": "maze2"})

    out = pd.DataFrame(
        {
            "row_id": df["row_id"].astype(np.int64),
            "exp_iter": df["exp_iter"].astype(np.int8),
            "subject": df["subject"].astype(str),
            "date": pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d"),
            "experiment_day": df["experiment_day"].astype(np.int16),
            "maze_day": df["maze_day"].astype(np.int16),
            "physical_maze_name": physical,
            "maze_name": pooled,
            "session_trial_count": df["session_trial_count"].astype(np.int32),
            "trial_step_count": df["trial_step_count"].astype(np.int32),
            "session_step_count": df["session_step_count"].astype(np.int32),
            "time_ms": df["time"].astype(np.float64),
            "time_next_step_ms": df["time_next_step"].astype(np.float64),
            "step_duration_ms": df["step_duration"].astype(np.float64),
            "trial_delay_period_ms": df["trial_delay_period"].astype(np.float64),
            "location_x": locs[:, 0],
            "location_y": locs[:, 1],
            "goal_x": goals[:, 0],
            "goal_y": goals[:, 1],
            "choice_x": choices[:, 0],
            "choice_y": choices[:, 1],
            "heading": df["heading"].astype(str),
            "cardinal_choice": df["cardinal_choice"].astype(str),
            "maze_trial_count": df["maze_trial_count"].astype(np.int32),
            "maze_step_count": df["maze_step_count"].astype(np.int32),
            "maze_loc_count": df["maze_loc_count"].astype(np.int32),
            "maze_goal_count": df["maze_goal_count"].astype(np.int32),
            "maze_loc_goal_count": df["maze_loc_goal_count"].astype(np.int32),
            "trial_loc_count": df["trial_loc_count"].astype(np.int32),
        }
    )
    assert len(out) == 558175, f"Unexpected row count: {len(out)}"
    out.to_csv(DATA_DIR / "behavior_steps.csv.gz", index=False, compression="gzip")
    print(f"  Wrote {len(out):,} rows to behavior_steps.csv.gz", flush=True)


def export_pretraining() -> None:
    print("Exporting pretraining_sessions.csv ...", flush=True)
    qmd_path = LAB_REPO / "notebooks/pretraining.qmd"
    text = qmd_path.read_text()
    python_fence = "`" * 3 + "{python}"
    blocks = []
    pos = 0
    while True:
        start = text.find(python_fence, pos)
        if start < 0:
            break
        start = text.find("\n", start) + 1
        end = text.find("`" * 3, start)
        blocks.append(text[start:end])
        pos = end + 3

    setup_blocks = []
    for block in blocks:
        if "def finalize_pretraining_axis" in block:
            break
        setup_blocks.append(block)

    namespace: dict = {}
    exec("\n\n".join(setup_blocks), namespace)
    pre = namespace["pretraining_sessions"].copy()
    keep_cols = [
        "exp_iter",
        "controller",
        "subject",
        "date",
        "pretraining_day",
        "calendar_pretraining_day",
        "n_trials",
        "n_wrong_pokes",
        "wrong_pokes_per_trial",
        "n_goal_ports",
        "n_active_ports",
        "chance_adjusted_wrong_pokes_per_trial",
        "wrong_pokes_per_available_wrong_port_trial",
    ]
    keep_cols = [c for c in keep_cols if c in pre.columns]
    out = pre[keep_cols].sort_values(
        ["exp_iter", "pretraining_day", "subject"]
    ).copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out.to_csv(DATA_DIR / "pretraining_sessions.csv", index=False)
    print(f"  Wrote {len(out):,} rows to pretraining_sessions.csv", flush=True)


def export_maze_search_ensemble() -> None:
    print("Exporting maze_search_ensemble.csv.gz ...", flush=True)
    cache_dir = LAB_REPO / "pickle_cache"
    maze_sizes = [35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 55]
    n_mazes = 10000

    masks = []
    n_edges_list = []
    metrics = []
    inv_vmrs = []

    for ms in maze_sizes:
        with (cache_dir / f"{n_mazes}mazes_{ms}.pickle").open("rb") as f:
            mazes = [restore_legacy_square_maze(m) for m in pickle.load(f)]
        with (cache_dir / f"{n_mazes}mazes_{ms}_metric_m_eucred.pickle").open("rb") as f:
            metric_m = np.asarray(pickle.load(f), dtype=np.float64)
        with (cache_dir / f"{n_mazes}mazes_{ms}_nodebetweenness.pickle").open("rb") as f:
            centralities = pickle.load(f)

        assert len(mazes) == len(metric_m) == len(centralities) == n_mazes
        for maze, m_val, bc in zip(mazes, metric_m, centralities):
            mask = encode_maze_bitmask(maze)
            assert mask.bit_count() == ms, (ms, mask.bit_count())
            masks.append(mask)
            n_edges_list.append(ms)
            metrics.append(float(m_val))
            bc_arr = np.asarray(bc, dtype=np.float64)
            inv_vmrs.append(float(np.average(bc_arr) / np.var(bc_arr)))

    df = pd.DataFrame(
        {
            "maze_id": np.arange(len(masks), dtype=np.int32),
            "n_edges": np.asarray(n_edges_list, dtype=np.int16),
            "edge_mask": np.asarray(masks, dtype=np.uint64),
            "fraction_informative_states": np.asarray(metrics, dtype=np.float64),
            "betweenness_inv_vmr": np.asarray(inv_vmrs, dtype=np.float64),
        }
    )
    df.to_csv(DATA_DIR / "maze_search_ensemble.csv.gz", index=False, compression="gzip")
    print(f"  Wrote {len(df):,} mazes to maze_search_ensemble.csv.gz", flush=True)


def export_derived_caches() -> None:
    print("Exporting derived caches ...", flush=True)
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. GP path efficiency surfaces (convert pickle -> open NPZ + JSON)
    gp_pkl = LAB_REPO / "notebooks/pickle_cache/maze_layouts_markov_combined_gp_surfaces_v1.pkl"
    with gp_pkl.open("rb") as f:
        gp_cache = pickle.load(f)
    arrays = {}
    for name, (gx, gy, mu) in gp_cache["results"].items():
        arrays[f"{name}_gx"] = np.asarray(gx, dtype=np.float64)
        arrays[f"{name}_gy"] = np.asarray(gy, dtype=np.float64)
        arrays[f"{name}_mu"] = np.asarray(mu, dtype=np.float64)
    np.savez_compressed(DERIVED_DIR / "gp_path_efficiency_surfaces.npz", **arrays)
    (DERIVED_DIR / "gp_path_efficiency_meta.json").write_text(
        json.dumps(gp_cache["meta"], indent=2) + "\n"
    )

    # 2. HBI stage-1 fitted outputs (~136 KB)
    hbi_src = LAB_REPO / "results/manuscript_stats/manuscript_recording_refresh/models_corrected"
    hbi_dst = DERIVED_DIR / "hbi_stage1"
    if hbi_dst.exists():
        shutil.rmtree(hbi_dst)
    hbi_dst.mkdir(parents=True)
    for item in sorted(hbi_src.iterdir()):
        if item.is_file():
            shutil.copy2(item, hbi_dst / item.name)

    # 3. Posterior predictive simulation summaries (Fig 5c, 1,000 replicates)
    pp_src = LAB_REPO / "results/manuscript_stats/figure5c_replication_check"
    pp_dst = DERIVED_DIR / "posterior_predictive"
    if pp_dst.exists():
        shutil.rmtree(pp_dst)
    pp_dst.mkdir(parents=True, exist_ok=True)
    for name in [
        "parameter_draws.csv",
        "subject_draw_excess_steps.csv.gz",
        "curve_comparison.csv",
        "maze_comparison.csv",
        "validation.json",
    ]:
        shutil.copy2(pp_src / name, pp_dst / name)

    # 4. Strategy-index simulation settings & dense KDE contour geometry
    idx_dst = DERIVED_DIR / "strategy_indices"
    idx_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        LAB_REPO / "figures_export/index_mixture_review/settings.json",
        idx_dst / "settings.json",
    )
    shutil.copy2(
        LAB_REPO / "figures_export/index_mixture_review/reference_sessions.csv",
        idx_dst / "reference_sessions.csv",
    )
    shutil.copy2(
        LAB_REPO / "figures_export/index_dense/contours.csv",
        idx_dst / "contours.csv",
    )

    # Extract lightweight mean curves & 95% KDE contour polygons from dense NPZ archives
    # so fast-mode plotting reproduces Figs 2d & 4d without storing 113 MB of raw draws.
    import contourpy
    from scipy.stats import gaussian_kde
    from mazex.analysis.probs import _kde_mass_threshold
    import sys

    sys.path.insert(0, str(LAB_REPO / "scripts"))
    from refresh_index_contour_domain import GRID, STEP, density_grid
    from review_index_mixture import PANELS

    contour_payload = {}
    for _, _, panel in PANELS:
        contour_payload[panel] = {}
        for agent in ("vector", "structure"):
            with np.load(LAB_REPO / f"figures_export/index_dense/{panel}-fixed-{agent}.npz") as f:
                draws = f["draws"]
                beta = f["beta"]
            mean_curve = draws.mean(axis=1)
            points = np.ascontiguousarray(draws.reshape(-1, 2))
            kde = gaussian_kde(points.T)
            threshold = float(_kde_mass_threshold(kde, 0.95, 200))
            density = density_grid(points, kde.covariance, GRID, STEP)
            polygons, offsets = contourpy.contour_generator(
                x=GRID, y=GRID, z=density, fill_type="OuterOffset"
            ).filled(threshold, density.max() + 1)
            rings = []
            for poly, offs in zip(polygons, offsets):
                for a, b in zip(offs[:-1], offs[1:]):
                    rings.append(np.round(poly[a:b], 6).tolist())
            contour_payload[panel][agent] = {
                "beta": beta.tolist(),
                "mean_curve": np.round(mean_curve, 6).tolist(),
                "kde_threshold_95": threshold,
                "contour_polygons": rings,
            }
            print(f"  Extracted dense KDE contours: {panel} / {agent} ({len(rings)} rings)", flush=True)
    (idx_dst / "dense_contours.json").write_text(json.dumps(contour_payload, indent=2) + "\n")

    # 5. Reference manuscript stats for automated parity verification
    ref_dst = DERIVED_DIR / "reference_manuscript_stats"
    if ref_dst.exists():
        shutil.rmtree(ref_dst)
    shutil.copytree(MANUSCRIPT_REPO / "stats", ref_dst)


def write_checksums() -> None:
    lines = []
    for path in sorted(DATA_DIR.rglob("*")):
        if path.is_file() and path.name != "CHECKSUMS.sha256":
            rel = path.relative_to(DATA_DIR).as_posix()
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            lines.append(f"{digest}  {rel}")
    (DATA_DIR / "CHECKSUMS.sha256").write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(lines)} SHA-256 checksums to data/CHECKSUMS.sha256", flush=True)


def main() -> None:
    global LAB_REPO, MANUSCRIPT_REPO
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-repo", type=Path, default=LAB_REPO)
    parser.add_argument("--manuscript-repo", type=Path, default=MANUSCRIPT_REPO)
    args = parser.parse_args()
    LAB_REPO = args.lab_repo.resolve()
    MANUSCRIPT_REPO = args.manuscript_repo.resolve()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ns = runpy.run_path(str(LAB_REPO / "notebooks/_methods.py"))

    export_maze_graphs(ns)
    export_behavior_steps(ns)
    export_pretraining()
    export_maze_search_ensemble()
    export_derived_caches()
    write_checksums()
    print("Export complete!", flush=True)


if __name__ == "__main__":
    main()
