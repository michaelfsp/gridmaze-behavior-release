"""Automated integrity and reproducibility tests for the public release package."""

from __future__ import annotations

import hashlib
import json

import networkx as nx
import numpy as np

from gridmaze_release.data import (
    decode_maze_bitmask,
    load_maze_metadata,
    load_maze_search_ensemble,
    load_pretraining_sessions,
)
from gridmaze_release.features import conditional_unique_choice
from gridmaze_release.paths import data_dir


def test_data_checksums():
    root = data_dir()
    manifest = root / "CHECKSUMS.sha256"
    assert manifest.is_file()
    entries = [line.strip() for line in manifest.read_text().splitlines() if line.strip()]
    assert len(entries) >= 10
    for line in entries:
        digest, rel = line.split(None, 1)
        path = root / rel
        assert path.is_file(), rel
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, rel


def test_maze_graphs_connectivity_and_sizes():
    meta = load_maze_metadata()
    assert len(meta["canonical_grid_edges"]) == 60
    expected_edges = {"fully": 60, "original": 39, "maze1": 42, "maze2": 40, "maze2_mod": 39}
    for name, n_edges in expected_edges.items():
        g = nx.Graph()
        g.add_nodes_from(tuple(n) for n in meta["graphs"][name]["nodes"])
        g.add_edges_from((tuple(u), tuple(v)) for u, v in meta["graphs"][name]["edges"])
        assert g.number_of_nodes() == 36
        assert g.number_of_edges() == n_edges
        assert nx.is_connected(g)


def test_maze_search_bitmask_decoding():
    meta = load_maze_metadata()
    canonical = [(tuple(u), tuple(v)) for u, v in meta["canonical_grid_edges"]]
    ensemble = load_maze_search_ensemble()
    assert len(ensemble) == 170000
    top6 = ensemble.nlargest(6, "fraction_informative_states")
    for row in top6.itertuples(index=False):
        maze = decode_maze_bitmask(int(row.edge_mask), canonical)
        assert maze.number_of_nodes() == 36
        assert maze.number_of_edges() == int(row.n_edges)
        assert nx.is_connected(maze)


def test_pretraining_table_shape():
    pre = load_pretraining_sessions()
    assert set(pre["exp_iter"]) == {1, 2}
    assert len(pre) == 224


def test_conditional_unique_choice_semantics():
    nodes = [(0, 1), (1, 0), (1, 2)]
    res = conditional_unique_choice(
        nodes=nodes,
        geodesic_distances=[1.0, 3.0, 2.0],
        euclidean_distances=[2.0, 1.0, 3.0],
        backward_node=(1, 2),
        choice=(0, 1),
    )
    assert res["eligible"] is True
    assert res["optimal"] == 1
    assert np.isclose(res["chance"], 0.5)


def test_posterior_predictive_archive_has_1000_replicates():
    import pandas as pd

    pp_dir = data_dir() / "derived/posterior_predictive"
    validation = json.loads((pp_dir / "validation.json").read_text())
    assert validation["n_replicates"] == 1000
    assert validation["n_subjects"] == 8
    draws = pd.read_csv(pp_dir / "parameter_draws.csv")
    assert len(draws) == 1000 * 8
    assert draws["draw_id"].nunique() == 1000
    excess = pd.read_csv(pp_dir / "subject_draw_excess_steps.csv.gz")
    sim = excess[excess["source"] == "posterior_predictive"]
    assert sim["draw_id"].nunique() == 1000


def test_hbi_directional_posteriors_reproduce_reference():
    import pickle
    from pathlib import Path
    import pandas as pd

    from gridmaze_release.modeling import (
        HBI_NAME,
        summarize_hbi_directional_posteriors,
    )

    main_path = data_dir() / "derived/hbi_stage1" / f"hbi__{HBI_NAME}"
    with main_path.open("rb") as stream:
        main_fit = pickle.load(stream)
    pilot_ref = json.loads(
        (Path(__file__).resolve().parents[1] / "src/gridmaze_release/pilot_hbi_reference.json").read_text()
    )
    df = summarize_hbi_directional_posteriors(main_fit, pilot_ref["fit"])
    assert len(df) == 2
    assert "p_both" not in df.columns
    assert df["claim"].tolist() == [
        "Structure > Vector",
        "Structure x experience > Vector x experience",
    ]
    assert np.allclose(df["tail_prob_main"], 1.0 - df["p_main"])
    assert np.allclose(df["tail_prob_pilot"], 1.0 - df["p_pilot"])
    ref_df = pd.read_csv(
        Path(__file__).resolve().parents[1]
        / "scripts/reference_manuscript_stats/hbi_directional_posteriors.csv"
    )
    pd.testing.assert_frame_equal(df, ref_df)
