#!/usr/bin/env python3
"""Verify data SHA-256 checksums and parity with published manuscript results."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from gridmaze_release.paths import data_dir, derived_dir, output_dir


def verify_checksums() -> int:
    root = data_dir()
    manifest = root / "CHECKSUMS.sha256"
    assert manifest.is_file(), f"Missing checksum manifest: {manifest}"
    checked = 0
    for line in manifest.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split(None, 1)
        path = root / rel
        assert path.is_file(), f"Missing data file listed in CHECKSUMS.sha256: {rel}"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == expected, f"Checksum mismatch for {rel}: {actual} != {expected}"
        checked += 1
    return checked


def parse_latex_macros(text: str) -> dict[str, str]:
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", text))


def verify_csv_parity(
    generated: Path,
    reference: Path,
    atol: float = 1e-10,
    *,
    column_atol: dict[str, float] | None = None,
) -> None:
    df_gen = pd.read_csv(generated)
    df_ref = pd.read_csv(reference)
    if column_atol is None:
        column_atol = {}
    assert list(df_gen.columns) == list(df_ref.columns), (
        f"Column mismatch in {generated.name}: {list(df_gen.columns)} vs {list(df_ref.columns)}"
    )
    assert len(df_gen) == len(df_ref), (
        f"Row count mismatch in {generated.name}: {len(df_gen)} vs {len(df_ref)}"
    )
    for col in df_ref.columns:
        if pd.api.types.is_numeric_dtype(df_ref[col]):
            np.testing.assert_allclose(
                df_gen[col].to_numpy(dtype=float),
                df_ref[col].to_numpy(dtype=float),
                atol=column_atol.get(col, atol),
                rtol=1e-9,
                equal_nan=True,
                err_msg=f"Numeric mismatch in {generated.name} column '{col}'",
            )
        else:
            assert df_gen[col].astype(str).tolist() == df_ref[col].astype(str).tolist(), (
                f"String mismatch in {generated.name} column '{col}'"
            )


def verify_pilot_hbi_parity(stats_dir: Path) -> None:
    # These manuscript exports are bundled with the checker, so it also works
    # when GRIDMAZE_DATA_DIR points to the original dataset archive.
    reference_dir = Path(__file__).resolve().with_name("reference_manuscript_stats")
    comparison = "model_comparison_pilot.csv"
    verify_csv_parity(stats_dir / comparison, reference_dir / comparison)
    print(f"  PASS CSV parity: {comparison}", flush=True)

    parameters = "hbi_pilot_parameter_tests.csv"
    verify_csv_parity(
        stats_dir / parameters,
        reference_dir / parameters,
        # Allow numerical differences observed in the portable pilot refit.
        column_atol={
            "group_mean": 1e-7,
            "hierarchical_errorbar": 5e-8,
            "t": 2e-6,
            "p": 1e-8,
        },
    )
    print(f"  PASS CSV parity: {parameters}", flush=True)

    rows = "model_comparison_pilot_rows.tex"
    assert (stats_dir / rows).read_bytes() == (reference_dir / rows).read_bytes(), (
        "Table S3 LaTeX rows mismatch"
    )
    print(f"  PASS Table S3 LaTeX parity: {rows}", flush=True)


def verify_hbi_directional_parity(stats_dir: Path) -> None:
    reference_dir = Path(__file__).resolve().with_name("reference_manuscript_stats")
    posteriors_csv = "hbi_directional_posteriors.csv"
    verify_csv_parity(
        stats_dir / posteriors_csv,
        reference_dir / posteriors_csv,
        column_atol={
            "p_pilot": 1e-7,
            "tail_prob_pilot": 1e-7,
            "quadrature_abserr_main": 1e-9,
            "quadrature_abserr_pilot": 1e-9,
        },
    )
    print(f"  PASS CSV parity: {posteriors_csv}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats-dir", type=Path, default=None)
    args = parser.parse_args()

    n_files = verify_checksums()
    print(f"Verified SHA-256 checksums for {n_files} files in data/.", flush=True)

    stats_dir = args.stats_dir or (output_dir() / "stats")
    ref_dir = derived_dir() / "reference_manuscript_stats"

    csv_names = [
        "trial_counts_subject_day.csv",
        "excess_steps_subject_day.csv",
        "conflict_optimal_choice_subject_day_exp1.csv",
        "conflict_optimal_choice_subject_day_exp2_first_visit.csv",
        "strategy_indices_subject_day.csv",
        "learning_curve_rm_anova.csv",
        "optimal_choice_vs_chance_exp1.csv",
        "first_day_conflict_optimal_choice_vs_chance_exp2.csv",
        "strategy_index_first_last_tests.csv",
        "strategy_index_last_day_structure_vs_vector_tests.csv",
        "hbi_parameter_tests.csv",
        "exp2_within_day_raw_slopes_panel_tests.csv",
    ]
    for name in csv_names:
        verify_csv_parity(stats_dir / name, ref_dir / name)
        print(f"  PASS CSV parity: {name}", flush=True)

    for tex_name in ("results_claim_stats.tex", "exp2_within_day_raw_slopes_macros.tex"):
        gen_macros = parse_latex_macros((stats_dir / tex_name).read_text())
        ref_macros = parse_latex_macros((ref_dir / tex_name).read_text())
        assert gen_macros == ref_macros, (
            f"LaTeX macro mismatch in {tex_name}:\n"
            f"  missing={set(ref_macros) - set(gen_macros)}\n"
            f"  extra={set(gen_macros) - set(ref_macros)}\n"
            f"  diff={ {k: (gen_macros[k], ref_macros[k]) for k in gen_macros if k in ref_macros and gen_macros[k] != ref_macros[k]} }"
        )
        print(f"  PASS LaTeX macro parity: {tex_name} ({len(gen_macros)} macros)", flush=True)

    gen_json = json.loads((stats_dir / "optimal_choice_analysis.json").read_text())
    ref_json = json.loads((ref_dir / "optimal_choice_analysis.json").read_text())
    for key in (
        "criterion",
        "reference",
        "observed_choice_condition",
        "first_visit_only",
        "physical_topology",
        "choice_counts",
    ):
        assert gen_json[key] == ref_json[key], f"JSON mismatch on {key}: {gen_json[key]} != {ref_json[key]}"
    print("  PASS JSON parity: optimal_choice_analysis.json", flush=True)

    gen_s1 = (stats_dir / "model_comparison_stage1_rows.tex").read_text()
    ref_s1 = (derived_dir() / "hbi_stage1/model_comparison_stage1_rows.tex").read_text()
    assert gen_s1 == ref_s1, "Table S1 LaTeX rows mismatch"
    print("  PASS Table S1 LaTeX parity: model_comparison_stage1_rows.tex", flush=True)

    reference = Path(__file__).resolve().with_name("reference_manuscript_stats")
    for name in ("path_efficiency_subject_day.csv", "path_efficiency_daily.csv"):
        verify_csv_parity(stats_dir / name, reference / name)
        print(f"  PASS Figure S5 parity: {name}", flush=True)
    name = "path_efficiency_maxima.tex"
    assert (stats_dir / name).read_text() == (reference / name).read_text(), name
    print(f"  PASS LaTeX macro parity: {name}", flush=True)

    verify_pilot_hbi_parity(stats_dir)
    verify_hbi_directional_parity(stats_dir)
    print("ALL PARITY CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
