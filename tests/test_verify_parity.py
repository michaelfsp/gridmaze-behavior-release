"""Regression tests for the pilot HBI release parity checks."""

import runpy
import shutil
from pathlib import Path

import pandas as pd
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_parity.py"
REFERENCE = SCRIPT.with_name("reference_manuscript_stats")
_PARITY_NS = runpy.run_path(str(SCRIPT))
verify_pilot_hbi_parity = _PARITY_NS["verify_pilot_hbi_parity"]
verify_hbi_joint_directional_parity = _PARITY_NS["verify_hbi_joint_directional_parity"]


@pytest.fixture
def pilot_stats(tmp_path):
    for reference in REFERENCE.iterdir():
        shutil.copyfile(reference, tmp_path / reference.name)
    return tmp_path


def test_pilot_parity_accepts_refit_roundoff(pilot_stats):
    path = pilot_stats / "hbi_pilot_parameter_tests.csv"
    parameters = pd.read_csv(path)
    parameters.loc[0, "group_mean"] += 4e-8
    parameters.loc[0, "t"] += 1.3e-6
    parameters.loc[0, "p"] += 4e-9
    parameters.to_csv(path, index=False)

    verify_pilot_hbi_parity(pilot_stats)


@pytest.mark.parametrize(
    ("name", "column", "message"),
    [
        ("model_comparison_pilot.csv", "protected_exceedance_probability", "Numeric mismatch"),
        ("hbi_pilot_parameter_tests.csv", "group_mean", "Numeric mismatch"),
        ("model_comparison_pilot_rows.tex", None, "Table S3 LaTeX rows mismatch"),
    ],
)
def test_pilot_parity_rejects_changed_results(pilot_stats, name, column, message):
    path = pilot_stats / name
    if column is None:
        path.write_bytes(path.read_bytes() + b"\n")
    else:
        results = pd.read_csv(path)
        results.loc[0, column] += 1e-4
        results.to_csv(path, index=False)

    with pytest.raises(AssertionError, match=message):
        verify_pilot_hbi_parity(pilot_stats)


def test_pilot_parity_requires_table_s3(pilot_stats):
    (pilot_stats / "model_comparison_pilot_rows.tex").unlink()

    with pytest.raises(FileNotFoundError, match="model_comparison_pilot_rows"):
        verify_pilot_hbi_parity(pilot_stats)


def test_joint_directional_parity_accepts_refit_roundoff(pilot_stats):
    path = pilot_stats / "hbi_joint_directional_posteriors.csv"
    df = pd.read_csv(path)
    df.loc[0, "p_pilot"] -= 2e-8
    df.loc[0, "p_both"] -= 2e-8
    df.loc[0, "tail_prob_both"] += 2e-8
    df.to_csv(path, index=False)

    verify_hbi_joint_directional_parity(pilot_stats)


@pytest.mark.parametrize(
    ("name", "column", "message"),
    [
        ("hbi_joint_directional_posteriors.csv", "p_both", "Numeric mismatch"),
        ("hbi_joint_directional_posteriors.csv", "marker", "String mismatch"),
        ("hbi_joint_directional_posteriors_rows.tex", None, "Table S4 LaTeX rows mismatch"),
    ],
)
def test_joint_directional_parity_rejects_changed_results(pilot_stats, name, column, message):
    path = pilot_stats / name
    if column is None:
        path.write_bytes(path.read_bytes() + b"\n")
    else:
        results = pd.read_csv(path)
        if column == "marker":
            results.loc[0, column] = "ns"
        else:
            results.loc[0, column] -= 1e-4
        results.to_csv(path, index=False)

    with pytest.raises(AssertionError, match=message):
        verify_hbi_joint_directional_parity(pilot_stats)


def test_joint_directional_parity_requires_table_s4(pilot_stats):
    (pilot_stats / "hbi_joint_directional_posteriors_rows.tex").unlink()

    with pytest.raises(FileNotFoundError, match="hbi_joint_directional_posteriors_rows"):
        verify_hbi_joint_directional_parity(pilot_stats)
