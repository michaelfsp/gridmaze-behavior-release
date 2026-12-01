"""Portable path resolution for the Grid-maze public release package."""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """Return the root directory of the release repository."""
    return Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    """Return the directory containing the public FAIR dataset.

    Override with the ``GRIDMAZE_DATA_DIR`` environment variable if the
    downloaded dataset archive is stored outside the code repository.
    """
    override = os.environ.get("GRIDMAZE_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return repo_root() / "data"


def derived_dir() -> Path:
    """Return the directory containing precomputed derived caches."""
    return data_dir() / "derived"


def output_dir() -> Path:
    """Return the root output directory for reproduced stats and figures."""
    override = os.environ.get("GRIDMAZE_OUTPUT_DIR")
    if override:
        path = Path(override).expanduser().resolve()
    else:
        path = repo_root() / "outputs"
    path.mkdir(parents=True, exist_ok=True)
    return path
