"""Reproducible data and analysis package for the Grid-maze manuscript.

Pereira, Godinho, Machens, Costa, & Akam:
"Flexible route planning and rapid structure learning by mice in complex environments"
"""

from .paths import data_dir, derived_dir, output_dir, repo_root

__all__ = ["data_dir", "derived_dir", "output_dir", "repo_root"]
__version__ = "1.0.0"
