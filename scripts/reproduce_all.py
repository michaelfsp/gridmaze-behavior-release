#!/usr/bin/env python3
"""Master entrypoint to reproduce all manuscript statistics, tables, and figure panels."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from gridmaze_release.data import LoadedStudyData, load_study_data
from gridmaze_release.efficiency import export_efficiency
from gridmaze_release.modeling import (
    load_or_fit_pilot_stage1_hbi,
    summarize_hbi_directional_posteriors,
    summarize_stage1_hbi,
)
from gridmaze_release.paths import output_dir
from gridmaze_release.plotting import generate_all_figures, plot_hbi_parameters
from gridmaze_release.stats import compute_all_manuscript_stats


def reproduce_pilot_hbi(
    study: LoadedStudyData,
    stats_out: Path,
    figs_out: Path | None,
    *,
    refit: bool = False,
) -> dict:
    fit = load_or_fit_pilot_stage1_hbi(study, stats_out / "hbi_stage1_pilot", refit=refit)
    comparison, params, rows = summarize_stage1_hbi(fit)
    stats_out.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(stats_out / "model_comparison_pilot.csv", index=False)
    params.to_csv(stats_out / "hbi_pilot_parameter_tests.csv", index=False)
    (stats_out / "model_comparison_pilot_rows.tex").write_text(rows + r"\hline" + "\n")
    if figs_out is not None:
        plot_hbi_parameters(fit, params, figs_out, pilot=True)
    return fit


def reproduce_hbi_directional_posteriors(
    main_fit: dict,
    pilot_fit: dict,
    stats_out: Path,
) -> None:
    posteriors_df = summarize_hbi_directional_posteriors(main_fit, pilot_fit)
    stats_out.mkdir(parents=True, exist_ok=True)
    posteriors_df.to_csv(stats_out / "hbi_directional_posteriors.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("fast", "full"),
        default="fast",
        help=(
            "'fast' uses bundled precomputed GP surfaces, Stage-1 HBI fits, "
            "posterior-predictive draws, and dense KDE contours (runs in ~1-2 min). "
            "'full' recomputes all expensive fits and Monte Carlo simulations from scratch."
        ),
    )
    parser.add_argument("--refit-hbi", action="store_true",
                        help="Refit the seven HBI models for both the main and pilot analyses.")
    parser.add_argument("--recompute-efficiency", action="store_true",
                        help="Repeat the four Figure S5 policy searches.")
    parser.add_argument("--recompute-gp", action="store_true", help="Recompute Fig 3c Markov GP surfaces from scratch.")
    parser.add_argument("--resimulate-indices", action="store_true", help="Resimulate Fig 2d/4d 200x5000 index contours.")
    parser.add_argument("--resimulate-posterior", action="store_true", help="Resimulate Fig 5c posterior predictive trajectories.")
    parser.add_argument("--skip-figures", action="store_true", help="Compute statistics and tables only.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to outputs/).")
    args = parser.parse_args()

    refit_hbi = args.refit_hbi or (args.mode == "full")
    recompute_gp = args.recompute_gp or (args.mode == "full")
    resimulate_indices = args.resimulate_indices or (args.mode == "full")
    resimulate_posterior = args.resimulate_posterior or (args.mode == "full")

    root_out = args.out_dir or output_dir()
    stats_out = root_out / "stats"
    figs_out = root_out / "figures"

    t0 = time.perf_counter()
    print("Loading FAIR study dataset ...", flush=True)
    study = load_study_data()
    print(
        f"  Loaded {len(study.steps_unfiltered):,} unfiltered steps "
        f"({len(study.steps_filtered):,} known-heading steps) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    t1 = time.perf_counter()
    print(f"Computing manuscript statistics (refit_hbi={refit_hbi}) ...", flush=True)
    stats_dict = compute_all_manuscript_stats(study, stats_out, refit_hbi=refit_hbi)
    stats_dict["path_efficiency"] = export_efficiency(
        study, stats_out, recompute=args.recompute_efficiency or args.mode == "full"
    )
    pilot_fit = reproduce_pilot_hbi(
        study, stats_out, None if args.skip_figures else figs_out, refit=refit_hbi
    )
    reproduce_hbi_directional_posteriors(stats_dict["hbi_cbm"], pilot_fit, stats_out)
    print(f"  Wrote statistics & LaTeX macros to {stats_out} in {time.perf_counter() - t1:.1f}s", flush=True)

    if not args.skip_figures:
        t2 = time.perf_counter()
        print(
            f"Generating manuscript figures (recompute_gp={recompute_gp}, "
            f"resimulate_indices={resimulate_indices}, resimulate_posterior={resimulate_posterior}) ...",
            flush=True,
        )
        generate_all_figures(
            study,
            stats_dict,
            figs_out,
            recompute_gp=recompute_gp,
            resimulate_indices=resimulate_indices,
            refit_hbi=refit_hbi,
            resimulate_posterior=resimulate_posterior,
        )
        print(f"  Wrote figures to {figs_out} in {time.perf_counter() - t2:.1f}s", flush=True)

    print(f"Done in {time.perf_counter() - t0:.1f}s total.", flush=True)


if __name__ == "__main__":
    main()
