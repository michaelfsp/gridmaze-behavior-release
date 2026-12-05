"""Reproduce all statistical tests, CSV tables, and LaTeX macros reported in the manuscript."""

from __future__ import annotations

import json
import math
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

import mazex as mx
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.multitest import multipletests

from .data import LoadedStudyData, MAZE_ORDER, load_pretraining_sessions
from .features import conditional_unique_choice_rates
from .modeling import load_or_fit_stage1_hbi, summarize_stage1_hbi


def _format_p(p: float) -> str:
    if not np.isfinite(p):
        return "NA"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def _format_int(value: int) -> str:
    return f"{int(value):,}"


def _latex_name(*parts: str) -> str:
    digit_words = {
        "0": "Zero",
        "1": "One",
        "2": "Two",
        "3": "Three",
        "4": "Four",
        "5": "Five",
        "6": "Six",
        "7": "Seven",
        "8": "Eight",
        "9": "Nine",
    }
    clean = "".join(
        part.replace("exp", "Exp")
        .replace("iter", "Iter")
        .replace("maze", "Maze")
        .replace("_", " ")
        .title()
        .replace(" ", "")
        .replace("*", "X")
        for part in parts
    ).replace("-", "")
    return "".join(digit_words.get(ch, ch) for ch in clean)


def build_dataset_counts(study: LoadedStudyData) -> pd.DataFrame:
    trial_id_cols = [
        "exp_iter",
        "subject",
        "maze_name",
        "maze_day",
        "session_trial_count",
    ]
    steps = study.steps_filtered
    unfilt = study.steps_unfiltered
    trial_counts = (
        unfilt.drop_duplicates(trial_id_cols)
        .groupby("exp_iter", observed=True)
        .size()
        .rename("total_trials")
    )
    summary = (
        pd.concat(
            [
                trial_counts,
                steps.groupby("exp_iter", observed=True).size().rename("total_steps"),
                steps[steps["n_available_nodes"] > 1]
                .groupby("exp_iter", observed=True)
                .size()
                .rename("steps_location_degree_gt_1"),
                steps[steps["n_available_nodes"] > 2]
                .groupby("exp_iter", observed=True)
                .size()
                .rename("steps_location_degree_gt_2"),
                steps[steps["n_available_nodes"].gt(2) & steps["is_revisit"].eq(0)]
                .groupby("exp_iter", observed=True)
                .size()
                .rename("steps_first_visit_location_degree_gt_2"),
            ],
            axis=1,
        )
        .fillna(0)
        .astype("int64")
    )
    return summary.reindex([1, 2]).rename_axis("exp_iter").reset_index()


def build_trial_counts(study: LoadedStudyData) -> pd.DataFrame:
    counts = (
        study.steps_filtered.groupby(
            ["exp_iter", "maze_name", "subject", "maze_day"], observed=True
        )["session_trial_count"]
        .nunique()
        .reset_index(name="n_trials")
    )
    counts = counts[counts["n_trials"] > 0].copy()
    counts["maze_name"] = counts["maze_name"].astype(str)
    return counts


def build_excess_steps(study: LoadedStudyData) -> pd.DataFrame:
    df = study.steps_unfiltered.copy()
    df["maze_name"] = df["maze_name"].astype(str)
    trial = (
        df.groupby(
            ["exp_iter", "maze_name", "subject", "maze_day", "session_trial_count"],
            observed=True,
            sort=False,
        )
        .agg(
            n_steps=("choice_was_optimal", "count"),
            trial_start_geodesic_dist_goal=("geodesic_dist_goal", "first"),
        )
        .reset_index()
    )
    trial["excess_steps"] = trial["n_steps"] - trial["trial_start_geodesic_dist_goal"]
    trial["maze_name"] = pd.Categorical(
        trial["maze_name"].replace({"maze2_mod": "maze2"}),
        categories=MAZE_ORDER,
        ordered=True,
    )
    return (
        trial.groupby(["exp_iter", "maze_name", "subject", "maze_day"], observed=True)[
            "excess_steps"
        ]
        .mean()
        .reset_index()
        .assign(maze_name=lambda d: d["maze_name"].astype(str))
    )


def build_strategy_indices(study: LoadedStudyData) -> pd.DataFrame:
    session_keys = ["exp_iter", "maze_name", "subject", "maze_day", "date"]
    sessions = study.steps_unfiltered.groupby(session_keys, observed=True, sort=False)
    rows = []
    for (exp_iter, maze_name, subject, maze_day, _), session_df in sessions:
        sort_cols = [
            c
            for c in ("session_trial_count", "trial_step_count", "session_step_count")
            if c in session_df
        ]
        session_df = session_df.sort_values(sort_cols)
        session = mx.data.load.load_session_from_steps_df(session_df, study.mazes_dic)
        steps = mx.analysis.iterators.first_exit(session)
        s_idx, v_idx = mx.analysis.probs.prob_plan_prob_vec(
            steps, spatial_distance="euclidian"
        )
        rows.append(
            {
                "exp_iter": int(exp_iter),
                "maze_name": "maze2" if maze_name == "maze2_mod" else str(maze_name),
                "subject": str(subject),
                "maze_day": int(maze_day),
                "structure_index": float(s_idx),
                "vector_index": float(v_idx),
                "index_radius": float(math.hypot(s_idx, v_idx)),
                "structure_minus_vector": float(s_idx - v_idx),
            }
        )
    return pd.DataFrame(rows)


def _anova_rm(df: pd.DataFrame, value_col: str, group: dict) -> dict:
    pivot = df.loc[:, ["subject", "maze_day", value_col]].dropna().pivot(
        index="subject", columns="maze_day", values=value_col
    ).dropna(axis=0, how="any")
    long = pivot.reset_index().melt(
        id_vars="subject", var_name="maze_day", value_name=value_col
    ).dropna()
    long["subject"] = long["subject"].astype(object)
    long["maze_day"] = long["maze_day"].astype(object)
    res = AnovaRM(long, depvar=value_col, subject="subject", within=["maze_day"]).fit()
    row = res.anova_table.iloc[0]
    df1, df2 = float(row["Num DF"]), float(row["Den DF"])
    f_val, p_val = float(row["F Value"]), float(row["Pr > F"])
    days = sorted(pivot.columns)
    return {
        **group,
        "test": "repeated_measures_anova",
        "metric": value_col,
        "n_subjects": int(pivot.shape[0]),
        "n_days": int(pivot.shape[1]),
        "first_day": int(days[0]),
        "last_day": int(days[-1]),
        "first_mean": float(pivot[days[0]].mean()),
        "last_mean": float(pivot[days[-1]].mean()),
        "df1": df1,
        "df2": df2,
        "F": f_val,
        "p": p_val,
        "partial_eta2": float((f_val * df1) / (f_val * df1 + df2)),
    }


def _paired_t(df: pd.DataFrame, value_col: str, group: dict) -> dict:
    pivot = df.pivot(index="subject", columns="period", values=value_col).dropna()
    t_val, p_val = stats.ttest_rel(pivot["last"], pivot["first"])
    diff = pivot["last"] - pivot["first"]
    return {
        **group,
        "test": "paired_t_last_vs_first",
        "metric": value_col,
        "n_subjects": int(pivot.shape[0]),
        "first_mean": float(pivot["first"].mean()),
        "last_mean": float(pivot["last"].mean()),
        "mean_difference_last_minus_first": float(diff.mean()),
        "df": int(pivot.shape[0] - 1),
        "t": float(t_val),
        "p": float(p_val),
        "cohens_dz": float(diff.mean() / diff.std(ddof=1)),
    }


def build_conflict_vs_chance_exp1(conflict: pd.DataFrame) -> pd.DataFrame:
    df = conflict.copy()
    df["optimal_minus_chance"] = df["optimal_choice_rate"] - df["chance_rate"]
    days = sorted(df["maze_day"].unique())
    rows = []
    for label, day_set in {
        "first_day": {days[0]},
        "last_day": {days[-1]},
        "all_days": set(days),
        "late_days": set(days[-2:]),
    }.items():
        vals = (
            df[df["maze_day"].isin(day_set)]
            .groupby("subject", observed=True)["optimal_minus_chance"]
            .mean()
        )
        t_val, p_val = stats.ttest_1samp(vals.to_numpy(), 0)
        rows.append(
            {
                "comparison": label,
                "n_subjects": int(vals.shape[0]),
                "mean_optimal_minus_chance": float(vals.mean()),
                "df": int(vals.shape[0] - 1),
                "t": float(t_val),
                "p": float(p_val),
            }
        )
    return pd.DataFrame(rows)


def build_first_day_conflict_vs_chance_exp2(conflict: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for maze_name, maze_data in conflict.groupby("maze_name", observed=True):
        if str(maze_name) == "fully" or maze_data.empty:
            continue
        first_day = int(maze_data["maze_day"].min())
        sd = maze_data[maze_data["maze_day"].eq(first_day)].copy()
        sd["optimal_minus_chance"] = sd["optimal_choice_rate"] - sd["chance_rate"]
        vals = sd["optimal_minus_chance"].dropna().to_numpy(dtype=float)
        res = stats.ttest_1samp(vals, popmean=0, alternative="greater")
        rows.append(
            {
                "exp_iter": 2,
                "maze_name": str(maze_name),
                "test": "one_sample_t_first_day_optimal_gt_chance",
                "metric": "optimal_choice_rate_minus_chance_rate",
                "alternative": "greater_than_zero",
                "first_day": first_day,
                "n_subjects": int(sd["subject"].nunique()),
                "n_subject_day_rows": int(len(vals)),
                "n_choices": int(sd["n_choices"].sum()),
                "mean_optimal_choice_rate": float(sd["optimal_choice_rate"].mean()),
                "mean_chance_rate": float(sd["chance_rate"].mean()),
                "mean_optimal_minus_chance": float(np.mean(vals)),
                "df": int(len(vals) - 1),
                "t": float(res.statistic),
                "p": float(res.pvalue),
                "cohens_d": float(np.mean(vals) / np.std(vals, ddof=1)),
            }
        )
    return pd.DataFrame(rows)


def build_first_last_index_tests(index_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = [(1, "original")] + [(2, m) for m in MAZE_ORDER]
    for exp_iter, maze_name in groups:
        sub = index_df[
            (index_df["exp_iter"] == exp_iter) & (index_df["maze_name"] == maze_name)
        ]
        days = sorted(sub["maze_day"].unique())
        period_df = sub[sub["maze_day"].isin([days[0], days[-1]])].copy()
        period_df["period"] = np.where(
            period_df["maze_day"].eq(days[0]), "first", "last"
        )
        sp = (
            period_df.groupby(["subject", "period"], observed=True)[
                [
                    "structure_index",
                    "vector_index",
                    "index_radius",
                    "structure_minus_vector",
                ]
            ]
            .mean()
            .reset_index()
        )
        for metric in [
            "index_radius",
            "structure_index",
            "vector_index",
            "structure_minus_vector",
        ]:
            rows.append(
                _paired_t(sp, metric, {"exp_iter": exp_iter, "maze_name": maze_name})
            )
    return pd.DataFrame(rows)


def build_last_day_structure_vs_vector_tests(index_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = [(1, "original")] + [(2, m) for m in MAZE_ORDER]
    for exp_iter, maze_name in groups:
        sub = index_df[
            (index_df["exp_iter"] == exp_iter) & (index_df["maze_name"] == maze_name)
        ]
        last_day = int(sub["maze_day"].max())
        sd = (
            sub[sub["maze_day"].eq(last_day)]
            .groupby("subject", observed=True)[
                ["structure_index", "vector_index", "structure_minus_vector"]
            ]
            .mean()
        )
        diff = sd["structure_minus_vector"].dropna()
        t_val, p_val = stats.ttest_1samp(diff.to_numpy(), 0, alternative="greater")
        rows.append(
            {
                "exp_iter": exp_iter,
                "maze_name": maze_name,
                "test": "one_sample_t_last_day_structure_gt_vector",
                "metric": "structure_minus_vector",
                "alternative": "greater_than_zero",
                "n_subjects": int(diff.shape[0]),
                "last_day": last_day,
                "structure_mean": float(sd.loc[diff.index, "structure_index"].mean()),
                "vector_mean": float(sd.loc[diff.index, "vector_index"].mean()),
                "mean_structure_minus_vector": float(diff.mean()),
                "df": int(diff.shape[0] - 1),
                "t": float(t_val),
                "p": float(p_val),
                "cohens_d": float(diff.mean() / diff.std(ddof=1)),
            }
        )
    return pd.DataFrame(rows)


def build_pretraining_first_last() -> pd.DataFrame:
    pre = load_pretraining_sessions()
    first_last = (
        pre.groupby("exp_iter")["pretraining_day"]
        .agg(first="min", last="max")
        .reset_index()
    )
    rows = []
    for row in first_last.itertuples(index=False):
        for period, day in {"first": row.first, "last": row.last}.items():
            sub = pre[
                (pre["exp_iter"] == row.exp_iter) & (pre["pretraining_day"] == day)
            ]
            rows.append(
                {
                    "exp_iter": int(row.exp_iter),
                    "period": period,
                    "pretraining_day": int(day),
                    "date": sub["date"].min().strftime("%Y-%m-%d"),
                    "n_subject_sessions": int(sub["subject"].nunique()),
                    "mean_trials": float(sub["n_trials"].mean()),
                    "sd_trials": float(sub["n_trials"].std()),
                }
            )
    return pd.DataFrame(rows)


def build_exp2_within_day_trials(study: LoadedStudyData) -> pd.DataFrame:
    """Reconstruct trial-level excess steps for Experiment 2 days 1, 2, 3, 10."""
    df = study.steps_unfiltered
    sub = df.loc[df["exp_iter"].eq(2) & df["maze_day"].isin([1, 2, 3, 10])].copy()
    sub["maze_name"] = sub["maze_name"].astype(str).replace({"maze2_mod": "maze2"})
    trials = (
        sub.groupby(
            ["subject", "maze_name", "maze_day", "session_trial_count"],
            observed=True,
            sort=False,
        )
        .agg(
            date=("date", "first"),
            n_steps=("choice_was_optimal", "count"),
            geodesic_dist_goal=("geodesic_dist_goal", "first"),
        )
        .reset_index()
    )
    trials["excess_steps"] = trials["n_steps"] - trials["geodesic_dist_goal"]
    trials = trials.sort_values(
        ["subject", "maze_name", "maze_day", "session_trial_count"]
    ).reset_index(drop=True)
    trials["trial_number"] = (
        trials.groupby(["subject", "maze_name", "maze_day"]).cumcount() + 1
    )
    trials["date"] = pd.to_datetime(trials["date"]).dt.strftime("%Y-%m-%d")
    return trials


def compute_within_day_raw_slopes(
    study: LoadedStudyData, out_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reproduce Table S2 and exp2_within_day_raw_slopes_macros.tex."""
    trials = build_exp2_within_day_trials(study)
    first75 = trials[trials["trial_number"].between(1, 75)].copy()

    slopes = []
    for (subject, maze, day), group in first75.groupby(
        ["subject", "maze_name", "maze_day"]
    ):
        group = group.sort_values("trial_number")
        x = group["trial_number"].to_numpy(dtype=float)
        y = group["excess_steps"].to_numpy(dtype=float)
        fit = stats.linregress(x, y)
        slopes.append(
            {
                "subject": subject,
                "maze_name": maze,
                "maze_day": int(day),
                "date": group["date"].iloc[0],
                "n_trials": len(group),
                "slope_steps_per_trial": float(fit.slope),
            }
        )
    slopes_df = pd.DataFrame(slopes).sort_values(["maze_day", "maze_name", "subject"])

    panel_rows = []
    for day in (1, 2, 3, 10):
        for maze in MAZE_ORDER:
            panel = slopes_df[
                slopes_df["maze_day"].eq(day) & slopes_df["maze_name"].eq(maze)
            ]
            vals = panel["slope_steps_per_trial"].to_numpy()
            res = stats.ttest_1samp(vals, 0, alternative="two-sided")
            mean = float(vals.mean())
            margin = float(stats.t.ppf(0.975, len(vals) - 1) * stats.sem(vals))
            panel_rows.append(
                {
                    "maze_day": day,
                    "maze_name": maze,
                    "n_mice": len(vals),
                    "n_trials": int(panel["n_trials"].sum()),
                    "min_trials": int(panel["n_trials"].min()),
                    "max_trials": int(panel["n_trials"].max()),
                    "n_negative_slopes": int((vals < 0).sum()),
                    "mean_slope_steps_per_trial": mean,
                    "ci_low": mean - margin,
                    "ci_high": mean + margin,
                    "t": float(res.statistic),
                    "df": len(vals) - 1,
                    "p_two_sided": float(res.pvalue),
                }
            )
    tests = pd.DataFrame(panel_rows)
    focus = tests["maze_day"].isin([1, 10])
    tests["p_holm_8_focus"] = np.nan
    tests.loc[focus, "p_holm_8_focus"] = multipletests(
        tests.loc[focus, "p_two_sided"], method="holm"
    )[1]
    tests["p_holm_16"] = multipletests(tests["p_two_sided"], method="holm")[1]
    tests["significant_holm_8_focus"] = tests["p_holm_8_focus"].lt(0.05)
    tests["significant_holm_16"] = tests["p_holm_16"].lt(0.05)

    out_dir.mkdir(parents=True, exist_ok=True)
    slopes_df.to_csv(out_dir / "exp2_within_day_raw_slopes_mouse_slopes.csv", index=False)
    tests.to_csv(out_dir / "exp2_within_day_raw_slopes_panel_tests.csv", index=False)

    maze_macros = {
        "fully": "Fully",
        "original": "Original",
        "maze1": "MazeA",
        "maze2": "MazeB",
    }
    day_macros = {1: "DayOne", 10: "DayTen"}
    lines = [
        "% Generated by gridmaze_release.stats.compute_within_day_raw_slopes.",
        "% Two-sided mouse-slope t tests; Holm-adjusted across eight day-1/day-10 panels.",
    ]
    day_lines = ["% Day-level summaries used in the Results."]
    for day, day_name in day_macros.items():
        panels = tests[tests["maze_day"].eq(day)]
        for maze, maze_name in maze_macros.items():
            row = panels[panels["maze_name"].eq(maze)].iloc[0]
            prefix = f"ExpTwoWithinDay{maze_name}{day_name}"
            lines.extend(
                [
                    f"\\newcommand{{\\{prefix}MeanSlope}}{{{row.mean_slope_steps_per_trial:.4f}}}",
                    f"\\newcommand{{\\{prefix}T}}{{{row.t:.3f}}}",
                    f"\\newcommand{{\\{prefix}HolmP}}{{{float(row.p_holm_8_focus):.5f}}}",
                ]
            )
        df_val = int(panels["df"].unique().item())
        p_max = Decimal(str(panels["p_holm_8_focus"].max()))
        p_bound = p_max.quantize(Decimal("0.0001"), rounding=ROUND_CEILING)
        prefix = f"ExpTwoWithinDay{day_name}"
        day_lines.extend(
            [
                f"\\newcommand{{\\{prefix}Df}}{{{df_val}}}",
                f"\\newcommand{{\\{prefix}TMin}}{{{panels.t.min():.3f}}}",
                f"\\newcommand{{\\{prefix}TMax}}{{{panels.t.max():.3f}}}",
                f"\\newcommand{{\\{prefix}HolmPBound}}{{\\leq {p_bound}}}",
            ]
        )
    (out_dir / "exp2_within_day_raw_slopes_macros.tex").write_text(
        "\n".join(lines + day_lines) + "\n"
    )
    return slopes_df, tests


def compute_all_manuscript_stats(
    study: LoadedStudyData,
    out_dir: Path,
    refit_hbi: bool = False,
) -> dict[str, pd.DataFrame]:
    """Compute and export every CSV table and LaTeX macro referenced by main.tex."""
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_counts = build_dataset_counts(study)
    trial_counts = build_trial_counts(study)
    excess = build_excess_steps(study)
    conflict_exp1 = conditional_unique_choice_rates(
        study.steps_filtered,
        study.mazes_dic,
        exp_iter=1,
        first_visit_only=True,
        trial_history=study.steps_unfiltered,
    )
    conflict_exp2 = conditional_unique_choice_rates(
        study.steps_filtered,
        study.mazes_dic,
        exp_iter=2,
        first_visit_only=True,
        trial_history=study.steps_unfiltered,
    )
    indices = build_strategy_indices(study)

    anova_rows = [
        _anova_rm(
            trial_counts.query("exp_iter == 1 and maze_name == 'original'"),
            "n_trials",
            {"exp_iter": 1, "maze_name": "original"},
        ),
        _anova_rm(
            excess.query("exp_iter == 1 and maze_name == 'original'"),
            "excess_steps",
            {"exp_iter": 1, "maze_name": "original"},
        ),
        _anova_rm(
            conflict_exp1.query("exp_iter == 1 and maze_name == 'original'"),
            "optimal_choice_rate",
            {"exp_iter": 1, "maze_name": "original"},
        ),
    ]
    for maze in MAZE_ORDER:
        anova_rows.append(
            _anova_rm(
                trial_counts.query("exp_iter == 2 and maze_name == @maze"),
                "n_trials",
                {"exp_iter": 2, "maze_name": maze},
            )
        )
        anova_rows.append(
            _anova_rm(
                excess.query("exp_iter == 2 and maze_name == @maze"),
                "excess_steps",
                {"exp_iter": 2, "maze_name": maze},
            )
        )
    anova = pd.DataFrame(anova_rows)

    chance_exp1 = build_conflict_vs_chance_exp1(conflict_exp1)
    chance_exp2_day1 = build_first_day_conflict_vs_chance_exp2(conflict_exp2)
    index_tests = build_first_last_index_tests(indices)
    last_day_index_tests = build_last_day_structure_vs_vector_tests(indices)

    hbi_task_dir = (out_dir / "hbi_stage1") if refit_hbi else None
    cbm, _ = load_or_fit_stage1_hbi(study, task_dir=hbi_task_dir, refit=refit_hbi)
    model_comp, hbi_params, table_s1_tex = summarize_stage1_hbi(cbm)
    pretraining_fl = build_pretraining_first_last()

    trial_counts.to_csv(out_dir / "trial_counts_subject_day.csv", index=False)
    excess.to_csv(out_dir / "excess_steps_subject_day.csv", index=False)
    conflict_exp1.to_csv(
        out_dir / "conflict_optimal_choice_subject_day_exp1.csv", index=False
    )
    conflict_exp2.to_csv(
        out_dir / "conflict_optimal_choice_subject_day_exp2_first_visit.csv",
        index=False,
    )
    indices.to_csv(out_dir / "strategy_indices_subject_day.csv", index=False)
    anova.to_csv(out_dir / "learning_curve_rm_anova.csv", index=False)
    chance_exp1.to_csv(out_dir / "optimal_choice_vs_chance_exp1.csv", index=False)
    chance_exp2_day1.to_csv(
        out_dir / "first_day_conflict_optimal_choice_vs_chance_exp2.csv", index=False
    )
    index_tests.to_csv(out_dir / "strategy_index_first_last_tests.csv", index=False)
    last_day_index_tests.to_csv(
        out_dir / "strategy_index_last_day_structure_vs_vector_tests.csv", index=False
    )
    hbi_params.to_csv(out_dir / "hbi_parameter_tests.csv", index=False)
    model_comp.to_csv(out_dir / "model_comparison_stage1.csv", index=False)
    (out_dir / "model_comparison_stage1_rows.tex").write_text(table_s1_tex)
    pretraining_fl.to_csv(
        out_dir / "pretraining_first_last_trial_counts.csv", index=False
    )

    # Write results_claim_stats.tex
    lines = [
        "% Auto-generated by gridmaze_release.stats.compute_all_manuscript_stats",
        "% Optimal choices: unique conditional recommendations; reference = 0.5.",
        f"\\newcommand{{\\DatasetNavigationTrajectories}}{{{_format_int(int(dataset_counts['total_trials'].sum()))}}}",
        f"\\newcommand{{\\DatasetFirstVisitDecisionPointsThreeFourActions}}{{{_format_int(int(dataset_counts['steps_first_visit_location_degree_gt_2'].sum()))}}}",
    ]
    for row in anova.itertuples(index=False):
        prefix = _latex_name(f"Exp{row.exp_iter}", str(row.maze_name), row.metric)
        lines.extend(
            [
                f"\\newcommand{{\\{prefix}AnovaF}}{{{row.F:.2f}}}",
                f"\\newcommand{{\\{prefix}AnovaDf}}{{{row.df1:.0f}, {row.df2:.0f}}}",
                f"\\newcommand{{\\{prefix}AnovaP}}{{{_format_p(row.p)}}}",
            ]
        )
    for row in chance_exp1.itertuples(index=False):
        prefix = _latex_name("Exp1", "optimal_choice", str(row.comparison))
        lines.extend(
            [
                f"\\newcommand{{\\{prefix}T}}{{{row.t:.2f}}}",
                f"\\newcommand{{\\{prefix}Df}}{{{row.df}}}",
                f"\\newcommand{{\\{prefix}P}}{{{_format_p(row.p)}}}",
            ]
        )
    for row in chance_exp2_day1.itertuples(index=False):
        prefix = _latex_name("Exp2", str(row.maze_name), "first_visit_conflict_first_day")
        lines.extend(
            [
                f"\\newcommand{{\\{prefix}Mean}}{{{row.mean_optimal_choice_rate:.2f}}}",
                f"\\newcommand{{\\{prefix}Chance}}{{{row.mean_chance_rate:.2f}}}",
                f"\\newcommand{{\\{prefix}MeanMinusChance}}{{{row.mean_optimal_minus_chance:.2f}}}",
                f"\\newcommand{{\\{prefix}N}}{{{row.n_subjects}}}",
                f"\\newcommand{{\\{prefix}T}}{{{row.t:.2f}}}",
                f"\\newcommand{{\\{prefix}Df}}{{{row.df}}}",
                f"\\newcommand{{\\{prefix}P}}{{{_format_p(row.p)}}}",
            ]
        )
    for row in index_tests.itertuples(index=False):
        if row.metric != "index_radius":
            continue
        prefix = _latex_name(f"Exp{row.exp_iter}", str(row.maze_name), "IndexRadius")
        lines.extend(
            [
                f"\\newcommand{{\\{prefix}PairedT}}{{{row.t:.2f}}}",
                f"\\newcommand{{\\{prefix}PairedDf}}{{{row.df}}}",
                f"\\newcommand{{\\{prefix}PairedP}}{{{_format_p(row.p)}}}",
            ]
        )
    for row in last_day_index_tests.itertuples(index=False):
        prefix = _latex_name(
            f"Exp{row.exp_iter}", str(row.maze_name), "structure_minus_vector_last_day"
        )
        lines.extend(
            [
                f"\\newcommand{{\\{prefix}StructureMean}}{{{row.structure_mean:.2f}}}",
                f"\\newcommand{{\\{prefix}VectorMean}}{{{row.vector_mean:.2f}}}",
                f"\\newcommand{{\\{prefix}Mean}}{{{row.mean_structure_minus_vector:.2f}}}",
                f"\\newcommand{{\\{prefix}T}}{{{row.t:.2f}}}",
                f"\\newcommand{{\\{prefix}Df}}{{{row.df}}}",
                f"\\newcommand{{\\{prefix}P}}{{{_format_p(row.p)}}}",
            ]
        )
    for row in hbi_params.itertuples(index=False):
        prefix = _latex_name("Hbi", str(row.parameter))
        lines.extend(
            [
                f"\\newcommand{{\\{prefix}T}}{{{row.t:.2f}}}",
                f"\\newcommand{{\\{prefix}Df}}{{{row.df}}}",
                f"\\newcommand{{\\{prefix}P}}{{{_format_p(row.p)}}}",
            ]
        )
    for row in pretraining_fl.itertuples(index=False):
        prefix = _latex_name(f"Exp{row.exp_iter}", "pretraining", str(row.period))
        lines.extend(
            [
                f"\\newcommand{{\\{prefix}Day}}{{{row.pretraining_day}}}",
                f"\\newcommand{{\\{prefix}Date}}{{{row.date}}}",
                f"\\newcommand{{\\{prefix}N}}{{{row.n_subject_sessions}}}",
                f"\\newcommand{{\\{prefix}MeanTrials}}{{{row.mean_trials:.2f}}}",
                f"\\newcommand{{\\{prefix}SdTrials}}{{{row.sd_trials:.2f}}}",
            ]
        )
    (out_dir / "results_claim_stats.tex").write_text("\n".join(lines) + "\n")
    (out_dir / "optimal_choice_analysis.json").write_text(
        json.dumps(
            {
                "criterion": "conditional_unique",
                "reference": 0.5,
                "observed_choice_condition": "either unique non-backward recommendation",
                "first_visit_only": True,
                "physical_topology": True,
                "zero_start_trials_excluded": True,
                "choice_counts": {
                    "exp1": int(conflict_exp1["n_choices"].sum()),
                    "exp2": int(conflict_exp2["n_choices"].sum()),
                },
                "policy_bound": "At most 0.5 for any nonnegative Euclidean-softmax strength plus anti-backward weight",
            },
            indent=2,
        )
        + "\n"
    )

    slopes_df, slope_tests = compute_within_day_raw_slopes(study, out_dir)

    return {
        "dataset_counts": dataset_counts,
        "trial_counts": trial_counts,
        "excess_steps": excess,
        "conflict_exp1": conflict_exp1,
        "conflict_exp2": conflict_exp2,
        "strategy_indices": indices,
        "anova": anova,
        "chance_exp1": chance_exp1,
        "chance_exp2_day1": chance_exp2_day1,
        "index_tests": index_tests,
        "last_day_index_tests": last_day_index_tests,
        "model_comparison": model_comp,
        "hbi_params": hbi_params,
        "hbi_cbm": cbm,
        "pretraining_first_last": pretraining_fl,
        "within_day_slopes": slopes_df,
        "within_day_tests": slope_tests,
    }
