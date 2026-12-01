"""Generate standalone publication figure panels for every numerical figure in main.tex."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pycbm
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.ticker import MaxNLocator
from scipy import stats

from .data import LoadedStudyData, MAZE_ORDER, MAZE_PALETTE, load_pretraining_sessions
from .indices import PANELS, load_or_simulate_strategy_index_contours
from .modeling import (
    FEATURE_DISPLAY_LABELS,
    STAGE1_SUBSETS,
    load_or_fit_stage1_hbi,
    model_shortname,
)
from .optimization import (
    plot_gp_path_efficiency_row,
    plot_maze_layouts_centrality,
    plot_maze_search_pointcloud,
    plot_top_informative_mazes,
)
from .simulation import load_or_run_posterior_predictive
from .stats import build_exp2_within_day_trials


def _save(fig: plt.Figure, out_dir: Path, stem: str, dpi: int = 300) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for ext in ("svg", "png"):
        path = out_dir / f"{stem}.{ext}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        saved.append(path)
    plt.close(fig)
    return saved


def _exp2_day_offset(study: LoadedStudyData) -> dict[str, int]:
    offsets = {}
    cum = 0
    for m in MAZE_ORDER:
        offsets[m] = cum
        cum += len(study.experiment_days[m])
    return offsets


def plot_exp1_panels(study: LoadedStudyData, stats_dict: dict, out_dir: Path) -> None:
    """Figures 2a, 2b, 2c: Pilot experiment trial counts, excess steps, optimal choice rate."""
    # 2a: Trial counts
    tc1 = stats_dict["trial_counts"].query("exp_iter == 1 and maze_name == 'original'")
    fig, ax = plt.subplots(figsize=(5, 3.5))
    sns.lineplot(
        tc1, x="maze_day", y="n_trials", errorbar=("ci", 95), seed=7,
        color=MAZE_PALETTE["original"], marker="o", ax=ax,
    )
    ax.set(xlabel="Day", ylabel="Number of trials", xlim=(0.75, 9.25))
    ax.set_ylim(0, ax.get_ylim()[1])
    ax.set_xticks(range(1, 10))
    sns.despine(ax=ax)
    fig.tight_layout()
    _save(fig, out_dir, "fig2a_exp1_trial_counts")

    # 2b: Excess steps
    ex1 = stats_dict["excess_steps"].query("exp_iter == 1 and maze_name == 'original'")
    fig, ax = plt.subplots(figsize=(5, 3.5))
    sns.lineplot(
        ex1, x="maze_day", y="excess_steps", errorbar=("ci", 95), seed=7,
        color=MAZE_PALETTE["original"], marker="o", ax=ax,
    )
    ax.set(xlabel="Day", ylabel="Excess steps per trial", xlim=(0.75, 9.25))
    ax.set_ylim(0, ax.get_ylim()[1])
    ax.set_xticks(range(1, 10))
    sns.despine(ax=ax)
    fig.tight_layout()
    _save(fig, out_dir, "fig2b_exp1_excess_steps")

    # 2c: Conditional optimal choice rate
    c1 = stats_dict["conflict_exp1"]
    fig, ax = plt.subplots(figsize=(5, 3.35))
    sns.lineplot(
        c1, x="maze_day", y="optimal_choice_rate", color=MAZE_PALETTE["original"],
        errorbar=("ci", 95), n_boot=10000, seed=20261013, marker="o", ax=ax,
    )
    ax.axhline(0.5, color="0.35", linestyle="--", linewidth=1, zorder=0)
    ax.set(xlabel="Day", ylabel="Optimal choice rate", ylim=(0, 1), xlim=(0.75, 9.25))
    ax.set_xticks(range(1, 10))
    sns.despine(ax=ax)
    fig.tight_layout()
    _save(fig, out_dir, "fig2c_exp1_optimal_choice_rate")


def plot_exp2_panels(study: LoadedStudyData, stats_dict: dict, out_dir: Path) -> None:
    """Figures 4a, 4b, 4c: Main experiment trial counts, excess steps, optimal choice rate."""
    offsets = _exp2_day_offset(study)

    # 4a: Trial counts
    tc2 = stats_dict["trial_counts"].query("exp_iter == 2").copy()
    tc2["experiment_day"] = tc2["maze_day"] + tc2["maze_name"].map(offsets)
    fig, ax = plt.subplots(figsize=(8, 2.8))
    for maze in MAZE_ORDER:
        sub = tc2[tc2["maze_name"] == maze]
        sns.lineplot(
            sub, x="experiment_day", y="n_trials", errorbar=("ci", 95), seed=7,
            color=MAZE_PALETTE[maze], marker="o", legend=False, ax=ax,
        )
    ax.set(xlabel="Experiment day", ylabel="Number of trials")
    ax.set_ylim(0, ax.get_ylim()[1])
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    sns.despine(ax=ax)
    fig.tight_layout()
    _save(fig, out_dir, "fig4a_exp2_trial_counts")

    # 4b: Excess steps
    ex2 = stats_dict["excess_steps"].query("exp_iter == 2").copy()
    ex2["experiment_day"] = ex2["maze_day"] + ex2["maze_name"].map(offsets)
    fig, ax = plt.subplots(figsize=(8, 2.8))
    for maze in MAZE_ORDER:
        sub = ex2[ex2["maze_name"] == maze]
        sns.lineplot(
            sub, x="experiment_day", y="excess_steps", errorbar=("ci", 95), seed=7,
            color=MAZE_PALETTE[maze], marker="o", legend=False, ax=ax,
        )
    ax.set(xlabel="Experiment day", ylabel="Excess steps per trial")
    ax.set_ylim(0, ax.get_ylim()[1])
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    sns.despine(ax=ax)
    fig.tight_layout()
    _save(fig, out_dir, "fig4b_exp2_excess_steps")

    # 4c: Conditional optimal choice rate
    c2 = stats_dict["conflict_exp2"].copy()
    c2["experiment_day"] = c2["maze_day"] + c2["maze_name"].map(offsets)
    fig, ax = plt.subplots(figsize=(8, 2.4))
    for maze in MAZE_ORDER:
        sub = c2[c2["maze_name"] == maze]
        if len(sub):
            sns.lineplot(
                sub, x="experiment_day", y="optimal_choice_rate",
                color=MAZE_PALETTE[maze], errorbar=("ci", 95), n_boot=10000,
                seed=20261013, marker="o", legend=False, ax=ax,
            )
    ax.axhline(0.5, color="0.35", linestyle="--", linewidth=1, zorder=0)
    ax.set(xlabel="Experiment day", ylabel="Optimal choice rate", ylim=(0, 1), xlim=(0, 42.5))
    ax.set_xticks(np.arange(0, 43, 5))
    sns.despine(ax=ax)
    fig.tight_layout()
    _save(fig, out_dir, "fig4c_exp2_optimal_choice_rate")


def plot_strategy_index_panels(
    study: LoadedStudyData,
    stats_dict: dict,
    out_dir: Path,
    resimulate: bool = False,
) -> None:
    """Figures 2d & 4d: Vector vs structure index planes with 95% simulated KDE contours."""
    contours = load_or_simulate_strategy_index_contours(study, resimulate=resimulate)
    idx_df = stats_dict["strategy_indices"]
    agent_colors = {"vector": "#5b8fd9", "structure": "#e07a5f"}

    def _draw_panel(ax, exp_iter: int, maze_name: str, panel_key: str, title: str):
        for agent in ("vector", "structure"):
            spec = contours[panel_key][agent]
            for ring in spec["contour_polygons"]:
                poly = Polygon(
                    np.asarray(ring), closed=True, facecolor=agent_colors[agent],
                    edgecolor="none", alpha=0.25, zorder=1,
                )
                ax.add_patch(poly)
            mc = np.asarray(spec["mean_curve"])
            ax.plot(mc[:, 0], mc[:, 1], color=agent_colors[agent], linewidth=1.6, zorder=2, label=agent.title())

        sub = idx_df[(idx_df["exp_iter"] == exp_iter) & (idx_df["maze_name"] == maze_name)]
        first_day, last_day = int(sub["maze_day"].min()), int(sub["maze_day"].max())
        d1 = sub[sub["maze_day"] == first_day]
        d_last = sub[sub["maze_day"] == last_day]
        ax.scatter(
            d1["structure_index"], d1["vector_index"],
            facecolors="white", edgecolors="black", s=36, zorder=4, label=f"Day {first_day}",
        )
        ax.scatter(
            d_last["structure_index"], d_last["vector_index"],
            facecolors="black", edgecolors="black", s=36, zorder=5, label=f"Day {last_day}",
        )
        m1 = (d1["structure_index"].mean(), d1["vector_index"].mean())
        m2 = (d_last["structure_index"].mean(), d_last["vector_index"].mean())
        ax.annotate(
            "", xy=m2, xytext=m1,
            arrowprops=dict(arrowstyle="->", color="black", lw=1.6), zorder=6,
        )
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", title=title)
        ax.set_xlabel("Structure index")
        ax.set_ylabel("Vector index")

    # Fig 2d (pilot)
    fig, ax = plt.subplots(figsize=(3.8, 3.8))
    _draw_panel(ax, 1, "original", "original-exp1", "Pilot: Original")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    _save(fig, out_dir, "fig2d_exp1_strategy_indices")

    # Fig 4d (main: 4 mazes in one row)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharex=True, sharey=True)
    main_panels = [
        (2, "fully", "fully", "Fully"),
        (2, "original", "original-exp2", "Original"),
        (2, "maze1", "maze1", "Maze A"),
        (2, "maze2", "maze2", "Maze B"),
    ]
    for i, (ax, (ei, m, key, title)) in enumerate(zip(axes, main_panels)):
        _draw_panel(ax, ei, m, key, title)
        if i > 0:
            ax.set_ylabel("")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    _save(fig, out_dir, "fig4d_exp2_strategy_indices")


def plot_model_panels(
    study: LoadedStudyData,
    stats_dict: dict,
    out_dir: Path,
    refit_hbi: bool = False,
    resimulate_posterior: bool = False,
) -> None:
    """Figures 5b & 5c: Winning HBI group parameters and posterior predictive excess steps."""
    hbi_dir = (out_dir.parent / "stats/hbi_stage1") if refit_hbi else None
    cbm, hbi_path = load_or_fit_stage1_hbi(study, task_dir=hbi_dir, refit=False)
    hbi_df = stats_dict["hbi_params"]
    winner = int(hbi_df["winning_model_index"].iloc[0]) - 1
    param_names = STAGE1_SUBSETS[winner]
    display_names = [FEATURE_DISPLAY_LABELS.get(p, p) for p in param_names]

    # Fig 5b: Winning model group parameters
    means = hbi_df["group_mean"].to_numpy(dtype=float)
    errs = hbi_df["hierarchical_errorbar"].to_numpy(dtype=float)
    pvals = hbi_df["p"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = np.arange(len(means))
    ax.bar(x, means, yerr=errs, color="#4c72b0", alpha=0.85, capsize=4, edgecolor="black", linewidth=0.7)
    ax.axhline(0, color="0.3", linewidth=0.9)
    top = np.max(means + errs)
    for i, p in enumerate(pvals):
        sig = "****" if p < 1e-4 else "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "ns"
        ax.text(i, top * 1.07, sig, ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylim(min(0, float(np.min(means - errs)) * 1.2), top * 1.22)
    ax.set_xticks(x)
    ax.set_xticklabels(display_names, fontsize=9)
    ax.set_ylabel("Group parameter estimate")
    ax.grid(axis="y", alpha=0.3)
    sns.despine(ax=ax)
    fig.tight_layout()
    _save(fig, out_dir, "fig5b_hbi_winning_parameters")

    # Fig 5c: Posterior predictive excess steps
    pp = load_or_run_posterior_predictive(
        study, resimulate=resimulate_posterior, hbi_task_dir=hbi_dir
    )
    emp = pp[pp["source"] == "empirical"]
    sim = pp[pp["source"] == "posterior_predictive"]
    sim_group = (
        sim.groupby(["draw_id", "maze_name", "experiment_day"], observed=True)["excess_steps"]
        .mean()
        .reset_index()
    )
    sim_summary = (
        sim_group.groupby(["maze_name", "experiment_day"], observed=True)["excess_steps"]
        .agg(mean="mean", low=lambda s: s.quantile(0.025), high=lambda s: s.quantile(0.975))
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(8, 2.8))
    for maze in MAZE_ORDER:
        em = emp[emp["maze_name"] == maze]
        sns.lineplot(
            em, x="experiment_day", y="excess_steps", errorbar=("ci", 95), seed=7,
            color=MAZE_PALETTE[maze], marker="o", legend=False, ax=ax,
        )
        sm = sim_summary[sim_summary["maze_name"] == maze].sort_values("experiment_day")
        ax.plot(sm["experiment_day"], sm["mean"], color="black", linestyle=":", linewidth=1.6)
        ax.fill_between(
            sm["experiment_day"],
            sm["low"],
            sm["high"],
            color="#0a0a0a",
            alpha=0.255906,
            linewidth=0,
        )

    handles = [
        Line2D([0], [0], color="0.2", marker="o", lw=1.5, label="Data"),
        Line2D([0], [0], color="black", ls=":", lw=1.6, label="Simulation"),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper right")
    ax.set(xlabel="Experiment day", ylabel="Excess steps per trial")
    ax.set_ylim(0, ax.get_ylim()[1])
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    sns.despine(ax=ax)
    fig.tight_layout()
    _save(fig, out_dir, "fig5c_posterior_predictive_excess_steps")


def plot_supplementary_panels(study: LoadedStudyData, out_dir: Path) -> None:
    """Supplementary Figures S1 (pretraining), S3 (egocentric polar), and S5 (within-day)."""
    # Figure S1: Pretraining 2x2
    pre = load_pretraining_sessions()
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
    configs = [
        (axes[0, 0], 1, "n_trials", "Number of trials", "Pilot: Trials / session", "#17becf", False),
        (axes[0, 1], 1, "wrong_pokes_per_trial", "Invalid pokes / trial", "Pilot: Invalid pokes / trial", "#17becf", False),
        (axes[1, 0], 2, "n_trials", "Number of trials", "Main: Trials / session", "#e377c2", True),
        (axes[1, 1], 2, "wrong_pokes_per_trial", "Invalid pokes / trial", "Main: Invalid pokes / trial", "#e377c2", True),
    ]
    for ax, ei, ycol, ylabel, title, color, split_gaps in configs:
        sub = pre[pre["exp_iter"] == ei].dropna(subset=[ycol]).sort_values("pretraining_day")
        if split_gaps:
            days = sorted(sub["calendar_pretraining_day"].unique())
            seg_id = 0
            seg_map = {}
            for i, d in enumerate(days):
                if i > 0 and d - days[i - 1] > 1:
                    seg_id += 1
                seg_map[d] = seg_id
            sub = sub.assign(_seg=sub["calendar_pretraining_day"].map(seg_map))
            for _, seg in sub.groupby("_seg"):
                sns.lineplot(
                    seg, x="pretraining_day", y=ycol, errorbar=("ci", 95), seed=7,
                    marker="o", color=color, ax=ax,
                )
        else:
            sns.lineplot(
                sub, x="pretraining_day", y=ycol, errorbar=("ci", 95), seed=7,
                marker="o", color=color, ax=ax,
            )
        ax.set(xlabel="Pretraining day", ylabel=ylabel, title=title)
        ax.set_ylim(0, ax.get_ylim()[1])
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        sns.despine(ax=ax)
    fig.tight_layout()
    _save(fig, out_dir, "figS1_pretraining")

    # Figure S3: Egocentric turning polar plot (Exp 2)
    ego = study.infodf[study.infodf["exp_iter"] == 2]
    polar_map = {"0.0": 0.0, "90.0": np.pi / 2, "180.0": np.pi, "-90.0": 3 * np.pi / 2}
    polar_labels = {
        "0.0": "Straight ahead (0°)",
        "90.0": "Right turn (90°)",
        "180.0": "U-turn (180°)",
        "-90.0": "Left turn (-90°)",
    }
    bar_width = np.deg2rad(360 / 4 * 0.6) / len(MAZE_ORDER)
    fig, axes = plt.subplots(1, 2, subplot_kw=dict(projection="polar"), figsize=(11, 5))
    splits = [("First step", ego[ego["trial_step_count"] == 0]), ("Steps > 0", ego[ego["trial_step_count"] > 0])]
    for ax, (title, sub) in zip(axes, splits):
        counts = sub.groupby(["subject", "maze_name", "signed_angle_to_heading"], observed=True).size()
        frac = counts.groupby(level=["subject", "maze_name"], observed=True).transform(lambda s: s / s.sum()).reset_index(name="fraction")
        frac["signed_angle_to_heading"] = frac["signed_angle_to_heading"].astype(str)
        summ = frac.groupby(["maze_name", "signed_angle_to_heading"], observed=True)["fraction"].agg(["mean", "std"]).reset_index()
        for i, maze in enumerate(MAZE_ORDER):
            msub = summ[summ["maze_name"] == maze]
            for a_str, theta in polar_map.items():
                r = msub[msub["signed_angle_to_heading"] == a_str]
                val = float(r["mean"].iloc[0]) if len(r) else 0.0
                err = float(r["std"].iloc[0]) if len(r) else 0.0
                offset = (i - (len(MAZE_ORDER) - 1) / 2) * bar_width
                ax.bar(theta + offset, val, width=bar_width, alpha=0.8, color=MAZE_PALETTE[maze], yerr=err, ecolor="gray", capsize=2)
        ax.set_title(title, pad=18, fontsize=12, fontweight="bold")
        ax.set_xticks(list(polar_map.values()))
        ax.set_xticklabels([polar_labels[k] for k in polar_map], fontsize=9)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
    ymax = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(0, ymax)
    handles = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor=MAZE_PALETTE[m], markersize=10,
               label={"maze1": "maze A", "maze2": "maze B"}.get(m, m))
        for m in MAZE_ORDER
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.12, wspace=0.45)
    _save(fig, out_dir, "figS3_egocentric_polar_summary")

    # Figure S5: Within-day local linear smoothed excess steps (sigma = 5, trials 1..75)
    trials = build_exp2_within_day_trials(study)
    records = []
    for (maze, day, subj), group in trials.groupby(["maze_name", "maze_day", "subject"]):
        group = group.sort_values("trial_number")
        x = group["trial_number"].to_numpy(dtype=float)
        y = group["excess_steps"].to_numpy(dtype=float)
        for target in range(1, min(len(x), 75) + 1):
            dx = x - target
            w = np.exp(-0.5 * (dx / 5.0) ** 2)
            design = np.column_stack([np.ones(len(x)), dx])
            coef = np.linalg.lstsq(design * np.sqrt(w[:, None]), y * np.sqrt(w), rcond=None)[0]
            records.append(dict(maze_name=maze, maze_day=day, subject=subj, trial_number=target, value=float(coef[0])))
    fitted = pd.DataFrame(records)
    fitted["n_subjects"] = fitted.groupby(["maze_name", "maze_day", "trial_number"])["subject"].transform("nunique")
    fitted = fitted[fitted["n_subjects"] >= 5]
    summ = fitted.groupby(["maze_name", "maze_day", "trial_number"])["value"].agg(mean="mean", sem="sem", n="count").reset_index()
    margin = summ["sem"] * stats.t.ppf(0.975, summ["n"] - 1)
    summ["ci_low"] = summ["mean"] - margin
    summ["ci_high"] = summ["mean"] + margin

    fig, axes = plt.subplots(4, 4, figsize=(12, 9.5), sharex=True, sharey=True)
    day_order = [1, 2, 3, 10]
    maze_labels = {"fully": "Fully", "original": "Original", "maze1": "Maze A", "maze2": "Maze B"}
    for r_i, maze in enumerate(MAZE_ORDER):
        for c_i, day in enumerate(day_order):
            ax = axes[r_i, c_i]
            sub_f = fitted[(fitted["maze_name"] == maze) & (fitted["maze_day"] == day)]
            for _, sgrp in sub_f.groupby("subject"):
                ax.plot(sgrp["trial_number"], sgrp["value"], color=MAZE_PALETTE[maze], alpha=0.22, lw=0.8)
            sub_s = summ[(summ["maze_name"] == maze) & (summ["maze_day"] == day)].sort_values("trial_number")
            ax.fill_between(sub_s["trial_number"], sub_s["ci_low"], sub_s["ci_high"], color=MAZE_PALETTE[maze], alpha=0.25)
            ax.plot(sub_s["trial_number"], sub_s["mean"], color=MAZE_PALETTE[maze], lw=2.0)
            if r_i == 0:
                ax.set_title(f"Maze day {day}", fontsize=11)
            if c_i == 0:
                ax.set_ylabel(f"{maze_labels[maze]}\nExcess steps", fontsize=10)
            if r_i == 3:
                ax.set_xlabel("Trial number", fontsize=10)
            ax.set_xlim(1, 75)
            ax.set_ylim(0, 20)
            sns.despine(ax=ax)
    fig.tight_layout()
    _save(fig, out_dir, "figS5_within_day_excess_steps")


def generate_all_figures(
    study: LoadedStudyData,
    stats_dict: dict,
    fig_dir: Path,
    recompute_gp: bool = False,
    resimulate_indices: bool = False,
    refit_hbi: bool = False,
    resimulate_posterior: bool = False,
) -> None:
    """Generate all standalone numerical panels for the manuscript."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plot_exp1_panels(study, stats_dict, fig_dir)
        plot_maze_search_pointcloud(study, fig_dir)
        plot_maze_layouts_centrality(study, fig_dir)
        plot_gp_path_efficiency_row(study, fig_dir, recompute=recompute_gp)
        plot_exp2_panels(study, stats_dict, fig_dir)
        plot_strategy_index_panels(study, stats_dict, fig_dir, resimulate=resimulate_indices)
        plot_model_panels(
            study,
            stats_dict,
            fig_dir,
            refit_hbi=refit_hbi,
            resimulate_posterior=resimulate_posterior,
        )
        plot_supplementary_panels(study, fig_dir)
        plot_top_informative_mazes(study, fig_dir)
