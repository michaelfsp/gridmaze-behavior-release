"""Generate standalone publication figure panels for every numerical figure in main.tex."""

from __future__ import annotations

import warnings
from math import ceil, floor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import MaxNLocator
from scipy import stats

from .data import LoadedStudyData, MAZE_DISPLAY_NAMES, MAZE_ORDER, MAZE_PALETTE, load_pretraining_sessions
from .indices import PANELS, load_or_simulate_strategy_index_contours
from .modeling import (
    FEATURE_DISPLAY_LABELS,
    STAGE1_SUBSETS,
    load_or_fit_stage1_hbi,
)
from .optimization import (
    plot_gp_path_efficiency_row,
    plot_maze_layouts_centrality,
    plot_maze_search_pointcloud,
    plot_top_informative_mazes,
)
from .simulation import load_or_run_posterior_predictive
from .stats import build_exp2_within_day_trials


def _save(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    dpi: int = 300,
    *,
    bbox_inches: str | None = "tight",
    transparent: bool = False,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for ext in ("svg", "png"):
        path = out_dir / f"{stem}.{ext}"
        fig.savefig(path, dpi=dpi, bbox_inches=bbox_inches, transparent=transparent)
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
    # Match the manuscript's purple_olive palette (notebooks/indices_plot.qmd).
    agent_colors = {"vector": "#bcbd22", "structure": "#9467bd"}
    first_color = "0.20"
    last_color = "0.85"

    def _draw_panel(ax, exp_iter: int, maze_name: str, panel_key: str, title: str):
        ax.set_facecolor("#f7f7f7")
        ax.set_axisbelow(True)
        ax.grid(True, color="white", linewidth=0.8)
        for spine in ax.spines.values():
            spine.set_visible(False)

        for agent in ("vector", "structure"):
            spec = contours[panel_key][agent]
            for ring in spec["contour_polygons"]:
                poly = Polygon(
                    np.asarray(ring),
                    closed=True,
                    facecolor=agent_colors[agent],
                    edgecolor="none",
                    alpha=0.35,
                    zorder=1,
                )
                ax.add_patch(poly)
            mc = np.asarray(spec["mean_curve"])
            ax.plot(
                mc[:, 0],
                mc[:, 1],
                color=agent_colors[agent],
                linestyle="--",
                linewidth=1.5,
                zorder=2,
            )

        sub = idx_df[(idx_df["exp_iter"] == exp_iter) & (idx_df["maze_name"] == maze_name)]
        first_day, last_day = int(sub["maze_day"].min()), int(sub["maze_day"].max())
        d1 = sub[sub["maze_day"] == first_day]
        d_last = sub[sub["maze_day"] == last_day]

        first_by_subj = d1.set_index("subject")[["structure_index", "vector_index"]]
        last_by_subj = d_last.set_index("subject")[["structure_index", "vector_index"]]
        for subj in sorted(set(first_by_subj.index).intersection(last_by_subj.index)):
            first_point = first_by_subj.loc[subj].to_numpy(dtype=float)
            last_point = last_by_subj.loc[subj].to_numpy(dtype=float)
            if not (np.isfinite(first_point).all() and np.isfinite(last_point).all()):
                continue
            ax.annotate(
                "",
                xy=last_point,
                xytext=first_point,
                arrowprops=dict(
                    arrowstyle="->",
                    lw=1.1,
                    color="0.15",
                    alpha=0.75,
                    mutation_scale=8,
                    shrinkA=3,
                    shrinkB=3,
                ),
                zorder=4,
            )

        ax.scatter(
            d1["structure_index"],
            d1["vector_index"],
            marker="o",
            s=46,
            c=first_color,
            edgecolors="white",
            linewidths=0.7,
            zorder=5,
        )
        ax.scatter(
            d_last["structure_index"],
            d_last["vector_index"],
            marker="^",
            s=58,
            c=last_color,
            edgecolors=first_color,
            linewidths=0.7,
            zorder=5,
        )
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", title=title)
        ax.set_xlabel("Structure index")
        ax.set_ylabel("Vector index")

    legend_handles = [
        Patch(facecolor=agent_colors["structure"], edgecolor="none", alpha=0.5, label="Structure (95% KDE)"),
        Patch(facecolor=agent_colors["vector"], edgecolor="none", alpha=0.5, label="Vector (95% KDE)"),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markerfacecolor=first_color,
            markeredgecolor="white",
            markersize=6.5,
            label="First day",
        ),
        Line2D(
            [],
            [],
            marker="^",
            linestyle="",
            markerfacecolor=last_color,
            markeredgecolor=first_color,
            markersize=7.0,
            label="Last day",
        ),
        Line2D([], [], color="0.15", lw=1.1, alpha=0.75, label="Subject change"),
    ]

    # Fig 2d (pilot)
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    _draw_panel(ax, 1, "original", "original-exp1", "Pilot: Original")
    ax.legend(
        handles=legend_handles,
        frameon=True,
        facecolor="white",
        framealpha=0.85,
        edgecolor="none",
        fontsize=7.5,
        loc="upper left",
    )
    fig.tight_layout()
    _save(fig, out_dir, "fig2d_exp1_strategy_indices")

    # Fig 4d (main: 4 mazes in one row)
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.9), sharex=True, sharey=True)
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
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, out_dir, "fig4d_exp2_strategy_indices")


def plot_hbi_parameters(
    cbm: dict,
    hbi_df: pd.DataFrame,
    out_dir: Path,
    *,
    pilot: bool = False,
) -> None:
    """Plot marginal group-mean posteriors and each mouse's fitted weights."""
    winner = int(hbi_df["winning_model_index"].iloc[0]) - 1
    labels = [FEATURE_DISPLAY_LABELS[p] for p in STAGE1_SUBSETS[winner]]
    means = hbi_df["group_mean"].to_numpy(dtype=float)
    errors = hbi_df["hierarchical_errorbar"].to_numpy(dtype=float)
    subject_means = np.asarray(cbm["output"]["parameters"][winner])
    tick_color = "#14776b" if pilot else "#b65324"
    posterior = stats.t(df=cbm["math"]["qmutau"][winner]["nk"], loc=means, scale=errors)
    # Show the central 99.8% of each marginal density at the same peak height.
    low, high = posterior.interval(0.998)
    weights = np.linspace(low, high, 300)
    densities = posterior.pdf(weights)
    heights = 0.33 * densities / densities.max(axis=0)
    x_min = min(0.0, low.min(), subject_means.min()) - 0.05
    x_max = max(0.0, high.max(), subject_means.max()) + 0.05
    rows = np.arange(len(labels) - 1, -1, -1)
    thresholds = ((1e-4, "****"), (1e-3, "***"), (1e-2, "**"), (0.05, "*"))
    beta_font = Path(__file__).with_name("fonts") / "OpenSans-SemiboldItalic.ttf"

    with plt.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arimo", "Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 11,
        "mathtext.fontset": "custom",
        "mathtext.bfit": FontProperties(fname=beta_font).get_fontconfig_pattern(),
        "svg.fonttype": "none",
    }):
        # Preserve the physical canvas used to place the panel in Figure 5.
        fig, ax = plt.subplots(figsize=(477.887 / 96, 252.1542 / 96))
        fig.subplots_adjust(left=0.28, right=0.912, bottom=0.18, top=0.955)
        stem = "fig5b_hbi_winning_parameters"
        if pilot:
            fig.set_figheight(fig.get_figheight() + 0.39)
            fig.subplots_adjust(bottom=0.157, top=0.831)
            handle = Line2D(
                [], [], color=tick_color, linestyle="none", marker="|", markersize=8,
                markeredgewidth=1.2, alpha=0.8, label=f"Pilot ({subject_means.shape[1]} mice)",
            )
            fig.legend(handles=[handle], loc="upper center", bbox_to_anchor=(0.596, 0.99),
                       frameon=False)
            stem = "figS7_hbi_pilot_parameters"
        for row, x, height in zip(rows, weights.T, heights.T, strict=True):
            ax.fill_between(x, row, row + height, color="#4c72b0", alpha=0.30, linewidth=0.6)
        ax.hlines(rows, means - errors, means + errors, color="#264d73", linewidth=1.71, zorder=4)
        ax.scatter(means, rows, color="#222222", s=6.4125**2, linewidths=0, zorder=5)

        tick_rows = np.repeat(rows - 0.19, subject_means.shape[1])
        ax.vlines(
            subject_means.ravel(), tick_rows - 0.055, tick_rows + 0.055,
            color=tick_color, linewidth=0.7125, alpha=0.8, zorder=5,
        )
        for row, p in zip(rows, hbi_df["p"], strict=True):
            label = next((stars for cutoff, stars in thresholds if p < cutoff), "ns")
            ax.text(
                1.018, row, label, transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontweight="bold", clip_on=False,
            )

        ax.set(xlabel="Component weight", xlim=(x_min, x_max), ylim=(-0.43, rows[0] + 0.44))
        ax.set_xticks(range(ceil(x_min), floor(x_max) + 1))
        ax.set_yticks(rows, labels)
        ax.tick_params(axis="both", pad=4)
        ax.tick_params(axis="y", length=0)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="0.88")
        ax.axvline(0, color="0.5", linewidth=0.51, zorder=1)
        _save(fig, out_dir, stem, bbox_inches=None, transparent=True)


def plot_model_panels(
    study: LoadedStudyData,
    stats_dict: dict,
    out_dir: Path,
    refit_hbi: bool = False,
    resimulate_posterior: bool = False,
) -> None:
    """Figures 5b & 5c: Winning HBI group parameters and posterior predictive excess steps."""
    hbi_dir = (out_dir.parent / "stats/hbi_stage1") if refit_hbi else None
    cbm, _ = load_or_fit_stage1_hbi(study, task_dir=hbi_dir, refit=False)
    plot_hbi_parameters(cbm, stats_dict["hbi_params"], out_dir)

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
    """Supplementary Figures S1 (pretraining), S3 (egocentric polar), and S6 (within-day)."""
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

    # Figure S6: Within-day local linear smoothed excess steps (sigma = 5, trials 1..75)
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

    day_order = [1, 2, 3, 10]
    maze_labels = {"fully": "fully", "original": "original", "maze1": "maze A", "maze2": "maze B"}
    fig, axes = plt.subplots(
        len(day_order), len(MAZE_ORDER), figsize=(16, 11), sharex=True, sharey=True, squeeze=False
    )
    for r_i, day in enumerate(day_order):
        for c_i, maze in enumerate(MAZE_ORDER):
            ax = axes[r_i, c_i]
            sub_f = fitted[(fitted["maze_name"] == maze) & (fitted["maze_day"] == day)]
            for _, sgrp in sub_f.groupby("subject"):
                sgrp = sgrp.sort_values("trial_number")
                ax.plot(
                    sgrp["trial_number"],
                    sgrp["value"],
                    color="0.75",
                    alpha=0.35,
                    linewidth=0.8,
                    zorder=1,
                )
            sub_s = summ[(summ["maze_name"] == maze) & (summ["maze_day"] == day)].sort_values("trial_number")
            ax.fill_between(
                sub_s["trial_number"],
                sub_s["ci_low"],
                sub_s["ci_high"],
                color=MAZE_PALETTE[maze],
                alpha=0.2,
                linewidth=0,
                zorder=2,
            )
            ax.plot(
                sub_s["trial_number"],
                sub_s["mean"],
                color=MAZE_PALETTE[maze],
                linewidth=2.0,
                zorder=3,
            )
            ax.set_xlim(0, 75)
            ax.set_xticks([0, 15, 30, 45, 60, 75])
            ax.set_ylim(0, 20)
            ax.set_yticks([0, 5, 10, 15, 20])
            ax.set_title(maze_labels[maze] if r_i == 0 else "", fontsize=22, pad=12)
            ax.set_xlabel("")
            ax.set_ylabel(f"Day {day}" if c_i == 0 else "", fontsize=22, labelpad=10)
            ax.tick_params(axis="both", labelsize=20)
            sns.despine(ax=ax)

    fig.supxlabel("Trial within maze day", fontsize=22)
    fig.supylabel("Smoothed excess steps per trial", fontsize=22)
    fig.tight_layout(h_pad=1.5, w_pad=1.2, rect=(0.025, 0.025, 1, 1))

    # Zoom-in inset for Maze B, Day 1 (trials 1–15), matching manuscript Figure S6.
    inset_parent = axes[day_order.index(1), MAZE_ORDER.index("maze2")]
    early_inset = inset_parent.inset_axes([0.43, 0.48, 0.53, 0.44])
    early_f = fitted[
        (fitted["maze_name"] == "maze2")
        & (fitted["maze_day"] == 1)
        & (fitted["trial_number"] <= 15)
    ]
    for _, sgrp in early_f.groupby("subject"):
        sgrp = sgrp.sort_values("trial_number")
        early_inset.plot(
            sgrp["trial_number"],
            sgrp["value"],
            color="0.75",
            alpha=0.35,
            linewidth=0.6,
            zorder=1,
        )
    early_s = summ[
        (summ["maze_name"] == "maze2")
        & (summ["maze_day"] == 1)
        & (summ["trial_number"] <= 15)
    ].sort_values("trial_number")
    early_inset.plot(
        early_s["trial_number"],
        early_s["mean"],
        color=MAZE_PALETTE["maze2"],
        linewidth=1.5,
        zorder=3,
    )
    early_inset.fill_between(
        early_s["trial_number"],
        early_s["ci_low"],
        early_s["ci_high"],
        color=MAZE_PALETTE["maze2"],
        alpha=0.2,
        linewidth=0,
        zorder=2,
    )
    early_inset_top = max(float(early_f["value"].max()), float(early_s["ci_high"].max()))
    early_inset.set_ylim(0, 1.08 * early_inset_top)
    early_inset.set_xlim(0, 15)
    early_inset.set_xticks([0, 5, 10, 15])
    early_inset.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    early_inset.tick_params(labelsize=18)
    sns.despine(ax=early_inset)

    _save(fig, out_dir, "figS6_within_day_excess_steps")


def plot_path_efficiency(daily: pd.DataFrame, out_dir: Path) -> None:
    """Figure S5, with one topology-wide benchmark per maze."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for maze in MAZE_ORDER:
        group = daily.loc[daily.maze_name == maze]
        days = group.experiment_day.to_numpy()
        color = MAZE_PALETTE[maze]
        ax.fill_between(days, group.lower, group.upper, alpha=0.2, color=color, lw=0)
        ax.plot(days, group["mean"], "o-", color=color, mec="white", mew=0.8)
        ax.hlines(group.benchmark.iloc[0], days[0], days[-1], color=color, ls="--", lw=1.5)
        ax.text(days.mean(), 1.075, MAZE_DISPLAY_NAMES[maze], ha="center", weight="medium")
    ax.set(xlabel="Experiment day", ylabel="Path efficiency", ylim=(0, 1.04),
           xticks=[1, *range(5, 43, 5)], yticks=np.arange(0, 1.01, 0.2))
    sns.despine()
    fig.legend(handles=[
        Line2D([], [], color="0.25", marker="o", ms=5, label="Mouse mean (95% CI)"),
        Line2D([], [], color="0.25", ls="--", label="Best vector + anti-backward policy"),
    ], loc="upper center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    with plt.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
        for ext in ["pdf", "svg", "png"]:
            fig.savefig(out_dir / f"figS5_path_efficiency.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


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
        plot_path_efficiency(stats_dict["path_efficiency"], fig_dir)
        plot_supplementary_panels(study, fig_dir)
        plot_top_informative_mazes(study, fig_dir)
