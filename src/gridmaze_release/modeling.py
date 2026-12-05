"""Hierarchical Bayesian Inference (HBI) conditional-logit model comparison."""

from __future__ import annotations

import copy
import json
import os
import pickle
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pycbm
from scipy.integrate import quad
from scipy.stats import t as student_t

from .data import LoadedStudyData
from .features import prepare_data_arrays_nkd
from .paths import derived_dir

jax.config.update("jax_enable_x64", True)

FEATURE_SHORT_NAME = {
    "antibackward": "AB",
    "euclidean": "Euc",
    "maze_step_log_count": "mslc",
    "optimal": "Op",
}

STAGE1_SUBSETS = [
    ["antibackward", "euclidean", "optimal"],
    ["antibackward", "euclidean", "maze_step_log_count*euclidean", "optimal"],
    [
        "antibackward",
        "maze_step_log_count*antibackward",
        "euclidean",
        "maze_step_log_count*euclidean",
        "optimal",
    ],
    ["antibackward", "euclidean", "optimal", "maze_step_log_count*optimal"],
    [
        "antibackward",
        "maze_step_log_count*antibackward",
        "euclidean",
        "optimal",
        "maze_step_log_count*optimal",
    ],
    [
        "antibackward",
        "euclidean",
        "maze_step_log_count*euclidean",
        "optimal",
        "maze_step_log_count*optimal",
    ],
    [
        "antibackward",
        "maze_step_log_count*antibackward",
        "euclidean",
        "maze_step_log_count*euclidean",
        "optimal",
        "maze_step_log_count*optimal",
    ],
]

STAGE1_FEATURE_ORDER = [
    "antibackward",
    "maze_step_log_count*antibackward",
    "euclidean",
    "maze_step_log_count*euclidean",
    "optimal",
    "maze_step_log_count*optimal",
]

FEATURE_DISPLAY_LABELS = {
    "antibackward": r"Anti-backward ($\mathbfit{\beta_b}$)",
    "maze_step_log_count*antibackward": "Anti-backward ×\n" r"experience ($\mathbfit{\beta_{bx}}$)",
    "euclidean": r"Vector ($\mathbfit{\beta_v}$)",
    "maze_step_log_count*euclidean": "Vector ×\n" r"experience ($\mathbfit{\beta_{vx}}$)",
    "optimal": r"Structure ($\mathbfit{\beta_s}$)",
    "maze_step_log_count*optimal": "Structure ×\n" r"experience ($\mathbfit{\beta_{sx}}$)",
}

DEFAULT_OPTCONFIG = {
    "parallel": False,
    "parallel_inits": False,
    "numba_optims": False,
    "explicit_hess": False,
    "interface": "scipy",
    "algorithm": "L-BFGS-B",
    "numinit": 0,
    "numinit_med": 0,
    "numinit_up": 0,
    "tolgrad": 0.1,
    "ftol": 1e-12,
    "gtol": 1e-4,
    "tolgrad_liberal": [0.5],
    "jax_fun_mode": "fun_jac_and_hess",
    "verbose": False,
}

DEFAULT_HBI_CONFIG = {
    "parallel": False,
    "initialize": "all_r_1",
}

HBI_NAME = "model_comparison_empirical_sds_optimal_sd"
PRIOR_VARIANCE = 6.25


def feature_to_shortname(feature: str) -> str:
    if "*" in feature:
        multiplier, base = feature.split("*")
        return f"{FEATURE_SHORT_NAME[multiplier]}*{FEATURE_SHORT_NAME[base]}"
    return FEATURE_SHORT_NAME[feature]


def model_shortname(subset: list[str], sort_features: bool = True) -> str:
    features = sorted(subset) if sort_features else subset
    return "+".join(feature_to_shortname(f) for f in features)


@jax.jit
def condlogit_loss_pre(
    beta: jnp.ndarray,
    data: dict,
    feat_idxs: tuple[int, ...],
):
    X = data["X"]
    y = data["y"]
    avail = data["avail"]
    X_sel = jnp.where(avail[..., None], X[..., feat_idxs], 0.0)
    U = jnp.einsum("nkd,d->nk", X_sel, jnp.atleast_1d(beta.squeeze()))
    U = jnp.where(avail, U, -jnp.inf)
    log_den = jax.nn.logsumexp(U, axis=1)
    chosen = jnp.take_along_axis(U, y[:, None], axis=1).squeeze()
    return jnp.sum(chosen - log_den)


def load_or_fit_stage1_hbi(
    study: LoadedStudyData,
    task_dir: Path | None = None,
    refit: bool = False,
    *,
    subject_frames: list[pd.DataFrame] | None = None,
) -> tuple[dict, Path]:
    """Load precomputed Stage-1 HBI results or refit all 7 models from scratch."""
    target_dir = task_dir or (derived_dir() / "hbi_stage1")
    hbi_path = target_dir / f"hbi__{HBI_NAME}"
    if not refit and hbi_path.exists():
        with hbi_path.open("rb") as f:
            return pickle.load(f), hbi_path

    target_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(7)
    features_list = sorted({f for subset in STAGE1_SUBSETS for f in subset})
    data_arrays_nkd, _ = prepare_data_arrays_nkd(
        study.super_dfs_exp2 if subject_frames is None else subject_frames,
        features_list,
        mazes_dic=study.mazes_dic,
        prior_dict=study.prior_dict,
        feature_scale="empirical_choice_set",
        force_numeric_features={"optimal"},
    )

    models_nkd = []
    fcbm_maps = []
    for subset in STAGE1_SUBSETS:
        idxs = tuple(features_list.index(f) for f in subset)
        model = partial(condlogit_loss_pre, feat_idxs=idxs)
        models_nkd.append(model)
        prior = {"mean": np.zeros(len(subset)), "variance": PRIOR_VARIANCE}
        fname = str(
            target_dir / f"lap__{model_shortname(subset, sort_features=False)}.pickle"
        )
        fcbm_maps.append(fname)
        pycbm.cbm_lap(
            data_arrays_nkd,
            model,
            prior,
            fname,
            pconfig=copy.deepcopy(DEFAULT_OPTCONFIG),
        )

    pycbm.cbm_hbi(
        data_arrays_nkd,
        models_nkd,
        fcbm_maps,
        str(hbi_path),
        config=copy.deepcopy(DEFAULT_HBI_CONFIG),
        optimconfigs=copy.deepcopy(DEFAULT_OPTCONFIG),
    )
    cbm = pycbm.cbm_hbi_null(data_arrays_nkd, str(hbi_path), models=models_nkd)
    return cbm, hbi_path


def load_or_fit_pilot_stage1_hbi(
    study: LoadedStudyData,
    task_dir: Path,
    refit: bool = False,
) -> dict:
    """Return the reference pilot fit or refit the seven models to pilot mice."""
    if not refit:
        reference = json.loads(Path(__file__).with_name("pilot_hbi_reference.json").read_text())
        return reference["fit"]

    pilot = study.steps_filtered.loc[study.steps_filtered["exp_iter"] == 1]
    pilot = pilot.assign(maze_name=pilot["physical_maze_name"])
    pilot_frames = [group for _, group in pilot.groupby("subject", sort=True)]
    fit, _ = load_or_fit_stage1_hbi(study, task_dir=task_dir, refit=True, subject_frames=pilot_frames)
    return fit


def summarize_stage1_hbi(cbm: dict) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Return model comparison, winning-model parameter tests, and LaTeX table rows."""
    n_models = len(STAGE1_SUBSETS)
    freq = np.asarray(cbm["output"]["model_frequency"], dtype=float).reshape(n_models)
    ep = np.asarray(cbm["output"]["exceedance_prob"], dtype=float).reshape(n_models)
    pep = np.asarray(cbm["output"]["protected_exceedance_prob"], dtype=float).reshape(
        n_models
    )
    winner = int(np.nanargmax(pep if np.isfinite(pep).any() else ep))

    comparison = pd.DataFrame(
        {
            "model": np.arange(1, n_models + 1),
            "model_name": [model_shortname(s) for s in STAGE1_SUBSETS],
            "model_frequency": freq,
            "exceedance_probability": ep,
            "protected_exceedance_probability": pep,
        }
    )

    pvals, tstats = pycbm.cbm_hbi_ttest(cbm, winner, 0)
    pvals = np.atleast_1d(pvals)
    tvals = np.atleast_1d(tstats["tstat"])
    df = int(tstats["df"])
    means = np.asarray(cbm["output"]["group_mean"][winner], dtype=float).reshape(-1)
    errs = np.asarray(
        cbm["output"]["group_hierarchical_errorbar"][winner], dtype=float
    ).reshape(-1)

    param_rows = []
    for i, name in enumerate(STAGE1_SUBSETS[winner]):
        param_rows.append(
            {
                "winning_model_index": winner + 1,
                "winning_model_frequency": float(freq[winner]),
                "winning_model_pep": float(pep[winner]),
                "parameter": name,
                "group_mean": float(means[i]),
                "hierarchical_errorbar": float(errs[i]),
                "df": df,
                "t": float(tvals[i]),
                "p": float(pvals[i]),
            }
        )
    params_df = pd.DataFrame(param_rows)

    tex_lines = []
    for m_idx, subset in enumerate(STAGE1_SUBSETS, start=1):
        bullets = [r"$\bullet$" if f in subset else "" for f in STAGE1_FEATURE_ORDER]
        tex_lines.append(
            " & ".join([str(m_idx), *bullets, f"{freq[m_idx-1]:.3f}", f"{pep[m_idx-1]:.3f}"])
            + r" \\"
        )
    return comparison, params_df, "\n".join(tex_lines) + "\n"


JOINT_DIRECTIONAL_PARAMETER_SPECS = [
    ("antibackward", "Anti-backward > 0", r"Anti-backward $> 0$"),
    ("euclidean", "Vector > 0", r"Vector $> 0$"),
    (
        "maze_step_log_count*euclidean",
        "Vector x experience > 0",
        r"Vector $\times$ experience $> 0$",
    ),
    ("optimal", "Structure > 0", r"Structure $> 0$"),
    (
        "maze_step_log_count*optimal",
        "Structure x experience > 0",
        r"Structure $\times$ experience $> 0$",
    ),
]

JOINT_DIRECTIONAL_CONTRAST_SPECS = [
    (
        "optimal",
        "euclidean",
        "optimal-euclidean",
        "Structure > Vector",
        r"Structure $>$ Vector",
    ),
    (
        "maze_step_log_count*optimal",
        "maze_step_log_count*euclidean",
        "maze_step_log_count*optimal-maze_step_log_count*euclidean",
        "Structure x experience > Vector x experience",
        r"Structure $\times$ experience $>$ Vector $\times$ experience",
    ),
]


def _directional_tail_marker(tail_prob: float) -> str:
    """Map a one-sided posterior tail probability to the Figure 5b marker ladder."""
    if tail_prob < 1e-4:
        return "****"
    if tail_prob < 1e-3:
        return "***"
    if tail_prob < 1e-2:
        return "**"
    if tail_prob < 5e-2:
        return "*"
    return "ns"


def _prob_student_t_exceeds(
    loc1: float, scale1: float, df1: float, loc2: float, scale2: float, df2: float
) -> tuple[float, float]:
    """Exact P(X1 > X2) for independent location-scale Student-t marginals via 1D quadrature."""
    def integrand(z: float) -> float:
        x = loc2 + scale2 * z
        return float(
            student_t.pdf(z, df=df2) * student_t.sf(x, df=df1, loc=loc1, scale=scale1)
        )

    value, abserr = quad(integrand, -np.inf, np.inf, epsabs=1e-12, epsrel=1e-11, limit=200)
    if abserr >= 1e-9:
        raise RuntimeError(f"Quadrature error too large: {abserr}")
    return float(value), float(abserr)


def summarize_hbi_joint_directional_posteriors(
    main_cbm: dict,
    pilot_cbm: dict,
    *,
    model_index: int = 5,
) -> tuple[pd.DataFrame, str]:
    """Compute joint directional posterior probabilities across cohorts (Table S4)."""
    subset = STAGE1_SUBSETS[model_index]
    qm = main_cbm["math"]["qmutau"][model_index]
    qp = pilot_cbm["math"]["qmutau"][model_index]
    a_m = np.asarray(qm["a"], dtype=float).reshape(-1)
    he_m = np.asarray(qm["he"], dtype=float).reshape(-1)
    df_m = float(qm["nk"])
    a_p = np.asarray(qp["a"], dtype=float).reshape(-1)
    he_p = np.asarray(qp["he"], dtype=float).reshape(-1)
    df_p = float(qp["nk"])

    rows = []
    for param_key, label, latex_label in JOINT_DIRECTIONAL_PARAMETER_SPECS:
        idx = subset.index(param_key)
        p_main = float(student_t.sf(0.0, df=df_m, loc=a_m[idx], scale=he_m[idx]))
        p_pilot = float(student_t.sf(0.0, df=df_p, loc=a_p[idx], scale=he_p[idx]))
        p_both = p_main * p_pilot
        tail_both = 1.0 - p_both
        rows.append(
            {
                "claim": label,
                "latex_claim": latex_label,
                "parameter": param_key,
                "method": "student_t_survival",
                "main_df": df_m,
                "pilot_df": df_p,
                "p_main": p_main,
                "p_pilot": p_pilot,
                "p_both": p_both,
                "tail_prob_both": tail_both,
                "marker": _directional_tail_marker(tail_both),
                "quadrature_abserr_main": 0.0,
                "quadrature_abserr_pilot": 0.0,
            }
        )

    for key1, key2, param_key, label, latex_label in JOINT_DIRECTIONAL_CONTRAST_SPECS:
        idx1, idx2 = subset.index(key1), subset.index(key2)
        p_main, err_main = _prob_student_t_exceeds(
            a_m[idx1], he_m[idx1], df_m, a_m[idx2], he_m[idx2], df_m
        )
        p_pilot, err_pilot = _prob_student_t_exceeds(
            a_p[idx1], he_p[idx1], df_p, a_p[idx2], he_p[idx2], df_p
        )
        p_both = p_main * p_pilot
        tail_both = 1.0 - p_both
        rows.append(
            {
                "claim": label,
                "latex_claim": latex_label,
                "parameter": param_key,
                "method": "independent_student_t_quadrature",
                "main_df": df_m,
                "pilot_df": df_p,
                "p_main": p_main,
                "p_pilot": p_pilot,
                "p_both": p_both,
                "tail_prob_both": tail_both,
                "marker": _directional_tail_marker(tail_both),
                "quadrature_abserr_main": err_main,
                "quadrature_abserr_pilot": err_pilot,
            }
        )

    df = pd.DataFrame(rows)
    tex_lines = [
        f"{row['latex_claim']} & {row['p_main']:.6f} & {row['p_pilot']:.6f} & {row['p_both']:.6f} & {row['marker']} \\\\"
        for _, row in df.iterrows()
    ]
    tex_lines.append(r"\hline")
    return df, "\n".join(tex_lines) + "\n"
