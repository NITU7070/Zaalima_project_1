from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import CausalConfig, DEFAULT_CONFIG
from src.dml import DMLResult
from src.synthetic_control import SyntheticControlResult, fit_synthetic_control


@dataclass(frozen=True)
class SensitivitySummary:
    """Combined robustness and sensitivity analysis results."""

    placebo_space_df: pd.DataFrame
    placebo_p_value: float
    placebo_time_result: SyntheticControlResult
    leave_one_out_df: pd.DataFrame
    dml_sensitivity_df: pd.DataFrame
    robustness_value: float


def run_placebo_in_space(
    df: pd.DataFrame,
    sc_result: SyntheticControlResult,
    cfg: CausalConfig | None = None,
) -> tuple[pd.DataFrame, float]:
    """Run permutation (placebo-in-space) tests across all donor markets."""
    cfg = cfg or DEFAULT_CONFIG
    rows = [
        {
            "market": sc_result.treated_market,
            "is_treated": True,
            "pre_mspe": round(sc_result.pre_mspe, 4),
            "post_mspe": round(sc_result.post_mspe, 4),
            "mspe_ratio": round(sc_result.mspe_ratio, 4),
            "att": round(sc_result.att, 4),
        }
    ]

    for donor in sc_result.donor_markets:
        res = fit_synthetic_control(
            df,
            cfg=cfg,
            treated_market=donor,
            exclude_markets=[sc_result.treated_market],
        )
        rows.append(
            {
                "market": donor,
                "is_treated": False,
                "pre_mspe": round(res.pre_mspe, 4),
                "post_mspe": round(res.post_mspe, 4),
                "mspe_ratio": round(res.mspe_ratio, 4),
                "att": round(res.att, 4),
            }
        )

    placebo_df = pd.DataFrame(rows).sort_values("mspe_ratio", ascending=False).reset_index(drop=True)
    n_ge = int((placebo_df["mspe_ratio"] >= sc_result.mspe_ratio - 1e-9).sum())
    p_value = n_ge / len(placebo_df)
    return placebo_df, float(p_value)


def run_placebo_in_time(
    df: pd.DataFrame,
    cfg: CausalConfig | None = None,
    backdate_period: int | None = None,
) -> SyntheticControlResult:
    """Run backdating (placebo-in-time) test on pre-treatment data only."""
    cfg = cfg or DEFAULT_CONFIG
    pre_only = df[df["period"] < cfg.treat_start].copy()
    t_back = backdate_period if backdate_period is not None else max(5, cfg.treat_start // 2)
    if t_back >= cfg.treat_start - 1:
        t_back = max(2, cfg.treat_start // 2)
    return fit_synthetic_control(pre_only, cfg=cfg, treat_start=t_back)


def run_leave_one_out(
    df: pd.DataFrame,
    sc_result: SyntheticControlResult,
    cfg: CausalConfig | None = None,
    min_weight: float = 0.01,
) -> pd.DataFrame:
    """Re-fit Synthetic Control dropping each active donor one at a time."""
    cfg = cfg or DEFAULT_CONFIG
    active_donors = sc_result.weights[sc_result.weights >= min_weight].index.tolist()
    if not active_donors:
        active_donors = sc_result.donor_markets[:3]

    rows = []
    for donor in active_donors:
        res = fit_synthetic_control(df, cfg=cfg, exclude_markets=[donor])
        rows.append(
            {
                "dropped_donor": donor,
                "original_weight": round(float(sc_result.weights.get(donor, 0.0)), 4),
                "att": round(res.att, 4),
                "cumulative_lift": round(res.cumulative_lift, 2),
                "pre_mspe": round(res.pre_mspe, 4),
            }
        )
    return pd.DataFrame(rows)


def run_dml_confounding_sensitivity(
    dml_result: DMLResult,
    n_obs: int,
) -> tuple[pd.DataFrame, float]:
    """Evaluate sensitivity of DML ATE to hypothetical unobserved confounding.

    Computes omitted-variable bias bounds across a grid of partial R^2 values
    (Cinelli & Hazlett style) and the Robustness Value (RV) required to drive
    the estimated ATE to zero.
    """
    df_resid = max(n_obs - 2, 1)
    se = dml_result.se
    ate = dml_result.ate

    # Robustness value: f^2 = (t_stat^2) / df_resid, RV = 0.5 * (sqrt(f^4 + 4*f^2) - f^2)
    f_val = abs(ate) / max(se * np.sqrt(df_resid), 1e-9)
    f2 = f_val ** 2
    rv = float(0.5 * (np.sqrt(f2 ** 2 + 4.0 * f2) - f2))

    r2_levels = [0.01, 0.03, 0.05, 0.10, 0.15, 0.25]
    rows = []
    for r2_d in r2_levels:
        for r2_y in r2_levels:
            bias = se * np.sqrt(df_resid) * np.sqrt((r2_y * r2_d) / max(1.0 - r2_d, 1e-9))
            adj_ate = ate - np.sign(ate) * bias
            rows.append(
                {
                    "r2_treatment_confounder": r2_d,
                    "r2_outcome_confounder": r2_y,
                    "max_bias": round(float(bias), 4),
                    "adjusted_ate": round(float(adj_ate), 4),
                    "sign_preserved": bool(np.sign(adj_ate) == np.sign(ate) and abs(adj_ate) > 0),
                }
            )
    return pd.DataFrame(rows), float(rv)


def run_all_sensitivity_checks(
    df: pd.DataFrame,
    sc_result: SyntheticControlResult,
    dml_result: DMLResult,
    cfg: CausalConfig | None = None,
) -> SensitivitySummary:
    """Execute the full suite of robustness and sensitivity checks."""
    cfg = cfg or DEFAULT_CONFIG
    placebo_space_df, placebo_p = run_placebo_in_space(df, sc_result, cfg=cfg)
    placebo_time_res = run_placebo_in_time(df, cfg=cfg)
    loo_df = run_leave_one_out(df, sc_result, cfg=cfg)
    dml_sens_df, rv = run_dml_confounding_sensitivity(dml_result, n_obs=len(df))

    return SensitivitySummary(
        placebo_space_df=placebo_space_df,
        placebo_p_value=placebo_p,
        placebo_time_result=placebo_time_res,
        leave_one_out_df=loo_df,
        dml_sensitivity_df=dml_sens_df,
        robustness_value=rv,
    )
