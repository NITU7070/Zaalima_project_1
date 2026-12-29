from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.config import CausalConfig, DEFAULT_CONFIG


@dataclass(frozen=True)
class SyntheticControlResult:
    """Results from fitting a Synthetic Control model."""

    treated_market: str
    donor_markets: list[str]
    weights: pd.Series
    trajectory: pd.DataFrame
    pre_mspe: float
    post_mspe: float
    mspe_ratio: float
    att: float
    cumulative_lift: float


def fit_synthetic_control(
    df: pd.DataFrame,
    cfg: CausalConfig | None = None,
    treated_market: str | None = None,
    treat_start: int | None = None,
    exclude_markets: list[str] | None = None,
    covariate_weight: float = 0.15,
    l2_reg: float = 1e-4,
) -> SyntheticControlResult:
    """Fit constrained convex Synthetic Control weights on pre-treatment data.

    Finds non-negative donor weights summing to 1 that minimize pre-treatment
    outcome MSPE plus standardized pre-treatment covariate discrepancy.
    """
    cfg = cfg or DEFAULT_CONFIG
    target_unit = treated_market or cfg.treated_market
    t_start = treat_start if treat_start is not None else cfg.treat_start
    excluded = set(exclude_markets or [])

    pivot = df.pivot(index="period", columns="market", values=cfg.target_col).sort_index()
    if target_unit not in pivot.columns:
        raise ValueError(f"Treated market '{target_unit}' not found in dataset.")

    donor_cols = [
        c for c in pivot.columns if c != target_unit and c not in excluded
    ]
    if not donor_cols:
        raise ValueError("At least one donor market is required.")

    pre_mask = pivot.index < t_start
    post_mask = pivot.index >= t_start
    if not pre_mask.any():
        raise ValueError(f"No pre-treatment periods found before period {t_start}.")

    y_treated_pre = pivot.loc[pre_mask, target_unit].to_numpy(dtype=float)
    y_donors_pre = pivot.loc[pre_mask, donor_cols].to_numpy(dtype=float)

    # Pre-treatment covariate means (standardized) for auxiliary balance
    pre_df = df[df["period"] < t_start]
    cov_cols = [c for c in cfg.confounders if c in df.columns]
    if cov_cols and covariate_weight > 0:
        cov_means = pre_df.groupby("market")[cov_cols].mean()
        z_treated = cov_means.loc[target_unit].to_numpy(dtype=float)
        z_donors = cov_means.loc[donor_cols].to_numpy(dtype=float)
        cov_std = np.std(cov_means.to_numpy(dtype=float), axis=0)
        cov_std = np.where(cov_std < 1e-8, 1.0, cov_std)
        z_treated = z_treated / cov_std
        z_donors = (z_donors / cov_std).T  # shape: (n_cov, n_donors)
    else:
        z_treated = None
        z_donors = None

    n_donors = len(donor_cols)

    def objective(w: np.ndarray) -> float:
        pred_pre = y_donors_pre @ w
        mspe = float(np.mean((y_treated_pre - pred_pre) ** 2))
        cov_loss = 0.0
        if z_treated is not None and z_donors is not None:
            cov_loss = float(np.mean((z_treated - z_donors @ w) ** 2))
        reg_loss = l2_reg * float(np.sum(w ** 2))
        return mspe + covariate_weight * cov_loss + reg_loss

    w0 = np.full(n_donors, 1.0 / n_donors, dtype=float)
    bounds = [(0.0, 1.0)] * n_donors
    constraints = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},)

    opt = minimize(
        objective,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 500},
    )
    w_opt = np.clip(opt.x, 0.0, 1.0)
    w_opt = w_opt / np.sum(w_opt)

    y_actual = pivot[target_unit].to_numpy(dtype=float)
    y_synth = pivot[donor_cols].to_numpy(dtype=float) @ w_opt
    lift = y_actual - y_synth

    pre_mspe = float(np.mean(lift[pre_mask] ** 2))
    post_mspe = float(np.mean(lift[post_mask] ** 2)) if post_mask.any() else 0.0
    mspe_ratio = post_mspe / max(pre_mspe, 1e-9)

    att = float(np.mean(lift[post_mask])) if post_mask.any() else 0.0
    cumulative_lift = float(np.sum(lift[post_mask])) if post_mask.any() else 0.0

    cum_lift_series = np.where(post_mask, np.cumsum(np.where(post_mask, lift, 0.0)), 0.0)

    trajectory = pd.DataFrame(
        {
            "period": pivot.index.to_numpy(dtype=int),
            "actual": np.round(y_actual, 4),
            "synthetic": np.round(y_synth, 4),
            "lift": np.round(lift, 4),
            "cumulative_lift": np.round(cum_lift_series, 4),
            "is_post": post_mask,
        }
    )

    weights = pd.Series(np.round(w_opt, 6), index=donor_cols, name="weight")

    return SyntheticControlResult(
        treated_market=target_unit,
        donor_markets=donor_cols,
        weights=weights,
        trajectory=trajectory,
        pre_mspe=pre_mspe,
        post_mspe=post_mspe,
        mspe_ratio=mspe_ratio,
        att=att,
        cumulative_lift=cumulative_lift,
    )
