from __future__ import annotations

from typing import IO

import numpy as np
import pandas as pd

from src.config import CausalConfig, DEFAULT_CONFIG


def load_market_data(cfg: CausalConfig | None = None) -> pd.DataFrame:
    """Generate regional market transaction data and competitor pricing telemetry.

    Includes shared macro seasonality, market-specific baseline scales/offsets,
    confounded dynamic pricing decisions, and heterogeneous treatment lift
    that varies with market demand (enabling CATE estimation).
    """
    cfg = cfg or DEFAULT_CONFIG
    rng = np.random.default_rng(cfg.seed)
    periods = np.arange(1, cfg.periods + 1)

    base_trend = 100.0 + 1.2 * periods + 5.0 * np.sin(periods / 4.0)
    comp_trend = 50.0 + 0.25 * periods

    markets = [cfg.treated_market] + [
        f"Donor_{i}" for i in range(1, cfg.donors + 1)
    ]

    rows = []
    for market in markets:
        is_treated = market == cfg.treated_market
        scale = 1.0 if is_treated else float(rng.uniform(0.85, 1.15))
        offset = 0.0 if is_treated else float(rng.uniform(-6.0, 6.0))

        comp_price = comp_trend + rng.normal(0.0, 1.5, size=cfg.periods)
        demand = 1.0 + 0.01 * periods + rng.normal(0.0, 0.04, size=cfg.periods)
        noise = rng.normal(0.0, 1.8, size=cfg.periods)

        # Dynamic price responds to competitor price and demand (confounding)
        dynamic_price = (
            45.0
            + 0.45 * comp_price
            + 8.0 * demand
            + rng.normal(0.0, 0.8, size=cfg.periods)
        )

        # Baseline revenue without algorithmic pricing intervention
        revenue = (
            scale * base_trend
            + offset
            + 0.30 * comp_price
            + 12.0 * demand
            + 0.15 * dynamic_price
            + noise
        )

        treated = np.zeros(cfg.periods, dtype=int)
        if is_treated:
            after_start = periods >= cfg.treat_start
            # Heterogeneous causal lift: higher lift during stronger demand
            centered_demand = demand - float(np.mean(demand))
            lift = cfg.base_lift + cfg.demand_heterogeneity * centered_demand
            revenue[after_start] += lift[after_start]
            dynamic_price[after_start] += 2.5
            treated[after_start] = 1

        for i in range(cfg.periods):
            rows.append(
                {
                    "period": int(periods[i]),
                    "market": market,
                    cfg.target_col: round(float(revenue[i]), 2),
                    "competitor_price": round(float(comp_price[i]), 2),
                    "demand": round(float(demand[i]), 3),
                    cfg.price_col: round(float(dynamic_price[i]), 2),
                    cfg.treatment_col: int(treated[i]),
                    "period_phase": (
                        "post_treatment"
                        if int(periods[i]) >= cfg.treat_start
                        else "pre_treatment"
                    ),
                }
            )

    return pd.DataFrame(rows)


def load_csv_data(
    source: str | IO[bytes] | IO[str],
    cfg: CausalConfig | None = None,
) -> pd.DataFrame:
    """Load and validate an external market panel CSV dataset."""
    cfg = cfg or DEFAULT_CONFIG
    df = pd.read_csv(source)
    required = {"period", "market", cfg.target_col, cfg.treatment_col, *cfg.confounders}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    df = df.copy()
    if "period_phase" not in df.columns:
        df["period_phase"] = np.where(
            df["period"] >= cfg.treat_start, "post_treatment", "pre_treatment"
        )
    return df


def split_pre_post(
    df: pd.DataFrame,
    cfg: CausalConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate pre-treatment learning periods from target treatment periods."""
    cfg = cfg or DEFAULT_CONFIG
    pre_df = df[df["period"] < cfg.treat_start].copy()
    post_df = df[df["period"] >= cfg.treat_start].copy()
    return pre_df, post_df
