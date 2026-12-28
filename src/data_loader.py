import numpy as np
import pandas as pd

from src import config


def load_market_data():
    rng = np.random.default_rng(config.SEED)
    periods = np.arange(1, config.PERIODS + 1)

    base_trend = 100 + 1.2 * periods + 5 * np.sin(periods / 4.0)
    comp_trend = 50 + 0.25 * periods

    markets = [config.TREATED_MARKET] + [
        f"Donor_{i}" for i in range(1, config.DONORS + 1)
    ]

    rows = []
    for market in markets:
        is_treated = market == config.TREATED_MARKET
        scale = 1.0 if is_treated else float(rng.uniform(0.85, 1.15))
        offset = 0.0 if is_treated else float(rng.uniform(-6, 6))

        comp_price = comp_trend + rng.normal(0, 1.5, size=config.PERIODS)
        demand = 1.0 + 0.01 * periods + rng.normal(0, 0.04, size=config.PERIODS)
        noise = rng.normal(0, 2.0, size=config.PERIODS)

        revenue = scale * base_trend + offset + 0.3 * comp_price + 10 * demand + noise
        treated = np.zeros(config.PERIODS, dtype=int)

        if is_treated:
            after_start = periods >= config.TREAT_START
            revenue[after_start] += 12.0
            treated[after_start] = 1

        for i in range(config.PERIODS):
            rows.append({
                "period": int(periods[i]),
                "market": market,
                config.TARGET_COL: round(float(revenue[i]), 2),
                "competitor_price": round(float(comp_price[i]), 2),
                "demand": round(float(demand[i]), 3),
                config.TREATMENT_COL: int(treated[i]),
            })

    return pd.DataFrame(rows)
