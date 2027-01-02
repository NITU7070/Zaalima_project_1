
import numpy as np
import pandas as pd


def generate_market_telemetry(seed: int = 42, n_periods: int = 24, n_donors: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    regions = ["treated_region"] + [f"donor_{i}" for i in range(1, n_donors + 1)]
    rows = []

    for region in regions:
        base_demand = rng.uniform(900, 1150) if region != "treated_region" else 1000.0
        for t in range(1, n_periods + 1):
            seasonality = 40.0 * np.sin(t / 3.0)
            trend = 15.0 * t
            competitor_price = 100.0 + 0.4 * t + rng.normal(0, 2.0)
            region_demand = base_demand + trend + seasonality + rng.normal(0, 15.0)
            is_treated_period = 1 if (region == "treated_region" and t > 12) else 0
            price_change = 0.08 if is_treated_period else rng.normal(0, 0.01)
            elasticity = -1.35
            revenue = (
                region_demand * (1.0 + price_change * (1.0 + elasticity))
                + 0.8 * (competitor_price - 100.0)
            )
            rows.append(
                {
                    "region": region,
                    "period": t,
                    "treated": is_treated_period,
                    "price_change": price_change,
                    "competitor_price": competitor_price,
                    "seasonality": seasonality,
                    "region_demand": region_demand,
                    "revenue": revenue,
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate_market_telemetry()
    df.to_csv("data/market_telemetry.csv", index=False)
    print(f"Saved data/market_telemetry.csv with shape {df.shape}")
