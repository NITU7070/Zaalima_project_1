import pandas as pd


def split_treatment_periods(
    df: pd.DataFrame,
    treated_region: str = "treated_region",
    intervention_period: int = 12,
) -> dict[str, pd.DataFrame]:
    treated_pre = df[(df["region"] == treated_region) & (df["period"] <= intervention_period)].sort_values("period")
    treated_post = df[(df["region"] == treated_region) & (df["period"] > intervention_period)].sort_values("period")
    donor_pre = (
        df[(df["region"] != treated_region) & (df["period"] <= intervention_period)]
        .pivot(index="period", columns="region", values="revenue")
        .sort_index()
    )
    donor_post = (
        df[(df["region"] != treated_region) & (df["period"] > intervention_period)]
        .pivot(index="period", columns="region", values="revenue")
        .sort_index()
    )
    return {
        "treated_pre": treated_pre,
        "treated_post": treated_post,
        "donor_pre": donor_pre,
        "donor_post": donor_post,
    }
    