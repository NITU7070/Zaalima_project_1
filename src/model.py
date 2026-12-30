import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src import config


def fit_synthetic_control(df):
    table = df.pivot(
        index="period",
        columns="market",
        values=config.TARGET_COL,
    ).sort_index()

    treated = config.TREATED_MARKET
    donors = [col for col in table.columns if col != treated]

    pre = table.loc[table.index < config.TREAT_START]
    X_pre = pre[donors].to_numpy()
    y_pre = pre[treated].to_numpy()

    n = len(donors)
    start_weights = np.ones(n) / n
    bounds = [(0.0, 1.0)] * n
    constraint = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    def loss(weights):
        pred = X_pre @ weights
        return np.mean((y_pre - pred) ** 2)

    result = minimize(
        loss,
        start_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraint,
    )
    weights = result.x

    synthetic = table[donors].to_numpy() @ weights
    out = pd.DataFrame({
        "period": table.index,
        "actual": table[treated].to_numpy(),
        "synthetic": synthetic,
    })
    out["lift"] = out["actual"] - out["synthetic"]

    weights_map = {d: round(float(w), 4) for d, w in zip(donors, weights)}
    return out, weights_map


def estimate_lift_summary(df, result_df):
    post = result_df[result_df["period"] >= config.TREAT_START]
    avg_lift = float(post["lift"].mean())

    treated_df = df[df["market"] == config.TREATED_MARKET]
    donor_df = df[df["market"] != config.TREATED_MARKET]

    t_post = treated_df[treated_df["period"] >= config.TREAT_START][config.TARGET_COL].mean()
    t_pre = treated_df[treated_df["period"] < config.TREAT_START][config.TARGET_COL].mean()
    d_post = donor_df[donor_df["period"] >= config.TREAT_START][config.TARGET_COL].mean()
    d_pre = donor_df[donor_df["period"] < config.TREAT_START][config.TARGET_COL].mean()

    did_lift = float((t_post - t_pre) - (d_post - d_pre))

    return {
        "avg_post_lift": round(avg_lift, 2),
        "did_lift": round(did_lift, 2),
    }
