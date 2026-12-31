import pandas as pd
from econml.dml import LinearDML
from sklearn.ensemble import RandomForestRegressor


def fit_dml_estimator(
    df: pd.DataFrame,
    covariates: list[str] | None = None,
    treatment_col: str = "price_change",
    outcome_col: str = "revenue",
) -> LinearDML:
    if covariates is None:
        covariates = ["competitor_price", "seasonality", "region_demand"]

    X = df[covariates].to_numpy()
    T = df[treatment_col].to_numpy()
    Y = df[outcome_col].to_numpy()

    est = LinearDML(
        model_y=RandomForestRegressor(n_estimators=100, random_state=42),
        model_t=RandomForestRegressor(n_estimators=100, random_state=42),
        random_state=42,
    )
    est.fit(Y, T, X=X)
    return est