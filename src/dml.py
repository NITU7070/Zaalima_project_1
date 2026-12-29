from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from src.config import CausalConfig, DEFAULT_CONFIG


@dataclass(frozen=True)
class DMLResult:
    """Results from Double Machine Learning (ATE, CATE, and CV diagnostics)."""

    ate: float
    se: float
    ci_lower: float
    ci_upper: float
    t_stat: float
    p_value: float
    learner_name: str
    n_folds: int
    outcome_cv_r2: float
    outcome_cv_rmse: float
    treatment_cv_r2: float
    treatment_cv_rmse: float
    cate_coefficients: dict[str, float]
    cate_by_segment: pd.DataFrame
    residuals_df: pd.DataFrame


def _build_feature_matrix(
    df: pd.DataFrame,
    cfg: CausalConfig,
) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Construct high-dimensional confounding features X, outcome Y, and treatment D."""
    work = df.copy()
    period = work["period"].to_numpy(dtype=float)

    features: dict[str, np.ndarray] = {
        "period": period,
        "sin_season": np.sin(period / 4.0),
        "cos_season": np.cos(period / 4.0),
    }

    for col in cfg.confounders:
        if col in work.columns:
            vals = work[col].to_numpy(dtype=float)
            features[col] = vals
            features[f"{col}_sq"] = vals ** 2

    if "competitor_price" in work.columns and "demand" in work.columns:
        features["comp_x_demand"] = (
            work["competitor_price"].to_numpy(dtype=float)
            * work["demand"].to_numpy(dtype=float)
        )

    # Market fixed effects (one-hot)
    market_dummies = pd.get_dummies(work["market"], prefix="mkt", dtype=float)
    for col in market_dummies.columns:
        features[col] = market_dummies[col].to_numpy(dtype=float)

    feature_names = list(features.keys())
    X = np.column_stack([features[name] for name in feature_names])
    Y = work[cfg.target_col].to_numpy(dtype=float)
    D = work[cfg.treatment_col].to_numpy(dtype=float)
    return X, feature_names, Y, D


def _get_learner(learner_name: str, seed: int):
    name = learner_name.lower()
    if name == "gradient_boosting":
        return GradientBoostingRegressor(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.05,
            random_state=seed,
        )
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=150,
            max_depth=6,
            random_state=seed,
            n_jobs=-1,
        )
    if name == "ridge":
        return Ridge(alpha=1.0)
    raise ValueError(f"Unsupported learner '{learner_name}'.")


def fit_dml(
    df: pd.DataFrame,
    cfg: CausalConfig | None = None,
    learner_name: str = "gradient_boosting",
) -> DMLResult:
    """Estimate ATE and CATE using cross-fitted Double Machine Learning (DML).

    Uses K-fold cross-fitting to residualize both outcome Y and treatment D
    against high-dimensional confounders X, then estimates ATE with
    heteroskedasticity-robust (HC1) standard errors and R-learner CATEs.
    """
    cfg = cfg or DEFAULT_CONFIG
    X, _, Y, D = _build_feature_matrix(df, cfg)
    n = len(Y)

    n_splits = min(cfg.n_folds, max(2, n // 10))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=cfg.seed)

    base_model = _get_learner(learner_name, cfg.seed)
    m_hat = np.zeros(n, dtype=float)
    e_hat = np.zeros(n, dtype=float)

    for train_idx, test_idx in kf.split(X):
        model_y = clone(base_model)
        model_d = clone(base_model)
        model_y.fit(X[train_idx], Y[train_idx])
        model_d.fit(X[train_idx], D[train_idx])
        m_hat[test_idx] = model_y.predict(X[test_idx])
        e_hat[test_idx] = np.clip(model_d.predict(X[test_idx]), 0.0, 1.0)

    y_res = Y - m_hat
    d_res = D - e_hat

    denom = float(np.sum(d_res ** 2))
    if denom < 1e-10:
        raise ValueError("Residualized treatment variance is near zero; ATE is unidentified.")

    ate = float(np.sum(d_res * y_res) / denom)
    eps = y_res - ate * d_res

    # Heteroskedasticity-robust sandwich variance (HC1)
    hc1_scale = n / max(n - 1, 1)
    var_ate = hc1_scale * float(np.sum((d_res * eps) ** 2)) / (denom ** 2)
    se = float(np.sqrt(max(var_ate, 1e-12)))
    ci_lower = ate - 1.96 * se
    ci_upper = ate + 1.96 * se
    t_stat = ate / se
    p_value = float(2.0 * norm.sf(abs(t_stat)))

    outcome_cv_r2 = float(r2_score(Y, m_hat))
    outcome_cv_rmse = float(np.sqrt(mean_squared_error(Y, m_hat)))
    treatment_cv_r2 = float(r2_score(D, e_hat))
    treatment_cv_rmse = float(np.sqrt(mean_squared_error(D, e_hat)))

    # CATE estimation via R-learner (weighted Ridge on residualized treatment * modifiers)
    mod_cols = [c for c in cfg.confounders if c in df.columns]
    cate_coefs: dict[str, float] = {}
    if mod_cols:
        scaler = StandardScaler()
        Z = scaler.fit_transform(df[mod_cols].to_numpy(dtype=float))
        # Design matrix: [d_res, d_res * Z_1, ..., d_res * Z_k]
        design = np.column_stack([d_res] + [d_res * Z[:, j] for j in range(Z.shape[1])])
        r_model = Ridge(alpha=5.0, fit_intercept=False)
        r_model.fit(design, y_res)
        cate_coefs["intercept"] = float(r_model.coef_[0])
        for j, col in enumerate(mod_cols):
            cate_coefs[col] = float(r_model.coef_[j + 1])

        cate_pred = r_model.coef_[0] + Z @ r_model.coef_[1:]
    else:
        cate_pred = np.full(n, ate, dtype=float)
        cate_coefs["intercept"] = ate

    # Segment-level CATE summary
    seg_df = df[["period", "market", cfg.treatment_col]].copy()
    seg_df["cate_estimate"] = cate_pred
    seg_df["y_residual"] = y_res
    seg_df["d_residual"] = d_res

    segment_rows = []
    if "demand" in df.columns:
        med_demand = float(df["demand"].median())
        high_mask = df["demand"] >= med_demand
        for label, mask in [("High Demand", high_mask), ("Low Demand", ~high_mask)]:
            vals = cate_pred[mask.to_numpy()]
            segment_rows.append(
                {
                    "segment": label,
                    "n_obs": int(mask.sum()),
                    "mean_cate": round(float(np.mean(vals)), 4),
                    "std_cate": round(float(np.std(vals)), 4),
                }
            )
    if "competitor_price" in df.columns:
        med_comp = float(df["competitor_price"].median())
        high_comp = df["competitor_price"] >= med_comp
        for label, mask in [
            ("High Competitor Price", high_comp),
            ("Low Competitor Price", ~high_comp),
        ]:
            vals = cate_pred[mask.to_numpy()]
            segment_rows.append(
                {
                    "segment": label,
                    "n_obs": int(mask.sum()),
                    "mean_cate": round(float(np.mean(vals)), 4),
                    "std_cate": round(float(np.std(vals)), 4),
                }
            )

    cate_by_segment = pd.DataFrame(segment_rows)

    return DMLResult(
        ate=ate,
        se=se,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        t_stat=t_stat,
        p_value=p_value,
        learner_name=learner_name,
        n_folds=n_splits,
        outcome_cv_r2=outcome_cv_r2,
        outcome_cv_rmse=outcome_cv_rmse,
        treatment_cv_r2=treatment_cv_r2,
        treatment_cv_rmse=treatment_cv_rmse,
        cate_coefficients=cate_coefs,
        cate_by_segment=cate_by_segment,
        residuals_df=seg_df,
    )
