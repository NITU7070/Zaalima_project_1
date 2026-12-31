import numpy as np
from sklearn.model_selection import KFold
from src.synthetic_control import compute_mspe, fit_synthetic_control


def compute_ate_cate(est, X: np.ndarray) -> tuple[float, np.ndarray]:
    cate = est.effect(X)
    ate = float(np.mean(cate))
    return ate, cate


def leave_one_donor_out_sensitivity(donor_pre: np.ndarray, treated_pre: np.ndarray) -> list[float]:
    scores: list[float] = []
    for i in range(donor_pre.shape[1]):
        sub = np.delete(donor_pre, i, axis=1)
        weights = fit_synthetic_control(sub, treated_pre)
        scores.append(compute_mspe(treated_pre, sub @ weights))
    return scores


def cross_validate_outcome_model(model_factory, X: np.ndarray, y: np.ndarray, n_splits: int = 5) -> float:
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    errors: list[float] = []
    for train_idx, val_idx in kf.split(X):
        model = model_factory()
        model.fit(X[train_idx], y[train_idx])
        preds = model.predict(X[val_idx])
        errors.append(float(np.mean((y[val_idx] - preds) ** 2)))
    return float(np.mean(errors))