from dataclasses import dataclass


@dataclass(frozen=True)
class CausalConfig:
    """Configuration for the Causal Inference & Synthetic Control Engine."""

    periods: int = 40
    donors: int = 8
    treat_start: int = 25
    treated_market: str = "Treated"
    target_col: str = "revenue"
    treatment_col: str = "treated"
    price_col: str = "dynamic_price"
    confounders: tuple[str, ...] = ("competitor_price", "demand")
    base_lift: float = 12.0
    demand_heterogeneity: float = 6.0
    n_folds: int = 5
    seed: int = 42


DEFAULT_CONFIG = CausalConfig()

# Module-level defaults for backwards compatibility
PERIODS = DEFAULT_CONFIG.periods
DONORS = DEFAULT_CONFIG.donors
TREAT_START = DEFAULT_CONFIG.treat_start
TREATED_MARKET = DEFAULT_CONFIG.treated_market
TARGET_COL = DEFAULT_CONFIG.target_col
TREATMENT_COL = DEFAULT_CONFIG.treatment_col
PRICE_COL = DEFAULT_CONFIG.price_col
CONFOUNDERS = DEFAULT_CONFIG.confounders
SEED = DEFAULT_CONFIG.seed
