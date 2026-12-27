from dataclasses import dataclass


@dataclass(frozen=True)
class CausalConfig:
    periods: int = 40
    donors: int = 8
    treat_start: int = 25
    treated_market: str = "Treated"
    target_col: str = "revenue"
    treatment_col: str = "treated"
    confounders: tuple[str, ...] = ("competitor_price", "demand")
    seed: int = 42
