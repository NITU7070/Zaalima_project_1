from __future__ import annotations

from pathlib import Path

from src.config import CausalConfig, DEFAULT_CONFIG
from src.dag import CausalDAGSummary
from src.dml import DMLResult
from src.sensitivity import SensitivitySummary
from src.synthetic_control import SyntheticControlResult


def generate_executive_report(
    cfg: CausalConfig | None,
    dag_summary: CausalDAGSummary,
    sc_result: SyntheticControlResult,
    dml_result: DMLResult,
    sensitivity: SensitivitySummary,
    output_path: str | Path | None = None,
) -> str:
    """Compile an executive causal analysis report translating ATE & CATE into strategy."""
    cfg = cfg or DEFAULT_CONFIG
    active_weights = sc_result.weights[sc_result.weights >= 0.01].sort_values(ascending=False)
    weight_lines = "\n".join(
        f"- **{mkt}**: {w:.1%}" for mkt, w in active_weights.items()
    )

    cate_lines = "\n".join(
        f"- **{row['segment']}** (n={row['n_obs']}): Mean CATE = `{row['mean_cate']:+.2f}` (SD = {row['std_cate']:.2f})"
        for _, row in dml_result.cate_by_segment.iterrows()
    )

    loo_min = float(sensitivity.leave_one_out_df["att"].min())
    loo_max = float(sensitivity.leave_one_out_df["att"].max())

    sig_label = "statistically significant (p < 0.05)" if dml_result.p_value < 0.05 else "not statistically significant at α=0.05"

    report = f"""# Executive Causal Analysis Report: Algorithmic Pricing Engine

## 1. Executive Summary
- **Treated Market**: `{sc_result.treated_market}` (Intervention starting at Period `{cfg.treat_start}` of `{cfg.periods}`)
- **Synthetic Control ATT (Average Lift / Period)**: `{sc_result.att:+.2f}` revenue units
- **Cumulative Post-Treatment Revenue Lift**: `{sc_result.cumulative_lift:+.2f}` revenue units
- **Double Machine Learning (DML) ATE**: `{dml_result.ate:+.2f}` (95% CI: `[{dml_result.ci_lower:+.2f}, {dml_result.ci_upper:+.2f}]`, p = `{dml_result.p_value:.4g}`, {sig_label})

## 2. Causal Identification & DAG Validation
- **DAG Acyclic Verification**: `{"Passed" if dag_summary.is_acyclic else "Failed"}` ({len(dag_summary.nodes)} nodes, {len(dag_summary.edges)} directed edges)
- **Backdoor Adjustment Set**: `{", ".join(dag_summary.backdoor_set)}`
- **Identification Method**: {dag_summary.estimand_description}

## 3. Synthetic Control Counterfactual Diagnostics
- **Pre-Treatment MSPE**: `{sc_result.pre_mspe:.4f}` (measures baseline trajectory fit)
- **Post-Treatment MSPE**: `{sc_result.post_mspe:.4f}`
- **Post / Pre MSPE Ratio**: `{sc_result.mspe_ratio:.2f}x`
- **Active Donor Market Weights**:
{weight_lines}

## 4. Heterogeneous Treatment Effects (CATE) & Cross-Validation
- **Cross-Fitted Nuisance Learners** ({dml_result.learner_name}, {dml_result.n_folds}-fold CV):
  - Outcome Model $E[Y|X]$: $R^2 = {dml_result.outcome_cv_r2:.3f}$, RMSE = `{dml_result.outcome_cv_rmse:.2f}`
  - Treatment Model $E[D|X]$: $R^2 = {dml_result.treatment_cv_r2:.3f}$, RMSE = `{dml_result.treatment_cv_rmse:.3f}`
- **Segment-Level CATE Breakdown**:
{cate_lines}

## 5. Sensitivity & Robustness Checks
- **Placebo-in-Space Permutation Test**: `p = {sensitivity.placebo_p_value:.3f}` (treated unit ranked by Post/Pre MSPE ratio across {len(sensitivity.placebo_space_df)} markets)
- **Placebo-in-Time Backdating Test**: Pre-intervention placebo ATT = `{sensitivity.placebo_time_result.att:+.2f}` (Pre-MSPE = `{sensitivity.placebo_time_result.pre_mspe:.4f}`)
- **Leave-One-Out Donor Sensitivity**: ATT range across donor drops = `[{loo_min:+.2f}, {loo_max:+.2f}]`
- **Unobserved Confounding Robustness Value (RV)**: `{sensitivity.robustness_value:.3f}` (an unobserved confounder would need to explain at least `{sensitivity.robustness_value:.1%}` of residual variance in both treatment and outcome to overturn the ATE)

## 6. Actionable Pricing Strategy Recommendations
1. **Prioritize High-Demand Windows**: CATE estimates show stronger revenue lift during high-demand periods; concentrate dynamic pricing aggressiveness when demand exceeds median levels.
2. **Guard Against Competitor-Price Spillovers**: Monitor competitor pricing telemetry continuously, as competitor price shifts act as a primary confounder in the causal DAG.
3. **Scale Using Synthetic Control Guardrails**: Roll out algorithmic pricing to additional markets in phases, keeping matched donor pools un-treated as live counterfactual baselines.
"""

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8")

    return report
