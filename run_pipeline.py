from __future__ import annotations

from pathlib import Path

from src.config import CausalConfig
from src.dag import build_causal_dag
from src.data_loader import load_market_data, split_pre_post
from src.dml import fit_dml
from src.reporting import generate_executive_report
from src.sensitivity import run_all_sensitivity_checks
from src.synthetic_control import fit_synthetic_control


def run_end_to_end(
    cfg: CausalConfig | None = None,
    learner_name: str = "gradient_boosting",
    report_path: str | Path = "reports/executive_causal_report.md",
) -> dict:
    """Execute the full Weeks 1-4 causal inference & synthetic control pipeline."""
    cfg = cfg or CausalConfig()

    # Week 1: Data ingestion, DAG construction, and pre/post split
    df = load_market_data(cfg)
    pre_df, post_df = split_pre_post(df, cfg)
    dag_summary = build_causal_dag(df, cfg)

    # Week 2: Synthetic Control & Double Machine Learning
    sc_result = fit_synthetic_control(df, cfg)
    dml_result = fit_dml(df, cfg, learner_name=learner_name)

    # Week 3: Sensitivity analyses & cross-validation
    sensitivity = run_all_sensitivity_checks(df, sc_result, dml_result, cfg)

    # Week 4: Executive causal analysis report
    report_md = generate_executive_report(
        cfg=cfg,
        dag_summary=dag_summary,
        sc_result=sc_result,
        dml_result=dml_result,
        sensitivity=sensitivity,
        output_path=report_path,
    )

    return {
        "data_rows": len(df),
        "pre_rows": len(pre_df),
        "post_rows": len(post_df),
        "dag_summary": dag_summary,
        "sc_result": sc_result,
        "dml_result": dml_result,
        "sensitivity": sensitivity,
        "report_path": str(report_path),
        "report_md": report_md,
    }


if __name__ == "__main__":
    out = run_end_to_end()
    sc = out["sc_result"]
    dml = out["dml_result"]
    sens = out["sensitivity"]
    print("=== Causal Inference & Synthetic Control Engine ===")
    print(f"Rows: {out['data_rows']} (Pre: {out['pre_rows']}, Post: {out['post_rows']})")
    print(f"Synthetic Control ATT: {sc.att:+.3f} | Cumulative Lift: {sc.cumulative_lift:+.2f}")
    print(f"Pre-MSPE: {sc.pre_mspe:.4f} | Post-MSPE: {sc.post_mspe:.4f} | Ratio: {sc.mspe_ratio:.2f}x")
    print(f"DML ATE: {dml.ate:+.3f} (95% CI [{dml.ci_lower:+.3f}, {dml.ci_upper:+.3f}], p={dml.p_value:.4g})")
    print(f"Placebo-in-Space p-value: {sens.placebo_p_value:.3f} | DML Robustness Value: {sens.robustness_value:.3f}")
    print(f"Executive Report saved to: {out['report_path']}")
