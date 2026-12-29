from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import CausalConfig
from src.dag import build_causal_dag
from src.data_loader import load_csv_data, load_market_data, split_pre_post
from src.dml import fit_dml
from src.reporting import generate_executive_report
from src.sensitivity import run_all_sensitivity_checks
from src.synthetic_control import fit_synthetic_control

st.set_page_config(
    page_title="Causal Inference & Synthetic Control Engine",
    page_icon="📈",
    layout="wide",
)

st.title("Causal Inference & Synthetic Control Engine for Algorithmic Pricing")
st.caption(
    "Counterfactual market simulation using Synthetic Control Methods, Double Machine Learning (DML), "
    "and robustness diagnostics."
)

# Sidebar configuration
with st.sidebar:
    st.header("Experiment Configuration")
    data_mode = st.radio("Data Source", ["Simulated Marketplace", "Upload CSV"])

    periods = st.slider("Total Periods", min_value=24, max_value=80, value=40, step=2)
    donors = st.slider("Donor Markets", min_value=4, max_value=15, value=8, step=1)
    treat_start = st.slider(
        "Treatment Start Period",
        min_value=10,
        max_value=periods - 5,
        value=min(25, periods - 5),
        step=1,
    )
    base_lift = st.slider("True Base Pricing Lift", min_value=0.0, max_value=30.0, value=12.0, step=0.5)
    demand_het = st.slider("Demand Heterogeneity", min_value=0.0, max_value=15.0, value=6.0, step=0.5)
    seed = st.number_input("Random Seed", min_value=0, max_value=9999, value=42, step=1)
    learner_name = st.selectbox(
        "DML Nuisance Learner",
        options=["gradient_boosting", "random_forest", "ridge"],
        index=0,
    )

    uploaded_file = None
    if data_mode == "Upload CSV":
        uploaded_file = st.file_uploader("Upload Market Panel CSV", type=["csv"])

cfg = CausalConfig(
    periods=periods,
    donors=donors,
    treat_start=treat_start,
    base_lift=base_lift,
    demand_heterogeneity=demand_het,
    seed=int(seed),
)

if data_mode == "Upload CSV" and uploaded_file is not None:
    df = load_csv_data(uploaded_file, cfg)
else:
    df = load_market_data(cfg)

pre_df, post_df = split_pre_post(df, cfg)
dag_summary = build_causal_dag(df, cfg)
sc_result = fit_synthetic_control(df, cfg)
dml_result = fit_dml(df, cfg, learner_name=learner_name)
sensitivity = run_all_sensitivity_checks(df, sc_result, dml_result, cfg)
report_md = generate_executive_report(cfg, dag_summary, sc_result, dml_result, sensitivity)

# Top-level KPI Strip
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Synthetic Control ATT", f"{sc_result.att:+.2f}")
k2.metric("Cumulative Lift", f"{sc_result.cumulative_lift:+.1f}")
k3.metric("DML ATE (95% CI)", f"{dml_result.ate:+.2f}", f"±{1.96 * dml_result.se:.2f}")
k4.metric("Pre-Treatment MSPE", f"{sc_result.pre_mspe:.3f}")
k5.metric("Placebo p-value", f"{sensitivity.placebo_p_value:.3f}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. Causal DAG & Data",
        "2. Synthetic Control",
        "3. DML (ATE & CATE)",
        "4. Sensitivity & Robustness",
        "5. What-If Simulator & Report",
    ]
)

with tab1:
    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        st.subheader("Causal Directed Acyclic Graph (DAG)")
        st.graphviz_chart(dag_summary.dot_graph)
        st.info(
            f"**Acyclic:** {dag_summary.is_acyclic} | "
            f"**Backdoor Set:** {', '.join(dag_summary.backdoor_set)} | "
            f"**DoWhy Active:** {dag_summary.dowhy_used}"
        )
    with c2:
        st.subheader("Pre/Post Period Split")
        st.write(
            f"- **Pre-Treatment Learning Rows:** {len(pre_df)} (Periods < {cfg.treat_start})\n"
            f"- **Post-Treatment Target Rows:** {len(post_df)} (Periods >= {cfg.treat_start})\n"
            f"- **Treated Market:** `{cfg.treated_market}` vs `{len(sc_result.donor_markets)}` Donors"
        )
        st.dataframe(df.head(15), use_container_width=True)

with tab2:
    st.subheader("Actual Revenue vs. Synthetic Counterfactual Trajectory")
    traj = sc_result.trajectory
    traj_long = traj.melt(
        id_vars=["period", "is_post"],
        value_vars=["actual", "synthetic"],
        var_name="series",
        value_name="revenue",
    )

    line_chart = (
        alt.Chart(traj_long)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("period:Q", title="Period"),
            y=alt.Y("revenue:Q", title="Revenue", scale=alt.Scale(zero=False)),
            color=alt.Color("series:N", title="Trajectory"),
            tooltip=["period", "series", "revenue"],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"treat_start": [cfg.treat_start]}))
        .mark_rule(color="red", strokeDash=[5, 5], strokeWidth=2)
        .encode(x="treat_start:Q")
    )
    st.altair_chart((line_chart + rule).interactive(), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Pointwise Causal Lift (Actual - Synthetic)")
        lift_chart = (
            alt.Chart(traj)
            .mark_bar()
            .encode(
                x=alt.X("period:Q", title="Period"),
                y=alt.Y("lift:Q", title="Revenue Lift"),
                color=alt.condition(
                    alt.datum.is_post,
                    alt.value("#16a34a"),
                    alt.value("#94a3b8"),
                ),
                tooltip=["period", "lift", "cumulative_lift"],
            )
        )
        st.altair_chart(lift_chart, use_container_width=True)

    with col_b:
        st.subheader("Optimal Donor Market Weights")
        w_df = sc_result.weights.reset_index()
        w_df.columns = ["market", "weight"]
        w_chart = (
            alt.Chart(w_df)
            .mark_bar(color="#2563eb")
            .encode(
                x=alt.X("weight:Q", title="Weight"),
                y=alt.Y("market:N", sort="-x", title="Donor Market"),
                tooltip=["market", "weight"],
            )
        )
        st.altair_chart(w_chart, use_container_width=True)

with tab3:
    st.subheader("Double Machine Learning (DML) Estimates")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("DML ATE", f"{dml_result.ate:+.3f}")
    m2.metric("Robust SE", f"{dml_result.se:.3f}")
    m3.metric("Outcome CV R²", f"{dml_result.outcome_cv_r2:.3f}")
    m4.metric("Treatment CV R²", f"{dml_result.treatment_cv_r2:.3f}")

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("#### Conditional Average Treatment Effect (CATE) by Segment")
        seg_chart = (
            alt.Chart(dml_result.cate_by_segment)
            .mark_bar(color="#7c3aed")
            .encode(
                x=alt.X("mean_cate:Q", title="Mean CATE"),
                y=alt.Y("segment:N", sort="-x", title="Market Segment"),
                tooltip=["segment", "n_obs", "mean_cate", "std_cate"],
            )
        )
        st.altair_chart(seg_chart, use_container_width=True)
        st.dataframe(dml_result.cate_by_segment, use_container_width=True)

    with c_right:
        st.markdown("#### R-Learner CATE Feature Coefficients")
        coef_df = pd.DataFrame(
            [{"feature": k, "coefficient": round(v, 4)} for k, v in dml_result.cate_coefficients.items()]
        )
        st.dataframe(coef_df, use_container_width=True)

with tab4:
    st.subheader("Sensitivity & Robustness Checks")
    s1, s2 = st.columns(2)
    with s1:
        st.markdown("#### Placebo-in-Space (Post/Pre MSPE Ratio)")
        p_chart = (
            alt.Chart(sensitivity.placebo_space_df)
            .mark_bar()
            .encode(
                x=alt.X("mspe_ratio:Q", title="Post / Pre MSPE Ratio"),
                y=alt.Y("market:N", sort="-x", title="Market"),
                color=alt.condition(
                    alt.datum.is_treated,
                    alt.value("#dc2626"),
                    alt.value("#64748b"),
                ),
                tooltip=["market", "pre_mspe", "post_mspe", "mspe_ratio", "att"],
            )
        )
        st.altair_chart(p_chart, use_container_width=True)

    with s2:
        st.markdown("#### Leave-One-Out Donor Sensitivity")
        st.dataframe(sensitivity.leave_one_out_df, use_container_width=True)
        st.metric(
            "Placebo-in-Time Backdated ATT",
            f"{sensitivity.placebo_time_result.att:+.2f}",
            help="Should be near zero before actual treatment starts.",
        )

    st.markdown("#### DML Unobserved Confounding Sensitivity")
    st.write(
        f"**Robustness Value (RV):** `{sensitivity.robustness_value:.3f}` — An unobserved confounder "
        f"would need to explain at least `{sensitivity.robustness_value:.1%}` of residual variance in both "
        "treatment and outcome to reduce the ATE to zero."
    )
    st.dataframe(sensitivity.dml_sensitivity_df, use_container_width=True)

with tab5:
    st.subheader("What-If Algorithmic Pricing Scenario Simulator")
    w1, w2, w3 = st.columns(3)
    price_delta_pct = w1.slider("Simulated Price Change (%)", -15.0, 25.0, 8.0, 0.5)
    elasticity = w2.slider("Demand Elasticity", -2.0, 0.0, -0.45, 0.05)
    horizon = w3.slider("Projection Horizon (Periods)", 5, 30, 12, 1)

    baseline_rev = float(sc_result.trajectory["synthetic"].iloc[-1])
    # Combine DML ATE scaling with price elasticity effect
    effective_multiplier = 1.0 + (price_delta_pct / 100.0) * (1.0 + elasticity)
    projected_lift_per_period = sc_result.att * (price_delta_pct / 8.0) * (1.0 + 0.3 * elasticity)
    sim_periods = np.arange(1, horizon + 1)
    sim_df = pd.DataFrame(
        {
            "period": sim_periods,
            "baseline_counterfactual": np.round(baseline_rev + 0.8 * sim_periods, 2),
            "simulated_revenue": np.round(
                (baseline_rev + 0.8 * sim_periods) * effective_multiplier + projected_lift_per_period,
                2,
            ),
        }
    )
    sim_long = sim_df.melt("period", var_name="scenario", value_name="revenue")
    sim_chart = (
        alt.Chart(sim_long)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("period:Q", title="Future Period"),
            y=alt.Y("revenue:Q", title="Projected Revenue", scale=alt.Scale(zero=False)),
            color="scenario:N",
            tooltip=["period", "scenario", "revenue"],
        )
    )
    st.altair_chart(sim_chart, use_container_width=True)
    total_sim_gain = float((sim_df["simulated_revenue"] - sim_df["baseline_counterfactual"]).sum())
    st.success(f"Projected Cumulative Revenue Impact over {horizon} Periods: **{total_sim_gain:+.2f}**")

    st.divider()
    st.subheader("Executive Causal Analysis Report")
    st.download_button(
        label="Download Executive Report (Markdown)",
        data=report_md,
        file_name="executive_causal_report.md",
        mime="text/markdown",
    )
    st.markdown(report_md)
