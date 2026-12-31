import numpy as np
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Causal Pricing Simulator", layout="wide")
st.title("Causal Pricing & Counterfactual Simulator")

price_shock = st.slider("Simulated Price Change (%)", -20, 20, 5)
elasticity = st.slider("Estimated Price Elasticity (CATE)", -3.0, -0.2, -1.4, step=0.1)

periods = np.arange(1, 25)
counterfactual = 1000 + 15 * periods + np.sin(periods / 3) * 40
actual = counterfactual.copy()
actual[12:] = counterfactual[12:] * (1 + elasticity * (price_shock / 100.0) + (price_shock / 100.0))

fig = go.Figure()
fig.add_trace(go.Scatter(x=periods, y=actual, name="Actual / Simulated Revenue"))
fig.add_trace(go.Scatter(x=periods, y=counterfactual, name="Synthetic Counterfactual", line=dict(dash="dash")))
fig.add_vline(x=12.5, line_dash="dot", annotation_text="Intervention")
st.plotly_chart(fig, use_container_width=True)

lift = (actual[12:].sum() - counterfactual[12:].sum()) / counterfactual[12:].sum()
st.metric("Post-Treatment Revenue Lift", f"{lift * 100:.2f}%")