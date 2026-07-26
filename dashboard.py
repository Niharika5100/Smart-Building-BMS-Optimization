"""
Run with: streamlit run dashboard.py
Reads ep_out/baseline/baseline_timeseries.csv and ep_out/ai/ai_timeseries.csv,
both produced by main_control_loop.py from REAL EnergyPlus runs (not formulas).
"""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(page_title="EchoBMS Dashboard", layout="wide")
st.title("Autonomous Building Management System — Measured Performance")
st.caption("Baseline and AI-controlled kWh/PMV below are both read directly from "
           "EnergyPlus's own meter and variable outputs, from two separate runs "
           "of the same IDF. Nothing here is computed from a hardcoded formula.")

try:
    base = pd.read_csv("ep_out/baseline/baseline_timeseries.csv")
    ai = pd.read_csv("ep_out/ai/ai_timeseries.csv")
except FileNotFoundError:
    st.error("Run main_control_loop.py with --mode baseline and --mode ai first.")
    st.stop()

base_total = base["cumulative_kwh"].iloc[-1]
ai_total = ai["cumulative_kwh"].iloc[-1]
savings_pct = (base_total - ai_total) / base_total * 100
avg_pmv = ai["pmv"].mean()

c1, c2, c3 = st.columns(3)
c1.metric("Baseline Energy (measured)", f"{base_total:.1f} kWh")
c2.metric("AI-Controlled Energy (measured)", f"{ai_total:.1f} kWh", delta=f"-{savings_pct:.1f}%")
c3.metric("Avg AI Comfort (PMV)", f"{avg_pmv:.2f}",
          delta="Within bounds" if -0.5 <= avg_pmv <= 0.5 else "Violation")

fig = go.Figure()
fig.add_trace(go.Scatter(x=base["hour"], y=base["cumulative_kwh"], name="Baseline", line=dict(color="red")))
fig.add_trace(go.Scatter(x=ai["hour"], y=ai["cumulative_kwh"], name="AI Controlled", line=dict(color="green")))
fig.update_layout(title="Cumulative Facility Electricity (EnergyPlus meter)", xaxis_title="Hour", yaxis_title="kWh")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Agent reasoning log (AI run)")
st.dataframe(ai[["hour", "indoor_temp", "cooling_setpoint", "pmv", "reasoning"]], use_container_width=True)
