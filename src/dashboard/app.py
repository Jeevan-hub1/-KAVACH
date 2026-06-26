"""
KAVACH Mission Control Dashboard.
Run with: streamlit run src/dashboard/app.py
"""
import streamlit as st
import plotly.graph_objects as go
import numpy as np
import pandas as pd

st.set_page_config(page_title="KAVACH Mission Control", page_icon="shield", layout="wide")
st.markdown("# KAVACH - Autonomous Satellite Radiation Defense")
st.markdown("### India's First Aditya-L1-Driven Radiation Protection System")


def create_gauge(value, title, max_val=5.0):
    """Create a threat-level gauge."""
    color = "green" if value < 3.0 else ("orange" if value < 4.0 else "red")
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value, title={"text": title},
        gauge={"axis": {"range": [0, max_val]}, "bar": {"color": color},
               "steps": [{"range": [0, 3], "color": "lightgreen"},
                         {"range": [3, 4], "color": "lightyellow"},
                         {"range": [4, 5], "color": "lightcoral"}],
               "threshold": {"line": {"color": "red", "width": 4},
                             "thickness": 0.75, "value": 4.0}}))
    fig.update_layout(height=250, margin=dict(t=50, b=0, l=20, r=20))
    return fig


# --- Row 1: Threat Gauges ---
st.markdown("### Threat Level")
col1, col2, col3 = st.columns(3)
with col1:
    st.plotly_chart(create_gauge(2.8, "45 MIN"), width="stretch")
with col2:
    st.plotly_chart(create_gauge(4.1, "6 HOURS"), width="stretch")
with col3:
    st.plotly_chart(create_gauge(3.5, "12 HOURS"), width="stretch")


# --- Row 2: Forecast Chart ---
st.markdown("### Flux Forecast (log10 scale)")
hours = np.arange(-24, 13)
np.random.seed(42)
past = 2.5 + 0.3 * np.sin(hours[:24] / 5) + np.random.randn(24) * 0.1
future_med = np.array([2.5, 2.6, 2.8, 3.2, 3.8, 4.1, 4.3, 4.2, 4.0, 3.8, 3.5, 3.3, 3.1])
future_hi = future_med + np.linspace(0.2, 0.6, 13)
future_lo = future_med - np.linspace(0.2, 0.5, 13)

fig = go.Figure()
fig.add_trace(go.Scatter(x=list(hours[24:]), y=list(future_hi),
    mode="lines", line=dict(width=0), showlegend=False))
fig.add_trace(go.Scatter(x=list(hours[24:]), y=list(future_lo),
    mode="lines", line=dict(width=0), fill="tonexty",
    fillcolor="rgba(255,165,0,0.2)", name="80% Confidence"))
fig.add_trace(go.Scatter(x=list(hours[:24]), y=list(past),
    mode="lines", line=dict(color="blue", width=2), name="Observed"))
fig.add_trace(go.Scatter(x=list(hours[24:]), y=list(future_med),
    mode="lines", line=dict(color="red", width=2, dash="dash"), name="Forecast"))
fig.add_hline(y=4.0, line_dash="dot", line_color="red",
              annotation_text="STORM THRESHOLD (10^4)")
fig.add_vline(x=0, line_dash="dash", line_color="gray", annotation_text="NOW")
fig.update_layout(xaxis_title="Hours from now", yaxis_title="log10(flux) [e/(cm2 s sr)]", height=350)
st.plotly_chart(fig, width="stretch")


# --- Row 3: Fleet Status ---
st.markdown("### Digital Twin Fleet Status")
fleet_df = pd.DataFrame({
    "Satellite": ["GSAT-11", "GSAT-30", "INSAT-3DR", "GSAT-15"],
    "Risk Level": ["SEVERE", "MODERATE", "LOW", "HIGH"],
    "Risk %": ["82%", "45%", "18%", "51%"],
    "Vulnerable Component": ["Power Module", "C-Band Transponder", "-", "Nav Payload"],
    "Recommended Action": ["Safe-mode T+4h", "Reduce ops", "Nominal", "Increase monitoring"],
    "Mission Priority": ["HIGH", "HIGH", "CRITICAL", "HIGH"],
})
st.dataframe(fleet_df, width="stretch", hide_index=True)


# --- Row 4: Attribution + Explainability ---
st.markdown("### Driver Attribution & Explainability")
col_a, col_b = st.columns(2)

with col_a:
    drivers = {"Solar Wind Speed (Vsw)": 55, "IMF Bz (southward)": 25, "Kp Index": 12, "Aditya-L1 ASPEX": 8}
    fig2 = go.Figure(go.Bar(
        x=list(drivers.values()), y=list(drivers.keys()),
        orientation="h",
        marker_color=["#e74c3c", "#f39c12", "#f1c40f", "#2ecc71"]))
    fig2.update_layout(title="Forecast Driver Contribution (%)", height=280,
                       xaxis_title="Contribution %")
    st.plotly_chart(fig2, width="stretch")

with col_b:
    st.markdown("#### Situation Report")
    st.code(
        "ALERT: GSAT-11 SEVERE risk in 6h (82% confidence)\n"
        "\n"
        "DRIVERS:\n"
        "  Solar wind speed: 680 km/s (HSS detected)\n"
        "  IMF Bz: -8 nT (southward turning)\n"
        "  Source: Aditya-L1 ASPEX upstream detection\n"
        "\n"
        "MECHANISM:\n"
        "  HSS-driven ULF radial diffusion accelerating\n"
        "  radiation belt electrons at GEO\n"
        "\n"
        "RISK CHAIN:\n"
        "  Predicted flux: 1.2e4 e/(cm2 s sr)\n"
        "  GSAT-11 shield transmission: 58%\n"
        "  Power Module: 87% of breakdown threshold\n"
        "  Time to critical: 4.2 hours\n"
        "\n"
        "ACTION: Schedule safe-mode by T+4h",
        language=None)


# --- Footer ---
st.markdown("---")
st.markdown(
    "**KAVACH** v1.0 | Bharatiya Antariksh Hackathon 2026 | "
    "Data: GOES-19 (NOAA) + OMNI (NASA) + Aditya-L1 (ISRO)"
)
