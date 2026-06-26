"""
KAVACH Mission Control Dashboard.
Run with: streamlit run src/dashboard/app.py
"""
import streamlit as st
import plotly.graph_objects as go
import numpy as np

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

st.markdown("### Threat Level")
col1, col2, col3 = st.columns(3)
with col1:
    st.plotly_chart(create_gauge(2.8, "45 MIN"), use_container_width=True)
with col2:
    st.plotly_chart(create_gauge(4.1, "6 HOURS"), use_container_width=True)
with col3:
    st.plotly_chart(create_gauge(3.5, "12 HOURS"), use_container_width=True)



# Forecast chart
st.markdown("### Flux Forecast (log10 scale)")
hours = np.arange(-24, 13)
past = 2.5 + 0.3 * np.sin(hours[:24] / 5) + np.random.randn(24) * 0.1
future_med = np.array([2.5,2.6,2.8,3.2,3.8,4.1,4.3,4.2,4.0,3.8,3.5,3.3,3.1])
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
              annotation_text="STORM THRESHOLD")
fig.add_vline(x=0, line_dash="dash", line_color="gray", annotation_text="NOW")
fig.update_layout(xaxis_title="Hours", yaxis_title="log10(flux)", height=350)
st.plotly_chart(fig, use_container_width=True)



# Fleet status
st.markdown("### Fleet Status (Digital Twins)")
import pandas as pd
fleet_df = pd.DataFrame({
    "Satellite": ["GSAT-11", "GSAT-30", "INSAT-3DR", "GSAT-15"],
    "Risk Level": ["SEVERE", "MODERATE", "LOW", "HIGH"],
    "Risk %": ["82%", "45%", "18%", "51%"],
    "Vulnerable Component": ["Power Module", "C-Band Transponder", "-", "Nav Payload"],
    "Action": ["Safe-mode T+4h", "Reduce ops", "Nominal", "Monitor"],
    "Priority": ["HIGH", "HIGH", "CRITICAL", "HIGH"],
})
st.dataframe(fleet_df, use_container_width=True, hide_index=True)

# Attribution
st.markdown("### Driver Attribution")
col_a, col_b = st.columns(2)
with col_a:
    drivers = {"Solar Wind Speed": 55, "IMF Bz": 25, "Kp": 12, "Aditya-L1": 8}
    fig2 = go.Figure(go.Bar(x=list(drivers.values()), y=list(drivers.keys()),
        orientation="h", marker_color=["#FF6B6B","#FFA07A","#FFD700","#98FB98"]))
    fig2.update_layout(title="Contribution %", height=250)
    st.plotly_chart(fig2, use_container_width=True)
with col_b:
    st.markdown("#### Situation Report")
    st.code(
        "ALERT: GSAT-11 HIGH risk in 6h (82%)\n"
        "DRIVER: HSS (Vsw=680 km/s) via Aditya-L1\n"
        "MECHANISM: ULF radial diffusion\n"
        "RISK: Power Module at 87% breakdown\n"
        "ACTION: Safe-mode by T+4h", language=None)

st.markdown("---")
st.markdown("**KAVACH** v1.0 | Bharatiya Antariksh Hackathon 2026 | "
            "GOES-19 + OMNI + Aditya-L1")



# Threat gauges
def gauge(value, title):
    color = "green" if value < 3 else ("orange" if value < 4 else "red")
    f = go.Figure(go.Indicator(mode="gauge+number", value=value, title={"text": title},
        gauge={"axis": {"range": [0, 5]}, "bar": {"color": color},
               "steps": [{"range": [0,3], "color": "lightgreen"},
                         {"range": [3,4], "color": "lightyellow"},
                         {"range": [4,5], "color": "lightcoral"}]}))
    f.update_layout(height=220, margin=dict(t=50, b=0))
    return f

st.markdown("### Threat Level")
c1, c2, c3 = st.columns(3)
c1.plotly_chart(gauge(2.8, "45 MIN"), use_container_width=True)
c2.plotly_chart(gauge(4.1, "6 HOURS"), use_container_width=True)
c3.plotly_chart(gauge(3.5, "12 HOURS"), use_container_width=True)

# Fleet table
st.markdown("### Digital Twin Fleet")
import pandas as pd
st.dataframe(pd.DataFrame({
    "Satellite": ["GSAT-11","GSAT-30","INSAT-3DR","GSAT-15"],
    "Risk": ["SEVERE","MODERATE","LOW","HIGH"],
    "Score": ["82%","45%","18%","51%"],
    "Component": ["Power Module","C-Band","--","Nav Payload"],
    "Action": ["Safe-mode T+4h","Reduce ops","Nominal","Monitor"],
}), use_container_width=True, hide_index=True)

# Attribution + explanation
st.markdown("### Explainability")
ca, cb = st.columns(2)
with ca:
    d = {"Vsw": 55, "Bz": 25, "Kp": 12, "Aditya-L1": 8}
    f2 = go.Figure(go.Bar(x=list(d.values()), y=list(d.keys()),
        orientation="h", marker_color=["#e74c3c","#f39c12","#f1c40f","#2ecc71"]))
    f2.update_layout(title="Driver Contribution %", height=220)
    st.plotly_chart(f2, use_container_width=True)
with cb:
    st.code("ALERT: GSAT-11 SEVERE in 6h\n"
            "DRIVER: HSS (Vsw=680 km/s) upstream\n"
            "SOURCE: Aditya-L1 ASPEX detection\n"
            "RISK: Power Module 87% breakdown\n"
            "ACTION: Schedule safe-mode T+4h")

st.markdown("---")
st.markdown("**KAVACH** v1.0 | Bharatiya Antariksh Hackathon 2026")
