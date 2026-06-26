# KAVACH System Architecture — Detailed Design Document

---

## 1. System Overview

KAVACH is an **autonomous satellite radiation defense system** composed of five cooperating AI agents, a fleet of satellite digital twins, and a physics-informed forecasting engine. It ingests multi-source space-weather data, produces calibrated multi-horizon radiation forecasts, evaluates per-satellite charging risk, and outputs operator-actionable decisions with full explainability.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        KAVACH SYSTEM BOUNDARY                                │
│                                                                             │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                    DATA INGESTION LAYER                                │  │
│  │  [GOES API] [OMNI/CDAWeb] [Aditya-L1 PRADAN] [Kp/Dst/AE]            │  │
│  └────────────────────────────────┬──────────────────────────────────────┘  │
│                                   │ unified time-series                      │
│                                   ▼                                          │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                 MULTI-AGENT ORCHESTRATION LAYER                        │  │
│  │                                                                       │  │
│  │  ┌─────────────┐  ┌──────────────┐  ┌──────────────┐                 │  │
│  │  │  FORECAST   │  │  CHARGING    │  │  DECISION    │                 │  │
│  │  │  AGENT (#1) │──│  AGENT (#2)  │──│  AGENT (#3)  │                 │  │
│  │  └─────────────┘  └──────────────┘  └──────────────┘                 │  │
│  │         │                │                   │                         │  │
│  │  ┌──────┴────────┐  ┌───┴──────────┐  ┌────┴─────────┐              │  │
│  │  │ MISSION-PLAN  │  │ EXPLAINABILITY│  │  DIGITAL     │              │  │
│  │  │ AGENT (#4)    │  │ AGENT (#5)    │  │  TWIN FLEET  │              │  │
│  │  └───────────────┘  └──────────────┘  └──────────────┘              │  │
│  └────────────────────────────────┬──────────────────────────────────────┘  │
│                                   │                                          │
│                                   ▼                                          │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                    KAVACH DASHBOARD                                    │  │
│  │  [Threat Gauges] [Fleet Map] [Alert Timeline] [Attribution Panel]     │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Data Ingestion Layer

### 2.1 Input Sources & Channels

| Channel | Source | Parameters | Cadence | Role |
|---------|--------|-----------|---------|------|
| **CH1: Target flux** | GOES-19 (NOAA SWPC) | >=2 MeV integral electron flux | 5 min | What we predict (label) + recent-history feature |
| **CH2: Solar wind** | NASA OMNI (CDAWeb) | Vsw, Np, Pdyn, IMF Bx/By/Bz (GSE/GSM) | 1 min / hourly | Primary physical drivers |
| **CH3: Geomagnetic** | OMNI (included) | Kp, Dst, AE, AL, AU, ap | 1 hr / 1 min | Magnetospheric state indicators |
| **CH4: Sovereign upstream** | Aditya-L1 ASPEX (PRADAN) | Energetic ions (0.12-2 MeV), solar wind ions | Variable | Early L1 warning (12h horizon hero) |

### 2.2 Preprocessing Pipeline

```
Raw data → Gap filling → Log-transform (flux) → Resample to common cadence (5-min)
        → Normalize (per-channel z-score) → Sliding window creation
        → Train/Val/Test split (temporal, no leakage)
```

**Key design decisions:**
- **Log-transform flux** because it spans 3+ orders of magnitude during storms.
- **Temporal split only** — never random split (avoids information leakage across time).
- **Data quality flag** as an additional input feature — model learns when inputs are unreliable.
- **Multiple window sizes:** 24h lookback for 45-min forecast, 72h for 6h/12h forecasts.

### 2.3 Feature Engineering

| Feature category | Derived features |
|---|---|
| **Flux features** | log10(flux), flux_1h_trend, flux_6h_trend, flux_24h_max, flux_std_6h |
| **Solar wind features** | Vsw, Vsw_6h_avg, Bz_min_3h, Pdyn, Pdyn_delta_1h |
| **Geomagnetic features** | Kp, Kp_sum_12h, Dst, Dst_rate, AE_max_3h |
| **Temporal features** | hour_of_day (cyclical), day_of_year (cyclical), solar_cycle_phase |
| **Aditya-L1 features** | aspex_ion_flux, aspex_flux_trend, swis_speed (when available) |

---

## 3. Forecast Agent (Agent #1) — The TFT Core

### 3.1 Why Temporal Fusion Transformer (TFT)

The TFT was chosen over alternatives because it natively provides **all three** things the problem requires in one architecture:

| Requirement | TFT capability |
|---|---|
| Multi-horizon output (45 min, 6h, 12h) | Built-in multi-step decoder |
| Uncertainty quantification | Native quantile regression (10th, 50th, 90th percentiles) |
| Explainability | Built-in variable importance + temporal attention weights |
| Handling of static + dynamic features | Separate encoding paths for known/unknown futures |

### 3.2 TFT Architecture (customized for KAVACH)

```
INPUT ENCODING
├── Static variables:     satellite_id, solar_cycle_phase
├── Known future inputs:  hour_of_day, day_of_year (temporal embeddings)
├── Observed past inputs: log_flux, Vsw, Bz, Pdyn, Kp, Dst, AE, aspex_flux
│
├── Variable Selection Network (per input type)
│   └── learns which inputs matter for each forecast step
│
├── LSTM Encoder (past sequence, 24-72h lookback)
│   └── captures temporal dependencies
│
├── Interpretable Multi-Head Attention
│   └── ADAPTIVE TIME-LAG ATTENTION ← (our novel modification)
│   └── learns variable Sun→Earth delays dynamically
│
├── LSTM Decoder (future sequence)
│
└── Quantile Output Layer
    ├── q10 (lower bound)
    ├── q50 (median forecast)  ← primary prediction
    └── q90 (upper bound)
    
    Output at: t+45min, t+6h, t+12h
```

### 3.3 Novel Modification: Adaptive Time-Lag Attention

**The problem:** The delay between a solar-wind driver hitting L1 and the belt electrons responding at GEO is **not fixed**:
- During active storms: ~hours (fast injection/diffusion)
- During quiet recurrence: ~1-3 days (slow acceleration via chorus waves)

**Our solution:** Modify the TFT's temporal attention to use a **learnable lag bias** conditioned on the current magnetospheric state:

```python
# Pseudocode for adaptive lag attention
state_embedding = encode(Kp, Dst, recent_flux_trend)
lag_bias = MLP(state_embedding)  # learns state-dependent temporal offset
attention_weights = softmax(Q @ K.T / sqrt(d) + lag_bias)
```

This lets the model "look back" at the right historical window dynamically — hours during storms, days during quiet periods.

### 3.4 Training Strategy

| Aspect | Design |
|---|---|
| **Loss function** | Quantile loss + focal weighting for extreme events |
| **Extreme-event weighting** | 5x weight when flux > 10^4 (storm threshold) |
| **Training data** | GOES + OMNI, 2010-2023 (solar cycles 24-25) |
| **Validation** | 2023 (full year, includes storms) |
| **Test** | 2024-2025 (unseen, includes Aditya-L1 era) |
| **Optimizer** | Adam, lr=1e-3, cosine annealing |
| **Early stopping** | On validation quantile loss, patience=10 |

### 3.5 Baselines (for comparison)

| Model | Purpose |
|---|---|
| **Persistence** | "Flux stays the same" — the floor |
| **NOAA REFM** | Linear filter on Vsw — operational benchmark |
| **XGBoost** | Strong tabular baseline with same features |
| **Plain LSTM** | Shows TFT's advantage over basic deep learning |

---

## 4. Digital Twin Fleet (The Major Innovation)

### 4.1 Concept

Each ISRO GEO satellite is represented as a **virtual replica** — a structured object holding its physical properties, current state, and charging history. The Charging Agent runs physics simulations *on each twin independently*, producing **personalized risk assessments**.

### 4.2 Satellite Twin Data Model

```yaml
# Example: GSAT-11 Digital Twin
satellite:
  id: "GSAT-11"
  orbit:
    longitude: 74.0  # degrees East
    altitude_km: 35786
    inclination: 0.05
  shielding:
    material: "aluminum"
    thickness_mm: 2.5         # primary shield
    secondary_layers: 
      - material: "kapton"
        thickness_mm: 0.1
  components:
    - name: "Power Module"
      criticality: "HIGH"
      dielectric_material: "FR4"
      breakdown_threshold_V_per_m: 2.0e7
    - name: "Comm Transponder"
      criticality: "HIGH"
      dielectric_material: "teflon"
      breakdown_threshold_V_per_m: 1.5e7
    - name: "Attitude Control"
      criticality: "MEDIUM"
      dielectric_material: "polyimide"
      breakdown_threshold_V_per_m: 2.2e7
  state:
    battery_soc: 0.85
    health_score: 0.92        # 0-1
    last_safe_mode: "2025-03-15T08:00:00Z"
    cumulative_charging_events: 3
  mission:
    priority: "HIGH"          # active communication satellite
    scheduled_maneuvers: []
    payload_status: "OPERATIONAL"
```

### 4.3 Why Digital Twins Win

- **Same storm, different risk:** Two satellites with different shielding thicknesses get different risk scores from the same flux forecast.
- **Component-level specificity:** "Power Module at risk" is infinitely more useful than "satellite at risk."
- **State awareness:** A satellite with degraded health or low battery is MORE vulnerable.
- **History tracking:** Cumulative charging exposure degrades dielectric over time.

---

## 5. Charging-Risk Agent (Agent #2) — Physics Engine

### 5.1 Deep-Dielectric Charging Model

The charging physics is **deterministic** (not ML) — which makes it trustworthy and explainable.

**Core equation (simplified 1-D charge transport):**

```
dQ/dt = J_in(E, shield) - J_leak(sigma, Q, T)

Where:
  Q     = accumulated charge density in dielectric [C/m^3]
  J_in  = incident current from forecasted flux, attenuated by shielding
  J_leak = leakage current (material conductivity * internal E-field)
  E     = internal electric field = Q / (epsilon_0 * epsilon_r)
  
Risk condition:
  E_internal > E_breakdown  →  discharge risk HIGH
```

### 5.2 Shielding Attenuation

Electron flux is attenuated by the satellite's shielding before reaching internal dielectrics:

```
J_in = flux_forecast * transmission_factor(energy, material, thickness)

# Transmission factor from empirical stopping-power tables (NIST ESTAR)
# For 2 MeV electrons in 2.5mm aluminum: ~60% penetrate
# For 0.8 MeV electrons in 2.5mm aluminum: ~5% penetrate
```

### 5.3 Risk Index Computation

```python
def compute_risk_index(twin, flux_forecast_timeseries, horizon_hours):
    """
    Integrate charging physics over forecast window.
    Returns risk level for each component.
    """
    for component in twin.components:
        # Calculate incident current (flux attenuated by shielding)
        J_in = attenuate(flux_forecast_timeseries, twin.shielding)
        
        # Integrate charge buildup
        Q_accumulated = integrate_charging(
            J_in, 
            component.conductivity,
            component.temperature,
            horizon_hours
        )
        
        # Calculate internal E-field
        E_internal = Q_accumulated / (eps_0 * component.epsilon_r)
        
        # Risk = fraction of breakdown threshold reached
        risk_ratio = E_internal / component.breakdown_threshold
        
        # Map to categorical risk level
        if risk_ratio > 0.8:
            risk_level = "SEVERE"
        elif risk_ratio > 0.5:
            risk_level = "HIGH"
        elif risk_ratio > 0.3:
            risk_level = "MODERATE"
        else:
            risk_level = "LOW"
    
    return per_component_risk
```

### 5.4 Output Format

```json
{
  "satellite": "GSAT-11",
  "timestamp": "2026-06-26T12:00:00Z",
  "overall_risk": "HIGH",
  "confidence": 0.82,
  "components": [
    {
      "name": "Power Module",
      "risk": "SEVERE",
      "risk_ratio": 0.87,
      "predicted_E_field_V_per_m": 1.74e7,
      "breakdown_threshold": 2.0e7,
      "time_to_critical": "4.2 hours"
    },
    {
      "name": "Comm Transponder",
      "risk": "HIGH",
      "risk_ratio": 0.63,
      "time_to_critical": "8.1 hours"
    }
  ]
}
```

---

## 6. Decision Agent (Agent #3) — Action Recommendations

### 6.1 Decision Logic (Rule-based core + optimization)

```
┌─────────────────────────────────────────────────────────┐
│                 DECISION MATRIX                           │
├──────────────┬───────────┬──────────────────────────────┤
│ Risk Level   │ Lead Time │ Recommended Action            │
├──────────────┼───────────┼──────────────────────────────┤
│ SEVERE       │ < 1 hour  │ IMMEDIATE safe-mode           │
│ SEVERE       │ 1-6 hours │ Schedule safe-mode at T-1h    │
│ HIGH         │ < 6 hours │ Reduce non-essential ops      │
│ HIGH         │ 6-12 hours│ Alert ops team, defer maneuvers│
│ MODERATE     │ any       │ Increase monitoring cadence   │
│ LOW          │ any       │ Nominal operations            │
└──────────────┴───────────┴──────────────────────────────┘
```

### 6.2 Action Set

| Action ID | Action | Impact |
|---|---|---|
| A1 | Enter full safe-mode | Maximum protection, suspends all payload ops |
| A2 | Enter partial safe-mode | Protects critical systems, maintains beacon |
| A3 | Delay scheduled transmission | Avoids high-current operations during risk window |
| A4 | Reconfigure payload (reduce power) | Lowers component stress |
| A5 | Defer orbital maneuver | Avoids thruster firing during charging |
| A6 | Increase monitoring cadence | More frequent telemetry checks |
| A7 | Continue nominal operations | No action needed |

### 6.3 Stretch: RL Decision Optimization

```python
# RL formulation (stretch goal)
class SatelliteProtectionEnv:
    state = [flux_forecast, battery_soc, health_score, mission_priority, 
             current_ops_mode, time_since_last_maneuver]
    
    actions = [A1, A2, A3, A4, A5, A6, A7]
    
    reward = (mission_continuity_score * w1 
              - damage_probability * damage_cost * w2 
              - unnecessary_safemode_penalty * w3)
```

---

## 7. Mission-Planning Agent (Agent #4)

Balances safety against mission requirements:

- If satellite has a **critical scheduled downlink** (e.g., disaster data relay), the agent weighs the mission cost of entering safe-mode vs. the damage risk.
- Uses satellite-specific `mission_priority` and scheduled operations to adjust the Decision Agent's recommendations.
- Output: **adjusted action** that accounts for operational context.

---

## 8. Explainability Agent (Agent #5)

### 8.1 Sources of Explainability

| Source | What it reveals |
|---|---|
| TFT variable importance | Which input channels drove the forecast (e.g., "Vsw: 45%, Bz: 30%") |
| TFT temporal attention | Which past time steps mattered most (shows the learned lag) |
| Charging physics | Deterministic — fully traceable from flux to E-field |
| Decision rules | Transparent matrix (not a black box) |

### 8.2 Output Example

```
ALERT: GSAT-11 — HIGH RISK in 6 hours (82% confidence)

WHY:
- Primary driver: High-speed solar wind stream detected upstream
  (Vsw = 680 km/s at Aditya-L1, contribution: 55%)
- Secondary: Elevated Kp index (Kp=5, contribution: 25%)
- Supporting: Negative Bz turning (IMF Bz = -8 nT, contribution: 20%)

PHYSICAL MECHANISM:
- HSS-driven ULF wave radial diffusion accelerating electrons
- Expected flux enhancement: 10x current levels within 6h

RISK CHAIN:
- Predicted flux: 1.2e4 e/(cm2 s sr) at peak
- GSAT-11 shielding transmission: 58% at 2 MeV
- Power Module: charge accumulation reaching 87% of breakdown
- Time to critical: 4.2 hours from storm onset

RECOMMENDATION: Schedule safe-mode by T+4h
```

---

## 9. Multi-Agent Orchestration

### 9.1 Message Flow

```
┌──────────┐     forecast     ┌──────────┐     risk      ┌──────────┐
│ Forecast │ ──────────────── │ Charging │ ───────────── │ Decision │
│ Agent    │                  │ Agent    │               │ Agent    │
└──────────┘                  └──────────┘               └──────────┘
      │                             │                          │
      │ variable_importance         │ component_risks          │ action
      ▼                             ▼                          ▼
┌──────────┐                  ┌──────────┐               ┌──────────┐
│ Explain  │ ◄────────────── │ Mission  │ ◄──────────── │ Dashboard│
│ Agent    │   context        │ Agent    │   adjusted     │          │
└──────────┘                  └──────────┘               └──────────┘
```

### 9.2 Orchestration Loop (every 5 minutes)

```python
def kavach_cycle(data_buffer, fleet):
    """One KAVACH decision cycle."""
    
    # 1. Forecast Agent: produce multi-horizon predictions
    forecast = forecast_agent.predict(data_buffer)
    # → {45min: {q10, q50, q90}, 6h: {...}, 12h: {...}}
    
    # 2. Charging Agent: evaluate risk per twin
    fleet_risk = charging_agent.evaluate(fleet, forecast)
    # → {GSAT-11: {overall: HIGH, components: [...]}, ...}
    
    # 3. Decision Agent: recommend actions
    raw_actions = decision_agent.recommend(fleet_risk)
    
    # 4. Mission Agent: adjust for operational context
    final_actions = mission_agent.adjust(raw_actions, fleet)
    
    # 5. Explainability Agent: generate human-readable explanation
    explanation = explain_agent.explain(forecast, fleet_risk, final_actions)
    
    return KavachOutput(
        forecast=forecast,
        fleet_risk=fleet_risk,
        actions=final_actions,
        explanation=explanation,
        timestamp=now()
    )
```

---

## 10. Dashboard Design

### 10.1 Main View Layout

```
┌─────────────────────────────────────────────────────────────────┐
│  KAVACH Mission Control                          [LIVE] 12:05 UTC│
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐                      │
│  │  45 MIN  │  │  6 HOUR  │  │  12 HOUR │   THREAT LEVEL       │
│  │   LOW    │  │   HIGH   │  │ MODERATE │   GAUGES              │
│  │   (G)    │  │   (R)    │  │   (Y)    │                      │
│  └──────────┘  └──────────┘  └──────────┘                      │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  FLEET STATUS                                            │    │
│  │  ● GSAT-11  [HIGH]  Power Module at risk    Safe-mode T+4h│   │
│  │  ● GSAT-30  [MOD]   Monitoring              Nominal      │    │
│  │  ● INSAT-3DR [LOW]  Nominal                 Nominal      │    │
│  │  ● GSAT-15  [MOD]   Transponder concern     Alert ops    │    │
│  └─────────────────────────────────────────────────────────┘    │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  FLUX FORECAST + UNCERTAINTY                             │    │
│  │                                                         │    │
│  │  10^5 ┤          ╭─── q90 (upper bound)                  │    │
│  │       │        ╭─┤                                       │    │
│  │  10^4 ┤    ╭───╯ ╰── q50 (median forecast)              │    │
│  │       │  ──╯      ╰── q10 (lower bound)                 │    │
│  │  10^3 ┤──                                                │    │
│  │       ├──────┼──────┼──────┼──────┼──────               │    │
│  │       now   +45m   +3h    +6h    +12h                   │    │
│  │       ▲ ALERT THRESHOLD ─────────────────                │    │
│  └─────────────────────────────────────────────────────────┘    │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  DRIVER ATTRIBUTION                                      │    │
│  │  ████████████████░░░░░  Vsw (55%)                        │    │
│  │  ██████████░░░░░░░░░░░  Kp/AE (25%)                     │    │
│  │  ████░░░░░░░░░░░░░░░░░  IMF Bz (20%)                    │    │
│  │                                                         │    │
│  │  Source: Aditya-L1 ASPEX detecting HSS upstream          │    │
│  └─────────────────────────────────────────────────────────┘    │
│                                                                 │
│  [REPLAY STORM] [EXPORT REPORT] [HISTORY]                       │
└─────────────────────────────────────────────────────────────────┘
```

### 10.2 Demo Mode: Storm Replay

For the hackathon demo, we replay a **real historical storm** (e.g., March 2024 or May 2024 event):
- Show the flux rising.
- Show KAVACH's alarm triggering **ahead** of the spike.
- Show the plain LSTM/persistence baseline **missing it**.
- Show the Digital Twin raising component-specific alerts.
- The "before/after" moment that wins the room.

---

## 11. Evaluation Framework

### 11.1 Forecast Metrics

| Metric | What it measures | Target |
|---|---|---|
| RMSE (log10 flux) | Average prediction accuracy | < 0.5 (literature benchmark) |
| Prediction Efficiency (PE) | Skill vs persistence | > 0.7 at 45min, > 0.5 at 12h |
| Quantile calibration | Do 80% bands contain truth 80% of time? | Within 5% of nominal |
| POD (Probability of Detection) | Did we catch storms? | > 90% |
| FAR (False Alarm Rate) | Did we cry wolf? | < 30% |
| Lead time | How early did we warn? | Avg > 45 min for storms |

### 11.2 System-Level Metrics

| Metric | Description |
|---|---|
| End-to-end latency | Time from data ingestion to action recommendation |
| Decision correctness | Would the recommended action have prevented damage? (backtest) |
| Explainability validity | Do attributed drivers match known physics of the event? |

---

## 12. Stretch Goals (Roadmap)

| Priority | Feature | Status |
|---|---|---|
| S1 | Soft physics-informed loss (Fokker-Planck regularizer) | Architect, build if time |
| S2 | RL decision agent (DQN/PPO on simulated env) | Architect, demo if converges |
| S3 | Full Aditya-L1 ASPEX integration (FITS parsing + feature engineering) | Depends on data access speed |
| S4 | Real-time streaming mode (websocket to GOES JSON API) | Post-hackathon |
| S5 | SDO/AIA solar imagery (coronal hole detection for 24h+ forecast) | Post-hackathon |

---

## 13. Security & Deployment Considerations

- **Air-gappable:** KAVACH runs entirely offline once data is ingested — suitable for secure ISRO operations centers.
- **Lightweight:** TFT inference is milliseconds on CPU — no GPU required for operational deployment.
- **Modular:** Each agent is a standalone service — can be independently updated/replaced.
- **Auditable:** Every decision is logged with full attribution chain (forecast → risk → action → why).

---

## 14. References

- [NOAA SWPC GOES Electron Flux](https://www.swpc.noaa.gov/products/goes-electron-flux)
- [NASA OMNI Data](https://omniweb.gsfc.nasa.gov/html/ow_data.html)
- [ISRO Aditya-L1 PRADAN Portal](https://pradan.issdc.gov.in/al1)
- [Temporal Fusion Transformers (Lim et al., 2021)](https://arxiv.org/abs/1912.09363)
- [PINN for Radiation Belt (Camporeale et al., 2022)](https://ui.adsabs.harvard.edu/abs/2022JGRA..12730377C)
- [SWSC LSTM+Transformer GEO forecast (2024)](https://www.swsc-journal.org/articles/swsc/full_html/2024/01/swsc230072/swsc230072.html)
- [NASA Internal Charging Tool](https://ntrs.nasa.gov/archive/nasa/casi.ntrs.nasa.gov/20140003208.pdf)
- [ESA GEO-SHAFT](https://swe.ssa.esa.int/TECEES/sda/geoshaft/index.html)
