# KAVACH - Autonomous Satellite Radiation Defense System

> **India's first Aditya-L1-driven, Digital-Twin-powered, Multi-Agent radiation defense system for ISRO's Geostationary satellite fleet.**

---

## Problem Statement

**Bharatiya Antariksh Hackathon 2026 — Challenge #14:**
*Forecasting Energetic Particle Radiation Environment for ISRO's Geostationary Satellites*

ISRO's geostationary satellites (GSAT, INSAT series) orbit at ~36,000 km — inside Earth's outer radiation belt. During space-weather storms, relativistic "killer electrons" (>=2 MeV) penetrate satellite shielding, accumulate inside dielectric materials, and can trigger deep-dielectric discharge — destroying electronics worth hundreds of crores.

**KAVACH** predicts these radiation storms **30-45 minutes, 6 hours, and 12 hours ahead**, translates flux forecasts into **per-satellite charging risk** via digital twins, and recommends **protective actions** through autonomous AI agents.

---

## What Makes KAVACH Unique (3 Unpublished Novelties)

1. **First Aditya-L1-driven GEO radiation forecast** — Uses India's own solar observatory at L1 (ASPEX/STEPS/SWIS) as the upstream early-warning sensor. No prior publication does this.

2. **End-to-end Forecast-to-Charging-to-Decision chain** — Flux forecasting and charging physics exist separately in literature; KAVACH integrates them into a deployable decision system via Digital Twins.

3. **Extreme-event-aware calibrated forecasting** — Addresses the documented gap where ML models miss rare storms. Uses quantile outputs + imbalance-aware loss to catch the events that actually matter.

---

## System Architecture

```
                 ADITYA-L1 (ASPEX/SWIS)  +  GOES e-flux  +  OMNI solar wind  +  Kp/Dst/AE
                              |
                              v
         +----------------------------------------------------------+
         |        MULTI-AGENT ORCHESTRATION LAYER                    |
         |                                                          |
         |  Agent 1: FORECAST AGENT                                  |
         |   - Temporal Fusion Transformer (TFT)                     |
         |   - Multi-horizon: 45 min / 6 h / 12 h                   |
         |   - Quantile uncertainty bands                            |
         |                                                          |
         |  Agent 2: CHARGING-RISK AGENT                             |
         |   - Physics engine on each Digital Twin                   |
         |   - Deep-dielectric charge accumulation model             |
         |                                                          |
         |  Agent 3: DECISION AGENT                                  |
         |   - Risk + lead time -> protective action                 |
         |   - Optimization-based (RL as stretch)                    |
         |                                                          |
         |  Agent 4: MISSION-PLANNING AGENT                          |
         |   - Balances safety vs mission priority                   |
         |                                                          |
         |  Agent 5: EXPLAINABILITY AGENT                            |
         |   - TFT variable importance + attention weights           |
         |   - Natural-language "why" generation                     |
         +---------------------------+------------------------------+
                                     |
                                     v
              DIGITAL TWIN FLEET (GSAT-11, INSAT-3DR, GSAT-30, ...)
              [shield | battery | health | orbit | charging history]
                                     |
                                     v
                    KAVACH MISSION-CONTROL DASHBOARD
              [threat gauges | alert timeline | fleet map | actions]
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| ML Framework | PyTorch + PyTorch Forecasting (TFT) |
| Data Processing | Pandas, NumPy, Astropy (FITS), xarray (netCDF) |
| Dashboard | Streamlit / Plotly Dash |
| Visualization | Plotly, Matplotlib |
| Database | SQLite (lightweight, hackathon-friendly) |
| Deployment | Docker (optional) |

---

## Data Sources

| Source | What | Format | URL |
|--------|------|--------|-----|
| NOAA SWPC | GOES >=2 MeV electron flux (target) | JSON (5-min) | `services.swpc.noaa.gov/json/goes/primary/` |
| NOAA NCEI | Historical GOES electron flux (training) | netCDF | `ncei.noaa.gov` via CLASS |
| NASA OMNI | Solar wind + indices (1963-present) | ASCII/CDF | `omniweb.gsfc.nasa.gov` |
| ISRO PRADAN | Aditya-L1 ASPEX/STEPS (sovereign hero) | FITS | `pradan.issdc.gov.in/al1` |

---

## Project Structure

```
KAVACH/
├── README.md                    # This file
├── docs/
│   ├── ARCHITECTURE.md          # Detailed system design
│   ├── BUILD_PLAN.md            # Hour-by-hour hackathon schedule
│   ├── PITCH_SCRIPT.md          # 5-minute presentation script
│   └── DATA_GUIDE.md            # Data download & preprocessing
├── src/
│   ├── data_pipeline/           # Data ingestion & preprocessing
│   │   ├── __init__.py
│   │   ├── goes_fetcher.py      # GOES electron flux (JSON API + archive)
│   │   ├── omni_fetcher.py      # OMNI solar wind data
│   │   ├── aditya_fetcher.py    # Aditya-L1 ASPEX (FITS)
│   │   ├── preprocessor.py      # Normalization, windowing, alignment
│   │   └── dataset.py           # PyTorch Dataset class
│   ├── models/
│   │   ├── __init__.py
│   │   ├── tft_forecast.py      # Temporal Fusion Transformer
│   │   ├── baseline.py          # Persistence + XGBoost baselines
│   │   └── physics_loss.py      # Radial diffusion soft constraint (stretch)
│   ├── digital_twin/
│   │   ├── __init__.py
│   │   ├── satellite.py         # Satellite twin class
│   │   ├── charging_physics.py  # Deep-dielectric charging model
│   │   └── fleet.py             # Fleet manager
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── forecast_agent.py    # Agent 1: runs TFT inference
│   │   ├── charging_agent.py    # Agent 2: runs physics on twins
│   │   ├── decision_agent.py    # Agent 3: action recommendation
│   │   ├── mission_agent.py     # Agent 4: mission priority balance
│   │   ├── explain_agent.py     # Agent 5: explainability
│   │   └── orchestrator.py      # Multi-agent coordination
│   ├── dashboard/
│   │   ├── __init__.py
│   │   ├── app.py               # Main Streamlit/Dash app
│   │   ├── components.py        # UI components (gauges, charts)
│   │   └── replay.py            # Historical storm replay demo
│   └── utils/
│       ├── __init__.py
│       ├── constants.py         # Physical constants, thresholds
│       ├── metrics.py           # Evaluation metrics (RMSE, PE, POD)
│       └── logger.py            # Logging utilities
├── configs/
│   ├── model_config.yaml        # TFT hyperparameters
│   ├── satellites.yaml          # Digital twin fleet definitions
│   └── thresholds.yaml          # Alert thresholds
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_baseline_model.ipynb
│   ├── 03_tft_training.ipynb
│   └── 04_demo_replay.ipynb
├── tests/
├── data/
│   ├── raw/                     # Downloaded data
│   ├── processed/               # Preprocessed features
│   └── models/                  # Saved model checkpoints
└── requirements.txt
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download data
python src/data_pipeline/goes_fetcher.py
python src/data_pipeline/omni_fetcher.py

# 3. Preprocess
python src/data_pipeline/preprocessor.py

# 4. Train baseline
python src/models/baseline.py

# 5. Train TFT
python src/models/tft_forecast.py --config configs/model_config.yaml

# 6. Launch dashboard
streamlit run src/dashboard/app.py
```

---

## Team

**Bharatiya Antariksh Hackathon 2026**

---

## License

MIT License - For hackathon purposes.
