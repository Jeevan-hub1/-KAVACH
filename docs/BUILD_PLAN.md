# KAVACH — Hour-by-Hour Hackathon Build Plan

---

## Philosophy

> **"Always have something that works. Never be the team with a broken demo on stage."**

This plan is structured in **4 tiers**. Each tier is independently demoable. You build them in order. If time runs out at any tier, you still have a complete, working, novel system.

---

## Assumptions

- **Hackathon duration:** 36 hours (adjust proportionally for 24h or 48h)
- **Team size:** 2-4 people
- **Pre-hackathon prep:** Data downloaded, environment set up, dependencies installed
- **Tools:** Python, PyTorch, Streamlit, Git

---

## Pre-Hackathon Prep (DO THIS BEFORE THE CLOCK STARTS)

| Task | Owner | Time | Status |
|------|-------|------|--------|
| Download GOES historical electron flux (2010-2025) from NCEI | Data | 2h | |
| Download OMNI hourly data (2010-2025) from OMNIWeb | Data | 1h | |
| Attempt Aditya-L1 ASPEX download from PRADAN (2024-present) | Data | 2h | |
| Set up Python environment + install all deps (see requirements.txt) | Dev | 30m | |
| Clone the KAVACH repo skeleton | Dev | 5m | |
| Read 2-3 key papers (SWSC 2024 LSTM+Transformer, TFT original) | All | 2h | |
| Identify 2-3 historical storm events for demo replay (dates) | All | 30m | |

**Storm events to target for demo:**
- May 10-11, 2024 (extreme G5 geomagnetic storm — strongest in 20 years)
- March 23-24, 2024 (severe radiation belt enhancement)
- December 2023 (strong HSS-driven event, Aditya-L1 was operational)

---

## TIER 0 — Foundation (Hours 0-6)
### Goal: Working baseline that produces predictions + minimal dashboard

> **Exit state:** A persistence + XGBoost model producing 45-min forecasts, displayed on a bare Streamlit page. You can demo something.

---

### Hour 0-1: Data Pipeline

| Task | Details |
|------|---------|
| Merge GOES + OMNI into unified dataframe | Align timestamps, handle gaps |
| Log-transform flux | `log10(flux)` |
| Create basic features | Vsw, Bz, Kp, Dst, flux_lag_1h, flux_lag_6h |
| Train/test split | Train: 2010-2022, Val: 2023, Test: 2024+ |
| Save as `processed/merged_features.parquet` | Fast reload |

**Owner:** Data person
**Output:** Clean parquet file, ready for modeling

---

### Hour 1-2: Persistence Baseline

| Task | Details |
|------|---------|
| Implement persistence model | "Flux in 45 min = flux now" |
| Calculate RMSE, PE on test set | Establish the floor |
| Log results | This is what we beat |

**Owner:** ML person
**Output:** Baseline scores logged

---

### Hour 2-4: XGBoost Baseline

| Task | Details |
|------|---------|
| Create sliding-window feature matrix | 24h lookback → predict t+45min, t+6h, t+12h |
| Train 3 XGBoost models (one per horizon) | Quick, no GPU needed |
| Evaluate on test set | RMSE, PE, plot predictions vs actual |
| Save models | `data/models/xgb_45min.pkl` etc. |

**Owner:** ML person
**Output:** 3 working models that beat persistence

---

### Hour 4-6: Minimal Dashboard (v0)

| Task | Details |
|------|---------|
| Set up Streamlit app skeleton | `src/dashboard/app.py` |
| Display 3 threat-level gauges (green/yellow/red) | Based on XGBoost output |
| Plot flux forecast (simple line chart) | Past 24h + forecast |
| Add "last updated" timestamp | |

**Owner:** Frontend/dashboard person
**Output:** `streamlit run src/dashboard/app.py` shows a working page

---

### Hour 6 Checkpoint: TIER 0 COMPLETE
- [ ] Data pipeline works end-to-end
- [ ] XGBoost beats persistence at all horizons
- [ ] Dashboard shows live-looking predictions
- [ ] **You can demo something if everything else fails**

---

## TIER 1 — The Win (Hours 6-18)
### Goal: TFT model + Digital Twins + Multi-Agent pipeline + full dashboard

> **Exit state:** The novel, complete system. This is your primary demo. Everything after this is polish.

---

### Hour 6-10: Temporal Fusion Transformer

| Task | Details |
|------|---------|
| Set up PyTorch Forecasting TFT | Use `pytorch_forecasting` library |
| Define TimeSeriesDataSet | Known futures (time features), observed (flux, Vsw, Bz, Kp, Dst) |
| Configure multi-horizon output | 45min, 6h, 12h steps (at 5-min or hourly resolution) |
| Configure quantile output | [0.1, 0.5, 0.9] |
| Train on GPU (if available) or CPU | ~2-4 hours depending on data size |
| Monitor training loss | Early stopping on val loss |

**Owner:** ML person (primary task for 4 hours)

**Tips:**
- Start with hourly resolution (fewer steps, faster training)
- Use a subset of data for rapid iteration (2018-2023)
- If TFT training is too slow, fall back to a simpler Transformer or keep XGBoost

**Output:** Trained TFT model with quantile predictions

---

### Hour 10-11: Extreme-Event Weighting

| Task | Details |
|------|---------|
| Add focal/weighted loss for high-flux events | Weight storms 5x |
| Retrain (or fine-tune) with weighted loss | Quick fine-tune |
| Verify: does it now catch the May 2024 storm? | Visual check |

**Owner:** ML person
**Output:** Model that doesn't smooth over storms

---

### Hour 8-12: Digital Twin Fleet (parallel with TFT training)

| Task | Details |
|------|---------|
| Create `satellites.yaml` config | 4-5 ISRO GEO satellites with realistic params |
| Implement `Satellite` class | Load from YAML, hold state |
| Implement `charging_physics.py` | Shielding attenuation + charge accumulation + risk index |
| Implement `Fleet` manager | Iterate over all twins, produce per-satellite risk |
| Unit test with mock flux data | Verify risk levels make sense |

**Owner:** Second developer (works in parallel with TFT training)

**Output:** `fleet.evaluate(flux_forecast)` → per-satellite risk dict

---

### Hour 12-14: Multi-Agent Orchestration

| Task | Details |
|------|---------|
| Implement `forecast_agent.py` | Wraps TFT inference |
| Implement `charging_agent.py` | Wraps fleet.evaluate() |
| Implement `decision_agent.py` | Decision matrix → action |
| Implement `mission_agent.py` | Priority-based adjustment |
| Implement `explain_agent.py` | TFT variable importance → text |
| Implement `orchestrator.py` | Chains all 5 agents in sequence |

**Owner:** Both developers collaborate
**Output:** `orchestrator.run(data_buffer)` → complete KavachOutput

---

### Hour 14-18: Full Dashboard (v1)

| Task | Details |
|------|---------|
| Threat-level gauges (45min/6h/12h) with color | Plotly gauge charts |
| Fleet status table | Per-satellite risk, component, action |
| Flux forecast chart with uncertainty band | Shaded q10-q90 region |
| Driver attribution bar chart | From TFT variable importance |
| Explainability text panel | Natural language from Agent 5 |
| Storm replay mode | Load historical event, animate |

**Owner:** Dashboard person (or everyone once agents are done)
**Output:** Polished, impressive Streamlit dashboard

---

### Hour 18 Checkpoint: TIER 1 COMPLETE
- [ ] TFT produces calibrated multi-horizon forecasts
- [ ] Digital Twins give per-satellite, per-component risk
- [ ] 5 agents orchestrate end-to-end
- [ ] Dashboard shows everything beautifully
- [ ] Storm replay demonstrates early warning
- [ ] **THIS IS YOUR PRIMARY DEMO — polish it**

---

## TIER 2 — The Sovereign Hero (Hours 18-26)
### Goal: Aditya-L1 integration + evaluation rigor + presentation prep

> **Exit state:** The Aditya-L1 story is demonstrated, metrics are rigorous, slides are ready.

---

### Hour 18-21: Aditya-L1 Integration

| Task | Details |
|------|---------|
| Parse ASPEX FITS files | `astropy.io.fits` |
| Extract relevant channels | Ion flux time series |
| Align with GOES/OMNI timeline | Resample to common cadence |
| Add as input feature to TFT | Retrain/fine-tune with Aditya channel |
| Demonstrate: show a recent event where Aditya sees it first | The "sovereign" demo moment |

**Owner:** Data + ML person

**Fallback if FITS parsing is hard:** Use the fact that OMNI *already includes* ACE/Wind L1 data. Frame Aditya-L1 as "architecture-ready" and show the input channel slot. Still novel architecturally.

---

### Hour 21-23: Rigorous Evaluation

| Task | Details |
|------|---------|
| Calculate all metrics on held-out test set | RMSE, PE, POD, FAR, calibration |
| Compare TFT vs baselines (table + plots) | Clear evidence of improvement |
| Backtest decision agent | "Would safe-mode have been triggered correctly?" |
| Storm event case studies | 2-3 events with before/after narrative |
| Document results in a summary table | For slides |

**Owner:** ML person
**Output:** Clean results table + comparison plots

---

### Hour 23-26: Presentation Preparation

| Task | Details |
|------|---------|
| Create slide deck (8-10 slides max) | See PITCH_SCRIPT.md |
| Record/rehearse 5-min pitch | Time it strictly |
| Prepare live demo flow | Know exactly what clicks to make |
| Prepare backup screenshots | In case live demo fails |
| Anticipate judge questions (see below) | Have answers ready |

**Owner:** Presenter + everyone reviews

---

### Hour 26 Checkpoint: TIER 2 COMPLETE
- [ ] Aditya-L1 demonstrated (at least proof-of-concept)
- [ ] Metrics table shows clear improvement over baselines
- [ ] Presentation is rehearsed and timed
- [ ] Live demo flow is practiced
- [ ] **You are presentation-ready**

---

## TIER 3 — Research Flex (Hours 26-34)
### Goal: Stretch features that add "wow" but are expendable

> **Exit state:** Additional technical depth for tough judge questions.

---

### Hour 26-29: Soft Physics-Informed Loss (stretch)

| Task | Details |
|------|---------|
| Implement radial diffusion constraint | Soft penalty in loss |
| Fine-tune TFT with physics loss | Monitor if it helps or hurts |
| If it helps: keep. If not: revert. | No risk to core system |

---

### Hour 29-32: RL Decision Agent (stretch)

| Task | Details |
|------|---------|
| Build simple satellite environment simulator | State transitions from flux scenarios |
| Train DQN/PPO agent | Small action space, should converge |
| Compare RL decisions vs rule-based | Show improvement (or explain why rules suffice) |
| If RL converges: integrate. If not: keep rules. | No risk. |

---

### Hour 32-34: Polish & Edge Cases

| Task | Details |
|------|---------|
| Handle edge cases in dashboard | Missing data, API errors |
| Add "About KAVACH" info panel to dashboard | |
| Code cleanup + comments | |
| Final rehearsal of presentation | |

---

### Hour 34 Checkpoint: TIER 3 COMPLETE (if reached)
- [ ] Physics loss demonstrates physical consistency
- [ ] RL agent shows learned decision-making (or honest "rules suffice" story)
- [ ] Code is clean and well-commented
- [ ] Ready to present

---

## FINAL HOURS (34-36): Presentation & Demo Lock

| Task | Time | Details |
|------|------|---------|
| Freeze all code | H+34 | No more changes — only bugs that break the demo |
| Full demo run-through | H+34 | Start to finish, time it |
| Fix any demo-breaking issues | H+35 | ONLY critical fixes |
| Final pitch rehearsal | H+35.5 | With timer |
| Submit / upload | H+36 | Done. |

---

## Parallel Work Allocation (for 3-person team)

```
Person A (ML Lead):
  H0-6:   Data pipeline + XGBoost baseline
  H6-18:  TFT training + extreme weighting + evaluation
  H18-26: Aditya-L1 integration + metrics
  H26-34: Physics loss + RL (stretch)

Person B (Systems/Backend):
  H0-6:   Help with data pipeline
  H6-18:  Digital Twins + Charging Physics + Agents
  H18-26: Orchestrator polish + unit tests
  H26-34: Edge cases + code cleanup

Person C (Dashboard/Presentation):
  H0-6:   Dashboard v0 (minimal)
  H6-18:  Dashboard v1 (full) + storm replay
  H18-26: Slide deck + presentation prep
  H26-34: Demo polish + rehearsal
```

---

## Critical Risk Mitigations

| Risk | Mitigation |
|------|-----------|
| TFT won't train in time | Keep XGBoost as the demo model — still shows digital twin + agents |
| Aditya-L1 FITS files are too complex | Use OMNI L1 data as proxy; show Aditya input architecture as "ready" |
| RL doesn't converge | Keep rule-based decisions (still impressive + explainable) |
| Physics loss destabilizes training | Revert to standard quantile loss (already trained without it) |
| Internet dies during hackathon | All data pre-downloaded; all code local |
| Live demo crashes on stage | Have backup screenshots + video recording of successful run |

---

## Judge Questions You MUST Prepare For

| Question | Your answer |
|----------|-------------|
| "How is this different from existing models?" | "Three unpublished novelties: Aditya-L1 driver, forecast→twin→decision chain, extreme-aware calibration. No paper combines all three." |
| "Why not just use the NOAA REFM?" | "REFM is a linear filter on solar wind speed — it gives one number for the whole orbit, no per-satellite risk, no uncertainty, no decisions. We go from forecast to action." |
| "How do you validate with only 2 years of Aditya-L1 data?" | "Core model trains on 15+ years of GOES+OMNI. Aditya-L1 is demonstrated as a sovereign enhancement on recent storms — the architecture is designed for it to improve as more data accumulates." |
| "Is the Digital Twin realistic?" | "Yes — we use published shielding attenuation data and breakdown thresholds from NIST/ESA literature. The charging physics is the same model used by NASA's internal charging tool." |
| "Can this actually be deployed?" | "Yes — TFT inference is milliseconds on CPU, the system is air-gappable, modular, and every decision is auditable. It could run in ISTRAC tomorrow." |
| "What about CME-driven events (not just HSS)?" | "Our model also captures CME-driven storms because they show up in the solar wind data (Vsw spike, Bz southward turning). The TFT doesn't care about the *source* — it learns the *signature* in the drivers." |

---

## Success Metrics (How You Know You've Won)

- [ ] Demo runs flawlessly for 5 minutes without crashing
- [ ] You visibly catch a real historical storm before it happens
- [ ] At least one judge says "this is impressive" or asks detailed follow-up questions
- [ ] You can answer every technical question without hesitation
- [ ] The Aditya-L1 / sovereign-data story lands emotionally
- [ ] You finish within your time slot (never go over)

---

## The Golden Rule

> **If you're ever choosing between "add one more feature" and "make the demo smoother," ALWAYS choose the demo.**

Features don't win hackathons. Working demos + clear stories win hackathons.
