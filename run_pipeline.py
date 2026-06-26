"""
KAVACH Complete Pipeline — Run this to process data + train model.

Usage (PowerShell):
    $env:PYTHONPATH = "."
    python run_pipeline.py

This script:
1. Loads the downloaded GOES + OMNI data
2. Merges and preprocesses into ML-ready features
3. Trains XGBoost baseline models (45min, 6h, 12h)
4. Evaluates against persistence baseline
5. Saves trained models
6. Runs a demo KAVACH cycle with real data
"""

import sys
import os
import json
import numpy as np
import pandas as pd
from pathlib import Path

# Ensure imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 60)
print("  KAVACH Pipeline — Data Processing + Model Training")
print("=" * 60)
print()


# =====================================================================
# STEP 1: Load GOES Electron Flux Data
# =====================================================================
print("[1/6] Loading GOES electron flux data...")

goes_path = Path("data/raw/goes/realtime_7day.json")
if not goes_path.exists():
    print("  ERROR: GOES data not found!")
    print("  Run: Invoke-WebRequest -Uri 'https://services.swpc.noaa.gov/json/goes/primary/integral-electrons-7-day.json' -OutFile 'data\\raw\\goes\\realtime_7day.json'")
    sys.exit(1)

with open(goes_path, "r") as f:
    goes_raw = json.load(f)

goes_df = pd.DataFrame(goes_raw)
goes_df = goes_df[goes_df["energy"] == ">=2 MeV"].copy()
goes_df["timestamp"] = pd.to_datetime(goes_df["time_tag"], utc=True)
goes_df = goes_df.rename(columns={"flux": "flux_2mev"})
goes_df = goes_df[["timestamp", "flux_2mev"]].sort_values("timestamp").reset_index(drop=True)

print(f"  Loaded {len(goes_df)} GOES records")
print(f"  Date range: {goes_df['timestamp'].min()} to {goes_df['timestamp'].max()}")
print(f"  Flux range: {goes_df['flux_2mev'].min():.1f} - {goes_df['flux_2mev'].max():.1f}")
print()


# =====================================================================
# STEP 2: Load OMNI Solar Wind Data
# =====================================================================
print("[2/6] Loading OMNI solar wind data...")

omni_dir = Path("data/raw/omni")
omni_files = sorted(omni_dir.glob("omni2_*.dat"))

if not omni_files:
    print("  ERROR: No OMNI data files found!")
    print("  Run the OMNI download commands first.")
    sys.exit(1)

print(f"  Found {len(omni_files)} OMNI yearly files")

# OMNI column names (simplified — key columns only)
# Full format has 55+ columns, we read all and pick what we need
omni_dfs = []
for filepath in omni_files:
    try:
        df = pd.read_csv(filepath, delim_whitespace=True, header=None,
                         on_bad_lines='skip')
        omni_dfs.append(df)
    except Exception as e:
        print(f"  Warning: Could not read {filepath.name}: {e}")

if not omni_dfs:
    print("  ERROR: Failed to load any OMNI files!")
    sys.exit(1)

omni_raw = pd.concat(omni_dfs, ignore_index=True)
print(f"  Raw OMNI records: {len(omni_raw)}")


# Parse OMNI columns (standard 55-word format)
# Col 0=year, 1=DOY, 2=hour, 24=Vsw, 23=Np, 28=Pdyn, 16=BzGSM, 15=ByGSM
# Col 9=|B|, 38=Kp*10, 40=Dst, 41=AE
try:
    omni_df = pd.DataFrame()
    omni_df["year"] = omni_raw.iloc[:, 0].astype(int)
    omni_df["doy"] = omni_raw.iloc[:, 1].astype(int)
    omni_df["hour"] = omni_raw.iloc[:, 2].astype(int)

    # Create timestamp
    omni_df["timestamp"] = pd.to_datetime(
        omni_df["year"].astype(str) + " " +
        omni_df["doy"].astype(str) + " " +
        omni_df["hour"].astype(str),
        format="%Y %j %H", utc=True
    )

    # Solar wind parameters
    omni_df["Vsw"] = pd.to_numeric(omni_raw.iloc[:, 24], errors="coerce")
    omni_df["Np"] = pd.to_numeric(omni_raw.iloc[:, 23], errors="coerce")
    omni_df["Pdyn"] = pd.to_numeric(omni_raw.iloc[:, 28], errors="coerce")
    omni_df["Bz_GSM"] = pd.to_numeric(omni_raw.iloc[:, 16], errors="coerce")
    omni_df["By_GSM"] = pd.to_numeric(omni_raw.iloc[:, 15], errors="coerce")
    omni_df["B_magnitude"] = pd.to_numeric(omni_raw.iloc[:, 9], errors="coerce")

    # Geomagnetic indices
    if omni_raw.shape[1] > 41:
        omni_df["Kp"] = pd.to_numeric(omni_raw.iloc[:, 38], errors="coerce") / 10.0
        omni_df["Dst"] = pd.to_numeric(omni_raw.iloc[:, 40], errors="coerce")
        omni_df["AE"] = pd.to_numeric(omni_raw.iloc[:, 41], errors="coerce")

    # Replace fill values with NaN
    fill_map = {"Vsw": 9999.0, "Np": 999.9, "Pdyn": 99.99,
                "Bz_GSM": 999.9, "By_GSM": 999.9, "B_magnitude": 999.9,
                "Kp": 9.9, "Dst": 99999.0, "AE": 9999.0}
    for col, fill in fill_map.items():
        if col in omni_df.columns:
            omni_df.loc[omni_df[col] >= fill, col] = np.nan

    # Keep only needed columns
    keep_cols = ["timestamp", "Vsw", "Np", "Pdyn", "Bz_GSM", "By_GSM",
                 "B_magnitude", "Kp", "Dst", "AE"]
    omni_df = omni_df[[c for c in keep_cols if c in omni_df.columns]]
    omni_df = omni_df.sort_values("timestamp").reset_index(drop=True)

    print(f"  Processed OMNI: {len(omni_df)} hourly records")
    print(f"  Date range: {omni_df['timestamp'].min()} to {omni_df['timestamp'].max()}")
    print(f"  Vsw range: {omni_df['Vsw'].min():.0f} - {omni_df['Vsw'].max():.0f} km/s")
    print()

except Exception as e:
    print(f"  ERROR parsing OMNI data: {e}")
    print("  Continuing with GOES-only pipeline...")
    omni_df = pd.DataFrame({"timestamp": goes_df["timestamp"]})
    for col in ["Vsw", "Np", "Pdyn", "Bz_GSM", "Kp", "Dst", "AE"]:
        omni_df[col] = np.nan


# =====================================================================
# STEP 3: Merge + Feature Engineering
# =====================================================================
print("[3/6] Merging data and engineering features...")

# Resample GOES to hourly (to match OMNI)
goes_hourly = goes_df.set_index("timestamp").resample("1h").mean().reset_index()

# Merge on timestamp (nearest hour)
merged = pd.merge_asof(
    goes_hourly.sort_values("timestamp"),
    omni_df.sort_values("timestamp"),
    on="timestamp",
    direction="nearest",
    tolerance=pd.Timedelta("2h")
)

# Log-transform flux
merged["log_flux"] = np.log10(merged["flux_2mev"].clip(lower=1))

# Create target columns (future flux)
merged["target_1h"] = merged["log_flux"].shift(-1)    # ~45 min proxy
merged["target_6h"] = merged["log_flux"].shift(-6)
merged["target_12h"] = merged["log_flux"].shift(-12)

# Storm flag
merged["is_storm"] = (merged["flux_2mev"] >= 10000).astype(int)

# Derived features
for window in [3, 6, 12]:
    if "Vsw" in merged.columns:
        merged[f"Vsw_mean_{window}h"] = merged["Vsw"].rolling(window, min_periods=1).mean()
    if "Bz_GSM" in merged.columns:
        merged[f"Bz_min_{window}h"] = merged["Bz_GSM"].rolling(window, min_periods=1).min()
    if "AE" in merged.columns:
        merged[f"AE_max_{window}h"] = merged["AE"].rolling(window, min_periods=1).max()
    merged[f"flux_mean_{window}h"] = merged["log_flux"].rolling(window, min_periods=1).mean()

# Rate of change
merged["Vsw_delta"] = merged["Vsw"].diff() if "Vsw" in merged.columns else 0
merged["flux_delta"] = merged["log_flux"].diff()

# Temporal encoding
merged["hour_sin"] = np.sin(2 * np.pi * merged["timestamp"].dt.hour / 24)
merged["hour_cos"] = np.cos(2 * np.pi * merged["timestamp"].dt.hour / 24)

# Fill remaining NaN with interpolation
numeric_cols = merged.select_dtypes(include=[np.number]).columns
merged[numeric_cols] = merged[numeric_cols].interpolate(method="linear", limit=6)
merged = merged.dropna(subset=["log_flux", "target_1h"]).reset_index(drop=True)

print(f"  Merged dataset: {len(merged)} rows, {len(merged.columns)} columns")
print(f"  Features: {[c for c in merged.columns if c not in ['timestamp','target_1h','target_6h','target_12h','is_storm']]}")
print(f"  Storm events: {merged['is_storm'].sum()}")
print()

# Save processed data
Path("data/processed").mkdir(parents=True, exist_ok=True)
merged.to_parquet("data/processed/merged_features.parquet", index=False)
print("  Saved: data/processed/merged_features.parquet")
print()


# =====================================================================
# STEP 4: Train XGBoost Baselines
# =====================================================================
print("[4/6] Training XGBoost models...")

try:
    from xgboost import XGBRegressor
except ImportError:
    print("  ERROR: xgboost not installed. Run: pip install xgboost")
    sys.exit(1)

from sklearn.metrics import mean_squared_error

# Feature columns (everything except targets/metadata)
exclude_cols = ["timestamp", "target_1h", "target_6h", "target_12h",
                "is_storm", "flux_2mev"]
feature_cols = [c for c in merged.columns
                if c not in exclude_cols
                and merged[c].dtype in [np.float64, np.float32, np.int64, np.int32]]

print(f"  Using {len(feature_cols)} features: {feature_cols[:10]}...")

# Since we only have 7 days, use 70/30 split (in production: temporal split by year)
split_idx = int(len(merged) * 0.7)
train_df = merged.iloc[:split_idx]
test_df = merged.iloc[split_idx:]

print(f"  Train: {len(train_df)} rows | Test: {len(test_df)} rows")

models = {}
results = {}

for horizon, target_col in [("45min", "target_1h"), ("6h", "target_6h"), ("12h", "target_12h")]:
    # Prepare data
    train_mask = ~train_df[target_col].isna()
    test_mask = ~test_df[target_col].isna()

    X_train = train_df.loc[train_mask, feature_cols].values
    y_train = train_df.loc[train_mask, target_col].values
    X_test = test_df.loc[test_mask, feature_cols].values
    y_test = test_df.loc[test_mask, target_col].values

    if len(X_train) == 0 or len(X_test) == 0:
        print(f"  {horizon}: Not enough data for this horizon, skipping.")
        continue

    # Storm weighting
    storm_mask = train_df.loc[train_mask, "is_storm"].values
    weights = np.where(storm_mask, 5.0, 1.0)

    # Train
    model = XGBRegressor(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1, verbosity=0
    )
    model.fit(X_train, y_train, sample_weight=weights)
    models[horizon] = model

    # Evaluate
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    # Persistence baseline (predict = current flux)
    y_persist = test_df.loc[test_mask, "log_flux"].values
    rmse_persist = np.sqrt(mean_squared_error(y_test, y_persist))

    # Prediction efficiency
    pe = 1 - (rmse**2) / np.var(y_test) if np.var(y_test) > 0 else 0

    results[horizon] = {"rmse": rmse, "pe": pe, "rmse_persist": rmse_persist}
    improvement = ((rmse_persist - rmse) / rmse_persist * 100) if rmse_persist > 0 else 0

    print(f"  {horizon:>5}: RMSE={rmse:.4f} | PE={pe:.3f} | "
          f"Persistence RMSE={rmse_persist:.4f} | "
          f"Improvement: {improvement:.1f}%")

print()


# =====================================================================
# STEP 5: Save Models + Feature Importance
# =====================================================================
print("[5/6] Saving models and feature importance...")

import pickle

Path("data/models").mkdir(parents=True, exist_ok=True)

# Save XGBoost models
model_data = {"models": models, "feature_cols": feature_cols}
with open("data/models/xgb_baseline.pkl", "wb") as f:
    pickle.dump(model_data, f)
print("  Saved: data/models/xgb_baseline.pkl")

# Print top features
for horizon, model in models.items():
    importances = model.feature_importances_
    top_idx = np.argsort(importances)[::-1][:5]
    top_features = [(feature_cols[i], importances[i]) for i in top_idx]
    print(f"  {horizon} top features: {[(f, f'{v:.3f}') for f, v in top_features]}")

print()


# =====================================================================
# STEP 6: Run Full KAVACH Cycle with Real Data
# =====================================================================
print("[6/6] Running full KAVACH system with real data...")
print()

from src.agents.orchestrator import KavachOrchestrator

kavach = KavachOrchestrator.create_default()

# Use the latest real data point
latest = merged.iloc[-1]
current_flux = float(latest["flux_2mev"]) if "flux_2mev" in latest.index else 500.0

# Get recent solar wind from data
solar_wind = {
    "Vsw": float(latest.get("Vsw", 400)),
    "Bz_GSM": float(latest.get("Bz_GSM", 0)),
    "Pdyn": float(latest.get("Pdyn", 2)),
}

data_buffer = {
    "current_flux": current_flux,
    "flux_history": merged["flux_2mev"].tail(72).values,
    "solar_wind": solar_wind,
}

print(f"  Current flux: {current_flux:.0f} e/(cm2 s sr)")
print(f"  Solar wind: Vsw={solar_wind['Vsw']:.0f} km/s, "
      f"Bz={solar_wind['Bz_GSM']:.1f} nT, Pdyn={solar_wind['Pdyn']:.1f} nPa")
print()

# Run KAVACH
output = kavach.run_cycle(data_buffer)

# Print full report
print(output.explanation)

# Summary
print()
print("=" * 60)
print("  PIPELINE COMPLETE")
print("=" * 60)
print()
print("  Results saved:")
print("    - data/processed/merged_features.parquet (ML-ready data)")
print("    - data/models/xgb_baseline.pkl (trained models)")
print()
print("  Performance summary:")
for horizon, res in results.items():
    print(f"    {horizon:>5}: RMSE={res['rmse']:.4f}, PE={res['pe']:.3f}")
print()
print("  Next steps:")
print("    1. Run dashboard:  streamlit run src\\dashboard\\app.py")
print("    2. Train TFT:      python -c \"from src.models.tft_forecast import *\"")
print("    3. Try extreme scenario (storm):")
print("       python run_storm_demo.py")
print()
