# KAVACH — Data Download & Preprocessing Guide

---

## Overview

KAVACH requires three data sources. Download them **before** the hackathon starts.

| Source | Role | Size (approx) | Time to download |
|--------|------|---------------|-----------------|
| GOES Electron Flux | Target (what we predict) | ~500 MB for 15 years | 30-60 min |
| NASA OMNI | Drivers (solar wind + indices) | ~200 MB for 15 years | 20-30 min |
| Aditya-L1 ASPEX | Sovereign hero layer | ~50-200 MB | 30-60 min |

**Total estimated storage:** ~1 GB raw, ~300 MB processed.

---

## 1. GOES >=2 MeV Electron Flux (THE TARGET)

### What it is
Integral electron flux at geostationary orbit, measured by NOAA's GOES satellites.
This is what KAVACH forecasts.

### Source A: Realtime JSON API (for demo / recent data)

**URL:** `https://services.swpc.noaa.gov/json/goes/primary/`

**Available endpoints:**
```
integral-electrons-1-day.json    (last 24 hours, 5-min cadence)
integral-electrons-3-day.json    (last 3 days)
integral-electrons-7-day.json    (last 7 days)
```

**Download command:**
```bash
mkdir -p data/raw/goes

# Recent data (7 days)
curl -o data/raw/goes/realtime_7day.json \
  "https://services.swpc.noaa.gov/json/goes/primary/integral-electrons-7-day.json"
```

**Format (JSON array):**
```json
[
  {
    "time_tag": "2026-06-26T00:05:00Z",
    "satellite": 19,
    "flux": 68.47,
    "energy": ">=2 MeV"
  }
]
```

**Fields:**
- `time_tag`: UTC timestamp (ISO 8601)
- `satellite`: GOES satellite number (16, 17, 18, or 19)
- `flux`: electron flux in electrons/(cm^2 s sr)
- `energy`: energy threshold (">=2 MeV" or ">=0.8 MeV")

### Source B: Historical Archive (for training — 2010-2025)

**Option 1: LASP Space Weather Portal (easiest)**
```
URL: https://lasp.colorado.edu/space-weather-portal/latis/dap/
Dataset: noaa_goes_eps_electron_flux_template
Fields: time, electron_flux_e2 (>2 MeV)
Format: CSV or ASCII
```

**Option 2: NCEI (comprehensive)**
```
URL: https://www.ncei.noaa.gov/products/space-weather
Navigate to: GOES Space Environment Monitor → Level 2
Select: EPS (Energetic Particle Sensor) or SEISS (for GOES-R series)
Format: netCDF
```

**Option 3: NOAA SWPC Warehouse (FTP archive)**
```
URL: ftp://ftp.swpc.noaa.gov/pub/warehouse/
Path: YYYY/GOES/ (organized by year)
Format: Text/CSV
```

**Download script (bulk):**
```bash
# Download from SWPC warehouse (requires FTP client)
# Or use the Python fetcher:
cd KAVACH
python -m src.data_pipeline.goes_fetcher
```

**Satellite timeline (which GOES to use):**
```
2010-2017: GOES-13, GOES-15 (older EPS instrument)
2017-2022: GOES-16 (SEISS/MPS-HI instrument)
2022-2024: GOES-16 + GOES-18
2024-now:  GOES-19 (current primary)
```

**Important:** The flux values between old (GOES-8 to 15) and new (GOES-16+) instruments
may need cross-calibration. For hackathon purposes, using 2017+ (GOES-16 era) is safest.

---

## 2. NASA OMNI Solar Wind Data (THE DRIVERS)

### What it is
Multi-spacecraft merged solar wind and geomagnetic index dataset.
Provides the physical drivers that predict radiation belt behavior.

### Download Method 1: OMNIWeb Interactive (quick, selective)

**URL:** https://omniweb.gsfc.nasa.gov/form/dx1.html

**Steps:**
1. Go to the URL above
2. Set Start/End date (e.g., 2010-01-01 to 2025-12-31)
3. Select "Hourly averages"
4. Check these parameters:
   - [x] Field magnitude (|B|)
   - [x] Bz, GSM (most important!)
   - [x] By, GSM
   - [x] Flow speed (Vsw)
   - [x] Proton density (Np)
   - [x] Flow pressure (Pdyn)
   - [x] Kp index
   - [x] Dst index
   - [x] AE index
   - [x] AL index
5. Select output: "Create File" → ASCII listing
6. Save the output file as `data/raw/omni/omni_2010_2025.dat`

### Download Method 2: Bulk FTP/HTTP (full history, all parameters)

**URL:** https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/

**Files:** `omni2_YYYY.dat` (one per year, ~2.5 MB each)

**Download script:**
```bash
mkdir -p data/raw/omni
cd data/raw/omni

# Download years 2010-2025
for year in $(seq 2010 2025); do
  wget -q "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_${year}.dat"
  echo "Downloaded omni2_${year}.dat"
done
```

**Format:** Fixed-width ASCII, 56 columns per row (space-separated).

**Key columns (from our code):**
```
Column  1: Year
Column  2: Day of year (1-366)
Column  3: Hour (0-23)
Column 25: Plasma speed (Vsw) [km/s]           — fill: 9999
Column 24: Proton density (Np) [N/cm^3]        — fill: 999.9
Column 29: Flow pressure (Pdyn) [nPa]          — fill: 99.99
Column 17: Bz GSM [nT]                         — fill: 999.9
Column 16: By GSM [nT]                         — fill: 999.9
Column 10: |B| [nT]                            — fill: 999.9
Column 39: Kp*10                               — fill: 99
Column 41: Dst [nT]                            — fill: 99999
Column 42: AE [nT]                             — fill: 9999
```

**Fill values:** Replace 999.9, 9999, 99999 etc. with NaN during preprocessing.

### Download Method 3: High-Resolution (1-min or 5-min)

**URL:** https://omniweb.gsfc.nasa.gov/form/omni_min.html

Use this if you want finer than hourly resolution (for 45-min forecasting).
Same parameters, but at 1-min or 5-min cadence. Much larger files (~50 MB/year).

### Download Method 4: CDAWeb API (programmatic)

```python
# Using cdasws Python package
from cdasws import CdasWs

cdas = CdasWs()
data = cdas.get_data(
    'OMNI_HRO_1MIN',  # 1-minute OMNI
    ['BZ_GSM', 'flow_speed', 'proton_density', 'Pressure', 'AE_INDEX', 'SYM_H'],
    '2020-01-01T00:00:00Z',
    '2025-01-01T00:00:00Z'
)
```

---

## 3. Aditya-L1 ASPEX/STEPS Data (THE SOVEREIGN HERO)

### What it is
In-situ energetic particle and solar wind measurements at Sun-Earth L1 point,
from India's own Aditya-L1 mission (launched Sep 2023, operational at L1 since Jan 2024).

### Download from PRADAN Portal

**URL:** https://pradan.issdc.gov.in/al1
**Mirror:** https://pradan1.issdc.gov.in/al1

**Steps:**
1. Go to the portal (registration may be required)
2. Navigate to: Browse Data → ASPEX
3. Select sub-instrument:
   - **STEPS** (SupraThermal and Energetic Particle Spectrometer): 0.12-2 MeV ions
   - **SWIS** (Solar Wind Ion Spectrometer): solar wind bulk parameters
4. Select date range: 2024-01-06 (L1 arrival) to present
5. Download FITS files

**Format:** FITS (Flexible Image Transport System)
- Standard astronomical data format
- Read with Python: `astropy.io.fits`

**Reading FITS files:**
```python
from astropy.io import fits

# Open and inspect
with fits.open("path/to/aspex_file.fits") as hdul:
    # Print structure
    hdul.info()
    
    # Science data is usually in HDU 1
    data = hdul[1].data
    columns = hdul[1].columns.names
    print(columns)
    
    # Convert to pandas
    import pandas as pd
    df = pd.DataFrame({col: data[col] for col in columns})
```

**Key data products:**
- Ion flux at multiple energy channels (0.12-2 MeV)
- Multi-directional measurements (multiple look directions)
- Time resolution: varies (seconds to minutes)

**Priority dates to download (major storm events):**
- May 10-12, 2024 (G5 extreme storm — MUST HAVE)
- March 23-25, 2024 (severe belt enhancement)
- October 2024 (multiple CME events)
- December 2023 (HSS-driven event)

### Fallback: Synthetic Proxy

If PRADAN access is slow or registration takes too long:
```python
from src.data_pipeline.aditya_fetcher import AdityaFetcher

fetcher = AdityaFetcher()
# Creates proxy from OMNI L1 data (same physics, different satellite)
proxy_df = fetcher.create_synthetic_proxy(omni_df)
```

This proxy uses ACE/Wind L1 measurements (already in OMNI) to simulate
what Aditya-L1 would see. The model architecture is identical —
you just swap the data source label for the hackathon demo.

---

## 4. Preprocessing Pipeline

Once all data is downloaded, run the preprocessing:

```bash
cd KAVACH

# Step 1: Process GOES data
python -m src.data_pipeline.goes_fetcher

# Step 2: Process OMNI data  
python -m src.data_pipeline.omni_fetcher

# Step 3: Process Aditya-L1 (or create proxy)
python -m src.data_pipeline.aditya_fetcher

# Step 4: Merge + preprocess → train/val/test
python -c "
from src.data_pipeline.goes_fetcher import GOESFetcher
from src.data_pipeline.omni_fetcher import OMNIFetcher
from src.data_pipeline.aditya_fetcher import AdityaFetcher
from src.data_pipeline.preprocessor import KavachPreprocessor

# Load
goes = GOESFetcher().load()
omni = OMNIFetcher().load()
aditya = AdityaFetcher().load()  # or None

# Preprocess
preprocessor = KavachPreprocessor()
train, val, test = preprocessor.run_pipeline(goes, omni, aditya)

print(f'Train: {len(train)} rows')
print(f'Val: {len(val)} rows')
print(f'Test: {len(test)} rows')
"
```

### Output files:
```
data/processed/
├── train.parquet     (2010-2022)
├── val.parquet       (2023)
└── test.parquet      (2024+)
```

---

## 5. Data Validation Checklist

After downloading, verify:

- [ ] GOES flux: `flux_2mev` column has values > 0 (typical range: 10-100000)
- [ ] GOES flux: timestamps are monotonically increasing, 5-min or hourly gaps
- [ ] OMNI: `plasma_speed` (Vsw) typical range: 250-900 km/s
- [ ] OMNI: `Bz_GSM` typical range: -30 to +30 nT
- [ ] OMNI: Kp range: 0-90 (note: stored as Kp*10 in raw files)
- [ ] OMNI: fill values (999.9 etc.) are replaced with NaN
- [ ] Data gap rate: < 20% missing values for any key parameter
- [ ] Time coverage: continuous coverage 2017-2025 minimum
- [ ] Storm events: verify May 2024 storm is in the dataset (flux should spike to ~10^5)

**Quick validation script:**
```python
import pandas as pd

# Load processed data
train = pd.read_parquet("data/processed/train.parquet")

print("=== Data Validation ===")
print(f"Rows: {len(train)}")
print(f"Date range: {train['timestamp'].min()} to {train['timestamp'].max()}")
print(f"Missing %: {train.isna().mean().sort_values(ascending=False).head(10)}")
print(f"\nFlux stats:")
print(train['flux_2mev'].describe())
print(f"\nStorm events (flux > 10000): {(train['flux_2mev'] > 10000).sum()}")
```

---

## 6. Quick-Start (Minimum Viable Data)

If you're short on time, here's the absolute minimum to get started:

```bash
# Just the realtime GOES data (7 days) — enough to demo the dashboard
curl -o data/raw/goes/realtime.json \
  "https://services.swpc.noaa.gov/json/goes/primary/integral-electrons-7-day.json"

# OMNI recent data via OMNIWeb (download 2020-2025 interactively)
# Go to: https://omniweb.gsfc.nasa.gov/form/dx1.html
# This gives you enough for a basic model + demo

# Skip Aditya-L1 initially — use the proxy
```

This gets you a working demo in < 1 hour. Add full historical data later for
better model training.

---

## 7. File Organization Summary

```
data/
├── raw/
│   ├── goes/
│   │   ├── realtime_7day.json          # From SWPC API
│   │   ├── goes16_electrons_2017.nc    # Historical netCDF (from NCEI)
│   │   ├── goes16_electrons_2018.nc
│   │   └── ...
│   ├── omni/
│   │   ├── omni2_2010.dat             # Yearly files from SPDF
│   │   ├── omni2_2011.dat
│   │   └── ...
│   └── aditya/
│       ├── aspex_steps_20240510.fits   # From PRADAN
│       └── ...
├── processed/
│   ├── train.parquet
│   ├── val.parquet
│   └── test.parquet
└── models/
    ├── xgb_baseline.pkl
    └── tft_kavach.ckpt
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| SWPC JSON returns empty | Check if NOAA servers are up: https://www.swpc.noaa.gov/ |
| OMNI file has wrong columns | Check the format doc: https://omniweb.gsfc.nasa.gov/html/ow_data.html |
| FITS file won't open | Install astropy: `pip install astropy` |
| PRADAN requires login | Register at https://pradan.issdc.gov.in — use .edu email |
| Too much missing data | Use interpolation (limit=6 hours) or reduce date range |
| Flux values seem wrong | Check units: should be electrons/(cm^2 s sr), not fluence |
| Can't access FTP | Use HTTP mirror or download interactively from OMNIWeb |
