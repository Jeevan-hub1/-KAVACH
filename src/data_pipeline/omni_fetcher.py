"""
NASA OMNI Solar Wind Data Fetcher.

Fetches solar wind parameters and geomagnetic indices from NASA SPDF/OMNIWeb.

OMNI provides:
- Solar wind: speed (Vsw), density (Np), dynamic pressure (Pdyn), IMF B components
- Geomagnetic indices: Kp, Dst, AE, AL, AU, ap
- Coverage: 1963 to present (hourly), 1995+ (1-min/5-min HRO)

Data access:
- Interactive: https://omniweb.gsfc.nasa.gov/ow.html
- Bulk FTP/HTTP: https://spdf.gsfc.nasa.gov/pub/data/omni/
- CDAWeb: https://cdaweb.gsfc.nasa.gov/
"""

import pandas as pd
import numpy as np
from pathlib import Path
from io import StringIO
from typing import Optional, List
import requests

from src.utils.logger import get_logger

logger = get_logger(__name__)

# OMNI hourly data column definitions (standard 56-word format)
OMNI_HOURLY_COLUMNS = [
    "year", "day_of_year", "hour",
    "bartels_rotation", "id_imf_sc", "id_sw_sc",
    "n_imf_points", "n_sw_points",
    "B_scalar", "B_magnitude",
    "B_lat_GSE", "B_lon_GSE",
    "Bx_GSE", "By_GSE", "Bz_GSE",
    "By_GSM", "Bz_GSM",
    "sigma_B_scalar", "sigma_B_magnitude",
    "sigma_Bx", "sigma_By", "sigma_Bz",
    "proton_temperature", "proton_density",
    "plasma_speed", "flow_lon", "flow_lat",
    "Na_Np_ratio", "flow_pressure",
    "sigma_T", "sigma_N", "sigma_V",
    "sigma_flow_lon", "sigma_flow_lat", "sigma_Na_Np",
    "electric_field", "plasma_beta",
    "alfven_mach", "Kp", "R_sunspot",
    "Dst", "AE",
    "proton_flux_1", "proton_flux_2", "proton_flux_4",
    "proton_flux_10", "proton_flux_30", "proton_flux_60",
    "magnetopause_flag",
    "f107",  
    "PC_N_index",
    "AL", "AU",
    "magnetosonic_mach",
]


class OMNIFetcher:
    """Fetches and processes NASA OMNI solar wind data."""
    
    def __init__(self, data_dir: str = "data/raw/omni"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def load_hourly_file(self, filepath: str) -> pd.DataFrame:
        """
        Load an OMNI hourly data file (fixed-width ASCII format).
        
        Download from: https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/
        Files named: omni2_YYYY.dat (one per year)
        """
        filepath = Path(filepath)
        if not filepath.exists():
            logger.error(f"File not found: {filepath}")
            return pd.DataFrame()
        
        logger.info(f"Loading OMNI hourly data from {filepath}")
        
        # Read fixed-width format
        df = pd.read_csv(
            filepath, 
            delim_whitespace=True, 
            header=None,
            names=OMNI_HOURLY_COLUMNS[:min(55, len(OMNI_HOURLY_COLUMNS))]
        )
        
        # Create proper timestamp
        df["timestamp"] = pd.to_datetime(
            df["year"].astype(str) + " " + df["day_of_year"].astype(str) + " " + df["hour"].astype(str),
            format="%Y %j %H",
            utc=True
        )
        
        # Replace fill values with NaN
        fill_values = {
            "B_scalar": 999.9, "B_magnitude": 999.9,
            "Bx_GSE": 999.9, "By_GSE": 999.9, "Bz_GSE": 999.9,
            "By_GSM": 999.9, "Bz_GSM": 999.9,
            "proton_temperature": 9999999,
            "proton_density": 999.9,
            "plasma_speed": 9999.0,
            "flow_pressure": 99.99,
            "Kp": 99, "Dst": 99999, "AE": 9999,
            "AL": 99999, "AU": 99999,
        }
        
        for col, fill_val in fill_values.items():
            if col in df.columns:
                df[col] = df[col].replace(fill_val, np.nan)
        
        logger.info(f"Loaded {len(df)} hourly records")
        return df
    
    def load_multiple_years(self, start_year: int, end_year: int) -> pd.DataFrame:
        """Load and concatenate multiple years of OMNI data."""
        dfs = []
        for year in range(start_year, end_year + 1):
            filepath = self.data_dir / f"omni2_{year}.dat"
            if filepath.exists():
                df = self.load_hourly_file(str(filepath))
                if not df.empty:
                    dfs.append(df)
            else:
                logger.warning(f"Missing file for year {year}: {filepath}")
        
        if not dfs:
            logger.error("No OMNI data files found!")
            return pd.DataFrame()
        
        combined = pd.concat(dfs, ignore_index=True)
        combined = combined.sort_values("timestamp").reset_index(drop=True)
        logger.info(f"Combined {len(combined)} records from {start_year} to {end_year}")
        return combined
    
    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract the key features needed for KAVACH from raw OMNI data.
        
        Returns DataFrame with columns:
            timestamp, Vsw, Np, Pdyn, Bz_GSM, By_GSM, B_magnitude,
            Kp, Dst, AE, AL, AU
        """
        features = pd.DataFrame()
        features["timestamp"] = df["timestamp"]
        
        # Solar wind parameters
        features["Vsw"] = df["plasma_speed"]           # km/s
        features["Np"] = df["proton_density"]          # N/cm^3
        features["Pdyn"] = df["flow_pressure"]         # nPa
        features["Bz_GSM"] = df["Bz_GSM"]             # nT (most geoeffective component)
        features["By_GSM"] = df["By_GSM"]             # nT
        features["B_magnitude"] = df["B_magnitude"]    # nT
        
        # Geomagnetic indices
        features["Kp"] = df["Kp"] / 10.0 if "Kp" in df.columns else np.nan  # OMNI Kp is *10
        features["Dst"] = df["Dst"] if "Dst" in df.columns else np.nan
        features["AE"] = df["AE"] if "AE" in df.columns else np.nan
        features["AL"] = df["AL"] if "AL" in df.columns else np.nan
        features["AU"] = df["AU"] if "AU" in df.columns else np.nan
        
        return features
    
    def compute_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute derived features for the ML model.
        """
        df = df.copy()
        
        # Rolling statistics (for different lookback windows)
        for window_hours in [3, 6, 12, 24]:
            window = window_hours  # hourly data, so window = hours
            
            df[f"Vsw_mean_{window_hours}h"] = df["Vsw"].rolling(window, min_periods=1).mean()
            df[f"Vsw_max_{window_hours}h"] = df["Vsw"].rolling(window, min_periods=1).max()
            df[f"Bz_min_{window_hours}h"] = df["Bz_GSM"].rolling(window, min_periods=1).min()
            df[f"Pdyn_max_{window_hours}h"] = df["Pdyn"].rolling(window, min_periods=1).max()
            
            if "AE" in df.columns:
                df[f"AE_max_{window_hours}h"] = df["AE"].rolling(window, min_periods=1).max()
            if "Kp" in df.columns:
                df[f"Kp_sum_{window_hours}h"] = df["Kp"].rolling(window, min_periods=1).sum()
        
        # Rate of change
        df["Vsw_delta_1h"] = df["Vsw"].diff(1)
        df["Dst_rate"] = df["Dst"].diff(1)
        df["Bz_rate"] = df["Bz_GSM"].diff(1)
        
        # Temporal features (cyclical encoding)
        if "timestamp" in df.columns:
            hours = df["timestamp"].dt.hour
            days = df["timestamp"].dt.dayofyear
            
            df["hour_sin"] = np.sin(2 * np.pi * hours / 24)
            df["hour_cos"] = np.cos(2 * np.pi * hours / 24)
            df["doy_sin"] = np.sin(2 * np.pi * days / 365.25)
            df["doy_cos"] = np.cos(2 * np.pi * days / 365.25)
        
        return df
    
    def save(self, df: pd.DataFrame, filename: str = "omni_features.parquet"):
        """Save processed data to parquet."""
        filepath = self.data_dir / filename
        df.to_parquet(filepath, index=False)
        logger.info(f"Saved to {filepath}")
    
    def load(self, filename: str = "omni_features.parquet") -> pd.DataFrame:
        """Load previously saved data."""
        filepath = self.data_dir / filename
        if filepath.exists():
            return pd.read_parquet(filepath)
        logger.warning(f"No saved data found at {filepath}")
        return pd.DataFrame()


# =============================================================================
# Download Instructions
# =============================================================================

DOWNLOAD_INSTRUCTIONS = """
OMNI Data Download Instructions:
================================

1. INTERACTIVE (recommended for first download):
   - Go to: https://omniweb.gsfc.nasa.gov/form/dx1.html
   - Select: Start/End dates, Hourly averages
   - Select parameters: IMF B, Plasma (V, N, P), Kp, Dst, AE
   - Output: ASCII listing → save as .dat file

2. BULK DOWNLOAD (for full history):
   - URL: https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/
   - Files: omni2_YYYY.dat (one file per year)
   - Download years 2010-2025 for KAVACH training
   
   Example (wget):
   for year in $(seq 2010 2025); do
     wget https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_$year.dat
   done

3. HIGH RESOLUTION (1-min/5-min):
   - URL: https://omniweb.gsfc.nasa.gov/form/omni_min.html
   - Or CDAWeb: https://cdaweb.gsfc.nasa.gov/
   - Dataset: OMNI_HRO_1MIN or OMNI_HRO_5MIN

Place all downloaded files in: data/raw/omni/
"""


if __name__ == "__main__":
    print(DOWNLOAD_INSTRUCTIONS)
    
    fetcher = OMNIFetcher()
    
    # Try to load existing data
    df = fetcher.load_multiple_years(2010, 2025)
    if not df.empty:
        features = fetcher.extract_features(df)
        features = fetcher.compute_derived_features(features)
        fetcher.save(features)
        print(f"\nProcessed {len(features)} records")
        print(features.describe())
    else:
        print("\nNo data files found. Follow download instructions above.")
