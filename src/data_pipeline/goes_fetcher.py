"""
GOES Electron Flux Data Fetcher.

Fetches >=2 MeV integral electron flux from NOAA SWPC (realtime JSON API)
and historical archives (NCEI).

Data format (JSON API):
    {"time_tag": "2026-06-26T00:05:00Z", "satellite": 19, "flux": 68.47, "energy": ">=2 MeV"}
"""

import json
import requests
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional

from src.utils.constants import (
    GOES_ELECTRONS_1DAY,
    GOES_ELECTRONS_3DAY, 
    GOES_ELECTRONS_7DAY,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


class GOESFetcher:
    """Fetches GOES electron flux data from NOAA SWPC."""
    
    def __init__(self, data_dir: str = "data/raw/goes"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def fetch_realtime(self, window: str = "7day") -> pd.DataFrame:
        """
        Fetch realtime GOES electron flux from SWPC JSON API.
        
        Args:
            window: "1day", "3day", or "7day"
        
        Returns:
            DataFrame with columns: [timestamp, flux_2mev, satellite]
        """
        url_map = {
            "1day": GOES_ELECTRONS_1DAY,
            "3day": GOES_ELECTRONS_3DAY,
            "7day": GOES_ELECTRONS_7DAY,
        }
        
        url = url_map.get(window, GOES_ELECTRONS_7DAY)
        logger.info(f"Fetching GOES electron flux ({window}) from SWPC...")
        
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            data = response.json()
        except requests.RequestException as e:
            logger.error(f"Failed to fetch GOES data: {e}")
            return pd.DataFrame()
        
        df = pd.DataFrame(data)
        
        # Filter to >=2 MeV only
        df = df[df["energy"] == ">=2 MeV"].copy()
        
        # Parse timestamps
        df["timestamp"] = pd.to_datetime(df["time_tag"], utc=True)
        df = df.rename(columns={"flux": "flux_2mev"})
        df = df[["timestamp", "flux_2mev", "satellite"]].sort_values("timestamp")
        df = df.reset_index(drop=True)
        
        logger.info(f"Fetched {len(df)} records ({df['timestamp'].min()} to {df['timestamp'].max()})")
        return df
    
    def load_historical_csv(self, filepath: str) -> pd.DataFrame:
        """
        Load historical GOES electron flux from a pre-downloaded CSV/text file.
        
        Expected columns: timestamp (or time_tag), flux_2mev (or e2_flux_ic)
        Adjust parsing based on actual file format from NCEI.
        """
        filepath = Path(filepath)
        if not filepath.exists():
            logger.error(f"File not found: {filepath}")
            return pd.DataFrame()
        
        logger.info(f"Loading historical GOES data from {filepath}")
        
        # Try common formats
        try:
            df = pd.read_csv(filepath, parse_dates=["timestamp"])
        except (ValueError, KeyError):
            # Try alternate column names
            df = pd.read_csv(filepath)
            # Attempt to find timestamp and flux columns
            time_cols = [c for c in df.columns if "time" in c.lower() or "date" in c.lower()]
            flux_cols = [c for c in df.columns if "e2" in c.lower() or "2mev" in c.lower() or "flux" in c.lower()]
            
            if time_cols:
                df["timestamp"] = pd.to_datetime(df[time_cols[0]], utc=True)
            if flux_cols:
                df["flux_2mev"] = df[flux_cols[0]]
        
        # Remove invalid values
        df = df[df["flux_2mev"] > 0].copy()
        df = df.sort_values("timestamp").reset_index(drop=True)
        
        logger.info(f"Loaded {len(df)} historical records")
        return df
    
    def fetch_from_omni_goes(self, start_year: int = 2010, end_year: int = 2025) -> pd.DataFrame:
        """
        Fetch historical GOES electron flux from OMNI/SPDF archives.
        Uses the LASP space-weather portal or direct NCEI download.
        
        Note: For hackathon, pre-download this data. This method provides
        the URL and instructions.
        """
        logger.info(
            f"Historical GOES data ({start_year}-{end_year}) should be pre-downloaded.\n"
            f"Sources:\n"
            f"  1. NCEI: https://www.ncei.noaa.gov/products/space-weather\n"
            f"  2. LASP: https://lasp.colorado.edu/space-weather-portal/\n"
            f"  3. CLASS: https://www.aev.class.noaa.gov/release/data_available/goes/\n"
            f"\nPlace downloaded files in: {self.data_dir}/"
        )
        return pd.DataFrame()
    
    def save(self, df: pd.DataFrame, filename: str = "goes_electrons.parquet"):
        """Save processed data to parquet."""
        filepath = self.data_dir / filename
        df.to_parquet(filepath, index=False)
        logger.info(f"Saved to {filepath}")
    
    def load(self, filename: str = "goes_electrons.parquet") -> pd.DataFrame:
        """Load previously saved data."""
        filepath = self.data_dir / filename
        if filepath.exists():
            return pd.read_parquet(filepath)
        logger.warning(f"No saved data found at {filepath}")
        return pd.DataFrame()


# =============================================================================
# CLI Entry Point
# =============================================================================

if __name__ == "__main__":
    fetcher = GOESFetcher()
    
    # Fetch realtime data
    df = fetcher.fetch_realtime("7day")
    if not df.empty:
        fetcher.save(df, "goes_realtime_7day.parquet")
        print(f"\nSample data:")
        print(df.head(10))
        print(f"\nFlux statistics:")
        print(df["flux_2mev"].describe())
