"""
Aditya-L1 ASPEX/STEPS Data Fetcher.

Fetches and processes data from ISRO's Aditya-L1 mission:
- ASPEX-STEPS: SupraThermal and Energetic Particle Spectrometer (0.12-2 MeV ions)
- ASPEX-SWIS: Solar Wind Ion Spectrometer

Data portal: https://pradan.issdc.gov.in/al1
Format: FITS (Flexible Image Transport System)

Active since: September 2023 (earth-bound phase), operational at L1 since January 2024.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List
from datetime import datetime

from src.utils.logger import get_logger

logger = get_logger(__name__)


class AdityaFetcher:
    """Fetches and processes Aditya-L1 ASPEX data from PRADAN portal."""
    
    def __init__(self, data_dir: str = "data/raw/aditya"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def load_fits_file(self, filepath: str) -> pd.DataFrame:
        """
        Load a single ASPEX FITS file.
        
        Requires astropy:
            pip install astropy
        
        FITS structure (typical for ISRO science data):
            HDU 0: Primary header (metadata)
            HDU 1: Binary table (science data)
        """
        filepath = Path(filepath)
        if not filepath.exists():
            logger.error(f"File not found: {filepath}")
            return pd.DataFrame()
        
        try:
            from astropy.io import fits
        except ImportError:
            logger.error("astropy not installed. Run: pip install astropy")
            return pd.DataFrame()
        
        logger.info(f"Loading FITS file: {filepath.name}")
        
        try:
            with fits.open(filepath) as hdul:
                # Log HDU structure for debugging
                logger.debug(f"HDUs: {[hdu.name for hdu in hdul]}")
                
                # Science data is typically in HDU 1 (binary table)
                if len(hdul) > 1:
                    data = hdul[1].data
                    columns = hdul[1].columns.names
                    
                    # Convert to DataFrame
                    df = pd.DataFrame({col: data[col] for col in columns})
                    logger.info(f"Loaded {len(df)} records, columns: {columns}")
                    return df
                else:
                    logger.warning(f"No binary table extension found in {filepath.name}")
                    return pd.DataFrame()
                    
        except Exception as e:
            logger.error(f"Error reading FITS file: {e}")
            return pd.DataFrame()
    
    def load_directory(self, subdir: str = "") -> pd.DataFrame:
        """Load all FITS files from a directory."""
        search_dir = self.data_dir / subdir if subdir else self.data_dir
        fits_files = sorted(search_dir.glob("*.fits")) + sorted(search_dir.glob("*.FITS"))
        
        if not fits_files:
            logger.warning(f"No FITS files found in {search_dir}")
            return pd.DataFrame()
        
        logger.info(f"Found {len(fits_files)} FITS files")
        
        dfs = []
        for f in fits_files:
            df = self.load_fits_file(str(f))
            if not df.empty:
                dfs.append(df)
        
        if not dfs:
            return pd.DataFrame()
        
        combined = pd.concat(dfs, ignore_index=True)
        logger.info(f"Combined {len(combined)} records from {len(dfs)} files")
        return combined
    
    def extract_steps_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract relevant features from ASPEX-STEPS data.
        
        STEPS measures suprathermal and energetic particles in multiple
        directions and energy ranges (0.12 - 2 MeV).
        
        Key features for radiation forecasting:
        - Total ion flux (proxy for upstream energetic particle environment)
        - Flux trends (rising = incoming disturbance)
        - Spectral hardness (ratio of high/low energy = acceleration indicator)
        
        Note: Exact column names depend on FITS file structure.
        Adjust based on actual PRADAN data format.
        """
        features = pd.DataFrame()
        
        # Attempt to extract based on likely column names
        # (will need adjustment based on actual FITS structure)
        
        # Look for time column
        time_candidates = [c for c in df.columns if "time" in c.lower() or "mjd" in c.lower()]
        if time_candidates:
            features["timestamp"] = pd.to_datetime(df[time_candidates[0]], utc=True)
        
        # Look for flux/count columns
        flux_candidates = [c for c in df.columns if "flux" in c.lower() or "count" in c.lower()]
        
        if flux_candidates:
            # Use first flux column as primary
            features["aspex_flux"] = df[flux_candidates[0]]
            
            # If multiple energy channels, compute spectral ratio
            if len(flux_candidates) >= 2:
                features["aspex_flux_high"] = df[flux_candidates[-1]]  # highest energy
                features["aspex_flux_low"] = df[flux_candidates[0]]    # lowest energy
                features["spectral_hardness"] = (
                    features["aspex_flux_high"] / features["aspex_flux_low"].replace(0, np.nan)
                )
        
        # Compute derived features if time-ordered
        if "aspex_flux" in features.columns and len(features) > 1:
            features["aspex_flux_trend"] = features["aspex_flux"].diff()
            features["aspex_flux_rolling_mean_1h"] = features["aspex_flux"].rolling(12, min_periods=1).mean()
        
        return features
    
    def create_synthetic_proxy(self, omni_df: pd.DataFrame) -> pd.DataFrame:
        """
        Create a synthetic Aditya-L1 proxy from OMNI L1 data.
        
        Rationale: If actual Aditya-L1 data is unavailable or too short,
        we can use ACE/Wind L1 measurements (already in OMNI) as a proxy
        to demonstrate the architecture. The model architecture is the same;
        the sovereign data slot is interchangeable.
        
        In the hackathon: Build the system with this proxy, then swap in
        real Aditya-L1 data when available.
        """
        logger.info("Creating Aditya-L1 proxy from OMNI L1 data...")
        
        proxy = pd.DataFrame()
        proxy["timestamp"] = omni_df["timestamp"]
        
        # Use OMNI solar wind speed as proxy for SWIS measurements
        proxy["aspex_flux"] = omni_df.get("Vsw", np.nan) * 0.1  # Scaled proxy
        proxy["aspex_flux_trend"] = proxy["aspex_flux"].diff()
        
        # Use OMNI proton density as proxy for STEPS measurements
        if "Np" in omni_df.columns:
            proxy["aspex_density"] = omni_df["Np"]
        
        # The model input shape is identical whether this is real Aditya or proxy
        logger.info(f"Created proxy with {len(proxy)} records")
        return proxy
    
    def save(self, df: pd.DataFrame, filename: str = "aditya_features.parquet"):
        """Save processed data to parquet."""
        filepath = self.data_dir / filename
        df.to_parquet(filepath, index=False)
        logger.info(f"Saved to {filepath}")


# =============================================================================
# Download Instructions
# =============================================================================

DOWNLOAD_INSTRUCTIONS = """
Aditya-L1 ASPEX Data Download Instructions:
============================================

1. Go to ISRO PRADAN Portal:
   https://pradan.issdc.gov.in/al1
   (or mirror: https://pradan1.issdc.gov.in/al1)

2. Select instrument: ASPEX → STEPS (or SWIS)

3. Select date range: 2024-01-01 to present
   (Aditya-L1 reached L1 halo orbit on 2024-01-06)

4. Browse/Preview available data products

5. Download FITS files

6. Place downloaded files in: data/raw/aditya/

Notes:
- Registration may be required on PRADAN
- Data is in FITS format (use astropy.io.fits to read)
- Second data release announced Feb 2025 (expanded coverage)
- If direct download is difficult, use the synthetic proxy
  (see create_synthetic_proxy method)

Key dates for storm events (prioritize these):
- May 10-11, 2024 (G5 extreme geomagnetic storm)
- March 23-24, 2024 (severe enhancement)
- October 2024 (multiple CME events)
"""


if __name__ == "__main__":
    print(DOWNLOAD_INSTRUCTIONS)
    
    fetcher = AdityaFetcher()
    
    # Try loading existing FITS files
    df = fetcher.load_directory()
    if not df.empty:
        features = fetcher.extract_steps_features(df)
        if not features.empty:
            fetcher.save(features)
            print(f"\nExtracted {len(features)} feature records")
    else:
        print("\nNo Aditya-L1 data found. Use proxy or follow download instructions.")
