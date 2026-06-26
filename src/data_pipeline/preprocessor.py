"""
Data Preprocessor for KAVACH.

Merges GOES + OMNI + Aditya-L1 into a unified, ML-ready dataset.
Handles: alignment, gap filling, normalization, windowing, train/test splitting.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
from sklearn.preprocessing import StandardScaler

from src.utils.constants import (
    DEFAULT_LOOKBACK_HOURS,
    FLUX_STORM,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)



class KavachPreprocessor:
    """Merges and preprocesses all data sources for KAVACH."""
    
    def __init__(self, data_dir: str = "data/processed"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.scaler = StandardScaler()
    
    def merge_sources(
        self,
        goes_df: pd.DataFrame,
        omni_df: pd.DataFrame,
        aditya_df: Optional[pd.DataFrame] = None,
        resample_freq: str = "1h",
    ) -> pd.DataFrame:
        """
        Merge all data sources on timestamp.
        
        Args:
            goes_df: GOES electron flux (timestamp, flux_2mev)
            omni_df: OMNI solar wind + indices
            aditya_df: Aditya-L1 features (optional)
            resample_freq: Target frequency ("5min" or "1h")
        """
        logger.info(f"Merging data sources at {resample_freq} cadence...")
        
        # Set timestamp as index for resampling
        goes = goes_df.set_index("timestamp").resample(resample_freq).mean()
        omni = omni_df.set_index("timestamp").resample(resample_freq).mean()
        
        # Merge on time index
        merged = goes.join(omni, how="outer")
        
        # Add Aditya-L1 if available
        if aditya_df is not None and not aditya_df.empty:
            if "timestamp" in aditya_df.columns:
                aditya = aditya_df.set_index("timestamp").resample(resample_freq).mean()
                merged = merged.join(aditya, how="left")
        
        merged = merged.reset_index()
        logger.info(f"Merged dataset: {len(merged)} rows, {merged.columns.tolist()}")
        return merged


    def add_target_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add forecast target columns (future flux at each horizon).
        """
        df = df.copy()
        
        # Log-transform flux (target)
        df["log_flux"] = np.log10(df["flux_2mev"].clip(lower=1))
        
        # Create target columns (shifted forward)
        # Assuming hourly data:
        df["target_45min"] = df["log_flux"].shift(-1)   # ~1 hour ahead
        df["target_6h"] = df["log_flux"].shift(-6)
        df["target_12h"] = df["log_flux"].shift(-12)
        
        # Storm flag (for weighted loss)
        df["is_storm"] = (df["flux_2mev"] >= FLUX_STORM).astype(int)
        
        return df
    
    def fill_gaps(self, df: pd.DataFrame, method: str = "interpolate") -> pd.DataFrame:
        """Fill data gaps."""
        df = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if method == "interpolate":
            df[numeric_cols] = df[numeric_cols].interpolate(
                method="linear", limit=6
            )
        elif method == "ffill":
            df[numeric_cols] = df[numeric_cols].ffill(limit=6)
        
        # Add data quality flag
        df["data_quality"] = (~df[numeric_cols].isna().any(axis=1)).astype(float)
        
        # Drop remaining NaN rows
        df = df.dropna(subset=["log_flux"]).reset_index(drop=True)
        
        return df


    def normalize(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Z-score normalization of input features (not targets)."""
        df = df.copy()
        
        feature_cols = [
            c for c in df.columns 
            if c not in ["timestamp", "target_45min", "target_6h", "target_12h",
                         "is_storm", "data_quality", "log_flux"]
            and df[c].dtype in [np.float64, np.float32, np.int64]
        ]
        
        if fit:
            self.scaler.fit(df[feature_cols])
        
        df[feature_cols] = self.scaler.transform(df[feature_cols])
        return df
    
    def temporal_split(
        self,
        df: pd.DataFrame,
        train_end: str = "2022-12-31",
        val_end: str = "2023-12-31",
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data temporally (no leakage).
        Train: up to train_end
        Val: train_end to val_end
        Test: after val_end
        """
        train = df[df["timestamp"] <= train_end].copy()
        val = df[(df["timestamp"] > train_end) & (df["timestamp"] <= val_end)].copy()
        test = df[df["timestamp"] > val_end].copy()
        
        logger.info(f"Split: train={len(train)}, val={len(val)}, test={len(test)}")
        return train, val, test
    
    def run_pipeline(
        self,
        goes_df: pd.DataFrame,
        omni_df: pd.DataFrame,
        aditya_df: Optional[pd.DataFrame] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Run the complete preprocessing pipeline."""
        
        # 1. Merge
        merged = self.merge_sources(goes_df, omni_df, aditya_df)
        
        # 2. Add targets
        merged = self.add_target_columns(merged)
        
        # 3. Fill gaps
        merged = self.fill_gaps(merged)
        
        # 4. Normalize (fit on train only)
        train, val, test = self.temporal_split(merged)
        
        train = self.normalize(train, fit=True)
        val = self.normalize(val, fit=False)
        test = self.normalize(test, fit=False)
        
        # 5. Save
        train.to_parquet(self.data_dir / "train.parquet", index=False)
        val.to_parquet(self.data_dir / "val.parquet", index=False)
        test.to_parquet(self.data_dir / "test.parquet", index=False)
        
        logger.info("Pipeline complete. Saved train/val/test to data/processed/")
        return train, val, test


    def normalize(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Z-score normalization of input features (not targets)."""
        df = df.copy()
        
        feature_cols = [
            c for c in df.columns 
            if c not in ["timestamp", "target_45min", "target_6h", "target_12h",
                         "is_storm", "data_quality", "log_flux"]
            and df[c].dtype in [np.float64, np.float32, np.int64]
        ]
        
        if fit:
            self.scaler.fit(df[feature_cols])
        
        df[feature_cols] = self.scaler.transform(df[feature_cols])
        return df
    
    def temporal_split(
        self,
        df: pd.DataFrame,
        train_end: str = "2022-12-31",
        val_end: str = "2023-12-31",
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data temporally (no leakage).
        """
        train = df[df["timestamp"] <= train_end].copy()
        val = df[(df["timestamp"] > train_end) & (df["timestamp"] <= val_end)].copy()
        test = df[df["timestamp"] > val_end].copy()
        
        logger.info(f"Split: train={len(train)}, val={len(val)}, test={len(test)}")
        return train, val, test
    
    def run_pipeline(
        self,
        goes_df: pd.DataFrame,
        omni_df: pd.DataFrame,
        aditya_df: Optional[pd.DataFrame] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Run the complete preprocessing pipeline."""
        merged = self.merge_sources(goes_df, omni_df, aditya_df)
        merged = self.add_target_columns(merged)
        merged = self.fill_gaps(merged)
        
        train, val, test = self.temporal_split(merged)
        train = self.normalize(train, fit=True)
        val = self.normalize(val, fit=False)
        test = self.normalize(test, fit=False)
        
        train.to_parquet(self.data_dir / "train.parquet", index=False)
        val.to_parquet(self.data_dir / "val.parquet", index=False)
        test.to_parquet(self.data_dir / "test.parquet", index=False)
        
        logger.info("Pipeline complete. Saved train/val/test to data/processed/")
        return train, val, test
