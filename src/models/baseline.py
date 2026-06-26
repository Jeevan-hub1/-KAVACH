"""
Baseline models for KAVACH.

Provides:
1. Persistence baseline ("flux stays the same")
2. XGBoost baseline (strong tabular model)

These establish the floor that the TFT must beat.
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from typing import Dict, Tuple
from sklearn.model_selection import TimeSeriesSplit

from src.utils.metrics import compute_all_metrics
from src.utils.constants import FLUX_STORM
from src.utils.logger import get_logger

logger = get_logger(__name__)


class PersistenceBaseline:
    """
    Persistence model: "flux in the future = flux now"
    This is the absolute floor - any useful model must beat this.
    """
    
    def predict(self, current_flux: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Predict all horizons as current value.
        
        Args:
            current_flux: array of current log10(flux) values
        
        Returns:
            Dict with predictions for each horizon
        """
        return {
            "45min": current_flux.copy(),
            "6h": current_flux.copy(),
            "12h": current_flux.copy(),
        }
    
    def evaluate(self, df: pd.DataFrame) -> Dict:
        """Evaluate persistence on a test DataFrame."""
        results = {}
        for horizon in ["45min", "6h", "12h"]:
            target_col = f"target_{horizon}"
            if target_col not in df.columns:
                continue
            
            mask = ~df[target_col].isna()
            y_true = df.loc[mask, target_col].values
            y_pred = df.loc[mask, "log_flux"].values
            
            results[horizon] = compute_all_metrics(
                y_true, y_pred,
                storm_threshold=np.log10(FLUX_STORM)
            )
        
        return results


class XGBoostBaseline:
    """
    XGBoost baseline: strong tabular model using hand-crafted features.
    Trains one model per forecast horizon.
    """
    
    def __init__(self):
        self.models = {}
        self.feature_cols = None
    
    def _get_feature_columns(self, df: pd.DataFrame) -> list:
        """Identify feature columns (exclude targets and metadata)."""
        exclude = [
            "timestamp", "target_45min", "target_6h", "target_12h",
            "is_storm", "data_quality"
        ]
        return [
            c for c in df.columns 
            if c not in exclude 
            and df[c].dtype in [np.float64, np.float32, np.int64, np.int32]
        ]
    
    def train(self, train_df: pd.DataFrame, val_df: pd.DataFrame = None):
        """
        Train XGBoost models for each horizon.
        """
        try:
            import xgboost as xgb
        except ImportError:
            logger.error("xgboost not installed. Run: pip install xgboost")
            return
        
        self.feature_cols = self._get_feature_columns(train_df)
        logger.info(f"Training XGBoost with {len(self.feature_cols)} features")
        
        for horizon in ["45min", "6h", "12h"]:
            target_col = f"target_{horizon}"
            if target_col not in train_df.columns:
                continue
            
            # Remove rows with NaN targets
            mask = ~train_df[target_col].isna()
            X_train = train_df.loc[mask, self.feature_cols].values
            y_train = train_df.loc[mask, target_col].values
            
            # Compute sample weights (upweight storms)
            storm_mask = train_df.loc[mask, "is_storm"].values
            sample_weights = np.where(storm_mask, 5.0, 1.0)
            
            # Train
            model = xgb.XGBRegressor(
                n_estimators=500,
                max_depth=8,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="reg:squarederror",
                random_state=42,
                n_jobs=-1,
            )
            
            # Fit with early stopping if validation data available
            if val_df is not None:
                val_mask = ~val_df[target_col].isna()
                X_val = val_df.loc[val_mask, self.feature_cols].values
                y_val = val_df.loc[val_mask, target_col].values
                
                model.fit(
                    X_train, y_train,
                    sample_weight=sample_weights,
                    eval_set=[(X_val, y_val)],
                    verbose=False,
                )
            else:
                model.fit(X_train, y_train, sample_weight=sample_weights)
            
            self.models[horizon] = model
            logger.info(f"  {horizon}: trained on {len(X_train)} samples")
    
    def predict(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Predict all horizons."""
        if not self.models:
            raise RuntimeError("Models not trained yet. Call train() first.")
        
        X = df[self.feature_cols].values
        predictions = {}
        
        for horizon, model in self.models.items():
            predictions[horizon] = model.predict(X)
        
        return predictions
    
    def evaluate(self, test_df: pd.DataFrame) -> Dict:
        """Evaluate on test set."""
        predictions = self.predict(test_df)
        results = {}
        
        for horizon in ["45min", "6h", "12h"]:
            target_col = f"target_{horizon}"
            if target_col not in test_df.columns:
                continue
            
            mask = ~test_df[target_col].isna()
            y_true = test_df.loc[mask, target_col].values
            y_pred = predictions[horizon][mask]
            
            results[horizon] = compute_all_metrics(
                y_true, y_pred,
                storm_threshold=np.log10(FLUX_STORM)
            )
        
        return results
    
    def feature_importance(self, horizon: str = "6h", top_n: int = 15) -> pd.DataFrame:
        """Get top feature importances."""
        if horizon not in self.models:
            return pd.DataFrame()
        
        model = self.models[horizon]
        importances = model.feature_importances_
        
        fi = pd.DataFrame({
            "feature": self.feature_cols,
            "importance": importances
        }).sort_values("importance", ascending=False).head(top_n)
        
        return fi
    
    def save(self, filepath: str = "data/models/xgb_baseline.pkl"):
        """Save trained models."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump({"models": self.models, "feature_cols": self.feature_cols}, f)
        logger.info(f"Saved XGBoost models to {filepath}")
    
    def load(self, filepath: str = "data/models/xgb_baseline.pkl"):
        """Load trained models."""
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        self.models = data["models"]
        self.feature_cols = data["feature_cols"]
        logger.info(f"Loaded XGBoost models from {filepath}")
