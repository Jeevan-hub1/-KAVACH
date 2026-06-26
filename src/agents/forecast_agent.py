"""
Forecast Agent (Agent #1) — Runs TFT or baseline model inference.

Produces multi-horizon predictions with uncertainty bands.
"""

import numpy as np
from typing import Dict, Optional

from src.utils.constants import FLUX_STORM
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ForecastAgent:
    """
    Agent 1: Generates radiation flux forecasts.
    
    Wraps the TFT model (or XGBoost baseline as fallback).
    Outputs predictions at 45min, 6h, 12h horizons with
    quantile uncertainty bands.
    """
    
    def __init__(self, model_path: Optional[str] = None, use_baseline: bool = False):
        self.model = None
        self.model_path = model_path
        self.use_baseline = use_baseline
        self._load_model()
    
    def _load_model(self):
        """Load the trained model."""
        if self.use_baseline or self.model_path is None:
            logger.info("ForecastAgent: Using baseline mode (no trained model)")
            return
        
        try:
            from src.models.tft_forecast import KavachTFT
            self.model = KavachTFT()
            self.model.load(self.model_path)
            logger.info(f"ForecastAgent: Loaded TFT from {self.model_path}")
        except Exception as e:
            logger.warning(f"Failed to load TFT model: {e}. Using baseline.")
            self.use_baseline = True
    
    def run(self, data_buffer: Dict) -> Dict:
        """
        Generate forecast from current data.
        
        Args:
            data_buffer: dict with "current_flux", "flux_history", "features"
        
        Returns:
            Dict with predictions for each horizon:
            {
                "45min": {"median": float, "lower": float, "upper": float},
                "6h": {...},
                "12h": {...},
                "flux_timeseries": np.ndarray,  # for charging agent
                "variable_importance": Dict,    # for explain agent
            }
        """
        current_flux = data_buffer.get("current_flux", 100.0)
        log_flux = np.log10(max(current_flux, 1.0))
        
        if self.model is not None and not self.use_baseline:
            return self._predict_tft(data_buffer)
        else:
            return self._predict_baseline(data_buffer, log_flux)
    
    def _predict_tft(self, data_buffer: Dict) -> Dict:
        """Run TFT model inference."""
        features_df = data_buffer.get("features")
        if features_df is None:
            return self._predict_baseline(data_buffer, 2.0)
        
        predictions = self.model.predict(features_df)
        
        # Extract specific horizons (assuming hourly steps)
        # Index 0 = +1h (~45min), index 5 = +6h, index 11 = +12h
        result = {
            "45min": {
                "median": float(predictions["q50"][-1, 0]),
                "lower": float(predictions["q10"][-1, 0]),
                "upper": float(predictions["q90"][-1, 0]),
            },
            "6h": {
                "median": float(predictions["q50"][-1, min(5, predictions["q50"].shape[1]-1)]),
                "lower": float(predictions["q10"][-1, min(5, predictions["q10"].shape[1]-1)]),
                "upper": float(predictions["q90"][-1, min(5, predictions["q90"].shape[1]-1)]),
            },
            "12h": {
                "median": float(predictions["q50"][-1, -1]),
                "lower": float(predictions["q10"][-1, -1]),
                "upper": float(predictions["q90"][-1, -1]),
            },
        }
        
        # Full timeseries for charging agent (convert from log to linear)
        result["flux_timeseries"] = 10 ** predictions["q50"][-1, :]
        result["variable_importance"] = self.model.get_variable_importance()
        
        return result
    
    def _predict_baseline(self, data_buffer: Dict, log_flux: float) -> Dict:
        """
        Baseline prediction (persistence + simple heuristics).
        Used when TFT is not available.
        """
        flux_history = data_buffer.get("flux_history", np.array([100.0]))
        current_flux = data_buffer.get("current_flux", 100.0)
        solar_wind = data_buffer.get("solar_wind", {})
        
        log_current = np.log10(max(current_flux, 1.0))
        
        # Simple persistence with solar-wind-based adjustment
        vsw = solar_wind.get("Vsw", 400)
        bz = solar_wind.get("Bz_GSM", 0)
        
        # Heuristic: high Vsw and negative Bz → expect enhancement
        enhancement = 0.0
        if vsw > 500:
            enhancement += (vsw - 500) / 500 * 0.5
        if bz < -5:
            enhancement += abs(bz + 5) / 10 * 0.3
        
        # Predictions with increasing uncertainty at longer horizons
        pred_45min = log_current + enhancement * 0.2
        pred_6h = log_current + enhancement * 0.6
        pred_12h = log_current + enhancement * 1.0
        
        # Uncertainty grows with horizon
        sigma_45min = 0.2
        sigma_6h = 0.5
        sigma_12h = 0.8
        
        # Generate flux timeseries (12 hourly steps)
        steps = 12
        flux_series = np.array([
            10 ** (log_current + enhancement * (i / steps))
            for i in range(steps)
        ])
        
        return {
            "45min": {
                "median": pred_45min,
                "lower": pred_45min - 1.28 * sigma_45min,
                "upper": pred_45min + 1.28 * sigma_45min,
            },
            "6h": {
                "median": pred_6h,
                "lower": pred_6h - 1.28 * sigma_6h,
                "upper": pred_6h + 1.28 * sigma_6h,
            },
            "12h": {
                "median": pred_12h,
                "lower": pred_12h - 1.28 * sigma_12h,
                "upper": pred_12h + 1.28 * sigma_12h,
            },
            "flux_timeseries": flux_series,
            "variable_importance": {
                "Vsw": 0.35, "Bz_GSM": 0.25, "log_flux": 0.20,
                "Kp": 0.10, "AE": 0.05, "Pdyn": 0.05,
            },
        }
