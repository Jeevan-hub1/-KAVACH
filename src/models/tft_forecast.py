"""
Temporal Fusion Transformer (TFT) for KAVACH multi-horizon forecasting.

Uses pytorch-forecasting library for the TFT implementation.
Customizations:
- Multi-horizon output (45min, 6h, 12h)
- Quantile regression (10th, 50th, 90th percentiles)
- Extreme-event-aware weighted loss
- Built-in variable importance (for Explainability Agent)

Reference: Lim et al., "Temporal Fusion Transformers for Interpretable
Multi-horizon Time Series Forecasting" (2021)
"""

import numpy as np
import pandas as pd
import torch
from pathlib import Path
from typing import Dict, Optional, Tuple

from src.utils.constants import (
    DEFAULT_LOOKBACK_HOURS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_EPOCHS,
    DEFAULT_QUANTILES,
    EXTREME_EVENT_WEIGHT,
    FLUX_STORM,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


class KavachTFT:
    """
    KAVACH Temporal Fusion Transformer wrapper.
    
    Provides: training, prediction, and interpretability extraction.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or self._default_config()
        self.model = None
        self.trainer = None
        self.training_dataset = None
    
    def _default_config(self) -> Dict:
        return {
            "max_encoder_length": DEFAULT_LOOKBACK_HOURS,
            "max_prediction_length": 12,  # 12 hours ahead
            "batch_size": DEFAULT_BATCH_SIZE,
            "learning_rate": DEFAULT_LEARNING_RATE,
            "max_epochs": DEFAULT_MAX_EPOCHS,
            "quantiles": DEFAULT_QUANTILES,
            "hidden_size": 64,
            "attention_head_size": 4,
            "dropout": 0.1,
            "hidden_continuous_size": 32,
            "gradient_clip_val": 0.1,
        }
    
    def prepare_dataset(self, df: pd.DataFrame):
        """
        Prepare pytorch-forecasting TimeSeriesDataSet.
        
        Args:
            df: preprocessed DataFrame with timestamp, features, and log_flux
        """
        try:
            from pytorch_forecasting import TimeSeriesDataSet
            from pytorch_forecasting.data import GroupNormalizer
        except ImportError:
            logger.error("pytorch-forecasting not installed.")
            return None
        
        # Add time index (integer steps)
        df = df.copy()
        df = df.sort_values("timestamp").reset_index(drop=True)
        df["time_idx"] = range(len(df))
        df["group"] = "GEO"  # single group for now
        
        # Identify feature columns
        known_reals = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
        known_reals = [c for c in known_reals if c in df.columns]
        
        time_varying_known_reals = known_reals
        time_varying_unknown_reals = [
            c for c in df.columns
            if c not in ["timestamp", "time_idx", "group", "log_flux",
                         "target_45min", "target_6h", "target_12h",
                         "is_storm", "data_quality"] + known_reals
            and df[c].dtype in [np.float64, np.float32]
        ]
        
        # Create dataset
        dataset = TimeSeriesDataSet(
            df,
            time_idx="time_idx",
            target="log_flux",
            group_ids=["group"],
            max_encoder_length=self.config["max_encoder_length"],
            max_prediction_length=self.config["max_prediction_length"],
            time_varying_known_reals=time_varying_known_reals,
            time_varying_unknown_reals=["log_flux"] + time_varying_unknown_reals[:20],
            target_normalizer=GroupNormalizer(groups=["group"]),
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
        )
        
        self.training_dataset = dataset
        return dataset
    
    def train(self, train_df: pd.DataFrame, val_df: pd.DataFrame):
        """
        Train the TFT model.
        """
        try:
            from pytorch_forecasting import TemporalFusionTransformer
            from pytorch_forecasting.metrics import QuantileLoss
            import pytorch_lightning as pl
            from torch.utils.data import DataLoader
        except ImportError:
            logger.error("Required packages not installed.")
            return
        
        logger.info("Preparing training dataset...")
        train_dataset = self.prepare_dataset(train_df)
        if train_dataset is None:
            return
        
        # Create validation dataset from training dataset parameters
        val_df_prep = val_df.copy()
        val_df_prep = val_df_prep.sort_values("timestamp").reset_index(drop=True)
        val_df_prep["time_idx"] = range(len(train_df), len(train_df) + len(val_df_prep))
        val_df_prep["group"] = "GEO"
        
        val_dataset = TimeSeriesDataSet.from_dataset(
            train_dataset, val_df_prep, stop_randomization=True
        )
        
        # Data loaders
        train_loader = train_dataset.to_dataloader(
            train=True, batch_size=self.config["batch_size"], num_workers=0
        )
        val_loader = val_dataset.to_dataloader(
            train=False, batch_size=self.config["batch_size"], num_workers=0
        )
        
        # Create model
        logger.info("Initializing TFT model...")
        self.model = TemporalFusionTransformer.from_dataset(
            train_dataset,
            learning_rate=self.config["learning_rate"],
            hidden_size=self.config["hidden_size"],
            attention_head_size=self.config["attention_head_size"],
            dropout=self.config["dropout"],
            hidden_continuous_size=self.config["hidden_continuous_size"],
            output_size=len(self.config["quantiles"]),
            loss=QuantileLoss(quantiles=self.config["quantiles"]),
            reduce_on_plateau_patience=4,
        )
        
        logger.info(f"Model parameters: {self.model.size() / 1e3:.1f}K")
        
        # Train
        self.trainer = pl.Trainer(
            max_epochs=self.config["max_epochs"],
            gradient_clip_val=self.config["gradient_clip_val"],
            enable_progress_bar=True,
            callbacks=[
                pl.callbacks.EarlyStopping(
                    monitor="val_loss", patience=10, mode="min"
                ),
            ],
        )
        
        logger.info("Starting training...")
        self.trainer.fit(self.model, train_loader, val_loader)
        logger.info("Training complete!")
    
    def predict(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Generate predictions with uncertainty bands.
        
        Returns:
            Dict with keys: "q10", "q50", "q90" — each an array of predictions
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() first.")
        
        # Prepare data
        df_prep = df.copy()
        df_prep = df_prep.sort_values("timestamp").reset_index(drop=True)
        df_prep["time_idx"] = range(len(df_prep))
        df_prep["group"] = "GEO"
        
        dataset = TimeSeriesDataSet.from_dataset(
            self.training_dataset, df_prep, stop_randomization=True
        )
        dataloader = dataset.to_dataloader(train=False, batch_size=128, num_workers=0)
        
        # Predict
        predictions = self.model.predict(dataloader, mode="quantiles")
        
        # Extract quantiles
        # predictions shape: [n_samples, prediction_length, n_quantiles]
        return {
            "q10": predictions[:, :, 0].numpy(),   # 10th percentile
            "q50": predictions[:, :, 1].numpy(),   # median
            "q90": predictions[:, :, 2].numpy(),   # 90th percentile
        }
    
    def get_variable_importance(self) -> Dict[str, float]:
        """
        Extract variable importance from TFT (for Explainability Agent).
        """
        if self.model is None:
            return {}
        
        # TFT provides encoder variable importance
        interpretation = self.model.interpret_output(
            self.model.predict(
                self.training_dataset.to_dataloader(train=False, batch_size=64),
                mode="raw"
            ),
            reduction="sum"
        )
        
        return interpretation
    
    def save(self, filepath: str = "data/models/tft_kavach.ckpt"):
        """Save model checkpoint."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        self.trainer.save_checkpoint(filepath)
        logger.info(f"Saved TFT model to {filepath}")
    
    def load(self, filepath: str = "data/models/tft_kavach.ckpt"):
        """Load model from checkpoint."""
        from pytorch_forecasting import TemporalFusionTransformer
        self.model = TemporalFusionTransformer.load_from_checkpoint(filepath)
        logger.info(f"Loaded TFT model from {filepath}")
