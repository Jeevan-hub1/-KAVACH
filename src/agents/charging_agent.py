"""
Charging Risk Agent (Agent #2) — Evaluates per-satellite risk.

Takes forecast flux, runs charging physics on each Digital Twin,
and produces component-level risk assessments.
"""

import numpy as np
from typing import Dict

from src.digital_twin.fleet import FleetManager
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ChargingRiskAgent:
    """
    Agent 2: Runs deep-dielectric charging physics on Digital Twins.
    
    Converts a flux forecast into per-satellite, per-component risk levels.
    """
    
    def __init__(self, fleet_config_path: str = None):
        self.fleet = FleetManager(config_path=fleet_config_path)
    
    def run(self, forecast: Dict) -> Dict:
        """
        Evaluate fleet risk given a forecast.
        
        Args:
            forecast: output from ForecastAgent, containing:
                - "flux_timeseries": predicted flux array
                - horizon predictions with uncertainty
        
        Returns:
            Dict mapping satellite_id -> risk assessment
        """
        # Get flux timeseries from forecast
        flux_ts = forecast.get("flux_timeseries", np.array([100.0]))
        
        # Use upper bound (q90) for conservative risk assessment
        # If 6h/12h upper bound is very high, use that as worst-case
        worst_case_log = max(
            forecast.get("6h", {}).get("upper", 2.0),
            forecast.get("12h", {}).get("upper", 2.0),
        )
        worst_case_flux = 10 ** worst_case_log
        
        # If the worst-case is much higher than the timeseries max,
        # extend the timeseries to include the storm peak
        if worst_case_flux > np.max(flux_ts) * 2:
            # Create a ramp-up to storm peak
            peak_idx = len(flux_ts) * 2 // 3  # peak at 2/3 through window
            extended = np.interp(
                np.linspace(0, 1, len(flux_ts)),
                [0, 0.6, 0.7, 1.0],
                [flux_ts[0], flux_ts[0] * 2, worst_case_flux, worst_case_flux * 0.8]
            )
            flux_ts = extended
        
        # Run physics on fleet (5-minute timesteps = 300 seconds)
        dt_seconds = 3600.0  # hourly if flux_ts is hourly (12 steps for 12h)
        if len(flux_ts) > 20:
            dt_seconds = 300.0  # 5-min if finer resolution
        
        fleet_risk = self.fleet.evaluate_fleet(flux_ts, dt_seconds=dt_seconds)
        
        return fleet_risk
    
    def get_fleet_summary(self, fleet_risk: Dict) -> list:
        """Get human-readable fleet summary."""
        return self.fleet.get_fleet_summary(fleet_risk)
