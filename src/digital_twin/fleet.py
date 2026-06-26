"""
Fleet Manager — manages all satellite Digital Twins.

Loads fleet configuration, runs charging physics on each twin,
and produces a fleet-wide risk assessment.
"""

import yaml
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional

from src.digital_twin.satellite import SatelliteTwin
from src.digital_twin.charging_physics import ChargingPhysics
from src.utils.constants import RISK_SEVERE, RISK_HIGH
from src.utils.logger import get_logger

logger = get_logger(__name__)


# Default fleet configuration (ISRO GEO satellites)
DEFAULT_FLEET_CONFIG = [
    {
        "id": "GSAT-11",
        "name": "GSAT-11 (Comm)",
        "longitude": 74.0,
        "mission_priority": "HIGH",
        "battery_soc": 0.88,
        "health_score": 0.92,
        "shielding": {"material": "aluminum", "thickness_mm": 2.5, "transmission_2mev": 0.58},
        "components": [
            {"name": "Power Module", "criticality": "HIGH", "dielectric_material": "FR4",
             "thickness_mm": 0.8, "breakdown_threshold": 2.0e7, "conductivity": 1e-12, "epsilon_r": 4.5},
            {"name": "Ka-Band Transponder", "criticality": "HIGH", "dielectric_material": "teflon",
             "thickness_mm": 0.3, "breakdown_threshold": 1.5e7, "conductivity": 1e-16, "epsilon_r": 2.1},
            {"name": "Attitude Control Unit", "criticality": "MEDIUM", "dielectric_material": "polyimide",
             "thickness_mm": 0.5, "breakdown_threshold": 2.2e7, "conductivity": 1e-13, "epsilon_r": 3.4},
        ],
    },
    {
        "id": "GSAT-30",
        "name": "GSAT-30 (Comm)",
        "longitude": 83.0,
        "mission_priority": "HIGH",
        "battery_soc": 0.91,
        "health_score": 0.96,
        "shielding": {"material": "aluminum", "thickness_mm": 3.0, "transmission_2mev": 0.50},
        "components": [
            {"name": "Power Module", "criticality": "HIGH", "dielectric_material": "FR4",
             "thickness_mm": 0.8, "breakdown_threshold": 2.0e7, "conductivity": 1e-12, "epsilon_r": 4.5},
            {"name": "C-Band Transponder", "criticality": "HIGH", "dielectric_material": "kapton",
             "thickness_mm": 0.1, "breakdown_threshold": 3.0e7, "conductivity": 1e-14, "epsilon_r": 3.5},
        ],
    },
    {
        "id": "INSAT-3DR",
        "name": "INSAT-3DR (Met)",
        "longitude": 74.0,
        "mission_priority": "CRITICAL",  # Meteorological - critical for disaster warning
        "battery_soc": 0.78,
        "health_score": 0.85,
        "shielding": {"material": "aluminum", "thickness_mm": 2.0, "transmission_2mev": 0.62},
        "components": [
            {"name": "Imager CCD", "criticality": "HIGH", "dielectric_material": "polyimide",
             "thickness_mm": 0.4, "breakdown_threshold": 2.2e7, "conductivity": 1e-13, "epsilon_r": 3.4},
            {"name": "Data Handling Unit", "criticality": "HIGH", "dielectric_material": "FR4",
             "thickness_mm": 1.0, "breakdown_threshold": 2.0e7, "conductivity": 1e-12, "epsilon_r": 4.5},
            {"name": "Solar Array Drive", "criticality": "MEDIUM", "dielectric_material": "kapton",
             "thickness_mm": 0.2, "breakdown_threshold": 3.0e7, "conductivity": 1e-14, "epsilon_r": 3.5},
        ],
    },
    {
        "id": "GSAT-15",
        "name": "GSAT-15 (NavIC/Comm)",
        "longitude": 93.5,
        "mission_priority": "HIGH",
        "battery_soc": 0.82,
        "health_score": 0.88,
        "shielding": {"material": "aluminum", "thickness_mm": 2.5, "transmission_2mev": 0.58},
        "components": [
            {"name": "Navigation Payload", "criticality": "HIGH", "dielectric_material": "FR4",
             "thickness_mm": 0.6, "breakdown_threshold": 2.0e7, "conductivity": 1e-12, "epsilon_r": 4.5},
            {"name": "Power Conditioning", "criticality": "HIGH", "dielectric_material": "polyimide",
             "thickness_mm": 0.5, "breakdown_threshold": 2.2e7, "conductivity": 1e-13, "epsilon_r": 3.4},
        ],
    },
]


class FleetManager:
    """Manages the fleet of satellite Digital Twins."""
    
    def __init__(self, config_path: Optional[str] = None):
        self.physics = ChargingPhysics()
        self.satellites: Dict[str, SatelliteTwin] = {}
        
        if config_path and Path(config_path).exists():
            self.load_from_yaml(config_path)
        else:
            self.load_default_fleet()
    
    def load_default_fleet(self):
        """Load the default ISRO GEO fleet configuration."""
        for sat_config in DEFAULT_FLEET_CONFIG:
            twin = SatelliteTwin.from_dict(sat_config)
            self.satellites[twin.id] = twin
        logger.info(f"Loaded default fleet: {list(self.satellites.keys())}")
    
    def load_from_yaml(self, filepath: str):
        """Load fleet configuration from YAML file."""
        with open(filepath, "r") as f:
            config = yaml.safe_load(f)
        
        for sat_config in config.get("satellites", []):
            twin = SatelliteTwin.from_dict(sat_config)
            self.satellites[twin.id] = twin
        
        logger.info(f"Loaded fleet from {filepath}: {list(self.satellites.keys())}")
    
    def evaluate_fleet(
        self,
        flux_timeseries: np.ndarray,
        dt_seconds: float = 300,  # 5-minute steps
    ) -> Dict[str, Dict]:
        """
        Run charging physics on every satellite in the fleet.
        
        Args:
            flux_timeseries: forecasted flux array (electrons/cm^2 s sr)
            dt_seconds: time step between flux values
        
        Returns:
            Dict mapping satellite_id -> risk assessment
        """
        fleet_risk = {}
        
        for sat_id, twin in self.satellites.items():
            sat_risk = self._evaluate_satellite(twin, flux_timeseries, dt_seconds)
            fleet_risk[sat_id] = sat_risk
        
        return fleet_risk
    
    def _evaluate_satellite(
        self,
        twin: SatelliteTwin,
        flux_timeseries: np.ndarray,
        dt_seconds: float,
    ) -> Dict:
        """Evaluate a single satellite."""
        component_risks = []
        overall_risk_ratio = 0.0
        
        for component in twin.components:
            result = self.physics.evaluate_component(
                flux_timeseries=flux_timeseries,
                dt_seconds=dt_seconds,
                transmission=twin.shielding.transmission_2mev,
                conductivity=component.conductivity,
                epsilon_r=component.epsilon_r,
                breakdown_threshold=component.breakdown_threshold,
                initial_charge=component.current_charge,
            )
            
            result["component_name"] = component.name
            result["criticality"] = component.criticality
            component_risks.append(result)
            
            # Track highest risk
            overall_risk_ratio = max(overall_risk_ratio, result["risk_ratio"])
        
        # Determine overall satellite risk
        if overall_risk_ratio >= 0.8:
            overall_level = RISK_SEVERE
        elif overall_risk_ratio >= 0.5:
            overall_level = RISK_HIGH
        elif overall_risk_ratio >= 0.3:
            from src.utils.constants import RISK_MODERATE
            overall_level = RISK_MODERATE
        else:
            from src.utils.constants import RISK_LOW
            overall_level = RISK_LOW
        
        # Health degradation factor (unhealthy satellites are more vulnerable)
        health_factor = 1.0 + (1.0 - twin.health_score) * 0.5
        adjusted_ratio = min(1.0, overall_risk_ratio * health_factor)
        
        return {
            "satellite_id": twin.id,
            "satellite_name": twin.name,
            "overall_risk": overall_level,
            "risk_ratio": adjusted_ratio,
            "mission_priority": twin.mission_priority,
            "health_score": twin.health_score,
            "components": component_risks,
            "most_vulnerable": max(component_risks, key=lambda x: x["risk_ratio"])["component_name"],
        }
    
    def get_fleet_summary(self, fleet_risk: Dict) -> List[Dict]:
        """Get a concise fleet summary for the dashboard."""
        summary = []
        for sat_id, risk in fleet_risk.items():
            summary.append({
                "satellite": risk["satellite_name"],
                "risk": risk["overall_risk"],
                "risk_ratio": f"{risk['risk_ratio']:.0%}",
                "vulnerable_component": risk["most_vulnerable"],
                "priority": risk["mission_priority"],
            })
        return sorted(summary, key=lambda x: x["risk_ratio"], reverse=True)
