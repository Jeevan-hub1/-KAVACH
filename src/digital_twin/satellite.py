"""
Satellite Digital Twin — virtual replica of an ISRO GEO satellite.

Each twin holds: physical properties, current state, and charging history.
The Charging Agent runs physics simulations on each twin independently.
"""

import yaml
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from datetime import datetime


@dataclass
class Component:
    """A satellite subsystem/component."""
    name: str
    criticality: str          # LOW, MEDIUM, HIGH
    dielectric_material: str  # FR4, kapton, teflon, polyimide
    thickness_mm: float       # dielectric thickness
    breakdown_threshold: float  # V/m
    conductivity: float       # S/m (dark conductivity)
    epsilon_r: float          # relative permittivity
    current_charge: float = 0.0  # current accumulated charge (C/m^3)
    
    def reset_charge(self):
        self.current_charge = 0.0


@dataclass 
class Shielding:
    """Satellite shielding configuration."""
    material: str
    thickness_mm: float
    transmission_2mev: float  # fraction of >=2 MeV electrons that penetrate


@dataclass
class SatelliteTwin:
    """
    Digital Twin of an ISRO geostationary satellite.
    """
    id: str
    name: str
    longitude: float          # orbital position (degrees East)
    altitude_km: float = 35786.0
    
    # Physical properties
    shielding: Shielding = None
    components: List[Component] = field(default_factory=list)
    
    # Current state
    battery_soc: float = 0.85
    health_score: float = 0.95   # 0-1
    ops_mode: str = "NOMINAL"    # NOMINAL, REDUCED, SAFE_MODE
    
    # Mission properties
    mission_priority: str = "HIGH"  # LOW, MEDIUM, HIGH, CRITICAL
    payload_status: str = "OPERATIONAL"
    
    # History
    cumulative_charging_events: int = 0
    last_safe_mode: Optional[str] = None
    charging_history: List[Dict] = field(default_factory=list)
    
    @classmethod
    def from_dict(cls, data: Dict) -> "SatelliteTwin":
        """Create a SatelliteTwin from a dictionary (e.g., YAML config)."""
        shielding_data = data.get("shielding", {})
        shielding = Shielding(
            material=shielding_data.get("material", "aluminum"),
            thickness_mm=shielding_data.get("thickness_mm", 2.5),
            transmission_2mev=shielding_data.get("transmission_2mev", 0.58),
        )
        
        components = []
        for comp_data in data.get("components", []):
            components.append(Component(
                name=comp_data["name"],
                criticality=comp_data.get("criticality", "MEDIUM"),
                dielectric_material=comp_data.get("dielectric_material", "FR4"),
                thickness_mm=comp_data.get("thickness_mm", 0.5),
                breakdown_threshold=comp_data.get("breakdown_threshold", 2.0e7),
                conductivity=comp_data.get("conductivity", 1e-12),
                epsilon_r=comp_data.get("epsilon_r", 4.5),
            ))
        
        return cls(
            id=data["id"],
            name=data.get("name", data["id"]),
            longitude=data.get("longitude", 74.0),
            altitude_km=data.get("altitude_km", 35786.0),
            shielding=shielding,
            components=components,
            battery_soc=data.get("battery_soc", 0.85),
            health_score=data.get("health_score", 0.95),
            mission_priority=data.get("mission_priority", "HIGH"),
        )
    
    def get_most_vulnerable_component(self) -> Optional[Component]:
        """Return the component with lowest margin to breakdown."""
        if not self.components:
            return None
        
        # Sort by how close they are to breakdown
        def vulnerability(comp):
            if comp.breakdown_threshold == 0:
                return 0
            return comp.current_charge / comp.breakdown_threshold
        
        return max(self.components, key=vulnerability)
    
    def to_status_dict(self) -> Dict:
        """Export current status as a dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "longitude": self.longitude,
            "battery_soc": self.battery_soc,
            "health_score": self.health_score,
            "ops_mode": self.ops_mode,
            "mission_priority": self.mission_priority,
            "n_components": len(self.components),
            "cumulative_events": self.cumulative_charging_events,
        }
