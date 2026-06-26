"""
Decision Agent (Agent #3) — Recommends protective actions.

Maps (risk_level, lead_time) -> recommended action for each satellite.
"""

from typing import Dict, List

from src.utils.constants import RISK_SEVERE, RISK_HIGH, RISK_MODERATE, RISK_LOW
from src.utils.logger import get_logger

logger = get_logger(__name__)


# Action definitions
ACTIONS = {
    "IMMEDIATE_SAFE_MODE": {
        "id": "A1",
        "name": "Enter Full Safe-Mode",
        "urgency": "IMMEDIATE",
        "impact": "Suspends all payload operations",
    },
    "SCHEDULE_SAFE_MODE": {
        "id": "A2",
        "name": "Schedule Safe-Mode",
        "urgency": "WITHIN_HOURS",
        "impact": "Plan safe-mode entry before storm peak",
    },
    "REDUCE_OPS": {
        "id": "A3",
        "name": "Reduce Non-Essential Operations",
        "urgency": "SOON",
        "impact": "Lower power draw, reduce component stress",
    },
    "DELAY_TRANSMISSION": {
        "id": "A4",
        "name": "Delay Scheduled Transmissions",
        "urgency": "ADVISORY",
        "impact": "Avoid high-current operations during risk window",
    },
    "DEFER_MANEUVER": {
        "id": "A5",
        "name": "Defer Orbital Maneuver",
        "urgency": "ADVISORY",
        "impact": "Avoid thruster firing during charging period",
    },
    "INCREASE_MONITORING": {
        "id": "A6",
        "name": "Increase Monitoring Cadence",
        "urgency": "LOW",
        "impact": "More frequent telemetry checks",
    },
    "NOMINAL": {
        "id": "A7",
        "name": "Continue Nominal Operations",
        "urgency": "NONE",
        "impact": "No action needed",
    },
}


class DecisionAgent:
    """
    Agent 3: Maps risk assessments to protective actions.
    
    Decision matrix:
    - SEVERE risk + short lead time → immediate safe-mode
    - SEVERE risk + long lead time → schedule safe-mode
    - HIGH risk → reduce operations, delay transmissions
    - MODERATE → increase monitoring
    - LOW → nominal
    """
    
    def run(self, fleet_risk: Dict, forecast: Dict) -> Dict:
        """
        Generate action recommendations for each satellite.
        
        Args:
            fleet_risk: per-satellite risk from Charging Agent
            forecast: forecast data (for lead-time context)
        
        Returns:
            Dict mapping satellite_id -> recommended action
        """
        actions = {}
        
        for sat_id, risk in fleet_risk.items():
            risk_level = risk.get("overall_risk", RISK_LOW)
            ttc = risk.get("components", [{}])
            
            # Get time-to-critical from most vulnerable component
            min_ttc = float("inf")
            for comp in risk.get("components", []):
                comp_ttc = comp.get("time_to_critical_hours", -1)
                if comp_ttc > 0:
                    min_ttc = min(min_ttc, comp_ttc)
            
            # Decision logic
            action = self._decide(risk_level, min_ttc)
            
            actions[sat_id] = {
                "satellite_id": sat_id,
                "risk_level": risk_level,
                "action": action,
                "time_to_critical_hours": min_ttc if min_ttc != float("inf") else None,
                "most_vulnerable": risk.get("most_vulnerable", "Unknown"),
            }
        
        return actions
    
    def _decide(self, risk_level: str, time_to_critical: float) -> Dict:
        """Apply decision matrix."""
        
        if risk_level == RISK_SEVERE:
            if time_to_critical < 1.0:
                return ACTIONS["IMMEDIATE_SAFE_MODE"]
            elif time_to_critical < 6.0:
                return ACTIONS["SCHEDULE_SAFE_MODE"]
            else:
                return ACTIONS["REDUCE_OPS"]
        
        elif risk_level == RISK_HIGH:
            if time_to_critical < 3.0:
                return ACTIONS["REDUCE_OPS"]
            else:
                return ACTIONS["DELAY_TRANSMISSION"]
        
        elif risk_level == RISK_MODERATE:
            return ACTIONS["INCREASE_MONITORING"]
        
        else:  # LOW
            return ACTIONS["NOMINAL"]
