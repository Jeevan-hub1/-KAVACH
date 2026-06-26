"""
Mission Planning Agent (Agent #4) — Balances safety vs mission needs.

Adjusts Decision Agent's raw recommendations based on:
- Satellite mission priority (CRITICAL > HIGH > MEDIUM > LOW)
- Scheduled operations (upcoming maneuvers, critical downlinks)
- Fleet redundancy (if backup satellite is available)
"""

from typing import Dict
from src.utils.logger import get_logger

logger = get_logger(__name__)


class MissionPlanningAgent:
    """
    Agent 4: Adjusts actions for operational context.
    
    Rules:
    - CRITICAL satellites (e.g., meteorological): delay safe-mode unless
      absolutely necessary, warn operators first.
    - If two satellites are in the same beam, one can cover for the other.
    - Never override SEVERE+IMMEDIATE (safety always wins over mission).
    """
    
    def run(self, raw_actions: Dict, fleet_risk: Dict) -> Dict:
        """
        Adjust actions based on mission priorities.
        
        Args:
            raw_actions: from Decision Agent
            fleet_risk: from Charging Agent (includes mission_priority)
        
        Returns:
            Adjusted actions dict
        """
        adjusted = {}
        
        for sat_id, action_data in raw_actions.items():
            risk_data = fleet_risk.get(sat_id, {})
            priority = risk_data.get("mission_priority", "MEDIUM")
            
            adjusted_action = action_data.copy()
            
            # Rule 1: CRITICAL satellites get extra caution messaging
            if priority == "CRITICAL":
                adjusted_action = self._handle_critical_satellite(action_data, risk_data)
            
            # Rule 2: Never override IMMEDIATE_SAFE_MODE regardless of priority
            # (safety always wins)
            if action_data["action"]["id"] == "A1":
                adjusted_action["override_note"] = (
                    "SAFETY OVERRIDE: Immediate safe-mode required regardless "
                    "of mission priority. Risk of hardware damage exceeds "
                    "mission continuity value."
                )
            
            adjusted_action["mission_priority"] = priority
            adjusted[sat_id] = adjusted_action
        
        return adjusted
    
    def _handle_critical_satellite(self, action_data: Dict, risk_data: Dict) -> Dict:
        """
        Special handling for CRITICAL-priority satellites.
        
        For met/disaster-warning satellites, we add urgency notes but 
        don't override safety decisions — we just provide more context.
        """
        adjusted = action_data.copy()
        action_id = action_data["action"]["id"]
        
        if action_id in ["A1", "A2"]:
            # Safe-mode will interrupt critical services
            adjusted["mission_impact_note"] = (
                f"WARNING: {risk_data.get('satellite_name', 'Unknown')} provides "
                f"critical services. Safe-mode will interrupt them. "
                f"Coordinate with disaster management agencies before execution."
            )
        elif action_id in ["A3", "A4"]:
            adjusted["mission_impact_note"] = (
                f"Advisory: Reduced operations on this satellite. "
                f"Verify backup coverage is available."
            )
        
        return adjusted
