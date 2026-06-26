"""
KAVACH Multi-Agent Orchestrator.

Coordinates the 5 agents in sequence every decision cycle:
  1. Forecast Agent → flux predictions + uncertainty
  2. Charging Agent → per-satellite risk via Digital Twins
  3. Decision Agent → recommended protective actions
  4. Mission Agent → adjusts actions for operational context
  5. Explainability Agent → human-readable explanation

Runs every 5 minutes (matching GOES data cadence).
"""

import numpy as np
from datetime import datetime, timezone
from typing import Dict, Optional
from dataclasses import dataclass, field

from src.agents.forecast_agent import ForecastAgent
from src.agents.charging_agent import ChargingRiskAgent
from src.agents.decision_agent import DecisionAgent
from src.agents.mission_agent import MissionPlanningAgent
from src.agents.explain_agent import ExplainabilityAgent
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class KavachOutput:
    """Complete output from one KAVACH decision cycle."""
    timestamp: str
    forecast: Dict
    fleet_risk: Dict
    actions: Dict
    explanation: str
    alerts: list = field(default_factory=list)
    
    def has_critical_alert(self) -> bool:
        """Check if any satellite is at SEVERE/HIGH risk."""
        for sat_risk in self.fleet_risk.values():
            if sat_risk.get("overall_risk") in ["SEVERE", "HIGH"]:
                return True
        return False


class KavachOrchestrator:
    """
    Main orchestrator — coordinates all 5 KAVACH agents.
    """
    
    def __init__(
        self,
        forecast_agent: ForecastAgent,
        charging_agent: ChargingRiskAgent,
        decision_agent: DecisionAgent,
        mission_agent: MissionPlanningAgent,
        explain_agent: ExplainabilityAgent,
    ):
        self.forecast_agent = forecast_agent
        self.charging_agent = charging_agent
        self.decision_agent = decision_agent
        self.mission_agent = mission_agent
        self.explain_agent = explain_agent
        
        self.history: list = []  # Track past outputs
    
    @classmethod
    def create_default(cls, model_path: Optional[str] = None) -> "KavachOrchestrator":
        """Create orchestrator with default agent configurations."""
        return cls(
            forecast_agent=ForecastAgent(model_path=model_path),
            charging_agent=ChargingRiskAgent(),
            decision_agent=DecisionAgent(),
            mission_agent=MissionPlanningAgent(),
            explain_agent=ExplainabilityAgent(),
        )
    
    def run_cycle(self, data_buffer: Dict) -> KavachOutput:
        """
        Run one complete KAVACH decision cycle.
        
        Args:
            data_buffer: dict with recent data:
                - "flux_history": recent flux values (numpy array)
                - "features": feature DataFrame for model input
                - "current_flux": latest flux reading
                - "solar_wind": latest solar wind params (dict)
        
        Returns:
            KavachOutput with complete assessment
        """
        timestamp = datetime.now(timezone.utc).isoformat()
        logger.info(f"=== KAVACH Cycle: {timestamp} ===")
        
        # --- Agent 1: Forecast ---
        logger.info("Agent 1 (Forecast): Generating predictions...")
        forecast = self.forecast_agent.run(data_buffer)
        logger.info(
            f"  45min: {forecast['45min']['median']:.2f} "
            f"[{forecast['45min']['lower']:.2f} - {forecast['45min']['upper']:.2f}]"
        )
        
        # --- Agent 2: Charging Risk ---
        logger.info("Agent 2 (Charging): Evaluating fleet risk...")
        fleet_risk = self.charging_agent.run(forecast)
        for sat_id, risk in fleet_risk.items():
            logger.info(f"  {sat_id}: {risk['overall_risk']} ({risk['risk_ratio']:.0%})")
        
        # --- Agent 3: Decision ---
        logger.info("Agent 3 (Decision): Recommending actions...")
        raw_actions = self.decision_agent.run(fleet_risk, forecast)
        
        # --- Agent 4: Mission Planning ---
        logger.info("Agent 4 (Mission): Adjusting for priorities...")
        final_actions = self.mission_agent.run(raw_actions, fleet_risk)
        
        # --- Agent 5: Explainability ---
        logger.info("Agent 5 (Explain): Generating explanation...")
        explanation = self.explain_agent.run(
            forecast=forecast,
            fleet_risk=fleet_risk,
            actions=final_actions,
            solar_wind=data_buffer.get("solar_wind", {}),
            variable_importance=forecast.get("variable_importance", {}),
        )
        
        # Build output
        output = KavachOutput(
            timestamp=timestamp,
            forecast=forecast,
            fleet_risk=fleet_risk,
            actions=final_actions,
            explanation=explanation,
        )
        
        # Track alerts
        if output.has_critical_alert():
            output.alerts.append({
                "level": "CRITICAL",
                "message": "One or more satellites at HIGH/SEVERE risk",
                "timestamp": timestamp,
            })
        
        self.history.append(output)
        logger.info(f"=== Cycle complete. Critical: {output.has_critical_alert()} ===\n")
        
        return output
    
    def get_latest(self) -> Optional[KavachOutput]:
        """Get the most recent output."""
        return self.history[-1] if self.history else None
