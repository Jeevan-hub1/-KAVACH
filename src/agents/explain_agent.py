"""
Explainability Agent (Agent #5) — Generates human-readable explanations.

Translates model internals (TFT variable importance, attention weights)
and physics outputs into natural-language explanations that operators trust.
"""

from typing import Dict
from src.utils.logger import get_logger

logger = get_logger(__name__)



# Driver name mapping for human-readable output
DRIVER_NAMES = {
    "Vsw": "Solar wind speed",
    "Bz_GSM": "IMF Bz (southward component)",
    "log_flux": "Current electron flux level",
    "Kp": "Kp geomagnetic index",
    "AE": "Auroral Electrojet index",
    "Pdyn": "Solar wind dynamic pressure",
    "aspex_flux": "Aditya-L1 upstream particle flux",
    "Np": "Solar wind proton density",
    "Dst": "Dst storm index",
}

MECHANISM_TEMPLATES = {
    "HSS": (
        "High-speed solar wind stream (HSS) driving ULF wave "
        "radial diffusion, accelerating radiation belt electrons."
    ),
    "CME": (
        "Coronal mass ejection (CME) impact causing magnetospheric "
        "compression and substorm injection of fresh electrons."
    ),
    "SUBSTORM": (
        "Substorm-injected electrons being energized via "
        "wave-particle interactions (chorus waves)."
    ),
    "QUIET": "No significant driver detected. Background conditions.",
}



class ExplainabilityAgent:
    """
    Agent 5: Generates natural-language explanations.
    
    Uses:
    - TFT variable importance (which inputs drove the forecast)
    - Solar wind parameters (to identify physical mechanism)
    - Charging physics chain (flux → charge → E-field → risk)
    """
    
    def run(
        self,
        forecast: Dict,
        fleet_risk: Dict,
        actions: Dict,
        solar_wind: Dict = None,
        variable_importance: Dict = None,
    ) -> str:
        """
        Generate a complete human-readable explanation.
        """
        lines = []
        
        # Header
        lines.append("=" * 60)
        lines.append("KAVACH SITUATION REPORT")
        lines.append("=" * 60)
        lines.append("")
        
        # Forecast summary
        lines.append("FORECAST SUMMARY:")
        for horizon in ["45min", "6h", "12h"]:
            if horizon in forecast:
                h = forecast[horizon]
                flux_val = 10 ** h["median"]
                lines.append(
                    f"  {horizon:>5}: {flux_val:.0f} e/(cm2 s sr) "
                    f"[{10**h['lower']:.0f} - {10**h['upper']:.0f}]"
                )
        lines.append("")
        
        # Driver attribution
        if variable_importance:
            lines.append("PRIMARY DRIVERS:")
            sorted_drivers = sorted(
                variable_importance.items(),
                key=lambda x: x[1], reverse=True
            )[:4]
            for driver, importance in sorted_drivers:
                name = DRIVER_NAMES.get(driver, driver)
                pct = importance * 100
                bar = "#" * int(pct / 5)
                lines.append(f"  {name:<35} {pct:>5.1f}% {bar}")
            lines.append("")
        
        # Physical mechanism
        mechanism = self._identify_mechanism(solar_wind)
        lines.append(f"PHYSICAL MECHANISM:")
        lines.append(f"  {mechanism}")
        lines.append("")
        
        # Fleet risk
        lines.append("FLEET STATUS:")
        for sat_id, risk in fleet_risk.items():
            level = risk.get("overall_risk", "UNKNOWN")
            component = risk.get("most_vulnerable", "N/A")
            ratio = risk.get("risk_ratio", 0)
            lines.append(
                f"  {sat_id:<12} [{level:<8}] "
                f"Risk: {ratio:.0%}  Vulnerable: {component}"
            )
        lines.append("")
        
        # Recommended actions
        lines.append("RECOMMENDED ACTIONS:")
        for sat_id, action_data in actions.items():
            action = action_data.get("action", {})
            lines.append(
                f"  {sat_id:<12} → {action.get('name', 'N/A')} "
                f"({action.get('urgency', 'N/A')})"
            )
            if "mission_impact_note" in action_data:
                lines.append(f"               NOTE: {action_data['mission_impact_note']}")
        
        lines.append("")
        lines.append("=" * 60)
        
        return "\n".join(lines)
    
    def _identify_mechanism(self, solar_wind: Dict) -> str:
        """Identify the likely physical mechanism from solar wind state."""
        if not solar_wind:
            return MECHANISM_TEMPLATES["QUIET"]
        
        vsw = solar_wind.get("Vsw", 400)
        bz = solar_wind.get("Bz_GSM", 0)
        pdyn = solar_wind.get("Pdyn", 2)
        
        # High speed stream
        if vsw > 600 and bz > -10:
            return MECHANISM_TEMPLATES["HSS"]
        
        # CME (sudden pressure + strong southward Bz)
        if pdyn > 10 and bz < -10:
            return MECHANISM_TEMPLATES["CME"]
        
        # Substorm (moderate Bz, elevated AE)
        if bz < -5:
            return MECHANISM_TEMPLATES["SUBSTORM"]
        
        return MECHANISM_TEMPLATES["QUIET"]
