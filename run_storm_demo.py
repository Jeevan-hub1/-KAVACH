"""
KAVACH Storm Demo — Simulates a May-2024-level extreme storm.

Usage (PowerShell):
    $env:PYTHONPATH = "."
    python run_storm_demo.py

Shows KAVACH detecting an extreme event and issuing SEVERE alerts.
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.agents.orchestrator import KavachOrchestrator

print("=" * 60)
print("  KAVACH STORM DEMO — Extreme Event Simulation")
print("  Simulating May 2024 G5 Geomagnetic Storm")
print("=" * 60)
print()

kavach = KavachOrchestrator.create_default()

# Simulate an EXTREME storm (May 2024 level)
# Vsw > 750, Bz < -20, flux rising from 1000 to 100000
print("Scenario: Extreme HSS + CME compound event")
print("  Solar wind speed: 800 km/s")
print("  IMF Bz: -25 nT (strongly southward)")
print("  Dynamic pressure: 20 nPa")
print("  Current flux: 50,000 e/(cm2 s sr)")
print("  Flux trend: rapidly rising over past 12 hours")
print()

data_buffer = {
    "current_flux": 50000.0,
    "flux_history": np.linspace(1000, 50000, 72),
    "solar_wind": {
        "Vsw": 800.0,
        "Bz_GSM": -25.0,
        "Pdyn": 20.0,
    },
}

output = kavach.run_cycle(data_buffer)
print(output.explanation)

if output.has_critical_alert():
    print()
    print("*** CRITICAL ALERTS TRIGGERED ***")
    for alert in output.alerts:
        print(f"  [{alert['level']}] {alert['message']}")
