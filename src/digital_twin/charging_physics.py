"""
Deep-Dielectric Charging Physics Engine.

Models the accumulation of charge inside satellite dielectric materials
from incident high-energy electron flux. Computes internal electric field
and determines risk of electrostatic discharge.

Physics:
    dQ/dt = J_in(flux, shield) - J_leak(conductivity, Q, T)
    E_internal = Q / (epsilon_0 * epsilon_r)
    Risk = E_internal / E_breakdown

References:
- NASA Internal Charging Tool (2014)
- ESA GEO-SHAFT model
- Spacecraft Charging Handbook (NASA-HDBK-4002A)
"""

import numpy as np
from typing import Dict, List, Tuple

from src.utils.constants import (
    EPSILON_0,
    ELECTRON_CHARGE,
    DEFAULT_TRANSMISSION_2MEV,
    RISK_LOW,
    RISK_MODERATE,
    RISK_HIGH,
    RISK_SEVERE,
    RISK_THRESHOLD_MODERATE,
    RISK_THRESHOLD_HIGH,
    RISK_THRESHOLD_SEVERE,
)


class ChargingPhysics:
    """
    Deep-dielectric charging physics engine.
    
    Computes charge accumulation and discharge risk for satellite components
    given a forecasted electron flux time series.
    """
    
    def __init__(self):
        pass
    
    def compute_incident_current(
        self,
        flux: np.ndarray,
        transmission: float = DEFAULT_TRANSMISSION_2MEV,
    ) -> np.ndarray:
        """
        Compute incident current density at the dielectric surface.
        
        Args:
            flux: electron flux in electrons/(cm^2 s sr)
            transmission: fraction that penetrates shielding
        
        Returns:
            Current density J_in in A/m^2
        
        Note: flux is differential directional; multiply by ~2*pi*sr for omnidirectional
              and convert cm^2 to m^2.
        """
        # Convert: flux [e/(cm2 s sr)] -> current [A/m2]
        # J = flux * charge * solid_angle * area_conversion
        # Approximate: omnidirectional factor ~2*pi, cm2->m2 = 1e4
        J_in = flux * transmission * ELECTRON_CHARGE * 2 * np.pi * 1e4
        return J_in
    
    def compute_leakage_current(
        self,
        charge_density: float,
        conductivity: float,
        epsilon_r: float,
    ) -> float:
        """
        Compute leakage current density (charge draining away).
        
        J_leak = sigma * E_internal = sigma * Q / (eps_0 * eps_r)
        """
        E_field = charge_density / (EPSILON_0 * epsilon_r)
        J_leak = conductivity * E_field
        return J_leak
    
    def integrate_charging(
        self,
        flux_timeseries: np.ndarray,
        dt_seconds: float,
        transmission: float,
        conductivity: float,
        epsilon_r: float,
        initial_charge: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Integrate charge buildup over a forecast window.
        
        Uses simple Euler integration:
            Q(t+dt) = Q(t) + (J_in - J_leak) * dt
        
        Args:
            flux_timeseries: predicted flux at each timestep
            dt_seconds: time between steps (e.g., 300 for 5-min)
            transmission: shielding transmission factor
            conductivity: material dark conductivity (S/m)
            epsilon_r: relative permittivity
            initial_charge: starting charge density (C/m^3)
        
        Returns:
            charge_history: charge density at each step
            efield_history: internal E-field at each step
        """
        n_steps = len(flux_timeseries)
        charge = np.zeros(n_steps)
        efield = np.zeros(n_steps)
        
        charge[0] = initial_charge
        
        # Incident current
        J_in = self.compute_incident_current(flux_timeseries, transmission)
        
        for i in range(1, n_steps):
            # Leakage
            J_leak = self.compute_leakage_current(charge[i-1], conductivity, epsilon_r)
            
            # Net charging rate
            dQ_dt = J_in[i] - J_leak
            
            # Euler step
            charge[i] = max(0, charge[i-1] + dQ_dt * dt_seconds)
            
            # E-field
            efield[i] = charge[i] / (EPSILON_0 * epsilon_r)
        
        return charge, efield
    
    def compute_risk_index(
        self,
        efield_max: float,
        breakdown_threshold: float,
    ) -> Tuple[str, float]:
        """
        Map E-field to risk level.
        
        Returns:
            (risk_level, risk_ratio)
        """
        if breakdown_threshold == 0:
            return RISK_LOW, 0.0
        
        risk_ratio = efield_max / breakdown_threshold
        
        if risk_ratio >= RISK_THRESHOLD_SEVERE:
            return RISK_SEVERE, risk_ratio
        elif risk_ratio >= RISK_THRESHOLD_HIGH:
            return RISK_HIGH, risk_ratio
        elif risk_ratio >= RISK_THRESHOLD_MODERATE:
            return RISK_MODERATE, risk_ratio
        else:
            return RISK_LOW, risk_ratio
    
    def time_to_critical(
        self,
        efield_history: np.ndarray,
        breakdown_threshold: float,
        dt_seconds: float,
    ) -> float:
        """
        Estimate time until E-field reaches breakdown (hours).
        Returns -1 if never reached within the forecast window.
        """
        for i, e in enumerate(efield_history):
            if e >= breakdown_threshold:
                return (i * dt_seconds) / 3600.0  # Convert to hours
        return -1.0  # Not reached
    
    def evaluate_component(
        self,
        flux_timeseries: np.ndarray,
        dt_seconds: float,
        transmission: float,
        conductivity: float,
        epsilon_r: float,
        breakdown_threshold: float,
        initial_charge: float = 0.0,
    ) -> Dict:
        """
        Full evaluation of one component under a flux forecast.
        
        Returns comprehensive risk assessment dictionary.
        """
        # Integrate charging
        charge_hist, efield_hist = self.integrate_charging(
            flux_timeseries, dt_seconds, transmission,
            conductivity, epsilon_r, initial_charge
        )
        
        # Peak values
        efield_max = np.max(efield_hist)
        charge_max = np.max(charge_hist)
        
        # Risk level
        risk_level, risk_ratio = self.compute_risk_index(efield_max, breakdown_threshold)
        
        # Time to critical
        ttc = self.time_to_critical(efield_hist, breakdown_threshold, dt_seconds)
        
        return {
            "risk_level": risk_level,
            "risk_ratio": risk_ratio,
            "efield_max_V_per_m": efield_max,
            "breakdown_threshold_V_per_m": breakdown_threshold,
            "charge_max_C_per_m3": charge_max,
            "time_to_critical_hours": ttc,
            "efield_history": efield_hist,
            "charge_history": charge_hist,
        }
