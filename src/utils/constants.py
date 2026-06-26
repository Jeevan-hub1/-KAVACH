"""
Physical constants and operational thresholds for KAVACH.
"""

# =============================================================================
# PHYSICAL CONSTANTS
# =============================================================================

# Vacuum permittivity (F/m)
EPSILON_0 = 8.854e-12

# Electron charge (C)
ELECTRON_CHARGE = 1.602e-19

# Speed of light (m/s)
C_LIGHT = 3.0e8

# =============================================================================
# RADIATION BELT THRESHOLDS
# =============================================================================

# GOES >=2 MeV electron flux thresholds (electrons / cm^2 s sr)
FLUX_QUIET = 100            # Quiet-time background
FLUX_ELEVATED = 1000        # Elevated (watch)
FLUX_STORM = 10000          # Storm level (warning)
FLUX_EXTREME = 100000       # Extreme event (alert)

# NOAA alert threshold for >2 MeV
NOAA_ALERT_THRESHOLD = 1000  # electrons / cm^2 s sr

# =============================================================================
# DEEP-DIELECTRIC CHARGING THRESHOLDS
# =============================================================================

# Critical accumulated fluence (electrons/cm^2) for internal discharge
# Rule of thumb from literature: 10^10 to 10^11
CRITICAL_FLUENCE_LOW = 1e10
CRITICAL_FLUENCE_HIGH = 1e11

# Typical dielectric breakdown thresholds (V/m)
BREAKDOWN_FR4 = 2.0e7           # FR4 circuit board
BREAKDOWN_KAPTON = 3.0e7        # Kapton (polyimide film)
BREAKDOWN_TEFLON = 1.5e7        # Teflon (PTFE)
BREAKDOWN_POLYIMIDE = 2.2e7     # Generic polyimide

# Material conductivities (S/m) - dark conductivity
CONDUCTIVITY_FR4 = 1e-12
CONDUCTIVITY_KAPTON = 1e-14
CONDUCTIVITY_TEFLON = 1e-16
CONDUCTIVITY_POLYIMIDE = 1e-13

# Relative permittivity
EPSILON_R_FR4 = 4.5
EPSILON_R_KAPTON = 3.5
EPSILON_R_TEFLON = 2.1
EPSILON_R_POLYIMIDE = 3.4

# =============================================================================
# SHIELDING PARAMETERS
# =============================================================================

# Aluminum shielding: approximate transmission fraction for electrons
# at given energy through given thickness (from NIST ESTAR tables)
# Format: {energy_MeV: {thickness_mm: transmission_fraction}}
AL_TRANSMISSION = {
    0.8: {1.0: 0.30, 2.0: 0.08, 2.5: 0.05, 3.0: 0.02},
    1.0: {1.0: 0.50, 2.0: 0.20, 2.5: 0.12, 3.0: 0.07},
    2.0: {1.0: 0.80, 2.0: 0.62, 2.5: 0.58, 3.0: 0.50},
    4.0: {1.0: 0.92, 2.0: 0.85, 2.5: 0.80, 3.0: 0.76},
}

# Default transmission for >=2 MeV through 2.5mm Al
DEFAULT_TRANSMISSION_2MEV = 0.58

# =============================================================================
# FORECAST HORIZONS
# =============================================================================

HORIZON_SHORT_MIN = 45        # 45 minutes
HORIZON_MEDIUM_HOURS = 6      # 6 hours
HORIZON_LONG_HOURS = 12       # 12 hours

# In 5-minute steps
HORIZON_SHORT_STEPS = 9       # 45 min / 5 min
HORIZON_MEDIUM_STEPS = 72     # 6 h / 5 min
HORIZON_LONG_STEPS = 144      # 12 h / 5 min

# =============================================================================
# RISK LEVELS
# =============================================================================

RISK_LOW = "LOW"
RISK_MODERATE = "MODERATE"
RISK_HIGH = "HIGH"
RISK_SEVERE = "SEVERE"

# Risk ratio thresholds (fraction of breakdown threshold)
RISK_THRESHOLD_MODERATE = 0.3
RISK_THRESHOLD_HIGH = 0.5
RISK_THRESHOLD_SEVERE = 0.8

# =============================================================================
# DATA SOURCE URLS
# =============================================================================

GOES_JSON_BASE = "https://services.swpc.noaa.gov/json/goes/primary/"
GOES_ELECTRONS_1DAY = GOES_JSON_BASE + "integral-electrons-1-day.json"
GOES_ELECTRONS_7DAY = GOES_JSON_BASE + "integral-electrons-7-day.json"
GOES_ELECTRONS_3DAY = GOES_JSON_BASE + "integral-electrons-3-day.json"

OMNI_BASE = "https://omniweb.gsfc.nasa.gov/"
OMNI_FTP = "https://spdf.gsfc.nasa.gov/pub/data/omni/"

PRADAN_BASE = "https://pradan.issdc.gov.in/al1"

# =============================================================================
# MODEL PARAMETERS (defaults)
# =============================================================================

DEFAULT_LOOKBACK_HOURS = 72       # Past 72 hours as input
DEFAULT_BATCH_SIZE = 64
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_MAX_EPOCHS = 50
DEFAULT_QUANTILES = [0.1, 0.5, 0.9]
EXTREME_EVENT_WEIGHT = 5.0        # Weight multiplier for storm events
