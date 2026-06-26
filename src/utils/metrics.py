"""
Evaluation metrics for KAVACH radiation forecasting.
"""

import numpy as np
from typing import Tuple


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Square Error."""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def prediction_efficiency(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Prediction Efficiency (PE) - standard space weather metric.
    PE = 1 - MSE(pred) / variance(true)
    PE = 1 means perfect, PE = 0 means no better than mean, PE < 0 means worse.
    """
    mse = np.mean((y_true - y_pred) ** 2)
    var = np.var(y_true)
    if var == 0:
        return 0.0
    return 1.0 - mse / var


def probability_of_detection(
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    threshold: float
) -> float:
    """
    POD = hits / (hits + misses)
    How many actual storms did we correctly predict?
    """
    actual_storms = y_true >= threshold
    predicted_storms = y_pred >= threshold
    
    hits = np.sum(actual_storms & predicted_storms)
    misses = np.sum(actual_storms & ~predicted_storms)
    
    total = hits + misses
    if total == 0:
        return 1.0  # No storms to miss
    return hits / total


def false_alarm_rate(
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    threshold: float
) -> float:
    """
    FAR = false_alarms / (hits + false_alarms)
    How many of our alarms were false?
    """
    actual_storms = y_true >= threshold
    predicted_storms = y_pred >= threshold
    
    hits = np.sum(actual_storms & predicted_storms)
    false_alarms = np.sum(~actual_storms & predicted_storms)
    
    total = hits + false_alarms
    if total == 0:
        return 0.0  # No alarms raised
    return false_alarms / total


def heidke_skill_score(
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    threshold: float
) -> float:
    """
    Heidke Skill Score (HSS) - measures improvement over random chance.
    HSS = 2*(hits*correct_negatives - misses*false_alarms) / 
          ((hits+misses)*(misses+CN) + (hits+FA)*(FA+CN))
    """
    actual_storms = y_true >= threshold
    predicted_storms = y_pred >= threshold
    
    hits = np.sum(actual_storms & predicted_storms)
    misses = np.sum(actual_storms & ~predicted_storms)
    false_alarms = np.sum(~actual_storms & predicted_storms)
    correct_neg = np.sum(~actual_storms & ~predicted_storms)
    
    numerator = 2 * (hits * correct_neg - misses * false_alarms)
    denominator = ((hits + misses) * (misses + correct_neg) + 
                   (hits + false_alarms) * (false_alarms + correct_neg))
    
    if denominator == 0:
        return 0.0
    return numerator / denominator


def quantile_calibration(
    y_true: np.ndarray, 
    q_lower: np.ndarray, 
    q_upper: np.ndarray,
    nominal_coverage: float = 0.8
) -> float:
    """
    Check if the prediction intervals are well-calibrated.
    Returns actual coverage (should be close to nominal_coverage).
    """
    within_bounds = np.sum((y_true >= q_lower) & (y_true <= q_upper))
    return within_bounds / len(y_true)


def mean_lead_time(
    timestamps: np.ndarray,
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    threshold: float
) -> float:
    """
    Average lead time (in minutes) of correct storm predictions.
    How early do we detect storms on average?
    """
    actual_storms = y_true >= threshold
    predicted_storms = y_pred >= threshold
    
    # Find storm onset times (first time flux exceeds threshold)
    storm_onsets = []
    in_storm = False
    for i, is_storm in enumerate(actual_storms):
        if is_storm and not in_storm:
            storm_onsets.append(i)
            in_storm = True
        elif not is_storm:
            in_storm = False
    
    if not storm_onsets:
        return 0.0
    
    # For each storm onset, find when we first predicted it
    lead_times = []
    for onset_idx in storm_onsets:
        # Look back: when did prediction first exceed threshold before onset?
        for look_back in range(onset_idx - 1, max(onset_idx - 200, -1), -1):
            if look_back < 0 or not predicted_storms[look_back]:
                # Found the start of prediction
                first_prediction = look_back + 1
                if first_prediction < onset_idx and predicted_storms[first_prediction]:
                    lead_time_steps = onset_idx - first_prediction
                    # Convert steps to minutes (assuming 5-min cadence)
                    lead_times.append(lead_time_steps * 5)
                break
    
    if not lead_times:
        return 0.0
    return np.mean(lead_times)


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred_median: np.ndarray,
    y_pred_q10: np.ndarray = None,
    y_pred_q90: np.ndarray = None,
    storm_threshold: float = 4.0,  # log10(10000) = 4.0
    timestamps: np.ndarray = None,
) -> dict:
    """
    Compute all KAVACH evaluation metrics.
    
    Args:
        y_true: actual log10(flux) values
        y_pred_median: predicted median (q50) log10(flux)
        y_pred_q10: predicted 10th percentile (optional)
        y_pred_q90: predicted 90th percentile (optional)
        storm_threshold: log10 flux threshold for storm detection
        timestamps: time array (optional, for lead time)
    
    Returns:
        Dictionary of all metrics
    """
    results = {
        "rmse": rmse(y_true, y_pred_median),
        "prediction_efficiency": prediction_efficiency(y_true, y_pred_median),
        "pod": probability_of_detection(y_true, y_pred_median, storm_threshold),
        "far": false_alarm_rate(y_true, y_pred_median, storm_threshold),
        "hss": heidke_skill_score(y_true, y_pred_median, storm_threshold),
    }
    
    if y_pred_q10 is not None and y_pred_q90 is not None:
        results["calibration_80pct"] = quantile_calibration(
            y_true, y_pred_q10, y_pred_q90, 0.8
        )
    
    if timestamps is not None:
        results["mean_lead_time_min"] = mean_lead_time(
            timestamps, y_true, y_pred_median, storm_threshold
        )
    
    return results
