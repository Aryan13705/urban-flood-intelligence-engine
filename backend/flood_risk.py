"""
flood_risk.py
Urban Flood Intelligence Engine
--------------------------------
Calculates flood risk level based on:
  - Rainfall             (mm / hour)
  - Terrain Elevation    (metres above sea level)
  - Drainage Capacity    (mm / hour the drainage system can handle)

Returns: "Low", "Moderate", or "High"
"""

from __future__ import annotations


def calculate_flood_risk(
    rainfall_mm_hr: float,
    elevation_m: float,
    drainage_capacity_mm_hr: float,
    rain_duration_hrs: float = 0.0,
) -> str:
    """
    Calculate the flood risk level for an urban area.

    Parameters
    ----------
    rainfall_mm_hr : float
        Current or forecasted rainfall intensity in mm per hour.
    elevation_m : float
        Terrain elevation in metres above sea level.
    drainage_capacity_mm_hr : float
        How many mm of rain per hour the local drainage system
        can safely discharge.
    rain_duration_hrs : float, optional
        Predicted duration of the rainfall event in hours.
        Longer duration leads to ground saturation.
    """
    # ── Input validation ────────────────────────────────────────────────────
    if rainfall_mm_hr < 0:
        raise ValueError(f"rainfall_mm_hr must be >= 0, got {rainfall_mm_hr}")
    if elevation_m < 0:
        raise ValueError(f"elevation_m must be >= 0, got {elevation_m}")
    if drainage_capacity_mm_hr < 0:
        raise ValueError(f"drainage_capacity_mm_hr must be >= 0, got {drainage_capacity_mm_hr}")
    if rain_duration_hrs < 0:
        raise ValueError(f"rain_duration_hrs must be >= 0, got {rain_duration_hrs}")

    # ── Factor 1: Rainfall score (0–40 pts) ─────────────────────────────────
    if rainfall_mm_hr < 10:
        rainfall_score = 0
    elif rainfall_mm_hr < 30:
        rainfall_score = 15
    elif rainfall_mm_hr < 60:
        rainfall_score = 30
    else:
        rainfall_score = 40

    # ── Factor 2: Elevation score (0–30 pts) ────────────────────────────────
    if elevation_m >= 100:
        elevation_score = 0
    elif elevation_m >= 50:
        elevation_score = 10
    elif elevation_m >= 20:
        elevation_score = 20
    else:
        elevation_score = 30

    # ── Factor 3: Drainage deficit score (0–30 pts) ─────────────────────────
    drainage_deficit = max(0.0, rainfall_mm_hr - drainage_capacity_mm_hr)
    if drainage_deficit == 0:
        drainage_score = 0
    elif drainage_deficit < 10:
        drainage_score = 10
    elif drainage_deficit < 30:
        drainage_score = 20
    else:
        drainage_score = 30

    # ── Factor 4: Saturation / Duration score (0–15 pts) ──────────────────────
    # Prolonged rain increases risk even at lower intensities
    if rain_duration_hrs > 6:
        duration_score = 15
    elif rain_duration_hrs > 3:
        duration_score = 8
    elif rain_duration_hrs > 1:
        duration_score = 4
    else:
        duration_score = 0

    # ── Composite risk score (0–115) ─────────────────────────────────────────
    total_score = rainfall_score + elevation_score + drainage_score + duration_score

    # ── Classification (Thresholds adjusted slightly for duration factor) ──
    if total_score < 30:
        return "Low"
    elif total_score < 65:
        return "Moderate"
    else:
        return "High"


def explain_prediction(
    rainfall_mm_hr: float,
    elevation_m: float,
    drainage_capacity_mm_hr: float,
    rain_duration_hrs: float = 0.0,
) -> list[str]:
    """
    Generate human-readable explanations for a flood risk prediction.
    """
    reasons = []

    # 1. Rainfall Impact
    if rainfall_mm_hr > 60:
        reasons.append(f"Extreme precipitation ({rainfall_mm_hr}mm/hr) detected.")
    elif rainfall_mm_hr > 30:
        reasons.append(f"Heavy rain ({rainfall_mm_hr}mm/hr) significantly increasing runoff.")
    elif rainfall_mm_hr > 15:
        reasons.append("Moderate rainfall contributing to rising water levels.")

    # 1b. Saturation/Duration Impact
    if rain_duration_hrs > 6:
        reasons.append(f"Prolonged rain expected ({rain_duration_hrs}hrs) will exhaust ground absorption capacity.")
    elif rain_duration_hrs > 3:
        reasons.append(f"Extended rainfall duration ({rain_duration_hrs}hrs) increases saturation risk.")

    # 2. Elevation/Topography Impact
    if elevation_m < 20:
        reasons.append(f"Critical low-lying terrain ({elevation_m}m) acts as a natural collection basin.")
    elif elevation_m < 50:
        reasons.append(f"Low elevation ({elevation_m}m) increases vulnerability to pooling.")

    # 3. Drainage Infrastructure Impact
    deficit = rainfall_mm_hr - drainage_capacity_mm_hr
    if deficit > 40:
        reasons.append(f"Severe drainage failure; rainfall exceeds capacity by {deficit:.1f}mm/hr.")
    elif deficit > 10:
        reasons.append(f"Drainage systems ({drainage_capacity_mm_hr}mm/hr) are currently overwhelmed.")
    elif drainage_capacity_mm_hr < 10:
        reasons.append("Sub-standard drainage capacity detected for this ward type.")

    if not reasons:
        reasons.append("All primary environmental factors are currently within safe thresholds.")

    return reasons


def get_risk_recommendation(risk_level: str) -> str:
    """
    Suggest actionable interventions based on the flood risk level.
    (Wrapped for backward compatibility with the recommendation engine)
    """
    from recommendation_engine import get_recommendation
    return get_recommendation(risk_level)


# ── Quick demo ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    scenarios = [
        # (rainfall, elevation, drainage, label)
        (5,   120, 30, "Light rain, high ground, good drainage"),
        (20,   60, 25, "Moderate rain, moderate elevation, adequate drainage"),
        (35,   15, 20, "Heavy rain, low-lying area, limited drainage"),
        (70,    5, 10, "Extreme rain, near sea level, overwhelmed drainage"),
        (15,   80, 5,  "Moderate rain, highland but very poor drainage"),
    ]

    header = f"{'Scenario':<48} {'Score Inputs':^35} {'Risk'}"
    print(header)
    print("─" * len(header))

    for rain, elev, drain, desc in scenarios:
        risk = calculate_flood_risk(rain, elev, drain)
        print(f"{desc:<48}  rain={rain:>3} mm/hr  elev={elev:>4} m  drain={drain:>2} mm/hr  →  {risk}")
