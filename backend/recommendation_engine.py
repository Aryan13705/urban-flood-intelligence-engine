"""
recommendation_engine.py
Urban Flood Intelligence Engine
--------------------------------
Suggests actionable interventions based on predicted flood risk levels.
"""

def get_recommendation(risk_level: str) -> str:
    """
    Suggest actionable interventions based on the flood risk level.

    Parameters
    ----------
    risk_level : str
        The predicted flood risk level ("Low", "Moderate", "High").

    Returns
    -------
    str
        A string containing the recommended action.
    """
    recommendations = {
        "High": "Recommend pump deployment and drain cleaning.",
        "Moderate": "Suggest monitoring.",
        "Low": "Indicate safe conditions."
    }
    
    # Capitalize input to handle variations
    risk_level = risk_level.strip().capitalize()
    
    return recommendations.get(risk_level, "Status indeterminate; follow standard city protocols.")

if __name__ == "__main__":
    # Quick test
    for level in ["High", "Moderate", "Low", "None"]:
        print(f"{level:>10}: {get_recommendation(level)}")
