import os
import folium
import pandas as pd
import joblib
from datetime import datetime
from weather_service import get_ncr_weather_cached, get_nearest_city_weather, OPENWEATHER_API_KEY

# ── Configuration ─────────────────────────────────────────────────────────────
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(os.path.dirname(BACKEND_DIR), "data")

CSV_PATH   = os.path.join(DATA_DIR, "flood_data.csv")
MODEL_PATH = os.path.join(DATA_DIR, "high_perf_flood_model.pkl")
ENCODER_PATH = os.path.join(DATA_DIR, "high_perf_encoder.pkl")

# Color mapping for risk levels
RISK_COLOUR = {"High": "red", "Moderate": "orange", "Low": "green"}
RISK_ICON = {"High": "exclamation-triangle", "Moderate": "exclamation-circle", "Low": "check-circle"}

def generate_real_time_map():
    """
    Fetches real-time weather, runs ML inference, and generates a Folium map.
    Returns the Folium Map object.
    """
    # 1. Load data and models
    df = pd.read_csv(CSV_PATH)
    df.columns = df.columns.str.strip().str.lower()
    
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("High-performance ML model not found. Run training script first.")
        
    model = joblib.load(MODEL_PATH)
    le = joblib.load(ENCODER_PATH)
    
    # 2. Fetch live weather
    weather_data = get_ncr_weather_cached(OPENWEATHER_API_KEY)
    
    # 3. Create Folium Map
    fmap = folium.Map(location=[df["latitude"].mean(), df["longitude"].mean()], zoom_start=11, tiles="CartoDB positron")
    
    # Track counts for the title banner
    counts = {"High": 0, "Moderate": 0, "Low": 0}

    for _, row in df.iterrows():
        # Live rainfall mapping
        rain = float(row["rainfall_mm_hr"])
        if weather_data:
            nearest = get_nearest_city_weather(row["latitude"], row["longitude"], weather_data)
            if nearest and "real_time" in nearest and "rainfall_mm" in nearest["real_time"]:
                rain = float(nearest["real_time"]["rainfall_mm"])

        # ML Inference
        X = [[rain, float(row["elevation_m"]), float(row["drainage_capacity_mm_hr"])]]
        pred_idx = model.predict(X)[0]
        probs = model.predict_proba(X)[0]
        risk = le.inverse_transform([pred_idx])[0]
        confidence = probs[pred_idx]
        
        counts[risk] += 1
        color = RISK_COLOUR[risk]
        icon = RISK_ICON[risk]

        # Popup content
        region_tag = f" <small>({row['region']})</small>" if 'region' in row else ""
        popup_html = f"""
        <div style="font-family:Arial,sans-serif;min-width:200px;">
            <h4 style="margin:0 0 6px;color:#333;">{row['location']}{region_tag}</h4>
            <hr style="margin:4px 0;">
            <table style="width:100%;font-size:13px;">
                <tr><td>🌧 Rainfall</td><td><b>{rain:.2f} mm/hr</b></td></tr>
                <tr><td>⛰ Elevation</td><td><b>{row['elevation_m']} m</b></td></tr>
                <tr><td>🎯 Confidence</td><td><b>{confidence:.1%}</b></td></tr>
            </table>
            <div style="margin-top:8px;text-align:center;padding:4px;border-radius:4px;
                        background:{color};color:white;font-weight:bold;font-size:14px;">
                {risk} ML Risk
            </div>
        </div>
        """

        folium.Marker(
            location=[row["latitude"], row["longitude"]],
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"<b>{row['location']}</b>: {risk} Predicted Risk",
            icon=folium.Icon(color=color, icon=icon, prefix="fa"),
        ).add_to(fmap)
        
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=18, color=color, fill=True, fill_color=color, fill_opacity=0.15
        ).add_to(fmap)

    # 4. Add Title and Legend
    title_html = f"""
    <div style="position:fixed; top:10px; left:50%; transform:translateX(-50%); z-index:1000;
                background:rgba(255,255,255,0.95); padding:10px 20px; border-radius:10px;
                box-shadow:0 2px 10px rgba(0,0,0,0.2); font-family:Arial; text-align:center;">
        <b style="font-size:16px;">🏙 Real-time ML Flood Risk Map</b><br>
        <small>Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</small><br>
        <span style="color:red;">⬤ High: {counts['High']}</span>&nbsp;&nbsp;
        <span style="color:orange;">⬤ Moderate: {counts['Moderate']}</span>&nbsp;&nbsp;
        <span style="color:green;">⬤ Low: {counts['Low']}</span>
    </div>
    """
    fmap.get_root().html.add_child(folium.Element(title_html))
    
    return fmap

if __name__ == "__main__":
    print("Generating Real-time ML Prediction Map...")
    m = generate_real_time_map()
    m.save(os.path.join(os.path.dirname(BACKEND_DIR), "frontend", "real_time_ml_map.html"))
    print("✅ Saved to frontend/real_time_ml_map.html")
