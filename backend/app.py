"""
app.py
Urban Flood Intelligence Engine — Flask API + Dashboard
--------------------------------------------------------
Endpoints
---------
GET  /                            Health check
GET  /dashboard                   Interactive web dashboard
GET  /api/predictions             All CSV predictions (legacy)
GET  /api/predictions/<location>  Single-location lookup (legacy)
POST /api/predict                 Ad-hoc rule-based prediction
GET  /api/summary                 Aggregate counts per risk level
GET  /api/wards                   All 25 wards with risk + readiness
GET  /api/wards/<ward_id>         Full detail for one ward
GET  /api/readiness-summary       City-level readiness aggregates
POST /api/ml/predict              ML-based prediction from JSON body
"""

import os
import pandas as pd
from flask import Flask, jsonify, request, abort, render_template, redirect
import joblib
from datetime import datetime

from flood_risk import calculate_flood_risk, explain_prediction
from recommendation_engine import get_recommendation
from readiness_score import score_all_wards, calculate_readiness
from weather_service import get_ncr_weather_cached, get_nearest_city_weather, OPENWEATHER_API_KEY
from real_time_map import generate_real_time_map
from firebase_service import firebase_service

# ── App setup ──────────────────────────────────────────────────────────────────
BACKEND_DIR  = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR     = os.path.dirname(BACKEND_DIR)
DATA_DIR     = os.path.join(ROOT_DIR, "data")
FRONTEND_DIR = os.path.join(ROOT_DIR, "frontend")

CSV_PATH   = os.path.join(DATA_DIR, "flood_data.csv")

app = Flask(__name__, 
            template_folder=os.path.join(FRONTEND_DIR, "templates"), 
            static_folder=os.path.join(FRONTEND_DIR, "static"))

REQUIRED_BASE = {"location", "rainfall_mm_hr", "elevation_m", "drainage_capacity_mm_hr"}
WARD_COLS     = {"ward_id", "population", "area_km2", "drain_length_km",
                 "pump_count", "days_since_last_drain_clean", "historical_flood_events", "region"}


# ── Data helpers ────────────────────────────────────────────────────────────────

def _load_csv() -> pd.DataFrame:
    # Try Firestore first, then fall back to local CSV
    firestore_data = firebase_service.get_all_wards()
    if firestore_data:
        print("🟢 Using Firestore as primary dataset.")
        return pd.DataFrame(firestore_data)

    if not os.path.exists(CSV_PATH):
        abort(500, description=f"Data file not found: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    df.columns = df.columns.str.strip().str.lower()
    missing = REQUIRED_BASE - set(df.columns)
    if missing:
        abort(500, description=f"CSV missing columns: {missing}")
    for col in ("rainfall_mm_hr", "elevation_m", "drainage_capacity_mm_hr"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _load_ward_csv() -> pd.DataFrame:
    df = _load_csv()
    all_cols = REQUIRED_BASE | WARD_COLS | {"latitude", "longitude"}
    numeric_cols = all_cols - {"location", "ward_id", "region"}   # keep ward_id, region as string
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["ward_id"] = df["ward_id"].astype(str)

    # Fetch Real-time Weather Data
    weather_data = None
    try:
        weather_data = get_ncr_weather_cached(OPENWEATHER_API_KEY)
    except Exception as e:
        print(f"Weather fetch failed: {e}")

    # Load ML Model artifacts
    model = joblib.load(os.path.join(DATA_DIR, "high_perf_flood_model.pkl"))
    le = joblib.load(os.path.join(DATA_DIR, "high_perf_encoder.pkl"))

    # Process each row
    def apply_ml_intelligence(row):
        rain = row["rainfall_mm_hr"]
        duration = 0
        if weather_data:
            nearest = get_nearest_city_weather(row["latitude"], row["longitude"], weather_data)
            if nearest and "real_time" in nearest and "rainfall_mm" in nearest["real_time"]:
                rain = nearest["real_time"]["rainfall_mm"]
            if nearest and "rain_duration_hrs" in nearest:
                duration = nearest["rain_duration_hrs"]
        
        # Risk calculation: Now including duration factor
        # Note: high_perf_flood_model only takes [rain, elevation, drainage]
        # We augment the final risk assessment with our custom logic
        X = [[float(rain), float(row["elevation_m"]), float(row["drainage_capacity_mm_hr"])]]
        model_risk_idx = model.predict(X)[0]
        model_risk = le.inverse_transform([model_risk_idx])[0]
        
        # We override/augment with our rule-set if durations are extreme
        calculated_risk = calculate_flood_risk(float(rain), float(row["elevation_m"]), float(row["drainage_capacity_mm_hr"]), duration)
        
        # Final decision: Use the more conservative (higher) risk if they differ
        risk_priority = {"High": 3, "Moderate": 2, "Low": 1}
        final_risk = model_risk if risk_priority.get(model_risk, 0) >= risk_priority.get(calculated_risk, 0) else calculated_risk

        # Explain and Recommend
        explanation = explain_prediction(float(rain), float(row["elevation_m"]), float(row["drainage_capacity_mm_hr"]), duration)
        risk_rec = get_recommendation(final_risk)
        
        return pd.Series([rain, duration, final_risk, explanation, risk_rec])

    df[["rainfall_mm_hr", "rain_duration_hrs", "flood_risk", "explanation", "risk_recommendation"]] = df.apply(apply_ml_intelligence, axis=1)
    
    df = score_all_wards(df)
    return df



def _row_to_pred(row: pd.Series) -> dict:
    # Use ML model for legacy helpers as well to ensure total consistency
    model = joblib.load(os.path.join(DATA_DIR, "high_perf_flood_model.pkl"))
    le = joblib.load(os.path.join(DATA_DIR, "high_perf_encoder.pkl"))
    
    X = [[float(row["rainfall_mm_hr"]), float(row["elevation_m"]), float(row["drainage_capacity_mm_hr"])]]
    pred_idx = model.predict(X)[0]
    risk = le.inverse_transform([pred_idx])[0]
    return {
        "location":   row["location"],
        "inputs": {
            "rainfall_mm_hr":          float(row["rainfall_mm_hr"]),
            "elevation_m":             float(row["elevation_m"]),
            "drainage_capacity_mm_hr": float(row["drainage_capacity_mm_hr"]),
        },
        "flood_risk": risk,
    }


def _ward_to_dict(row: pd.Series) -> dict:
    return {
        "ward_id":          row.get("ward_id", ""),
        "location":         row["location"],
        "region":           row.get("region", "NCR"),
        "coordinates":      {"lat": float(row.get("latitude", 0)),
                             "lon": float(row.get("longitude", 0))},
        "population":       int(row.get("population", 0)),
        "area_km2":         float(row.get("area_km2", 0)),
        "infrastructure": {
            "drain_length_km":            float(row.get("drain_length_km", 0)),
            "pump_count":                 int(row.get("pump_count", 0)),
            "days_since_last_drain_clean":int(row.get("days_since_last_drain_clean", 0)),
            "historical_flood_events":    int(row.get("historical_flood_events", 0)),
        },
        "inputs": {
            "rainfall_mm_hr":          float(row["rainfall_mm_hr"]),
            "rain_duration_hrs":       float(row.get("rain_duration_hrs", 0)),
            "elevation_m":             float(row["elevation_m"]),
            "drainage_capacity_mm_hr": float(row["drainage_capacity_mm_hr"]),
        },
        "flood_risk":       row.get("flood_risk", ""),
        "risk_recommendation": row.get("risk_recommendation", ""),
        "explanation":      row.get("explanation", []),
        "readiness_score":  float(row.get("readiness_score", 0)),
        "readiness_grade":  row.get("readiness_grade", ""),
        "recommendations":  row.get("recommendations", []),
        "sub_scores":       row.get("sub_scores", {}),
    }


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/")
def home():
    user_agent = request.headers.get('User-Agent', '').lower()
    is_mobile = any(m in user_agent for m in ['mobile', 'android', 'iphone', 'ipad'])
    if is_mobile:
        return redirect("/mobile-dashboard")
    return redirect("/dashboard")


@app.get("/mobile-dashboard")
def mobile_dashboard():
    return render_template("mobile_dashboard.html")


@app.get("/health")
def health():
    return jsonify({"status": "ok", "service": "Urban Flood Intelligence Engine", "version": "2.0.0"})


@app.get("/dashboard")
def dashboard():
    return render_template("dashboard.html")


# ── Legacy prediction endpoints ─────────────────────────────────────────────────

@app.get("/api/predictions")
def all_predictions():
    df      = _load_csv()
    results = [_row_to_pred(row) for _, row in df.iterrows()]
    rf      = request.args.get("risk", "").strip().capitalize()
    if rf:
        if rf not in ("Low", "Moderate", "High"):
            abort(400, description="risk param must be one of: Low, Moderate, High")
        results = [r for r in results if r["flood_risk"] == rf]
    return jsonify({"count": len(results), "predictions": results})


@app.get("/api/predictions/<string:location>")
def single_prediction(location: str):
    df    = _load_csv()
    match = df[df["location"].str.lower() == location.lower()]
    if match.empty:
        abort(404, description=f"Location '{location}' not found.")
    return jsonify(_row_to_pred(match.iloc[0]))


@app.post("/api/predict")
def ad_hoc_predict():
    data = request.get_json(silent=True)
    if not data:
        abort(400, description="Request body must be valid JSON.")
    required = ("rainfall_mm_hr", "elevation_m", "drainage_capacity_mm_hr")
    missing  = [k for k in required if k not in data]
    if missing:
        abort(400, description=f"Missing fields: {missing}")
    try:
        rain, elev, drain = float(data["rainfall_mm_hr"]), float(data["elevation_m"]), float(data["drainage_capacity_mm_hr"])
    except (TypeError, ValueError) as exc:
        abort(400, description=f"Numeric fields required. {exc}")
    try:
        risk = calculate_flood_risk(rain, elev, drain)
    except ValueError as exc:
        abort(400, description=str(exc))
    return jsonify({
        "location":   data.get("location", "Custom"),
        "inputs":     {"rainfall_mm_hr": rain, "elevation_m": elev, "drainage_capacity_mm_hr": drain},
        "flood_risk": risk,
    }), 201


@app.get("/api/summary")
def summary():
    df      = _load_csv()
    results = [_row_to_pred(row) for _, row in df.iterrows()]
    bkd: dict[str, list] = {"High": [], "Moderate": [], "Low": []}
    for r in results:
        bkd[r["flood_risk"]].append(r["location"])
    return jsonify({
        "total_locations": len(results),
        "summary": {lvl: {"count": len(locs), "locations": locs} for lvl, locs in bkd.items()},
    })


# ── Ward endpoints ──────────────────────────────────────────────────────────────

@app.get("/api/wards")
def all_wards():
    df      = _load_ward_csv()
    rf      = request.args.get("risk", "").strip().capitalize()
    grade   = request.args.get("grade", "").strip().upper()
    sort_by = request.args.get("sort", "readiness_score")

    wards = [_ward_to_dict(row) for _, row in df.iterrows()]

    if rf:
        if rf not in ("Low", "Moderate", "High"):
            abort(400, description="risk must be Low, Moderate, or High")
        wards = [w for w in wards if w["flood_risk"] == rf]
    if grade:
        if grade not in ("A", "B", "C", "D", "F"):
            abort(400, description="grade must be one of A B C D F")
        wards = [w for w in wards if w["readiness_grade"] == grade]

    # Sort
    reverse = sort_by.startswith("-")
    key     = sort_by.lstrip("-")
    if key in ("readiness_score", "population", "area_km2"):
        wards.sort(key=lambda w: w.get(key, 0), reverse=reverse)

    return jsonify({"count": len(wards), "wards": wards})


@app.get("/api/wards/<string:ward_id>")
def single_ward(ward_id: str):
    df = _load_ward_csv()
    df["ward_id"] = df["ward_id"].astype(str)
    match = df[df["ward_id"].str.upper() == ward_id.upper()]
    if match.empty:
        # fall back to location name search
        match = df[df["location"].str.lower() == ward_id.lower()]
    if match.empty:
        abort(404, description=f"Ward '{ward_id}' not found.")
    return jsonify(_ward_to_dict(match.iloc[0]))



@app.get("/api/readiness-summary")
def readiness_summary():
    df     = _load_ward_csv()
    grades = df["readiness_grade"].value_counts().to_dict()
    risks  = df["flood_risk"].value_counts().to_dict()

    critical = df[df["readiness_grade"].isin(["D", "F"])].sort_values("readiness_score")
    top_action = [
        {"ward_id": r["ward_id"], "location": r["location"],
         "readiness_score": round(r["readiness_score"], 1),
         "readiness_grade": r["readiness_grade"],
         "flood_risk": r["flood_risk"],
         "top_recommendation": r["recommendations"][0] if r["recommendations"] else ""}
        for _, r in critical.head(5).iterrows()
    ]

    return jsonify({
        "total_wards":      len(df),
        "avg_readiness":    round(df["readiness_score"].mean(), 1),
        "min_readiness":    round(df["readiness_score"].min(), 1),
        "max_readiness":    round(df["readiness_score"].max(), 1),
        "grade_breakdown":  {g: int(grades.get(g, 0)) for g in ("A", "B", "C", "D", "F")},
        "risk_breakdown":   {r: int(risks.get(r, 0)) for r in ("High", "Moderate", "Low")},
        "top_action_wards": top_action,
    })


@app.get("/api/real-predict")
def real_predict_all():
    """
    Fetches real-time rainfall and predicts flood risk using the high-performance ML model.
    """
    try:
        # 1. Load ward data
        df = _load_csv()

        # 2. Fetch weather info (from cache)
        weather_data = get_ncr_weather_cached(OPENWEATHER_API_KEY)

        # 3. Load ML model artifacts
        # Using the high-performance model trained specifically on [rain, elevation, drainage]
        model_path = os.path.join(DATA_DIR, "high_perf_flood_model.pkl")
        encoder_path = os.path.join(DATA_DIR, "high_perf_encoder.pkl")
        
        if not os.path.exists(model_path):
            return jsonify({"error": "High-performance model not found. Run training script first."}), 500
            
        model = joblib.load(model_path)
        le = joblib.load(encoder_path)

        predictions = []
        for _, row in df.iterrows():
            # Determine rainfall: map to nearest NCR city if available
            rain = row["rainfall_mm_hr"]
            source = "csv_baseline"
            
            if weather_data:
                nearest = get_nearest_city_weather(row["latitude"], row["longitude"], weather_data)
                if nearest and "real_time" in nearest and "rainfall_mm" in nearest["real_time"]:
                    rain = nearest["real_time"]["rainfall_mm"]
                    source = "openweather_realtime"

            # Execute ML Inference
            # Features: rainfall_mm_hr, elevation_m, drainage_capacity_mm_hr
            X = [[float(rain), float(row["elevation_m"]), float(row["drainage_capacity_mm_hr"])]]
            pred_idx = model.predict(X)[0]
            probs = model.predict_proba(X)[0]

            predictions.append({
                "ward_id": row["ward_id"],
                "location": row["location"],
                "region": row.get("region", "NCR"),
                "data_source": source,
                "inputs": {
                    "rainfall_mm_hr": rain,
                    "elevation_m": float(row["elevation_m"]),
                    "drainage_sqp": float(row["drainage_capacity_mm_hr"])
                },
                "ml_risk": le.inverse_transform([pred_idx])[0],
                "ml_confidence": round(float(probs[pred_idx]), 4),
                "explanation": explain_prediction(float(rain), float(row["elevation_m"]), float(row["drainage_capacity_mm_hr"])),
                "risk_recommendation": get_recommendation(le.inverse_transform([pred_idx])[0]),
                "lat": float(row["latitude"]),
                "lon": float(row["longitude"])
            })

        return jsonify({
            "service": "Real-time ML Predictor",
            "timestamp": datetime.now().isoformat(),
            "count": len(predictions),
            "results": predictions
        })

    except Exception as e:
        print(f"Error in /api/real-predict: {e}")
        return jsonify({"error": str(e)}), 500


@app.get("/map/real-time")
def show_real_time_map():
    """Renders the real-time ML prediction map using Folium."""
    try:
        fmap = generate_real_time_map()
        # Return the HTML representation of the map
        return fmap._repr_html_()
    except Exception as e:
        print(f"Error generating real-time map: {e}")
        return jsonify({"error": str(e)}), 500


@app.get("/map/leaflet")
def show_leaflet_map():
    """Renders the real-time ML prediction map using dynamic Leaflet.js."""
    return render_template("real_time_leaflet.html")


@app.post("/api/ml/predict")
def ml_predict():
    try:
        from ml_model import predict as ml_pred, FEATURES
    except ImportError:
        abort(500, description="ML module unavailable.")

    data = request.get_json(silent=True)
    if not data:
        abort(400, description="JSON body required.")
    missing = [f for f in FEATURES if f not in data]
    if missing:
        abort(400, description=f"Missing ML features: {missing}")
    try:
        features = {f: float(data[f]) for f in FEATURES}
    except (TypeError, ValueError) as exc:
        abort(400, description=f"All features must be numeric. {exc}")

    result = ml_pred(features)
    return jsonify({
        "location":       data.get("location", "Custom"),
        "inputs":         features,
        "ml_prediction":  result,
        "rule_based":     calculate_flood_risk(
            features["rainfall_mm_hr"],
            features["elevation_m"],
            features["drainage_capacity_mm_hr"],
        ),
    }), 201


# ── Error handlers ──────────────────────────────────────────────────────────────

@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(500)
def handle_error(exc):
    return jsonify({"error": exc.description}), exc.code


# ── Entry point ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(debug=True, port=5001)
