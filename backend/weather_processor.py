import pandas as pd
import os
from weather_service import get_ncr_weather_cached, get_nearest_city_weather, OPENWEATHER_API_KEY

def process_weather_for_ml(csv_path="flood_data.csv"):
    """
    Processes real-time weather data and merges it with static ward data.
    Returns a pandas DataFrame suitable for ML input.
    """
    # 1. Load static ward data
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    
    df_static = pd.read_csv(csv_path)
    df_static.columns = df_static.columns.str.strip().str.lower()

    # 2. Fetch Real-time Weather
    try:
        weather_data = get_ncr_weather_cached(OPENWEATHER_API_KEY)
    except Exception as e:
        print(f"Warning: Weather fetch failed ({e}). Using CSV rainfall as fallback.")
        weather_data = None

    # 3. Process each ward to extract features
    ml_records = []

    for _, row in df_static.iterrows():
        # Initialize with static features
        record = {
            "ward_id": row["ward_id"],
            "location": row["location"],
            "elevation_m": row["elevation_m"],
            "drainage_capacity_mm_hr": row["drainage_capacity_mm_hr"],
            "days_since_last_drain_clean": row["days_since_last_drain_clean"],
            "pump_count": row["pump_count"],
            "historical_flood_events": row["historical_flood_events"],
            "area_km2": row["area_km2"],
            "drain_length_km": row["drain_length_km"],
            "latitude": row["latitude"],
            "longitude": row["longitude"]
        }

        # rainfall fallback
        rainfall = row["rainfall_mm_hr"]
        temp = None
        timestamp = None

        if weather_data:
            nearest = get_nearest_city_weather(row["latitude"], row["longitude"], weather_data)
            if nearest and "real_time" in nearest and "rainfall_mm" in nearest["real_time"]:
                rainfall = nearest["real_time"]["rainfall_mm"]
                temp = nearest["real_time"].get("temp_c")
                timestamp = nearest["real_time"].get("timestamp")

        record["rainfall_mm_hr"] = rainfall
        record["temperature_c"] = temp
        record["timestamp"] = timestamp
        
        ml_records.append(record)

    # 4. Create DataFrame
    df_ml = pd.DataFrame(ml_records)
    
    # Reorder columns for better readability in ML contexts
    cols = ["timestamp", "ward_id", "location", "rainfall_mm_hr", "temperature_c"] + \
           [c for c in df_ml.columns if c not in ["timestamp", "ward_id", "location", "rainfall_mm_hr", "temperature_c"]]
    
    return df_ml[cols]

if __name__ == "__main__":
    try:
        print("Fetching and processing weather data for ML...")
        df = process_weather_for_ml()
        
        print("\n--- Processed Machine Learning Input (first 5 wards) ---")
        print(df.head().to_string())
        
        # Save to CSV for convenience
        output_file = "ml_input_ready.csv"
        df.to_csv(output_file, index=False)
        print(f"\nData saved to {output_file}")
        
    except Exception as e:
        print(f"Error: {e}")
