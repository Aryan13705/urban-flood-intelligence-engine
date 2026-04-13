import requests
import json
from datetime import datetime
import collections
import time

import os

# OpenWeather API Key (retrieved from environment variable for security)
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")

# Coordinates for NCR cities
NCR_CITIES = {
    "Delhi": {"lat": 28.6139, "lon": 77.2090},
    "Noida": {"lat": 28.5355, "lon": 77.3910},
    "Ghaziabad": {"lat": 28.6692, "lon": 77.4538},
    "Gurugram": {"lat": 28.4595, "lon": 77.0266},
    "Faridabad": {"lat": 28.4089, "lon": 77.3178}
}

BASE_URL_CURRENT = "https://api.openweathermap.org/data/2.5/weather"
BASE_URL_FORECAST = "https://api.openweathermap.org/data/2.5/forecast"

def fetch_rainfall_data(api_key):
    """
    Fetches real-time and forecast rainfall data for NCR cities.
    
    Args:
        api_key (str): OpenWeather API key.
        
    Returns:
        dict: Structured data containing real-time and forecast rainfall for each city.
    """
    results = {}

    for city, coords in NCR_CITIES.items():
        city_data = {
            "city": city,
            "coordinates": coords,
            "real_time": None,
            "forecast": [],
            "rain_duration_hrs": 0
        }

        # 1. Fetch Current Weather
        try:
            current_resp = requests.get(
                BASE_URL_CURRENT,
                params={
                    "lat": coords["lat"],
                    "lon": coords["lon"],
                    "appid": api_key,
                    "units": "metric"
                }
            )
            current_resp.raise_for_status()
            current_json = current_resp.json()
            
            # Extract rainfall (last 1h or 3h if available)
            rain_1h = current_json.get("rain", {}).get("1h", 0.0)
            rain_3h = current_json.get("rain", {}).get("3h", 0.0)
            
            city_data["real_time"] = {
                "rainfall_mm": rain_1h or rain_3h,
                "temp_c": current_json.get("main", {}).get("temp"),
                "timestamp": datetime.fromtimestamp(current_json.get("dt")).isoformat(),
                "description": current_json.get("weather", [{}])[0].get("description", "N/A")
            }

        except Exception as e:
            print(f"Error fetching current weather for {city}: {e}")
            city_data["real_time"] = {"error": str(e)}

        # 2. Fetch Forecast (5-day / 3-hour)
        try:
            forecast_resp = requests.get(
                BASE_URL_FORECAST,
                params={
                    "lat": coords["lat"],
                    "lon": coords["lon"],
                    "appid": api_key,
                    "units": "metric"
                }
            )
            forecast_resp.raise_for_status()
            forecast_json = forecast_resp.json()

            forecast_list = forecast_json.get("list", [])
            for item in forecast_list:
                # OpenWeather forecast provides rainfall for the last 3 hours
                forecast_rain = item.get("rain", {}).get("3h", 0.0)
                city_data["forecast"].append({
                    "rainfall_mm": forecast_rain,
                    "temp_c": item.get("main", {}).get("temp"),
                    "timestamp": item.get("dt_txt"),
                    "dt": item.get("dt")
                })

            # 3. Calculate Rain Duration: count consecutive 3h blocks starting from now/soon
            duration_3h_blocks = 0
            for item in forecast_list[:8]: # Check next 24 hours (8 * 3h)
                rain_val = item.get("rain", {}).get("3h", 0.0)
                if rain_val > 0.1: # Significant rain threshold
                    duration_3h_blocks += 1
                elif duration_3h_blocks > 0:
                     # Stop if there's a break in the rain
                     break
            
            city_data["rain_duration_hrs"] = duration_3h_blocks * 3

        except Exception as e:
            print(f"Error fetching forecast for {city}: {e}")
            city_data["forecast"] = [{"error": str(e)}]

        results[city] = city_data

    return results

import collections
import time

# Simple in-memory cache
# { 'data': last_fetched_results, 'timestamp': time_in_seconds }
WEATHER_CACHE = {"data": None, "timestamp": 0}
CACHE_DURATION = 900  # 15 minutes

def get_ncr_weather_cached(api_key):
    """Fetches weather data with a 15-minute cache."""
    now = time.time()
    if WEATHER_CACHE["data"] and (now - WEATHER_CACHE["timestamp"] < CACHE_DURATION):
        return WEATHER_CACHE["data"]
    
    data = fetch_rainfall_data(api_key)
    # If any errors occur for all cities, we might not want to cache it, 
    # but for simplicity, we cache the result of the attempt.
    WEATHER_CACHE["data"] = data
    WEATHER_CACHE["timestamp"] = now
    return data

def get_nearest_city_weather(lat, lon, weather_data):
    """
    Finds the nearest NCR city from the fetched weather data based on coordinates.
    """
    import math
    
    def distance(p1, p2):
        return math.sqrt((p1["lat"] - p2["lat"])**2 + (p1["lon"] - p2["lon"])**2)

    nearest_city = None
    min_dist = float('inf')

    for city, data in weather_data.items():
        coords = data["coordinates"]
        dist = distance({"lat": lat, "lon": lon}, coords)
        if dist < min_dist:
            min_dist = dist
            nearest_city = city
            
    return weather_data.get(nearest_city)

if __name__ == "__main__":
    # Placeholder for local testing
    # Replace 'YOUR_API_KEY' with a valid key to run
    API_KEY = os.getenv("OPENWEATHER_API_KEY", "YOUR_API_KEY")
    
    if API_KEY == "YOUR_API_KEY":
        print("Please provide a valid OpenWeather API key for testing.")
    else:
        data = fetch_rainfall_data(API_KEY)
        print(json.dumps(data, indent=4))
