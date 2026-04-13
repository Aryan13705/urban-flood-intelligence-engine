import unittest
from unittest.mock import patch, MagicMock
from weather_service import fetch_rainfall_data

class TestWeatherService(unittest.TestCase):
    
    @patch('requests.get')
    def test_fetch_rainfall_data_success(self, mock_get):
        # Mock responses
        mock_current_resp = MagicMock()
        mock_current_resp.status_code = 200
        mock_current_resp.json.return_value = {
            "rain": {"1h": 0.5},
            "dt": 1710780000,
            "weather": [{"description": "light rain"}]
        }
        
        mock_forecast_resp = MagicMock()
        mock_forecast_resp.status_code = 200
        mock_forecast_resp.json.return_value = {
            "list": [
                {
                    "dt": 1710790800,
                    "dt_txt": "2024-03-18 21:00:00",
                    "rain": {"3h": 1.2}
                },
                {
                    "dt": 1710801600,
                    "dt_txt": "2024-03-19 00:00:00"
                }
            ]
        }
        
        # Configure the mock to return current then forecast for each city
        # Since I'm testing for 5 cities, it needs 10 responses
        mock_get.side_effect = [mock_current_resp, mock_forecast_resp] * 5
        
        results = fetch_rainfall_data("FAKE_KEY")
        
        # Verify Delhi
        delhi_data = results["Delhi"]
        self.assertEqual(delhi_data["real_time"]["rainfall_mm"], 0.5)
        self.assertEqual(len(delhi_data["forecast"]), 2)
        self.assertEqual(delhi_data["forecast"][1]["rainfall_mm"], 0.0) # No rain in 2nd forecast

    @patch('requests.get')
    def test_fetch_rainfall_data_error(self, mock_get):
        # Mock an error
        mock_current_resp = MagicMock()
        mock_current_resp.status_code = 404
        mock_current_resp.raise_for_status.side_effect = Exception("Not Found")
        
        mock_get.return_value = mock_current_resp
        
        results = fetch_rainfall_data("FAKE_KEY")
        # Ensure errors are handled gracefully
        self.assertIn("error", results["Delhi"]["real_time"])

if __name__ == "__main__":
    unittest.main()
