import unittest
from recommendation_engine import get_recommendation

class TestRecommendationEngine(unittest.TestCase):
    def test_high_risk(self):
        self.assertEqual(
            get_recommendation("High"),
            "Recommend pump deployment and drain cleaning."
        )

    def test_moderate_risk(self):
        self.assertEqual(
            get_recommendation("Moderate"),
            "Suggest monitoring."
        )

    def test_low_risk(self):
        self.assertEqual(
            get_recommendation("Low"),
            "Indicate safe conditions."
        )

    def test_case_insensitivity(self):
        self.assertEqual(
            get_recommendation("high"),
            "Recommend pump deployment and drain cleaning."
        )
        self.assertEqual(
            get_recommendation("MODERATE"),
            "Suggest monitoring."
        )

    def test_invalid_risk(self):
        self.assertEqual(
            get_recommendation("Unknown"),
            "Status indeterminate; follow standard city protocols."
        )

if __name__ == "__main__":
    unittest.main()
