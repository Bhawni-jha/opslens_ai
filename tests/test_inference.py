import unittest
from pathlib import Path

import joblib

from src.inference import predict_incident


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "opslens_v2.pkl"


class IncidentPredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = joblib.load(MODEL_PATH)

    def test_minor_request_can_be_classified_as_low(self):
        result = predict_incident(
            self.model,
            "Minor issue with email signature formatting."
        )

        self.assertEqual(result["priority"], "LOW")
        self.assertEqual(set(result["probabilities"]), {"HIGH", "LOW", "MEDIUM"})

    def test_low_cutoff_catches_low_even_when_medium_score_is_higher(self):
        class BorderlineModel:
            classes_ = ["high", "low", "medium"]

            def predict_proba(self, _):
                return [[0.30, 0.36, 0.34]]

        result = predict_incident(BorderlineModel(), "An incident description.")

        self.assertEqual(result["priority"], "LOW")
        self.assertEqual(result["confidence"], 0.36)

    def test_low_below_cutoff_falls_back_to_best_non_low_class(self):
        class BorderlineModel:
            classes_ = ["high", "low", "medium"]

            def predict_proba(self, _):
                return [[0.30, 0.34, 0.36]]

        result = predict_incident(BorderlineModel(), "An incident description.")

        self.assertEqual(result["priority"], "MEDIUM")

    def test_empty_incident_description_is_rejected(self):
        with self.assertRaises(ValueError):
            predict_incident(self.model, "   ")


if __name__ == "__main__":
    unittest.main()
