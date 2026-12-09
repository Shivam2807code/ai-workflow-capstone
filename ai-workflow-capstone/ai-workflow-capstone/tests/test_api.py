import unittest
from unittest.mock import patch
from src.app import app


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_health_endpoint(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)

    @patch("src.app.predict_revenue")
    def test_predict_endpoint_all_and_country(self, mock_predict):
        mock_predict.return_value = {
            "country": "all",
            "predicted_30d_revenue": 5200.0,
            "runtime_sec": 0.01,
        }
        res = self.client.get("/predict?country=all")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["country"], "all")

        mock_predict.return_value = {
            "country": "Germany",
            "predicted_30d_revenue": 1400.0,
            "runtime_sec": 0.01,
        }
        res_country = self.client.post(
            "/predict", json={"country": "Germany", "lag_30d": 1200}
        )
        self.assertEqual(res_country.status_code, 200)
        self.assertEqual(res_country.get_json()["country"], "Germany")
