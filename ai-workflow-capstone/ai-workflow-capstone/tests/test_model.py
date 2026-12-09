import os
import tempfile
import unittest
import pandas as pd
from src.model import train_and_select_model, predict_revenue


class TestModel(unittest.TestCase):
    def test_train_and_predict_isolated(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "sample.csv")
            dates = pd.date_range("2025-01-01", periods=60)
            df = pd.DataFrame(
                {
                    "country": [
                        "United Kingdom" if i % 2 == 0 else "EIRE" for i in range(60)
                    ],
                    "date": dates,
                    "revenue": [100 + i * 2 for i in range(60)],
                    "purchases": [10 for _ in range(60)],
                    "views": [200 for _ in range(60)],
                }
            )
            df.to_csv(csv_path, index=False)

            artifact = train_and_select_model(
                data_path=csv_path, model_dir=tmpdir, log_dir=tmpdir
            )
            self.assertIn("model", artifact)

            res_all = predict_revenue(country="all", model_dir=tmpdir, log_dir=tmpdir)
            res_uk = predict_revenue(
                country="United Kingdom", model_dir=tmpdir, log_dir=tmpdir
            )
            self.assertIn("predicted_30d_revenue", res_all)
            self.assertIn("predicted_30d_revenue", res_uk)
