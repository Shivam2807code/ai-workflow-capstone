import os
import json
import tempfile
import unittest
import pandas as pd
from src.model import train_and_select_model, predict_revenue


class TestLogging(unittest.TestCase):
    def test_logs_written_to_isolated_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "sample.csv")
            df = pd.DataFrame(
                {
                    "country": ["United Kingdom"] * 50,
                    "date": pd.date_range("2025-01-01", periods=50),
                    "revenue": [150.0] * 50,
                    "purchases": [5] * 50,
                    "views": [100] * 50,
                }
            )
            df.to_csv(csv_path, index=False)

            train_and_select_model(
                data_path=csv_path, model_dir=tmpdir, log_dir=tmpdir
            )
            predict_revenue(country="all", model_dir=tmpdir, log_dir=tmpdir)

            train_log = os.path.join(tmpdir, "train.log")
            pred_log = os.path.join(tmpdir, "predict.log")
            self.assertTrue(os.path.exists(train_log))
            self.assertTrue(os.path.exists(pred_log))

            with open(pred_log, encoding="utf-8") as f:
                entry = json.loads(f.readline())
                self.assertIn("runtime_sec", entry)
                self.assertEqual(entry["country"], "all")
