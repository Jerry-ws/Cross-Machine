"""Audit the published two-stage predictions without rerunning training."""
import csv
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class PublishedAlarmTest(unittest.TestCase):
    def test_two_stage_keeps_source_binary_alarm(self):
        with (ROOT / "results/two_stage/predictions.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        groups = {}
        for row in rows:
            key = row["target"], row["seed"], row["row"]
            groups.setdefault(key, {})[row["method"]] = int(row["pred"])
        checked = 0
        for predictions in groups.values():
            if "source_only" not in predictions:
                continue
            for shots in (1, 5):
                method = f"two_stage_k{shots}"
                if method in predictions:
                    self.assertEqual(predictions[method] == 1, predictions["source_only"] == 1)
                    checked += 1
        self.assertGreater(checked, 1000)


if __name__ == "__main__":
    unittest.main()
