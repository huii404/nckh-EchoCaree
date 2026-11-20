"""
Unit test kiểm thử mô-đun tổng hợp chỉ số đánh giá thực nghiệm (code/evaluation/).
"""

import json
import math
import tempfile
import unittest
from pathlib import Path

from evaluation import (
    compute_classification_metrics,
    run_all_benchmarks,
)


class TestEvaluationModule(unittest.TestCase):
    def test_compute_classification_metrics_zero_division_and_bounds(self):
        # Empty slice
        empty_res = compute_classification_metrics([], [])
        self.assertEqual(empty_res["precision"], 0.0)
        self.assertEqual(empty_res["recall"], 0.0)
        self.assertEqual(empty_res["f1_score"], 0.0)

        # Zero division
        zero_res = compute_classification_metrics([0, 0, 0], [0, 0, 0])
        self.assertEqual(zero_res["precision"], 0.0)
        self.assertEqual(zero_res["recall"], 0.0)
        self.assertEqual(zero_res["f1_score"], 0.0)

        # Perfect positive
        perfect = compute_classification_metrics([1, 1], [1, 1])
        self.assertEqual(perfect["precision"], 1.0)
        self.assertEqual(perfect["recall"], 1.0)
        self.assertEqual(perfect["f1_score"], 1.0)

        # All false positive
        fp_only = compute_classification_metrics([0, 0], [1, 1])
        self.assertEqual(fp_only["f1_score"], 0.0)

        # All false negative
        fn_only = compute_classification_metrics([1, 1], [0, 0])
        self.assertEqual(fn_only["f1_score"], 0.0)

    def test_run_all_benchmarks_covers_four_groups_and_exports_files(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            summary = run_all_benchmarks(output_dir=tmp_path)

            self.assertIn("groups", summary)
            self.assertEqual(len(summary["groups"]), 4)

            group_keys = [g["group"] for g in summary["groups"]]
            for expected in ("map_vision", "medicine", "lifestyle", "voice"):
                self.assertIn(expected, group_keys)

            for g in summary["groups"]:
                p = g["precision"]
                r = g["recall"]
                f1 = g["f1_score"]
                lat = g["latency_ms"]
                self.assertTrue(0.0 <= p <= 1.0)
                self.assertTrue(0.0 <= r <= 1.0)
                self.assertTrue(0.0 <= f1 <= 1.0)
                self.assertGreaterEqual(lat, 0.0)
                if p + r > 0:
                    expected_f1 = (2.0 * p * r) / (p + r)
                    self.assertAlmostEqual(f1, expected_f1, delta=1e-2)

            json_file = tmp_path / "evaluation_summary.json"
            md_file = tmp_path / "evaluation_summary.md"
            self.assertTrue(json_file.exists())
            self.assertTrue(md_file.exists())

            md_content = md_file.read_text(encoding="utf-8").lower()
            self.assertIn("precision", md_content)
            self.assertIn("recall", md_content)
            self.assertIn("f1", md_content)


if __name__ == "__main__":
    unittest.main()
