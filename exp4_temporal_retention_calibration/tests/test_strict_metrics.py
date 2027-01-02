import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from strict_metrics import (contiguous_events, evaluate_shared_event, forward_scores,
                            internal_partitions, overlap_ids)


class StrictMetricTests(unittest.TestCase):
    def test_figure4_exact_indices(self):
        starts = np.arange(113) * 32
        ids = overlap_ids(starts, 512, 1124, 1636)
        self.assertEqual(len(ids), 32)
        self.assertEqual((ids[0], ids[-1]), (20, 51))
        tail = ids[len(ids) // 2:]
        self.assertEqual(len(tail), 16)
        self.assertTrue(np.all(starts[tail] + 512 >= 1636))
        internal, head, tail = internal_partitions(starts, 512, 1124, 1636)
        self.assertEqual((len(internal), len(head), len(tail)), (16, 8, 8))
        self.assertEqual((internal[0], internal[-1]), (20, 35))

    def test_forward_has_no_backfill(self):
        scores = np.array([2.0, 100.0])
        availability = np.array([32, 64])
        mapped, source = forward_scores(scores, availability, 70)
        self.assertEqual(source[31], -1)
        self.assertTrue(np.isnan(mapped[31]))
        self.assertEqual(mapped[32], 2.0)
        self.assertEqual(mapped[63], 2.0)
        self.assertEqual(mapped[64], 100.0)

    def test_no_valid_support_is_nan_not_zero(self):
        starts = np.arange(10) * 32
        labels = np.zeros(1024, dtype=int)
        labels[100:110] = 1
        valid = np.zeros(10, dtype=bool)
        rows, _ = evaluate_shared_event(starts, labels, 100, 110,
                                        {"rolling": np.ones(10)}, {"rolling": 0.5}, valid, 32)
        self.assertTrue(all(r["status"] == "not_evaluable" for r in rows))
        self.assertTrue(all(np.isnan(r["value"]) for r in rows))

    def test_true_midpoint_and_odd_point_split(self):
        starts = np.array([0, 10, 20, 30, 40, 50])
        labels = np.zeros(100, dtype=int)
        labels[20:35] = 1
        scores = np.arange(6, dtype=float)
        valid = np.ones(6, dtype=bool)
        rows, eligibility = evaluate_shared_event(starts, labels, 20, 35,
                                                  {"p": scores}, {"p": 2.5}, valid, 10)
        self.assertEqual(eligibility["event_midpoint"], 27.5)
        self.assertEqual(eligibility["n_forward_head_points"], 8)
        self.assertEqual(eligibility["n_forward_tail_points"], 7)
        by_metric = {r["metric"]: r for r in rows}
        self.assertEqual(by_metric["event_internal_head"]["n_evaluable"], 0)
        self.assertEqual(by_metric["event_internal_tail"]["n_evaluable"], 1)

    def test_contiguous_half_open_events(self):
        labels = np.array([0, 1, 1, 0, 1, 0])
        self.assertEqual(contiguous_events(labels), [(1, 3), (4, 5)])


if __name__ == "__main__":
    unittest.main()
