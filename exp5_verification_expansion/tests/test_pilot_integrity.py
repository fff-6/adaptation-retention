import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]


class PilotIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = pd.read_csv(EXP / "PILOT" / "PILOT_STREAM_LEVEL_RESULTS.csv")

    def test_factorial_counts(self):
        params = pd.read_csv(EXP / "data" / "STREAM_GENERATION_PARAMETERS.csv")
        self.assertEqual(len(params), 540)
        self.assertEqual(params.stream_id.nunique(), 540)
        self.assertEqual(params.seed.nunique(), 540)
        self.assertEqual(int(params.robustness_selected.sum()), 108)
        counts = params.groupby(["duration", "strength", "background", "anomaly_shape"]).size()
        self.assertEqual(len(counts), 54)
        self.assertTrue((counts == 10).all())

    def test_pilot_queries_and_strict_evaluability(self):
        d = self.results
        self.assertEqual(len(d), 87)
        self.assertTrue((d[d.arm == "A_no_verification"].actual_queries == 0).all())
        self.assertTrue(d.event_internal_evaluable.all())
        self.assertTrue(d.event_internal_tail.notna().all())
        self.assertTrue(d.forward_point_tail.notna().all())
        for (_, _, budget), group in d.groupby(["experiment", "stream_id", "B"]):
            b = group[group.arm == "B_verification_no_propagation"].iloc[0]
            c = group[group.arm == "C_matched_query_propagation"].iloc[0]
            self.assertEqual(b.actual_queries, c.actual_queries)
            self.assertEqual(b.query_candidate_indices, c.query_candidate_indices)
            self.assertEqual(b.scheduled_query_opportunities, c.scheduled_query_opportunities)

    def test_npz_is_safe_and_causal(self):
        for path in (EXP / "trajectories").glob("pilot_*/*/*.npz"):
            with np.load(path, allow_pickle=False) as d:
                self.assertEqual(set(d.files), {"windows", "decisions", "metadata"})
                windows = pd.DataFrame(d["windows"])
                self.assertTrue(np.all(windows.score_available_at == windows.start + 512))
                self.assertTrue(np.all(windows.end_inclusive == windows.start + 511))
                json.loads(str(d["metadata"]))

    def test_vus_equivalence(self):
        check = pd.read_csv(EXP / "PILOT" / "VUS_EQUIVALENCE.csv")
        self.assertLess(check.absolute_error.max(), 1e-10)

    def test_no_verification_effect_in_a(self):
        a = self.results[self.results.arm == "A_no_verification"]
        self.assertTrue((a.actual_queries == 0).all())
        self.assertTrue((a.propagation_matched_windows == 0).all())


if __name__ == "__main__":
    unittest.main()
