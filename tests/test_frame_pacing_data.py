"""Offline evidence integrity. Passing this suite is not a benchmark pass."""
import json
import math
import unittest
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1] / "runs" / "dst_frame_pacing_768736.json"


class FramePacingData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(BASELINE.read_text(encoding="utf-8"))

    def test_windows_partition_each_run(self):
        setup = self.data["density_setup"]
        views = setup["view_order"]
        self.assertEqual(views, ["2", "4", "3", "7", "6"])
        cases = self.data["density"]
        self.assertEqual(len(cases), 10)
        self.assertEqual(len({r["id"] for r in cases}), 10)
        self.assertEqual(sum(r["windows"]["all"]["frames"] for r in cases), 146339)
        for row in cases:
            with self.subTest(run=row["id"]):
                windows = row["windows"]
                self.assertEqual(set(windows), {*views, "all"})
                for field in ("frames", "network_over_1ms"):
                    self.assertEqual(sum(windows[v][field] for v in views), windows["all"][field])
                for i in range(3):
                    peak = max(windows[v]["peak_ms"][i] for v in views)
                    self.assertEqual(peak, windows["all"]["peak_ms"][i])

    def test_recompute_low_and_strict_decisions(self):
        setup = self.data["density_setup"]
        self.assertEqual(setup["clock_order"], ["main", "swap", "gpuComplete"])
        self.assertEqual(setup["strict_tail_us_lt"], 5000)
        passing_views = 0
        for row in self.data["density"]:
            decisions = []
            for view, w in row["windows"].items():
                with self.subTest(run=row["id"], view=view):
                    self.assertGreater(w["frames"], 0)
                    self.assertEqual(w["tail_frames"], (w["frames"] + 99) // 100)
                    for key in ("tail_mean_us", "low_fps", "avg_fps", "peak_ms", "p99_ms"):
                        self.assertEqual(len(w[key]), 3)
                        self.assertTrue(all(math.isfinite(n) and n > 0 for n in w[key]))
                    for i, us in enumerate(w["tail_mean_us"]):
                        self.assertAlmostEqual(1e6 / us, w["low_fps"][i], delta=0.005)
                        self.assertLessEqual(w["low_fps"][i], w["avg_fps"][i])
                        self.assertLessEqual(w["p99_ms"][i], w["peak_ms"][i])
                    decision = max(w["tail_mean_us"]) < setup["strict_tail_us_lt"]
                    self.assertIs(w["strict"], decision)
                    decisions.append(decision)
                    passing_views += int(view != "all" and decision)
            self.assertEqual(row["status"], "PASS" if all(decisions) else "FAIL")
            self.assertEqual(row["status"], "FAIL")
        self.assertEqual(passing_views, 4)

    def test_movement_and_inconclusive_cases(self):
        motion = self.data["motion"]
        self.assertEqual(len(motion), 3)
        self.assertEqual({r["target_fps"]: r["strict"] for r in motion},
                         {144: False, 165: True, 240: False})
        for row in motion:
            self.assertEqual(row["turns"], 17)
            self.assertEqual(row["carried"], row["turns"])
            self.assertEqual(row["unchanged"], 0)
            # A peak violation is sufficient to reject, never sufficient to certify.
            if max(row["actor_peak_ms"], row["draw_peak_ms"]) >= 10:
                self.assertFalse(row["strict"])
        excluded = self.data["excluded"]
        self.assertEqual(len(excluded), 3)
        for row in excluded:
            self.assertEqual(row["status"], "UNKNOWN")
            if row["reason"] == "insufficient_parent_samples":
                self.assertLessEqual(row["parent_samples"], 30000)
            else:
                self.assertEqual(row["reason"], "skeleton_ownership_unresolved")
                self.assertGreater(row["skeleton_streams"], row["actor_streams"])

    def test_affinity_effect_changes_sign(self):
        pairs = self.data["affinity_pairs"]
        self.assertEqual(len(pairs), 5)
        self.assertEqual(len({p[k] for p in pairs for k in ("a", "b")}), 10)
        for hz, sign in ((144, -1), (240, 1)):
            warm = [p for p in pairs if p["hz"] == hz and p["start"] == "warm"]
            self.assertEqual(len(warm), 2)
            self.assertTrue(all(sign * p["draw_peak_delta_ms"] > 0 for p in warm))
        cold, = (p for p in pairs if p["start"] == "cold")
        self.assertFalse(cold["both_passed"])
        self.assertGreater(cold["draw_peak_delta_ms"], 0)
