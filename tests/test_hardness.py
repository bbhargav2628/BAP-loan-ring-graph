"""Hardness Gate: baseline & testcase corpus validation (Node 5)."""
from collections import Counter, defaultdict
import csv
import os
import sys
import unittest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

import run as pipeline_run  # noqa: E402

APPLICATIONS_CSV = os.path.join(ROOT_DIR, "testcases", "applications.csv")
LABELS_CSV = os.path.join(ROOT_DIR, "testcases", "labels.csv")


class TestHardnessGate(unittest.TestCase):
    def test_testcase_schema_window_and_ring_constraints(self):
        self.assertTrue(os.path.isfile(APPLICATIONS_CSV), "Missing testcases/applications.csv")
        self.assertTrue(os.path.isfile(LABELS_CSV), "Missing testcases/labels.csv")

        rows, stats = pipeline_run.load_applications(APPLICATIONS_CSV)
        n_rows = len(rows)
        self.assertGreaterEqual(n_rows, 1000)
        self.assertEqual(stats["duplicate_ids"], 0)
        self.assertEqual(stats["missing_app_ids"], 0)
        self.assertEqual(stats["invalid_ts"], 0)

        # 90-day window constraint
        min_ts = min(r["ts"] for r in rows if r["ts"] is not None)
        max_ts = max(r["ts"] for r in rows if r["ts"] is not None)
        self.assertLessEqual((max_ts - min_ts).days, 90)

        # Labels schema & fraud-rate bounds (2% - 10%, >= 3 rings, size >= 3)
        labels: dict[str, str] = {}
        ring_members: dict[str, list[str]] = defaultdict(list)
        with open(LABELS_CSV, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            self.assertEqual(reader.fieldnames, ["application_id", "ring_id"])
            for row in reader:
                aid = row["application_id"].strip()
                rid = row["ring_id"].strip()
                self.assertTrue(aid and rid)
                labels[aid] = rid
                ring_members[rid].append(aid)

        fraud_rate = len(labels) / n_rows
        self.assertGreaterEqual(fraud_rate, 0.02)
        self.assertLessEqual(fraud_rate, 0.10)
        self.assertGreaterEqual(len(ring_members), 3)
        for rid, members in ring_members.items():
            self.assertGreaterEqual(len(members), 3, f"Ring {rid} has fewer than 3 members")

    def test_hardness_not_trivially_solvable_by_single_device_id(self):
        """Ensure testcases include rings that cannot be solved by device_id alone."""
        rows, _ = pipeline_run.load_applications(APPLICATIONS_CSV)
        by_id = {r["application_id"]: r for r in rows}

        ring_members: dict[str, list[str]] = defaultdict(list)
        with open(LABELS_CSV, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                ring_members[row["ring_id"].strip()].append(row["application_id"].strip())

        non_device_rings = 0
        for rid, members in ring_members.items():
            dev_counts = Counter(by_id[m]["device_id"] for m in members if by_id[m]["device_id"])
            # If every member has a unique device_id, device-only linking misses the ring
            if max(dev_counts.values(), default=0) <= 1:
                non_device_rings += 1

        self.assertGreaterEqual(
            non_device_rings,
            3,
            "Hardness gate requires multiple rings without shared device_id",
        )

    def test_baseline_pipeline_runs_cleanly_and_deterministically(self):
        rows, _ = pipeline_run.load_applications(APPLICATIONS_CSV)
        model_dir = os.path.join(ROOT_DIR, "models")
        preds_a, metrics_a = pipeline_run.run_pipeline(rows, model_dir)
        preds_b, _ = pipeline_run.run_pipeline(rows, model_dir)

        self.assertEqual(len(preds_a), len(rows))
        self.assertEqual(preds_a, preds_b)
        self.assertGreater(metrics_a["rings"], 0)
        for _, score, _ in preds_a:
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)


if __name__ == "__main__":
    unittest.main()
