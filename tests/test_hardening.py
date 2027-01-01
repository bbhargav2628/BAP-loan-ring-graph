"""Regression & hardening unit tests covering all P0/P1 audit fixes."""
import csv
import importlib.util
import math
import os
import sys
import tempfile
import unittest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(ROOT_DIR, "src")
UI_DIR = os.path.join(ROOT_DIR, "ui")
for p in (ROOT_DIR, SRC_DIR, os.path.dirname(__file__)):
    if p not in sys.path:
        sys.path.insert(0, p)

import clustering  # noqa: E402
import entity_resolution as er  # noqa: E402
import explainer  # noqa: E402
import fixtures as fx  # noqa: E402
import lofo_eval  # noqa: E402
import run as pipeline_run  # noqa: E402
import scorer  # noqa: E402
import temporal_features  # noqa: E402


def _load_ui_app():
    spec = importlib.util.spec_from_file_location("ui_app", os.path.join(UI_DIR, "app.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class TestAuditHardening(unittest.TestCase):
    def test_phonetic_qh_kh_equivalence(self):
        self.assertEqual(er.phonetic_name_key("farhan khan"), er.phonetic_name_key("pharhan qhan"))
        self.assertEqual(er.phonetic_name_key("zeeshan shaikh"), er.phonetic_name_key("jisan saik"))

    def test_entity_resolution_non_finite_and_bool_safety(self):
        self.assertIsNone(er.parse_utc_minutes(float("nan")))
        self.assertIsNone(er.parse_utc_minutes(float("inf")))
        self.assertIsNone(er.parse_utc_minutes(True))
        apps = [
            fx._make_app(0, "N1", ts_min=float("nan"), amount=float("nan"), pin_code="560001", ifsc="SBIN0001234"),
            fx._make_app(1, "N2", ts_min=float("inf"), amount=float("inf"), pin_code="560001", ifsc="SBIN0001234"),
        ]
        self.assertEqual(er.build_soft_edges(apps), {})

    def test_entity_resolution_mega_bucket_order_invariance(self):
        rows_fwd = [{"application_id": f"M{i:03d}", "device_id": "d_mega"} for i in range(110)]
        rows_rev = list(reversed(rows_fwd))
        _, ef = er.build_identity_graph(rows_fwd)
        _, er_edges = er.build_identity_graph(rows_rev)
        pairs_fwd = {tuple(sorted((rows_fwd[u]["application_id"], rows_fwd[v]["application_id"]))) for u, v in ef}
        pairs_rev = {tuple(sorted((rows_rev[u]["application_id"], rows_rev[v]["application_id"]))) for u, v in er_edges}
        self.assertEqual(pairs_fwd, pairs_rev)

    def test_run_ingest_nulls_invalid_pin_ifsc_and_zero_amount(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "bad.csv")
            with open(p, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(pipeline_run.REQUIRED_COLS)
                w.writerow(["A1", "2026-10-01T10:00:00", "Aarav Sharma", "1990-01-01", "XXXXXX", "d1", "s1", "p1", "BADIFSC", "0.0", "android"])
                w.writerow(["A2", "2026-10-01T10:05:00", "Aarav Sharma", "1990-01-01", "XXXXXX", "d2", "s2", "p2", "BADIFSC", "-100", "android"])
            rows, stats = pipeline_run.load_applications(p)
            self.assertEqual(stats["invalid_pin"], 2)
            self.assertEqual(stats["invalid_ifsc"], 2)
            self.assertEqual(stats["invalid_amount"], 2)
            for r in rows:
                self.assertIsNone(r["pin_code"])
                self.assertIsNone(r["ifsc"])
                self.assertIsNone(r["amount"])
            self.assertEqual(er.build_soft_edges(pipeline_run.to_app_records(rows)), {})

    def test_normalize_soft_edges_drops_nan_and_does_not_mutate_input(self):
        apps = [fx._make_app(0, "E0"), fx._make_app(1, "E1")]
        bad_edge = er.EdgeData(u=1, v=0, soft_types={"burst"}, weight=float("nan"))
        good_edge = er.EdgeData(u=1, v=0, soft_types={"burst"}, weight=0.80)
        self.assertEqual(pipeline_run._normalize_soft_edges({(1, 0): bad_edge}, apps), {})
        norm = pipeline_run._normalize_soft_edges({(1, 0): good_edge}, apps)
        self.assertIn((0, 1), norm)
        self.assertEqual((good_edge.u, good_edge.v), (1, 0))

    def test_temporal_features_tie_order_invariance_and_nan_safety(self):
        apps = [
            fx._make_app(0, "T1", ts_min=1000.0, pin_code="560001", ifsc="SBIN0001234", amount=10000.0),
            fx._make_app(1, "T2", ts_min=1000.0, pin_code="560001", ifsc="SBIN0001234", amount=float("nan")),
            fx._make_app(2, "T3", ts_min=float("nan"), pin_code="400001", ifsc="SBIN0001234", amount=float("inf")),
        ]
        pruned = clustering.prune_identity_graph(apps, {})
        tf = temporal_features.extract_temporal_features(apps, pruned)
        self.assertEqual(tf[0]["pin_vel_15m"], 1.0)
        self.assertEqual(tf[1]["pin_vel_15m"], 1.0)
        self.assertEqual(tf[0]["pin_gap_burst"], tf[1]["pin_gap_burst"])
        for d in tf:
            for k, v in d.items():
                self.assertTrue(math.isfinite(v), f"Non-finite {k}: {v}")

    def test_scorer_nan_inf_and_corrupt_model_fallback(self):
        nan_row = {"comp_size": float("nan"), "active_hard_types_count": float("inf")}
        s = scorer.compute_unsupervised_score(nan_row, 100)
        self.assertTrue(math.isfinite(s) and 0.0 <= s <= 1.0)

        tree = {"feature": "x", "threshold": 1.0, "missing_left": True, "left": 2.0, "right": 5.0}
        self.assertEqual(scorer.eval_tree(tree, {"x": float("inf")}), 2.0)
        self.assertEqual(scorer.eval_tree(tree, {"x": float("nan")}), 2.0)

        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, scorer.GRAPH_ONLY_MODEL), "w", encoding="utf-8") as f:
                f.write("{corrupt json")
            self.assertIsNone(scorer.load_json_model(td, has_temp=False))

    def test_lofo_eval_one_to_one_matching_and_recall_at_fpr(self):
        true_rings = {"T1": {"1", "2", "3", "4"}, "T2": {"5", "6", "7", "8"}}
        pred_rings = {"P1": {"1", "2", "3", "4", "5", "6", "7", "8"}}
        res = lofo_eval.evaluate_ring_matching(true_rings, pred_rings, jaccard_threshold=0.5)
        self.assertEqual(res["matched_rings"], 1)
        self.assertLessEqual(res["ring_precision"], 1.0)
        self.assertEqual(res["ring_recall"], 0.5)

        y_true = [1] * 10 + [0] * 100
        y_score = [0.99] * 8 + [0.50, 0.40] + [0.80, 0.70] + [0.10] * 98
        self.assertAlmostEqual(lofo_eval.compute_recall_at_fpr(y_true, y_score, max_fpr=0.02), 1.0)

    def test_explainer_and_ui_xss_escaping(self):
        self.assertEqual(explainer._ts_iso(float("nan")), "unknown")
        self.assertEqual(explainer._ts_iso(float("inf")), "unknown")

        ui_app = _load_ui_app()
        xss_payload = {
            "total_applications": 1,
            "total_rings": 1,
            "total_flagged_apps": 1,
            "total_exposure_inr": 1000.0,
            "rings": [
                {
                    "ring_id": "</script><img src=x onerror=alert(1)>",
                    "pattern": "<script>alert(2)</script>",
                    "size": 1,
                    "total_amount_inr": 1000.0,
                    "median_score": 0.9,
                    "span_hours": 1.0,
                    "peak_24h_count": 1,
                    "time_start_iso": "2026-10-01T00:00:00Z",
                    "time_end_iso": "2026-10-01T01:00:00Z",
                    "top_reasons": ["<b>inject</b>"],
                    "nodes": [],
                    "edges": [],
                    "timeline": [],
                }
            ],
        }
        html = ui_app.render_dashboard_html(xss_payload)
        self.assertNotIn("</script><img", html)
        self.assertIn("\\u003c/script\\u003e", html)
        self.assertIn("escHtml(", html)

    def test_no_duplicate_root_shadow_files(self):
        for name in ("app.py", "explainer.py", "temporal_features.py"):
            self.assertFalse(
                os.path.exists(os.path.join(ROOT_DIR, name)),
                f"Duplicate root file {name} should be removed",
            )


if __name__ == "__main__":
    unittest.main()
