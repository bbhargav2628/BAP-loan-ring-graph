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

    def test_zero_amount_excluded_from_soft_burst_buckets(self):
        apps = [
            fx._make_app(0, "Z1", pin_code="560001", ifsc="SBIN0001234", amount=0.0, ts_min=1000.0),
            fx._make_app(1, "Z2", pin_code="560001", ifsc="SBIN0001234", amount=0.0, ts_min=1005.0),
        ]
        self.assertEqual(er.build_soft_edges(apps), {})

    def test_same_dob_pin_bucket_respects_check_cap(self):
        apps = [
            fx._make_app(i, f"D{i:03d}", name_clean=f"user{i} x{i}", dob_days=727000, pin_code="560001")
            for i in range(400)
        ]
        _, elapsed_ms = fx.assert_latency_under(er.build_soft_edges, 1000.0, apps)
        self.assertLessEqual(elapsed_ms, 1000.0)

    def test_clustering_dense_soft_burst_preserved_and_bad_weight_safe(self):
        apps = [fx._make_app(k, f"B{k}", pin_code="600001") for k in range(6)]
        # Two hard-linked anchor nodes + 4 soft burst nodes with comp_soft_deg >= 3
        apps[0].sim_hash = apps[1].sim_hash = "s_pair"
        edges = {}
        for i in range(6):
            for j in range(i + 1, 6):
                edges[(i, j)] = fx.MockEdge(u=i, v=j, soft_types={"burst"}, weight=0.78)
        pruned = clustering.prune_identity_graph(apps, edges)
        scores = [0.90, 0.90, 0.40, 0.40, 0.40, 0.40]
        ring_ids, summaries = clustering.extract_rings(apps, pruned, scores)
        self.assertEqual(len(summaries), 1)
        self.assertTrue(all(r == "R001" for r in ring_ids))

        bad_edges = {(0, 1): fx.MockEdge(u=0, v=1, soft_types={"burst"}, weight="not_a_float")}  # type: ignore[arg-type]
        pruned_bad = clustering.prune_identity_graph(apps[:2], bad_edges)
        self.assertEqual(pruned_bad.kept_soft_edges, {})

    def test_explainer_pattern_labels_for_burner_and_burst_rings(self):
        # Burner SIM farm: 2 devices (6 apps each), 12 unique SIMs, 1 bridge payout (2 apps)
        burner = [
            fx._make_app(
                k, f"F{k:02d}",
                device_id="d_a" if k % 2 == 0 else "d_b",
                sim_hash=f"sim_{k}",
                payout_account_hash="p_bridge" if k < 2 else f"p_{k}",
                pin_code="560001",
                ifsc="SBIN0001234",
            )
            for k in range(12)
        ]
        d_burner = explainer._build_ring_dossier("R001", list(range(12)), burner, clustering.prune_identity_graph(burner, {}), [0.8] * 12)
        self.assertEqual(d_burner["pattern"], "SIM-Box / Device Farm")

        # Coordinated burst: 6 apps, 2 size-2 SIM bridges, dense burst soft links
        burst = [
            fx._make_app(k, f"C{k:02d}", sim_hash="s1" if k in (0, 1) else ("s2" if k in (2, 3) else f"su_{k}"), pin_code="560001", ifsc="HDFC0001234", amount=20000.0)
            for k in range(6)
        ]
        b_edges = {(i, j): fx.MockEdge(u=i, v=j, soft_types={"burst"}, weight=0.78) for i in range(6) for j in range(i + 1, 6)}
        d_burst = explainer._build_ring_dossier("R002", list(range(6)), burst, clustering.prune_identity_graph(burst, b_edges), [0.5] * 6)
        self.assertEqual(d_burst["pattern"], "Coordinated Velocity Burst")

    def test_ui_no_inline_oninput_and_dynamic_svg_width(self):
        ui_app = _load_ui_app()
        self.assertNotIn('oninput="renderList()"', ui_app.HTML_PAGE)
        self.assertIn("Math.max(640, apps.length * 46", ui_app.HTML_PAGE)
        self.assertIn("Entity-Resolution", ui_app.HTML_PAGE)
        self.assertIn("sortBy", ui_app.HTML_PAGE)

        # Verify P3 explainer fields: headline, recommended_action, counter_signal, strongest_entity_id
        apps = [
            fx._make_app(k, f"P{k:02d}", device_id=f"d_{k}", sim_hash=f"s_{k}", payout_account_hash="p_hub", name_clean=f"user{k} test")
            for k in range(5)
        ]
        pruned = clustering.prune_identity_graph(apps, {})
        dossier = explainer._build_ring_dossier("R001", list(range(5)), apps, pruned, [0.85] * 5)
        self.assertIn("5 applications", dossier["headline"])
        self.assertIn(dossier["recommended_action"], ("Escalate", "Hold for review"))
        self.assertTrue(dossier["counter_signal"])
        self.assertEqual(dossier["strongest_entity_id"], "payout:p_hub")

    def test_scores_csv_preserves_every_unique_app_id_with_bad_fields(self):
        with tempfile.TemporaryDirectory() as td:
            in_csv = os.path.join(td, "apps.csv")
            out_csv = os.path.join(td, "scores.csv")
            with open(in_csv, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(pipeline_run.REQUIRED_COLS)
                w.writerow(["APP_BAD_1", "not-a-ts", "Aarav", "bad-dob", "000000", "null", "NA", "-", "BADIFSC", "-500", "sms"])
                w.writerow(["APP_BAD_2", "2026-10-01T10:00:00Z", "Priya", "1995-05-05", "560001.0", "d_1", "s_1", "p_1", "HDFC0001234", "NaN", "web"])
                w.writerow(["APP_GOOD_3", "2026-10-01T11:00:00+05:30", "Rohan", "1991-02-03", "560001", "d_2", "s_2", "p_2", "SBIN0001234", "10000", "android"])
            old_argv = sys.argv
            try:
                sys.argv = ["run.py", "--input", in_csv, "--output", out_csv, "--model-dir", os.path.join(ROOT_DIR, "models")]
                pipeline_run.main()
            finally:
                sys.argv = old_argv

            with open(out_csv, encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, ["application_id", "fraud_score", "ring_id"])
                out_rows = list(reader)
            out_ids = [r["application_id"] for r in out_rows]
            self.assertEqual(sorted(out_ids), ["APP_BAD_1", "APP_BAD_2", "APP_GOOD_3"])
            self.assertEqual(len(out_ids), len(set(out_ids)))
            for r in out_rows:
                sc = float(r["fraud_score"])
                self.assertTrue(math.isfinite(sc) and 0.0 <= sc <= 1.0)


if __name__ == "__main__":
    unittest.main()
