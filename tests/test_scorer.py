import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import clustering  # noqa: E402
import fixtures as fx  # noqa: E402
import graph_features  # noqa: E402
import scorer  # noqa: E402


class TestScorer(unittest.TestCase):
    def test_combined_fixture_ordering_and_tie_freeness(self):
        apps, edges, _ = fx.build_combined_fixture()
        pruned = clustering.prune_identity_graph(apps, edges)
        gf = graph_features.extract_graph_features(apps, pruned)
        app_ids = [a.application_id for a in apps]

        scores, elapsed_ms = fx.assert_latency_under(
            scorer.predict_fraud_scores, 100.0, app_ids, gf, None, "nonexistent_models"
        )
        fx.assert_tie_free(scores, min_unique_ratio=1.0)
        by_id = dict(zip(app_ids, scores))

        # Benign singleton, pruned kiosk leaf, and null row stay near zero
        self.assertLess(by_id["S1_01"], 0.01)
        self.assertLess(by_id["S6_01"], 0.01)
        self.assertLess(by_id["S8_01"], 0.01)

        # Every true ring clearly outranks the benign size-2 household pair
        for ring_member in ("S3_01", "S4A_01", "S4B_01", "S5A_01", "S7_01"):
            self.assertGreater(
                by_id[ring_member],
                by_id["S2_01"] + 0.15,
                f"{ring_member} ({by_id[ring_member]:.4f}) did not clear S2_01 ({by_id['S2_01']:.4f})",
            )

        # Soft-only dense clique must NOT outrank strong multi-device hard-bridged ring (S5A)
        self.assertGreater(by_id["S5A_01"], by_id["S7_01"])
        # Dense hard device+payout ring ranks highest
        self.assertGreater(by_id["S3_01"], by_id["S5A_01"])
        self.assertGreater(by_id["S3_01"], by_id["S4A_01"])

        # Determinism check
        second = scorer.predict_fraud_scores(app_ids, gf, None, "nonexistent_models")
        self.assertEqual(scores, second)
        print(
            f"\nScorer fixture OK ({elapsed_ms:.2f} ms): "
            f"S1={by_id['S1_01']:.3f} S2={by_id['S2_01']:.3f} S6={by_id['S6_01']:.3f} "
            f"S4A={by_id['S4A_01']:.3f} S7={by_id['S7_01']:.3f} S5A={by_id['S5A_01']:.3f} S3={by_id['S3_01']:.3f}"
        )

    def test_zero_fraud_dataset_stays_low(self):
        # 100 clean singletons + 5 benign household pairs (0% fraud)
        apps = [fx._make_app(i, f"B{i:03d}") for i in range(100)]
        for k in range(5):
            a = 100 + 2 * k
            apps.append(fx._make_app(a, f"H{k}A", device_id=f"d_h{k}", ts_min=fx._BASE_MIN))
            apps.append(fx._make_app(a + 1, f"H{k}B", device_id=f"d_h{k}", ts_min=fx._BASE_MIN + 20 * 1440))
        pruned = clustering.prune_identity_graph(apps, {})
        gf = graph_features.extract_graph_features(apps, pruned)
        app_ids = [a.application_id for a in apps]
        scores = scorer.predict_fraud_scores(app_ids, gf, None, "nonexistent_models")
        self.assertLess(max(scores), 0.25)

    def test_json_gbdt_selection_and_noisy_or_rescue(self):
        apps, edges, _ = fx.build_combined_fixture()
        pruned = clustering.prune_identity_graph(apps, edges)
        gf = graph_features.extract_graph_features(apps, pruned)
        app_ids = [a.application_id for a in apps]
        s7_idx = next(a.idx for a in apps if a.application_id == "S7_01")

        # Tiny mock model blind to soft-only rings (returns low p_sup ~0.047 when hard_types == 0)
        graph_only = {
            "model_type": "gbdt_json",
            "base_score": -3.0,
            "learning_rate": 1.0,
            "platt": {"a": 1.0, "b": 0.0},
            "beta": 0.50,
            "trees": [
                {
                    "feature": "active_hard_types_count",
                    "threshold": 0.5,
                    "missing_left": True,
                    "left": 0.0,
                    "right": 5.0,
                }
            ],
        }
        # graph_plus_temp always fires high when vel_1h > 0.5 (tests model auto-selection)
        graph_plus_temp = {
            "model_type": "gbdt_json",
            "base_score": 0.0,
            "learning_rate": 1.0,
            "platt": {"a": 1.0, "b": 0.0},
            "beta": 0.45,
            "trees": [
                {
                    "feature": "vel_1h",
                    "threshold": 0.5,
                    "missing_left": True,
                    "left": -3.0,
                    "right": 4.0,
                }
            ],
        }

        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, scorer.GRAPH_ONLY_MODEL), "w", encoding="utf-8") as f:
                json.dump(graph_only, f)
            with open(os.path.join(td, scorer.GRAPH_PLUS_TEMP_MODEL), "w", encoding="utf-8") as f:
                json.dump(graph_plus_temp, f)

            # Without temporal features -> selects graph_only; noisy-OR rescues S7_01 above p_sup=0.047
            no_temp_scores = scorer.predict_fraud_scores(app_ids, gf, None, td)
            s_unsup_s7 = scorer.compute_unsupervised_score(gf[s7_idx], len(apps))
            expected_or = 1.0 - (1.0 - scorer._sigmoid(-3.0)) * (1.0 - 0.50 * s_unsup_s7)
            self.assertAlmostEqual(no_temp_scores[s7_idx], expected_or * 0.999, places=3)
            self.assertGreater(no_temp_scores[s7_idx], scorer._sigmoid(-3.0) + 0.15)

            # With temporal features -> selects graph_plus_temp
            tf = fx.build_mock_temporal_features(apps)
            tf[s7_idx]["vel_1h"] = 1.0
            with_temp_scores = scorer.predict_fraud_scores(app_ids, gf, tf, td)
            self.assertGreater(with_temp_scores[s7_idx], 0.95)

            # Saturated clones remain tie-free and <= 1.0
            clone_gf = [dict(gf[s7_idx]), dict(gf[s7_idx])]
            clone_scores = scorer.predict_fraud_scores(
                ["CLONE_A", "CLONE_B"], clone_gf, [{"vel_1h": 10.0}, {"vel_1h": 10.0}], td
            )
            fx.assert_tie_free(clone_scores, min_unique_ratio=1.0)
            self.assertNotEqual(scorer.format_score(clone_scores[0]), scorer.format_score(clone_scores[1]))

    def test_5k_scale_latency(self):
        apps = [fx._make_app(i, f"A{i:05d}") for i in range(5000)]
        pruned = clustering.prune_identity_graph(apps, {})
        gf = graph_features.extract_graph_features(apps, pruned)
        app_ids = [a.application_id for a in apps]
        scores, elapsed_ms = fx.assert_latency_under(
            scorer.predict_fraud_scores, 500.0, app_ids, gf, None, "nonexistent_models"
        )
        fx.assert_tie_free(scores, min_unique_ratio=1.0)
        print(f"Scorer 5k scale test passed (100% unique) in {elapsed_ms:.2f} ms")

    def test_payout_pair_outranks_calm_five_person_family_device(self):
        # S3: 5-person honest family sharing 1 phone 14 days apart, same PIN, unique payouts/names
        apps = [
            fx._make_app(
                k, f"FAM_{k}",
                device_id="d_family5",
                pin_code="560001",
                name_clean=f"member{k} sharma",
                ts_min=fx._BASE_MIN + k * 14 * 1440,
            )
            for k in range(5)
        ]
        # S4: 2 unrelated applicants sharing 1 payout_account_hash across different devices & PINs
        apps.append(
            fx._make_app(5, "MULE_A", payout_account_hash="p_mule_pair", pin_code="400001", name_clean="ravi verma")
        )
        apps.append(
            fx._make_app(6, "MULE_B", payout_account_hash="p_mule_pair", pin_code="700001", name_clean="neha gupta")
        )
        pruned = clustering.prune_identity_graph(apps, {})
        gf = graph_features.extract_graph_features(apps, pruned)
        scores = scorer.predict_fraud_scores([a.application_id for a in apps], gf, None, "nonexistent_models")
        by_id = dict(zip([a.application_id for a in apps], scores))

        # Payout pair must decisively outrank calm 5-person family phone share
        self.assertGreater(by_id["MULE_A"], by_id["FAM_0"] + 0.25)
        self.assertGreater(by_id["MULE_B"], by_id["FAM_0"] + 0.25)
        # Calm family must NOT be emitted as a ring (even with model OFF)
        ring_ids, summaries = clustering.extract_rings(apps, pruned, scores)
        self.assertEqual(summaries, [])
        self.assertTrue(all(r == "" for r in ring_ids))

    def test_uncorroborated_salary_day_burst_not_emitted_as_ring(self):
        # S7: 12 unrelated borrowers, same PIN/IFSC/amount within 1h, zero shared hard IDs or name/DOB links
        apps = [
            fx._make_app(k, f"SAL_{k:02d}", pin_code="560001", ifsc="HDFC0001234", amount=20000.0, ts_min=fx._BASE_MIN + k * 5)
            for k in range(12)
        ]
        edges = {
            (i, j): fx.MockEdge(u=i, v=j, soft_types={"burst"}, weight=0.78)
            for i in range(12) for j in range(i + 1, 12)
        }
        pruned = clustering.prune_identity_graph(apps, edges)
        gf = graph_features.extract_graph_features(apps, pruned)
        scores = scorer.predict_fraud_scores([a.application_id for a in apps], gf, None, "nonexistent_models")
        _, summaries = clustering.extract_rings(apps, pruned, scores)
        self.assertEqual(summaries, [])

    def test_strong_unsupervised_anomaly_not_crushed_by_conservative_model(self):
        # Simulate a conservative model outputting p_sup ~ 0.01 on an unseen scattered-PIN farm (s_unsup >= 0.70).
        apps = [
            fx._make_app(
                k, f"SF_{k:02d}",
                device_id="d_unseen_farm",
                pin_code=f"{100001 + k * 50000:06d}"[:6],
                dob_days=fx._BASE_DOB + k * 240,
                ts_min=fx._BASE_MIN + k * 3 * 1440,
            )
            for k in range(14)
        ]
        pruned = clustering.prune_identity_graph(apps, {})
        gf = graph_features.extract_graph_features(apps, pruned)
        s_unsup = scorer.compute_unsupervised_score(gf[0], len(apps))
        self.assertGreaterEqual(s_unsup, 0.70)

        import json, os, tempfile
        with tempfile.TemporaryDirectory() as td:
            conservative = {
                "model_type": "gbdt_json",
                "base_score": -5.0,
                "learning_rate": 0.1,
                "platt": {"a": 1.0, "b": 0.0},
                "beta": 0.35,
                "trees": [],
            }
            with open(os.path.join(td, scorer.GRAPH_ONLY_MODEL), "w", encoding="utf-8") as f:
                json.dump(conservative, f)
            scores = scorer.predict_fraud_scores([a.application_id for a in apps], gf, None, model_dir=td)
        self.assertGreaterEqual(min(scores), 0.55)
        _, summaries = clustering.extract_rings(apps, pruned, scores)
        self.assertEqual(len(summaries), 1)


if __name__ == "__main__":
    unittest.main()
