import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import clustering  # noqa: E402
import fixtures as fx  # noqa: E402
import graph_features  # noqa: E402


class TestGraphFeatures(unittest.TestCase):
    def test_combined_fixture_features(self):
        apps, edges, _ = fx.build_combined_fixture()
        pruned = clustering.prune_identity_graph(apps, edges)
        feats, elapsed_ms = fx.assert_latency_under(
            graph_features.extract_graph_features, 100.0, apps, pruned
        )
        self.assertEqual(len(feats), len(apps))

        by_id = {apps[i].application_id: feats[i] for i in range(len(apps))}

        # Every feature value must be finite float
        for aid, fd in by_id.items():
            for k, v in fd.items():
                self.assertTrue(math.isfinite(v), f"Non-finite {k} on {aid}: {v}")

        # Benign singleton: comp_size=1, no active hard/soft links
        self.assertEqual(by_id["S1_01"]["comp_size"], 1.0)
        self.assertEqual(by_id["S1_01"]["active_hard_types_count"], 0.0)

        # Benign household pair: comp_size=2, 1 hard type, pair_overlap_max=1
        self.assertEqual(by_id["S2_01"]["comp_size"], 2.0)
        self.assertEqual(by_id["S2_01"]["active_hard_types_count"], 1.0)
        self.assertEqual(by_id["S2_01"]["pair_overlap_max"], 1.0)

        # Dense hard ring: comp_size=5, 2 active hard types, pair_overlap_max=5
        self.assertEqual(by_id["S3_01"]["comp_size"], 5.0)
        self.assertEqual(by_id["S3_01"]["active_hard_types_count"], 2.0)
        self.assertEqual(by_id["S3_01"]["pair_overlap_max"], 5.0)
        self.assertEqual(by_id["S3_01"]["device_unique_sims"], 5.0)

        # Pruned kiosk leaf keeps raw_device_bucket_size=20; device fan-out drops to 0, pair_overlap_max=1 (own sim+payout)
        self.assertEqual(by_id["S6_01"]["attached_to_kiosk_device"], 1.0)
        self.assertEqual(by_id["S6_01"]["raw_device_bucket_size"], 20.0)
        self.assertEqual(by_id["S6_01"]["comp_size"], 1.0)
        self.assertEqual(by_id["S6_01"]["device_unique_sims"], 0.0)
        self.assertEqual(by_id["S6_01"]["pair_overlap_max"], 1.0)

        # Soft-only dense clique ring: soft_clustering_coeff=1.0, comp_soft_density=1.0
        self.assertEqual(by_id["S7_01"]["comp_size"], 5.0)
        self.assertAlmostEqual(by_id["S7_01"]["soft_clustering_coeff"], 1.0)
        self.assertAlmostEqual(by_id["S7_01"]["comp_soft_density"], 1.0)
        self.assertEqual(by_id["S7_01"]["active_hard_types_count"], 0.0)

        # Missing-field rows produce clean finite zeros with zero crashes
        self.assertEqual(by_id["S8_01"]["pin_idf"], 0.0)
        self.assertEqual(by_id["S8_01"]["ifsc_idf"], 0.0)
        self.assertEqual(by_id["S8_01"]["name_dob_idf"], 0.0)

        # Determinism check
        second = graph_features.extract_graph_features(apps, pruned)
        self.assertEqual(feats, second)
        print(f"\nGraph features fixture test passed ({len(feats[0])} features) in {elapsed_ms:.2f} ms")

    def test_mule_payout_fan_in_signal(self):
        apps = [
            fx._make_app(k, f"M{k}", payout_account_hash="p_mule", pin_code=f"{400001 + k:06d}")
            for k in range(6)
        ]
        pruned = clustering.prune_identity_graph(apps, {})
        feats = graph_features.extract_graph_features(apps, pruned)
        self.assertEqual(feats[0]["payout_unique_devices"], 6.0)
        self.assertEqual(feats[0]["payout_unique_sims"], 6.0)
        self.assertEqual(feats[0]["payout_unique_pins"], 6.0)

    def test_5k_scale_latency(self):
        apps = [fx._make_app(i, f"A{i:05d}") for i in range(5000)]
        pruned = clustering.prune_identity_graph(apps, {})
        feats, elapsed_ms = fx.assert_latency_under(
            graph_features.extract_graph_features, 500.0, apps, pruned
        )
        self.assertEqual(len(feats), 5000)
        print(f"Graph features 5k scale test passed in {elapsed_ms:.2f} ms")


if __name__ == "__main__":
    unittest.main()
