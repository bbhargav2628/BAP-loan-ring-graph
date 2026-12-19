import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import clustering  # noqa: E402
import fixtures as fx  # noqa: E402


def _comp_map(apps, components):
    out = {}
    for comp in components:
        ids = frozenset(apps[i].application_id for i in comp)
        for app_id in ids:
            out[app_id] = ids
    return out


class TestNode11Pruning(unittest.TestCase):
    def test_combined_fixture_scenarios(self):
        apps, edges, _ = fx.build_combined_fixture()
        pruned, elapsed_ms = fx.assert_latency_under(clustering.prune_identity_graph, 100.0, apps, edges)
        cmap = _comp_map(apps, pruned.components)

        # 1. Benign singleton stays alone
        self.assertEqual(cmap["S1_01"], frozenset({"S1_01"}))

        # 2. Benign household pair stays size 2
        self.assertEqual(cmap["S2_01"], frozenset({"S2_01", "S2_02"}))

        # 3. Dense hard ring stays intact (5 apps)
        self.assertEqual(cmap["S3_01"], frozenset(f"S3_0{k}" for k in range(1, 6)))

        # 4. Weak soft bridge splits twin rings cleanly into two 4-node components
        self.assertEqual(cmap["S4A_01"], frozenset(f"S4A_0{k}" for k in range(1, 5)))
        self.assertEqual(cmap["S4B_01"], frozenset(f"S4B_0{k}" for k in range(1, 5)))

        # 5. Hard payout bridge keeps multi-device ring intact (8 apps)
        self.assertEqual(
            cmap["S5A_01"],
            frozenset([f"S5A_0{k}" for k in range(1, 5)] + [f"S5B_0{k}" for k in range(1, 5)]),
        )

        # 6. Noisy mega-hub kiosk is split while keeping raw stats + flag
        self.assertIn("d_kiosk_hub", pruned.kiosk_devices)
        for k in range(1, 21):
            aid = f"S6_{k:02d}"
            self.assertEqual(cmap[aid], frozenset({aid}))
        s6_idx = next(a.idx for a in apps if a.application_id == "S6_01")
        self.assertEqual(pruned.node_stats[s6_idx]["attached_to_kiosk_device"], 1.0)
        self.assertEqual(pruned.node_stats[s6_idx]["raw_device_bucket_size"], 20.0)

        # 7. Dense soft-only burst ring survives intact
        self.assertEqual(cmap["S7_01"], frozenset(f"S7_0{k}" for k in range(1, 6)))

        # 8. Missing/null rows stay isolated with zero crashes
        for k in (1, 2, 3):
            aid = f"S8_0{k}"
            self.assertEqual(cmap[aid], frozenset({aid}))

        # Determinism check
        second = clustering.prune_identity_graph(apps, edges)
        self.assertEqual(pruned.components, second.components)
        self.assertEqual(pruned.kiosk_devices, second.kiosk_devices)
        self.assertEqual(pruned.pruned_soft_bridges, second.pruned_soft_bridges)
        print(f"\nNode 11 fixture test passed in {elapsed_ms:.2f} ms")

    def test_delayed_bimodal_mule_payout_stays_intact(self):
        apps = []
        # 6 apps Day 1 + 6 apps Day 21, mismatched PINs, same mule payout account
        for k in range(12):
            day_offset = 0 if k < 6 else 20
            apps.append(
                fx._make_app(
                    k,
                    f"M{k:02d}",
                    payout_account_hash="p_mule_delayed",
                    pin_code=f"{400001 + k:06d}",
                    ifsc=f"HDFC0{300000 + k:06d}",
                    ts_min=fx._BASE_MIN + day_offset * 1440 + k * 10,
                )
            )
        pruned = clustering.prune_identity_graph(apps, {})
        self.assertEqual(len(pruned.components), 1)
        self.assertEqual(len(pruned.components[0]), 12)
        self.assertEqual(len(pruned.kiosk_devices), 0)

    def test_slow_drip_30_day_ring_stays_intact(self):
        apps = []
        # 15 apps spread 1 every 2 days (30 days), same device + same payout (low payout diversity)
        for k in range(15):
            apps.append(
                fx._make_app(
                    k,
                    f"D{k:02d}",
                    device_id="d_slow_ring",
                    payout_account_hash="p_slow_ring",
                    pin_code=f"{560001 + k:06d}",
                    ifsc=f"ICIC0{400000 + k:06d}",
                    ts_min=fx._BASE_MIN + k * 2 * 1440,
                )
            )
        pruned = clustering.prune_identity_graph(apps, {})
        self.assertEqual(len(pruned.components), 1)
        self.assertEqual(len(pruned.components[0]), 15)
        self.assertNotIn("d_slow_ring", pruned.kiosk_devices)

    def test_two_phone_fraudster_soft_bridge_kept(self):
        apps = [
            fx._make_app(0, "P_A1", device_id="d_A", pin_code="781001", name_clean="aarav sharma", dob_days=fx._BASE_DOB, ts_min=fx._BASE_MIN),
            fx._make_app(1, "P_A2", device_id="d_A", pin_code="781001", name_clean="aarav sharma", dob_days=fx._BASE_DOB + 1, ts_min=fx._BASE_MIN + 20),
            fx._make_app(2, "P_B1", device_id="d_B", pin_code="781001", name_clean="arav shrma", dob_days=fx._BASE_DOB + 2, ts_min=fx._BASE_MIN + 40),
            fx._make_app(3, "P_B2", device_id="d_B", pin_code="781001", name_clean="arav shrma", dob_days=fx._BASE_DOB + 3, ts_min=fx._BASE_MIN + 60),
        ]
        edges = {
            (1, 2): fx.MockEdge(
                u=1,
                v=2,
                soft_types={"name_dob_pin"},
                weight=0.88,
                reasons=["name_dob_pin_sim=0.92"],
            )
        }
        pruned = clustering.prune_identity_graph(apps, edges)
        self.assertEqual(len(pruned.components), 1)
        self.assertEqual(len(pruned.components[0]), 4)

    def test_weak_soft_leaf_stripped_before_ring_emission(self):
        # 3-node true ring + 1 weak soft-only leaf (weight=0.60) + background rows so IDF >= 2.5
        apps = [
            fx._make_app(0, "R1", device_id="d_r", pin_code="110001", name_clean="rohan das", dob_days=fx._BASE_DOB, ts_min=fx._BASE_MIN),
            fx._make_app(1, "R2", device_id="d_r", pin_code="110001", name_clean="rohan das", dob_days=fx._BASE_DOB, ts_min=fx._BASE_MIN + 5),
            fx._make_app(2, "R3", device_id="d_r", pin_code="110001", name_clean="rohan das", dob_days=fx._BASE_DOB, ts_min=fx._BASE_MIN + 10),
            fx._make_app(3, "LEAF", device_id="d_leaf", pin_code="110001", name_clean="rohan ds", dob_days=fx._BASE_DOB + 2, ts_min=fx._BASE_MIN + 15),
        ] + [fx._make_app(k, f"BG{k}") for k in range(4, 30)]
        edges = {
            (2, 3): fx.MockEdge(
                u=2,
                v=3,
                soft_types={"name_dob_pin"},
                weight=0.60,
                reasons=["name_dob_pin_sim=0.85"],
            )
        }
        pruned = clustering.prune_identity_graph(apps, edges)
        # Confirm leaf survived Stage-2 pruning so we truly test prune_weak_soft_leaves
        self.assertIn((2, 3), pruned.kept_soft_edges)
        clean_comps = clustering.prune_weak_soft_leaves(pruned, min_leaf_weight=0.70)
        cmap = _comp_map(apps, clean_comps)
        self.assertEqual(cmap["R1"], frozenset({"R1", "R2", "R3"}))
        self.assertEqual(cmap["LEAF"], frozenset({"LEAF"}))

    def test_5k_scale_latency(self):
        apps = [fx._make_app(i, f"A{i:05d}") for i in range(5000)]
        _, elapsed_ms = fx.assert_latency_under(clustering.prune_identity_graph, 500.0, apps, {})
        print(f"Node 11 5k scale test passed in {elapsed_ms:.2f} ms")


if __name__ == "__main__":
    unittest.main()
