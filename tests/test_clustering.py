import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import clustering  # noqa: E402
import fixtures as fx  # noqa: E402
import graph_features  # noqa: E402
import scorer  # noqa: E402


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
        clean_comps, _ = clustering.prune_weak_soft_leaves(pruned, min_leaf_weight=0.70)
        cmap = _comp_map(apps, clean_comps)
        self.assertEqual(cmap["R1"], frozenset({"R1", "R2", "R3"}))
        self.assertEqual(cmap["LEAF"], frozenset({"LEAF"}))

    def test_5k_scale_latency(self):
        apps = [fx._make_app(i, f"A{i:05d}") for i in range(5000)]
        _, elapsed_ms = fx.assert_latency_under(clustering.prune_identity_graph, 500.0, apps, {})
        print(f"Node 11 5k scale test passed in {elapsed_ms:.2f} ms")

    def test_single_pin_local_cafe_pruned_but_scattered_pin_farm_kept(self):
        # Local 1-PIN cafe (30 unrelated users over 60d, dispersed DOBs) -> PRUNED
        cafe = [
            fx._make_app(
                k, f"CAFE_{k:02d}",
                device_id="d_local_cafe",
                pin_code="560001",
                dob_days=fx._BASE_DOB + k * 240,
                ts_min=fx._BASE_MIN + k * 2 * 1440,
            )
            for k in range(30)
        ]
        pruned_cafe = clustering.prune_identity_graph(cafe, {})
        self.assertIn("d_local_cafe", pruned_cafe.kiosk_devices)
        self.assertEqual(len(pruned_cafe.components), 30)

        # Pan-India scattered-PIN 1-device farm (25 apps over 60d) -> NOT pruned
        pan_pins = ["110001", "201301", "302001", "400001", "500001", "560001", "600001", "700001", "781001", "800001"]
        farm = [
            fx._make_app(
                k, f"FARM_{k:02d}",
                device_id="d_pan_farm",
                pin_code=pan_pins[k % len(pan_pins)],
                dob_days=fx._BASE_DOB + k * 240,
                ts_min=fx._BASE_MIN + k * 2 * 1440,
            )
            for k in range(25)
        ]
        pruned_farm = clustering.prune_identity_graph(farm, {})
        self.assertNotIn("d_pan_farm", pruned_farm.kiosk_devices)
        self.assertEqual(len(pruned_farm.components), 1)
        self.assertEqual(len(pruned_farm.components[0]), 25)

    def test_same_pin_slow_drip_synthetic_id_ring_not_pruned_as_kiosk(self):
        # 15 apps on 1 device, same PIN, 45d span, unique payouts, but mutated names & tight DOBs
        names = ["aarav sharma", "arav sharma", "aarav sarma", "arav sarma", "aarab sharma"]
        ring = [
            fx._make_app(
                k, f"SYN_{k:02d}",
                device_id="d_syn_drip",
                pin_code="560001",
                name_clean=names[k % len(names)],
                dob_days=fx._BASE_DOB + (k % 15) * 2,
                ts_min=fx._BASE_MIN + k * 3 * 1440,
            )
            for k in range(15)
        ]
        pruned = clustering.prune_identity_graph(ring, {})
        self.assertNotIn("d_syn_drip", pruned.kiosk_devices)
        self.assertEqual(len(pruned.components), 1)


class TestNode22To23RingEmission(unittest.TestCase):
    def test_end_to_end_fixture_perfect_rings(self):
        apps, edges, meta = fx.build_combined_fixture()
        pruned = clustering.prune_identity_graph(apps, edges)
        gf = graph_features.extract_graph_features(apps, pruned)
        app_ids = [a.application_id for a in apps]
        scores = scorer.predict_fraud_scores(app_ids, gf, None, "nonexistent_models")

        (ring_ids, summaries), elapsed_ms = fx.assert_latency_under(
            clustering.extract_rings, 100.0, apps, pruned, scores
        )
        # Verify determinism
        ring_ids_2, summaries_2 = clustering.extract_rings(apps, pruned, scores)
        self.assertEqual(ring_ids, ring_ids_2)
        self.assertEqual(summaries, summaries_2)

        # Build true vs predicted sets and verify exact 1.000 precision & recall at Jaccard >= 0.5
        true_rings = {}
        pred_rings = {}
        for a, rid in zip(apps, ring_ids):
            tr = meta[a.application_id]["true_ring"]
            if tr:
                true_rings.setdefault(tr, set()).add(a.application_id)
            if rid:
                pred_rings.setdefault(rid, set()).add(a.application_id)

        self.assertEqual(len(pred_rings), 5)
        self.assertEqual(len(true_rings), 5)
        for p in pred_rings.values():
            self.assertTrue(any(len(p & t) / len(p | t) >= 0.5 for t in true_rings.values()))
        for t in true_rings.values():
            self.assertTrue(any(len(p & t) / len(p | t) >= 0.5 for p in pred_rings.values()))
        print(f"\nNodes 22-23 fixture OK ({len(summaries)} rings) in {elapsed_ms:.2f} ms")

    def test_zero_fraud_dataset_emits_zero_rings(self):
        apps = [fx._make_app(i, f"B{i:03d}") for i in range(100)]
        for k in range(5):
            a = 100 + 2 * k
            apps.append(fx._make_app(a, f"H{k}A", device_id=f"d_h{k}", ts_min=fx._BASE_MIN))
            apps.append(fx._make_app(a + 1, f"H{k}B", device_id=f"d_h{k}", ts_min=fx._BASE_MIN + 20 * 1440))
        pruned = clustering.prune_identity_graph(apps, {})
        gf = graph_features.extract_graph_features(apps, pruned)
        scores = scorer.predict_fraud_scores([a.application_id for a in apps], gf, None, "nonexistent_models")
        ring_ids, summaries = clustering.extract_rings(apps, pruned, scores)
        self.assertEqual(summaries, [])
        self.assertTrue(all(r == "" for r in ring_ids))

    def test_single_outlier_cannot_drag_benign_neighbors(self):
        apps = [fx._make_app(k, f"O{k}", device_id="d_o") for k in range(3)]
        pruned = clustering.prune_identity_graph(apps, {})
        ring_ids, summaries = clustering.extract_rings(apps, pruned, [0.95, 0.05, 0.05])
        self.assertEqual(summaries, [])
        self.assertEqual(ring_ids, ["", "", ""])

    def test_four_node_hard_ring_tolerates_one_weak_member(self):
        apps = [fx._make_app(k, f"H{k}", device_id="d_h4") for k in range(4)]
        pruned = clustering.prune_identity_graph(apps, {})
        ring_ids, summaries = clustering.extract_rings(apps, pruned, [0.10, 0.45, 0.45, 0.45])
        self.assertEqual(len(summaries), 1)
        self.assertEqual(ring_ids, ["R001", "R001", "R001", "R001"])

    def test_large_soft_ring_passes_via_avg_soft_deg(self):
        # 10-node soft ring (2-regular cycle + 2 chords -> density < 0.50, avg_soft_deg >= 2.0)
        apps = [fx._make_app(k, f"SR{k}", pin_code="600001") for k in range(10)]
        edges = {}
        for k in range(10):
            nxt = (k + 1) % 10
            edges[clustering._edge_key(k, nxt)] = fx.MockEdge(
                u=min(k, nxt), v=max(k, nxt), soft_types={"burst_branch_amt"}, weight=0.90
            )
        # Add triangles so edges survive Step 2 pruning
        for k in range(10):
            nxt2 = (k + 2) % 10
            edges[clustering._edge_key(k, nxt2)] = fx.MockEdge(
                u=min(k, nxt2), v=max(k, nxt2), soft_types={"burst_branch_amt"}, weight=0.90
            )
        pruned = clustering.prune_identity_graph(apps, edges)
        scores = [0.42] * 10
        ring_ids, summaries = clustering.extract_rings(apps, pruned, scores)
        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0]["track"], "soft")
        self.assertLess(summaries[0]["soft_density"], 0.50)
        self.assertGreaterEqual(summaries[0]["avg_soft_deg"], 2.0)
        self.assertTrue(all(r == "R001" for r in ring_ids))

    def test_weak_soft_triangle_rejected(self):
        apps = [fx._make_app(k, f"W{k}", pin_code="600001") for k in range(3)]
        edges = {
            (0, 1): fx.MockEdge(u=0, v=1, soft_types={"burst_branch_amt"}, weight=0.75),
            (1, 2): fx.MockEdge(u=1, v=2, soft_types={"burst_branch_amt"}, weight=0.75),
            (0, 2): fx.MockEdge(u=0, v=2, soft_types={"burst_branch_amt"}, weight=0.75),
        }
        pruned = clustering.prune_identity_graph(apps, edges)
        gf = graph_features.extract_graph_features(apps, pruned)
        scores = scorer.predict_fraud_scores([a.application_id for a in apps], gf, None, "nonexistent_models")
        ring_ids, summaries = clustering.extract_rings(apps, pruned, scores)
        self.assertEqual(summaries, [])
        self.assertEqual(ring_ids, ["", "", ""])

    def test_low_score_soft_chain_splits_two_hard_rings(self):
        # Edge case 1: H1(0..3) -- s1(4) -- s2(5) -- H2(6..9), s1/s2 degree 2 with score=0.15
        apps = (
            [fx._make_app(k, f"A{k}", device_id="d_A", pin_code="500001") for k in range(4)]
            + [fx._make_app(4, "S1", pin_code="500001"), fx._make_app(5, "S2", pin_code="500001")]
            + [fx._make_app(k, f"B{k}", device_id="d_B", pin_code="500001") for k in range(6, 10)]
        )
        edges = {
            (3, 4): fx.MockEdge(u=3, v=4, soft_types={"name_dob_pin"}, weight=0.78),
            (4, 5): fx.MockEdge(u=4, v=5, soft_types={"name_dob_pin"}, weight=0.78),
            (5, 6): fx.MockEdge(u=5, v=6, soft_types={"name_dob_pin"}, weight=0.78),
        }
        pruned = clustering.prune_identity_graph(apps, edges)
        scores = [0.50, 0.50, 0.50, 0.50, 0.15, 0.15, 0.50, 0.50, 0.50, 0.50]
        ring_ids, summaries = clustering.extract_rings(apps, pruned, scores)
        self.assertEqual(len(summaries), 2)
        self.assertEqual(ring_ids[4], "")
        self.assertEqual(ring_ids[5], "")
        self.assertEqual(set(ring_ids[:4]), {"R001"})
        self.assertEqual(set(ring_ids[6:]), {"R002"})

    def test_strong_multi_linked_soft_burner_kept(self):
        # Exception to Step 0: low-score soft-only node with >=2 strong edges (weight>=0.80) survives
        apps = [fx._make_app(k, f"H{k}", device_id="d_H", pin_code="500001") for k in range(3)]
        apps.append(fx._make_app(3, "BURN", pin_code="500001"))
        edges = {
            (0, 3): fx.MockEdge(u=0, v=3, soft_types={"name_dob_pin"}, weight=0.85),
            (1, 3): fx.MockEdge(u=1, v=3, soft_types={"name_dob_pin"}, weight=0.85),
        }
        pruned = clustering.prune_identity_graph(apps, edges)
        scores = [0.45, 0.45, 0.45, 0.15]
        ring_ids, summaries = clustering.extract_rings(apps, pruned, scores)
        self.assertEqual(len(summaries), 1)
        self.assertEqual(ring_ids, ["R001", "R001", "R001", "R001"])

    def test_hard_core_perimeter_trims_moderate_soft_triangle(self):
        # Edge case 2: 3-node hard ring (~0.45) + 2 soft nodes (0.26) in triangle h0-s1-s2-h0
        apps = (
            [fx._make_app(k, f"H{k}", device_id="d_H", pin_code="600001") for k in range(3)]
            + [fx._make_app(3, "S1", pin_code="600001"), fx._make_app(4, "S2", pin_code="600001")]
        )
        edges = {
            (0, 3): fx.MockEdge(u=0, v=3, soft_types={"burst_branch_amt"}, weight=0.76),
            (0, 4): fx.MockEdge(u=0, v=4, soft_types={"burst_branch_amt"}, weight=0.76),
            (3, 4): fx.MockEdge(u=3, v=4, soft_types={"burst_branch_amt"}, weight=0.76),
        }
        pruned = clustering.prune_identity_graph(apps, edges)
        scores = [0.45, 0.45, 0.45, 0.26, 0.26]
        ring_ids, summaries = clustering.extract_rings(apps, pruned, scores)
        self.assertEqual(len(summaries), 1)
        self.assertEqual(ring_ids, ["R001", "R001", "R001", "", ""])

    def test_model_thresholds_dict_override(self):
        apps = [fx._make_app(k, f"T{k}", device_id="d_T") for k in range(4)]
        pruned = clustering.prune_identity_graph(apps, {})
        scores = [0.50, 0.50, 0.50, 0.50]
        _, s_low = clustering.extract_rings(apps, pruned, scores, thresholds={"thr_med": 0.40, "thr_core": 0.45})
        _, s_high = clustering.extract_rings(apps, pruned, scores, thresholds={"thr_med": 0.60, "thr_core": 0.65})
        self.assertEqual(len(s_low), 1)
        self.assertEqual(len(s_high), 0)


if __name__ == "__main__":
    unittest.main()
