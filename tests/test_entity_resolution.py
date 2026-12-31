"""Unit tests for Entity Resolution, null/sentinel safety, and zero-leakage (Node 12)."""
import datetime as dt
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import entity_resolution as er  # noqa: E402
import fixtures as fx  # noqa: E402


class TestNode8Normalization(unittest.TestCase):
    def test_text_and_indian_phonetics(self):
        self.assertEqual(er.normalize_text("  Aarav   Sharma! "), "aarav sharma")
        self.assertEqual(er.normalize_text("Priya-Nair_01"), "priya nair")

        # Common Indian transliteration / typo mutations should share phonetic keys
        self.assertEqual(er.phonetic_name_key("aarav sharma"), er.phonetic_name_key("arav sarma"))
        self.assertEqual(er.phonetic_name_key("farhan khan"), er.phonetic_name_key("pharhan qhan"))
        self.assertEqual(er.phonetic_name_key("vivek verma"), er.phonetic_name_key("bibek berma"))

    def test_utc_and_dob_normalization(self):
        t_utc = er.parse_utc_minutes("2026-10-01T00:00:00Z")
        t_ist = er.parse_utc_minutes("2026-10-01T05:30:00+05:30")
        t_naive = er.parse_utc_minutes("2026-10-01T00:00:00")
        self.assertIsNotNone(t_utc)
        self.assertAlmostEqual(t_utc, t_ist, places=6)
        self.assertAlmostEqual(t_utc, t_naive, places=6)

        self.assertIsNone(er.parse_utc_minutes("null"))
        self.assertIsNone(er.parse_utc_minutes(""))

        d1 = er.parse_dob_days("1995-04-12")
        d2 = er.parse_dob_days("1995-04-12T10:20:00Z")
        self.assertEqual(d1, d2)
        self.assertEqual(d1, dt.date(1995, 4, 12).toordinal())
        self.assertIsNone(er.parse_dob_days("N/A"))


class TestNode9And10EntityResolution(unittest.TestCase):
    def test_sentinel_nulls_zero_leakage(self):
        sentinels = ["", "null", "NULL", "N/A", "na", "none", "0000", "unknown", "-", None]
        rows = []
        for i, val in enumerate(sentinels):
            rows.append(
                {
                    "application_id": f"NULL_{i:02d}",
                    "ts": "2026-10-01T10:00:00",
                    "name": "",
                    "dob": val,
                    "pin_code": val,
                    "device_id": val,
                    "sim_hash": val,
                    "payout_account_hash": val,
                    "ifsc": val,
                    "amount": None,
                    "channel": "android",
                }
            )
        _, edges = er.build_identity_graph(rows)
        self.assertEqual(edges, {}, "Sentinel/null fields must never produce edges")

    def test_hard_id_linking_device_sim_payout(self):
        rows = [
            {
                "application_id": "H1",
                "ts": "2026-10-01T10:00:00",
                "name": "Aarav Sharma",
                "dob": "1992-01-01",
                "pin_code": "560001",
                "device_id": "d_shared",
                "sim_hash": "s_1",
                "payout_account_hash": "p_1",
                "ifsc": "HDFC0001001",
                "amount": 10000.0,
                "channel": "android",
            },
            {
                "application_id": "H2",
                "ts": "2026-10-01T10:05:00",
                "name": "Priya Nair",
                "dob": "1994-05-10",
                "pin_code": "400001",
                "device_id": "d_shared",
                "sim_hash": "s_2",
                "payout_account_hash": "p_shared",
                "ifsc": "SBIN0002002",
                "amount": 15000.0,
                "channel": "android",
            },
            {
                "application_id": "H3",
                "ts": "2026-10-01T10:10:00",
                "name": "Rohan Das",
                "dob": "1989-08-20",
                "pin_code": "700001",
                "device_id": "d_3",
                "sim_hash": "s_3",
                "payout_account_hash": "p_shared",
                "ifsc": "ICIC0003003",
                "amount": 20000.0,
                "channel": "web",
            },
        ]
        _, edges = er.build_identity_graph(rows)
        self.assertIn((0, 1), edges)
        self.assertIn("device", edges[(0, 1)].hard_types)
        self.assertIn((1, 2), edges)
        self.assertIn("payout", edges[(1, 2)].hard_types)
        self.assertNotIn((0, 2), edges)

    def test_soft_name_dob_pin_and_zero_leak_across_pins(self):
        apps = [
            fx._make_app(
                0,
                "S_A",
                name_clean="aarav sharma",
                dob_days=fx._BASE_DOB,
                pin_code="560001",
                amount=15000.0,
            ),
            fx._make_app(
                1,
                "S_B",
                name_clean="arav sarma",
                dob_days=fx._BASE_DOB + 7,
                pin_code="560001",
                amount=15000.0,
            ),
            # Different PIN -> must NOT leak/link
            fx._make_app(
                2,
                "S_DIFF_PIN",
                name_clean="aarav sharma",
                dob_days=fx._BASE_DOB,
                pin_code="400001",
                amount=15000.0,
            ),
            # Same PIN & name, but DOB > 45 days apart -> must NOT link
            fx._make_app(
                3,
                "S_FAR_DOB",
                name_clean="aarav sharma",
                dob_days=fx._BASE_DOB + 90,
                pin_code="560001",
                amount=15000.0,
            ),
        ]
        edges = er.build_soft_edges(apps)
        self.assertIn((0, 1), edges)
        self.assertIn("name_dob_pin", edges[(0, 1)].soft_types)
        self.assertGreaterEqual(edges[(0, 1)].weight, 0.55)
        self.assertNotIn((0, 2), edges)
        self.assertNotIn((0, 3), edges)
        self.assertNotIn((1, 2), edges)
        self.assertNotIn((1, 3), edges)

    def test_soft_burst_linking(self):
        apps = [
            fx._make_app(
                0,
                "B1",
                pin_code="781001",
                ifsc="SBIN0001234",
                amount=10000.0,
                ts_min=fx._BASE_MIN,
            ),
            fx._make_app(
                1,
                "B2",
                pin_code="781001",
                ifsc="SBIN0001234",
                amount=10000.0,
                ts_min=fx._BASE_MIN + 15.0,
            ),
            # 10 hours later -> outside burst window
            fx._make_app(
                2,
                "B_LATE",
                pin_code="781001",
                ifsc="SBIN0001234",
                amount=10000.0,
                ts_min=fx._BASE_MIN + 600.0,
            ),
        ]
        edges = er.build_soft_edges(apps)
        self.assertIn((0, 1), edges)
        self.assertIn("burst", edges[(0, 1)].soft_types)
        self.assertNotIn((0, 2), edges)
        self.assertNotIn((1, 2), edges)

    def test_determinism_under_reverse_order(self):
        apps, _, _ = fx.build_combined_fixture()
        edges_fwd = er.build_soft_edges(apps)
        # Map edges back to application_id pairs so order-independence is verified
        fwd_pairs = {
            tuple(sorted((apps[u].application_id, apps[v].application_id))): e.weight
            for (u, v), e in edges_fwd.items()
        }
        rev_apps = list(reversed(apps))
        edges_rev = er.build_soft_edges(rev_apps)
        rev_pairs = {
            tuple(sorted((rev_apps[u].application_id, rev_apps[v].application_id))): e.weight
            for (u, v), e in edges_rev.items()
        }
        self.assertEqual(fwd_pairs, rev_pairs)


if __name__ == "__main__":
    unittest.main()
