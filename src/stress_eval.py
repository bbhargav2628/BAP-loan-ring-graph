#!/usr/bin/env python3
"""Distribution-Shift Stress Suite for PS-02 (Node 26).

Verifies pipeline stability under:
  1. 0% fraud (pure benign + household pairs -> zero false rings, low max score)
  2. 10% high-fraud regime (dense rings remain cleanly detected)
  3. Timezone / ISO format shifts (Z vs +05:30 -> identical scores & rings)
  4. Row-shuffle invariance (shuffled rows -> identical predictions)
  5. Sentinel / missing-field injection -> zero crashes, zero false merges
  6. Benign mega-kiosk device (30 unrelated borrowers) -> pruned, not emitted as ring

Usage:
    python src/stress_eval.py
"""
import argparse
from collections import defaultdict
import csv
import datetime as dt
import os
import random
import sys
import tempfile
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(HERE, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import generate_testcases  # noqa: E402
import lofo_eval  # noqa: E402
import run as pipeline_run  # noqa: E402


def _write_csv(path: str, records: list[dict[str, Any]]) -> None:
    cols = [
        "application_id", "ts", "name", "dob", "pin_code",
        "device_id", "sim_hash", "payout_account_hash", "ifsc", "amount", "channel",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in records:
            w.writerow([r.get(c, "") for c in cols])


def _make_benign_row(rng: random.Random, idx: int, **overrides: Any) -> dict[str, Any]:
    rec = generate_testcases.make_legitimate_app(rng)
    rec["application_id"] = f"STRESS_{idx:05d}"
    rec["ts"] = rec["ts_dt"].strftime("%Y-%m-%dT%H:%M:%S")
    rec.update(overrides)
    return rec


def run_stress_suite(model_dir: str) -> dict[str, bool]:
    """Run all 6 distribution-shift stress checks and return pass/fail map."""
    results: dict[str, bool] = {}

    # 1. 0% Fraud regime (500 benign + 10 household pairs)
    rng = random.Random(101)
    zero_rows = [_make_benign_row(rng, i) for i in range(500)]
    for k in range(10):
        dev = f"d_house_{k:02d}"
        h_pin, h_bank = generate_testcases.pick_region(rng)
        h_ifsc = generate_testcases.make_ifsc(rng, h_bank)
        t0 = dt.datetime(2026, 9, 5, 11, 0, 0)
        zero_rows.append(
            _make_benign_row(
                rng,
                500 + 2 * k,
                device_id=dev,
                pin_code=h_pin,
                ifsc=h_ifsc,
                ts=t0.strftime("%Y-%m-%dT%H:%M:%S"),
            )
        )
        zero_rows.append(
            _make_benign_row(
                rng,
                501 + 2 * k,
                device_id=dev,
                pin_code=h_pin,
                ifsc=h_ifsc,
                ts=(t0 + dt.timedelta(days=21)).strftime("%Y-%m-%dT%H:%M:%S"),
            )
        )
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "zero.csv")
        _write_csv(p, zero_rows)
        loaded, _ = pipeline_run.load_applications(p)
        preds, metrics = pipeline_run.run_pipeline(loaded, model_dir)
        max_score = max((s for _, s, _ in preds), default=0.0)
        results["zero_fraud_no_false_rings"] = (metrics["rings"] == 0 and max_score < 0.35)

    # 2. 10% Fraud regime (900 benign + 100 ring members across 10 rings)
    rng = random.Random(202)
    high_rows = [_make_benign_row(rng, i) for i in range(900)]
    true_high_rings: dict[str, set[str]] = defaultdict(set)
    true_high_apps: set[str] = set()
    idx_counter = 900
    for r_idx in range(10):
        base_t = dt.datetime(2026, 10, 1 + r_idx, 9, 0, 0)
        rid = f"TR{r_idx:02d}"
        for m in range(10):
            rec = _make_benign_row(
                rng,
                idx_counter,
                device_id=f"d_high_farm_{r_idx}",
                payout_account_hash=f"p_high_mule_{r_idx}",
                pin_code="560001",
                ts=(base_t + dt.timedelta(minutes=5 * m)).strftime("%Y-%m-%dT%H:%M:%S"),
            )
            high_rows.append(rec)
            true_high_rings[rid].add(rec["application_id"])
            true_high_apps.add(rec["application_id"])
            idx_counter += 1
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "high.csv")
        _write_csv(p, high_rows)
        loaded, _ = pipeline_run.load_applications(p)
        preds, metrics = pipeline_run.run_pipeline(loaded, model_dir)
        pred_high_rings: dict[str, set[str]] = defaultdict(set)
        y_true = []
        y_score = []
        for aid, sc, rid in preds:
            y_true.append(1 if aid in true_high_apps else 0)
            y_score.append(sc)
            if rid:
                pred_high_rings[rid].add(aid)
        rm = lofo_eval.evaluate_ring_matching(dict(true_high_rings), dict(pred_high_rings), jaccard_threshold=0.5)
        rec_2pct = lofo_eval.compute_recall_at_fpr(y_true, y_score, max_fpr=0.02)
        results["high_fraud_10pct_detected"] = (
            8 <= metrics["rings"] <= 12
            and rm["matched_rings"] >= 8
            and rm["ring_precision"] >= 0.80
            and rec_2pct >= 0.90
        )

    # 3. Timezone shift invariance (UTC Z vs +05:30 IST)
    rng = random.Random(303)
    tz_utc = []
    tz_ist = []
    for i in range(60):
        base = dt.datetime(2026, 9, 10, 10, 0, 0) + dt.timedelta(minutes=i * 30)
        row_u = _make_benign_row(rng, i, ts=base.strftime("%Y-%m-%dT%H:%M:%SZ"))
        row_i = dict(row_u)
        ist_dt = base + dt.timedelta(hours=5, minutes=30)
        row_i["ts"] = ist_dt.strftime("%Y-%m-%dT%H:%M:%S+05:30")
        tz_utc.append(row_u)
        tz_ist.append(row_i)
    with tempfile.TemporaryDirectory() as td:
        p1 = os.path.join(td, "utc.csv")
        p2 = os.path.join(td, "ist.csv")
        _write_csv(p1, tz_utc)
        _write_csv(p2, tz_ist)
        l1, _ = pipeline_run.load_applications(p1)
        l2, _ = pipeline_run.load_applications(p2)
        pred1, _ = pipeline_run.run_pipeline(l1, model_dir)
        pred2, _ = pipeline_run.run_pipeline(l2, model_dir)
        results["timezone_shift_invariant"] = (pred1 == pred2)

    # 4. Row-shuffle invariance on testcases/applications.csv
    tc_csv = os.path.join(ROOT_DIR, "testcases", "applications.csv")
    if os.path.isfile(tc_csv):
        with open(tc_csv, encoding="utf-8-sig", newline="") as f:
            orig_rows = list(csv.DictReader(f))
        shuffled = list(orig_rows[:600])
        random.Random(404).shuffle(shuffled)
        with tempfile.TemporaryDirectory() as td:
            p_orig = os.path.join(td, "orig.csv")
            p_shuf = os.path.join(td, "shuf.csv")
            _write_csv(p_orig, orig_rows[:600])
            _write_csv(p_shuf, shuffled)
            lo, _ = pipeline_run.load_applications(p_orig)
            ls, _ = pipeline_run.load_applications(p_shuf)
            po, _ = pipeline_run.run_pipeline(lo, model_dir)
            ps, _ = pipeline_run.run_pipeline(ls, model_dir)
            results["row_shuffle_invariant"] = (po == ps)

    # 5. Sentinel / missing-field resilience
    sentinels = ["", "null", "NA", "0000", "unknown", "-"]
    sen_rows = [
        _make_benign_row(
            rng,
            i,
            device_id=sentinels[i % len(sentinels)],
            sim_hash=sentinels[(i + 1) % len(sentinels)],
            payout_account_hash=sentinels[(i + 2) % len(sentinels)],
            pin_code="null",
            dob="NA",
        )
        for i in range(40)
    ]
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "sentinel.csv")
        _write_csv(p, sen_rows)
        loaded, _ = pipeline_run.load_applications(p)
        _, metrics = pipeline_run.run_pipeline(loaded, model_dir)
        results["sentinel_zero_false_merges"] = (metrics["rings"] == 0)

    # 6. Benign 1-PIN local CSC/cyber-cafe kiosk (30 unrelated walk-in borrowers over 60 days)
    kiosk_rows = [
        _make_benign_row(
            rng,
            i,
            device_id="d_csc_kiosk_stress",
            pin_code="560001",
            ts=(dt.datetime(2026, 9, 1, 10, 0, 0) + dt.timedelta(days=2 * i)).strftime("%Y-%m-%dT%H:%M:%S"),
        )
        for i in range(30)
    ]
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "kiosk.csv")
        _write_csv(p, kiosk_rows)
        loaded, _ = pipeline_run.load_applications(p)
        _, metrics = pipeline_run.run_pipeline(loaded, model_dir)
        results["kiosk_hub_pruned_cleanly"] = (metrics["kiosk_devices"] >= 1 and metrics["rings"] == 0)

    # 6b. Scattered-PIN single-device farm (25 apps over 60d across pan-India PINs) must NOT be pruned
    farm_rows = [
        _make_benign_row(
            rng,
            i,
            device_id="d_remote_farm_stress",
            ts=(dt.datetime(2026, 9, 1, 11, 0, 0) + dt.timedelta(days=2 * i)).strftime("%Y-%m-%dT%H:%M:%S"),
        )
        for i in range(25)
    ]
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "farm.csv")
        _write_csv(p, farm_rows)
        loaded, _ = pipeline_run.load_applications(p)
        _, metrics = pipeline_run.run_pipeline(loaded, model_dir)
        results["scattered_pin_device_farm_not_pruned"] = (
            metrics["kiosk_devices"] == 0 and metrics["rings"] == 1
        )

    # 7. Malformed PIN/IFSC/amount/NaN + empty & 1-row CSV resilience
    malformed_rows = [
        _make_benign_row(
            rng,
            i,
            name="Rahul Sharma",
            dob="1992-05-10",
            pin_code="INVALID_PIN",
            ifsc="BAD_IFSC",
            amount="NaN" if i % 3 == 0 else ("-500" if i % 3 == 1 else "0"),
            ts="2026-10-01T10:00:00Z",
        )
        for i in range(12)
    ]
    with tempfile.TemporaryDirectory() as td:
        p_empty = os.path.join(td, "empty.csv")
        p_one = os.path.join(td, "one.csv")
        p_bad = os.path.join(td, "malformed.csv")
        _write_csv(p_empty, [])
        _write_csv(p_one, [_make_benign_row(rng, 0)])
        _write_csv(p_bad, malformed_rows)
        l_empty, _ = pipeline_run.load_applications(p_empty)
        p_e, m_e = pipeline_run.run_pipeline(l_empty, model_dir)
        l_one, _ = pipeline_run.load_applications(p_one)
        p_o, m_o = pipeline_run.run_pipeline(l_one, model_dir)
        l_bad, stats_b = pipeline_run.load_applications(p_bad)
        p_b, m_b = pipeline_run.run_pipeline(l_bad, model_dir)
        results["malformed_and_edge_csv_safe"] = (
            len(p_e) == 0
            and m_e["rings"] == 0
            and len(p_o) == 1
            and m_o["rings"] == 0
            and len(p_b) == 12
            and stats_b["invalid_pin"] == 12
            and stats_b["invalid_ifsc"] == 12
            and stats_b["invalid_amount"] == 12
            and m_b["rings"] == 0
            and m_b["used_soft_edges"] == 0
        )

    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Distribution-Shift Stress Suite (Node 26).")
    ap.add_argument("--model-dir", default=os.path.join(ROOT_DIR, "models"))
    args = ap.parse_args()

    res = run_stress_suite(args.model_dir)
    all_ok = True
    for name, passed in res.items():
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")
        if not passed:
            all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
