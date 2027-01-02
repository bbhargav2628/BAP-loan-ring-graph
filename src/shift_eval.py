#!/usr/bin/env python3
"""Shifted-World Generalization Harness for PS-02 (P1-0).

Generates 22 disjoint synthetic evaluation worlds (never overlapping training
worlds or testcases/) spanning:
  - ring sizes 3-30, fraud rates 0%-10%
  - cross-PIN identity jitter, slow payout funnels (7-60d), chain/cycle mules
  - +/-5% amount jitter and sub-INR-500 micro-loans
  - salary-day benign spikes and 50k dense rows in few PINs
  - non-standard IFSCs and float-formatted PINs (e.g. "560001.0")
  - mixed naive + offset timestamps in one CSV
  - small and medium kiosks (6-30 users) and high-frequency placeholder noise

Usage:
    python src/shift_eval.py
    python src/shift_eval.py --save-baseline dev/p1_baseline.json
    python src/shift_eval.py --compare dev/p1_baseline.json
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import datetime as dt
import hashlib
import json
import os
import random
import sys
import tempfile
import time
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(HERE, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import lofo_eval  # noqa: E402
import run as pipeline_run  # noqa: E402

SHIFT_HUBS = [
    (["495001", "495677", "496001", "491001", "493445"], ["CRGB", "SBIN", "UCBA", "CBIN"]),
    (["790001", "791110", "793001", "795001", "797112"], ["SBIN", "UBIN", "PUNB", "BARB"]),
    (["670001", "671121", "676101", "678001", "685501"], ["FDRL", "CSBK", "CNRB", "SBIN"]),
    (["175001", "176001", "177001", "180001", "184101"], ["PUNB", "JAKA", "SBIN", "HDFC"]),
    (["311001", "312001", "324001", "326001", "335001"], ["BARB", "RMGB", "ICIC", "SBIN"]),
    (["515001", "516001", "517501", "518001", "534001"], ["APGB", "IOBA", "SBIN", "HDFC"]),
]

SHIFT_FIRST_NAMES = [
    "Abhinav", "Bhavesh", "Charan", "Devansh", "Eshan", "Firoz", "Girish", "Hemant",
    "Indrajit", "Jayesh", "Keshav", "Lokesh", "Madhav", "Nitin", "Omkar", "Parth",
    "Raghav", "Saurabh", "Tanmay", "Uday", "Vaibhav", "Yogesh", "Zafar", "Anirudh",
    "Chitra", "Damini", "Ekta", "Falguni", "Garima", "Hema", "Ishita", "Jhanvi",
    "Kalpana", "Lavanya", "Meenakshi", "Nandini", "Ojaswini", "Prachi", "Radhika", "Shalini",
]

SHIFT_LAST_NAMES = [
    "Kulkarni", "Bhattacharya", "Chatterjee", "Desai", "Gokhale", "Hazarika",
    "Iyengar", "Jaiswal", "Kamble", "Lohia", "Mahajan", "Nambiar",
    "Purohit", "Qazi", "Rastogi", "Subramanian", "Tripathi", "Upadhyay",
    "Vaidya", "Wagle", "Zaveri", "Bhardwaj", "Dutta", "Phukan",
]

NONSTD_IFSC_PREFIXES = ["BANK001", "FINTECH", "COOP", "MICRO", "NBFC"]


def _s_hex(rng: random.Random, prefix: str = "", length: int = 16) -> str:
    raw = f"shift_v1:{rng.getrandbits(128):032x}:{rng.getrandbits(64):016x}"
    return f"{prefix}{hashlib.sha256(raw.encode('ascii')).hexdigest()[:length]}"


def _pick_hub(rng: random.Random, dense_pins: list[str] | None = None) -> tuple[str, str]:
    if dense_pins:
        return rng.choice(dense_pins), rng.choice(["SBIN", "HDFC", "ICIC", "PUNB"])
    pins, banks = rng.choice(SHIFT_HUBS)
    return rng.choice(pins), rng.choice(banks)


def _fmt_pin(rng: random.Random, pin: str, nonstd: bool) -> str:
    if nonstd and rng.random() < 0.70:
        return f"{pin}.0" if rng.random() < 0.75 else f" {pin} "
    return pin


def _fmt_ifsc(rng: random.Random, bank: str, nonstd: bool) -> str:
    if nonstd and rng.random() < 0.80:
        pref = rng.choice(NONSTD_IFSC_PREFIXES)
        return f"{pref}{rng.randint(10, 999):03d}"
    return f"{bank}0{rng.randint(1000, 999999):06d}"


def _sample_amt(rng: random.Random, sub500: bool) -> int:
    if sub500:
        return rng.randint(150, 480)
    return rng.choice([1500, 2500, 5000, 7500, 10000, 15000, 22000, 35000, 45000])


def _mutate_name(rng: random.Random, name: str) -> str:
    parts = name.split(" ", 1)
    if len(parts) < 2:
        return name
    first, last = parts
    swaps = [("aa", "a"), ("ee", "i"), ("oo", "u"), ("sh", "s"), ("v", "b"), ("ph", "f"), ("k", "q"), ("th", "t")]
    target = first if rng.random() < 0.6 else last
    mut = target
    rng.shuffle(swaps)
    for src, dst in swaps:
        pos = mut.lower().find(src)
        if pos >= 0:
            mut = mut[:pos] + dst + mut[pos + len(src):]
            break
    if mut == target and len(target) >= 4:
        i = rng.randint(1, len(target) - 2)
        mut = target[:i] + target[i + 1] + target[i] + target[i + 2:]
    return f"{mut} {last}" if target == first else f"{first} {mut}"


def _fmt_ts(ts_utc: dt.datetime, mixed_tz: bool, rng: random.Random) -> str:
    if not mixed_tz:
        return ts_utc.strftime("%Y-%m-%dT%H:%M:%S")
    mode = rng.random()
    if mode < 0.45:
        # Naive IST local clock time (UTC + 05:30 without offset suffix)
        return (ts_utc + dt.timedelta(hours=5, minutes=30)).strftime("%Y-%m-%dT%H:%M:%S")
    if mode < 0.75:
        return (ts_utc + dt.timedelta(hours=5, minutes=30)).strftime("%Y-%m-%dT%H:%M:%S+05:30")
    return ts_utc.strftime("%Y-%m-%dT%H:%M:%SZ")


def _make_row(
    rng: random.Random,
    start_dt: dt.datetime,
    window_days: int,
    *,
    nonstd: bool = False,
    sub500: bool = False,
    mixed_tz: bool = False,
    dense_pins: list[str] | None = None,
    ts_utc: dt.datetime | None = None,
    name: str | None = None,
    dob: dt.date | None = None,
    pin: str | None = None,
    device_id: str | None = None,
    sim_hash: str | None = None,
    payout: str | None = None,
    ifsc_raw: str | None = None,
    amount: int | float | None = None,
    ring_key: str | None = None,
) -> dict[str, Any]:
    p_def, b_def = _pick_hub(rng, dense_pins)
    pin_use = pin if pin is not None else p_def
    if ts_utc is None:
        d = rng.randint(0, window_days)
        h = rng.randint(8, 22) if rng.random() < 0.87 else rng.choice([0, 1, 2, 3, 4, 5, 6, 7, 23])
        ts_utc = start_dt + dt.timedelta(days=d, hours=h, minutes=rng.randint(0, 59), seconds=rng.randint(0, 59))
    if dob is None:
        dob = dt.date(2026 - rng.randint(21, 58), rng.randint(1, 12), rng.randint(1, 28))
    return {
        "ts_utc": ts_utc,
        "ts": _fmt_ts(ts_utc, mixed_tz, rng),
        "name": name if name is not None else f"{rng.choice(SHIFT_FIRST_NAMES)} {rng.choice(SHIFT_LAST_NAMES)}",
        "dob": dob.isoformat(),
        "pin_code": _fmt_pin(rng, pin_use, nonstd),
        "device_id": device_id if device_id is not None else _s_hex(rng, "sd_"),
        "sim_hash": sim_hash if sim_hash is not None else _s_hex(rng, "ss_"),
        "payout_account_hash": payout if payout is not None else _s_hex(rng, "sp_"),
        "ifsc": ifsc_raw if ifsc_raw is not None else _fmt_ifsc(rng, b_def, nonstd),
        "amount": int(round(amount)) if amount is not None else _sample_amt(rng, sub500),
        "channel": rng.choices(["android", "ios", "web"], weights=[0.80, 0.12, 0.08], k=1)[0],
        "ring_key": ring_key,
    }


def _gen_shift_ring(
    rng: random.Random,
    motif: str,
    ring_key: str,
    size: int,
    start_dt: dt.datetime,
    window_days: int,
    *,
    nonstd: bool,
    sub500: bool,
    mixed_tz: bool,
    amt_jitter: bool,
    dense_pins: list[str] | None,
) -> list[dict[str, Any]]:
    pin, bank = _pick_hub(rng, dense_pins)
    shared_ifsc = _fmt_ifsc(rng, bank, nonstd)
    base_ts = start_dt + dt.timedelta(days=rng.randint(2, max(3, window_days - 10)), hours=rng.randint(1, 21))
    rows: list[dict[str, Any]] = []

    if motif == "burner_sim_farm":
        n_dev = 1 if size <= 5 else (2 if size < 14 else 3)
        devs = [_s_hex(rng, "sd_") for _ in range(n_dev)]
        bridge_pay = _s_hex(rng, "sp_")
        for k in range(size):
            ts = base_ts + dt.timedelta(minutes=k * rng.randint(4, 15))
            pay = bridge_pay if (n_dev > 1 and k < n_dev) else _s_hex(rng, "sp_")
            rows.append(_make_row(rng, start_dt, window_days, nonstd=nonstd, sub500=sub500, mixed_tz=mixed_tz, dense_pins=dense_pins, ts_utc=ts, pin=pin, device_id=devs[k % n_dev], payout=pay, ring_key=ring_key))

    elif motif == "slow_payout_funnel":
        n_mules = 1 if size < 12 else 2
        mules = [_s_hex(rng, "sp_") for _ in range(n_mules)]
        bridge_dev = _s_hex(rng, "sd_")
        span_d = rng.randint(14, min(55, max(15, window_days - 5)))
        t_start = start_dt + dt.timedelta(days=rng.randint(1, max(2, window_days - span_d - 1)), hours=10)
        for k in range(size):
            p_rand, _ = _pick_hub(rng, dense_pins)
            day_off = int((k * span_d) / max(1, size - 1))
            ts = t_start + dt.timedelta(days=day_off, minutes=rng.randint(0, 180))
            dev = bridge_dev if (n_mules == 2 and k in (0, 1)) else _s_hex(rng, "sd_")
            rows.append(_make_row(rng, start_dt, window_days, nonstd=nonstd, sub500=sub500, mixed_tz=mixed_tz, dense_pins=dense_pins, ts_utc=ts, pin=p_rand, device_id=dev, payout=mules[k % n_mules], ifsc_raw=shared_ifsc, ring_key=ring_key))

    elif motif == "chain_cycle_mule":
        # Chain / cycle across device -> sim -> payout -> device hops
        devs = [_s_hex(rng, "sd_") for _ in range(size)]
        sims = [_s_hex(rng, "ss_") for _ in range(size)]
        pays = [_s_hex(rng, "sp_") for _ in range(size)]
        for k in range(size):
            ts = base_ts + dt.timedelta(minutes=k * rng.randint(10, 40))
            if k % 3 == 0:
                sim_k = sims[k]
                dev_k = devs[k]
                pay_k = pays[k]
            elif k % 3 == 1:
                sim_k = sims[k - 1]  # shares SIM with previous
                dev_k = devs[k]
                pay_k = pays[k]
            else:
                sim_k = sims[k]
                dev_k = devs[k - 1] if k >= 2 else devs[0]
                pay_k = pays[k - 1]  # shares payout with previous
            # Close cycle on last node back to node 0
            if k == size - 1 and size >= 4:
                pay_k = pays[0]
            rows.append(_make_row(rng, start_dt, window_days, nonstd=nonstd, sub500=sub500, mixed_tz=mixed_tz, dense_pins=dense_pins, ts_utc=ts, pin=pin, device_id=dev_k, sim_hash=sim_k, payout=pay_k, ifsc_raw=shared_ifsc, ring_key=ring_key))

    elif motif == "cross_pin_identity":
        anchor_name = f"{rng.choice(SHIFT_FIRST_NAMES)} {rng.choice(SHIFT_LAST_NAMES)}"
        anchor_dob = dt.date(2026 - rng.randint(24, 44), rng.randint(1, 12), rng.randint(1, 28))
        # Unique rare middle/double token or standard full name with exact DOB across varied PINs
        for k in range(size):
            p_rand, _ = _pick_hub(rng, dense_pins)
            ts = base_ts + dt.timedelta(minutes=k * rng.randint(15, 60))
            rows.append(_make_row(rng, start_dt, window_days, nonstd=nonstd, sub500=sub500, mixed_tz=mixed_tz, dense_pins=dense_pins, ts_utc=ts, name=anchor_name, dob=anchor_dob, pin=p_rand, ifsc_raw=shared_ifsc, ring_key=ring_key))

    elif motif == "jittered_burst":
        base_amt = 320 if sub500 else rng.choice([10000, 15000, 20000, 30000])
        pair_sims = [_s_hex(rng, "ss_"), _s_hex(rng, "ss_")]
        for k in range(size):
            ts = base_ts + dt.timedelta(minutes=k * rng.randint(2, 7))
            amt_k = base_amt * rng.uniform(0.95, 1.05) if amt_jitter else base_amt
            sim_k = pair_sims[0] if k in (0, 1) else (pair_sims[1] if (size >= 4 and k in (2, 3)) else _s_hex(rng, "ss_"))
            rows.append(_make_row(rng, start_dt, window_days, nonstd=nonstd, sub500=sub500, mixed_tz=mixed_tz, dense_pins=dense_pins, ts_utc=ts, pin=pin, sim_hash=sim_k, ifsc_raw=shared_ifsc, amount=amt_k, ring_key=ring_key))

    else:  # same_pin_synth_jitter
        anchor_name = f"{rng.choice(SHIFT_FIRST_NAMES)} {rng.choice(SHIFT_LAST_NAMES)}"
        anchor_dob = dt.date(2026 - rng.randint(24, 44), rng.randint(1, 12), rng.randint(1, 28))
        base_amt = 280 if sub500 else rng.choice([8000, 12000, 25000])
        for k in range(size):
            ts = base_ts + dt.timedelta(minutes=k * rng.randint(12, 45))
            dob_k = anchor_dob if k == 0 else anchor_dob + dt.timedelta(days=rng.choice([-14, -7, -3, -1, 1, 2, 7, 14]))
            name_k = anchor_name if k == 0 else _mutate_name(rng, anchor_name)
            amt_k = base_amt * rng.uniform(0.95, 1.05) if amt_jitter else base_amt
            rows.append(_make_row(rng, start_dt, window_days, nonstd=nonstd, sub500=sub500, mixed_tz=mixed_tz, dense_pins=dense_pins, ts_utc=ts, name=name_k, dob=dob_k, pin=pin, ifsc_raw=shared_ifsc, amount=amt_k, ring_key=ring_key))

    return rows


def build_shift_world(spec: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, set[str]]]:
    rng = random.Random(spec["seed"])
    total_rows: int = spec["rows"]
    fraud_rate: float = spec["fraud_rate"]
    window_days: int = spec.get("window_days", 85)
    min_sz, max_sz = spec.get("ring_size_range", (6, 16))
    motifs: list[str] = spec.get("motifs", ["burner_sim_farm", "slow_payout_funnel", "same_pin_synth_jitter", "jittered_burst"])
    nonstd: bool = spec.get("nonstd", False)
    sub500: bool = spec.get("sub500", False)
    mixed_tz: bool = spec.get("mixed_tz", False)
    amt_jitter: bool = spec.get("amt_jitter", False)
    salary_spikes: bool = spec.get("salary_spikes", False)
    dense_pins: list[str] | None = spec.get("dense_pins")
    kiosk_sizes: list[int] = spec.get("kiosk_sizes", [])
    placeholder_noise: float = spec.get("placeholder_noise", 0.0)

    start_dt = dt.datetime(2026, 3, 1, 0, 0, 0)
    records: list[dict[str, Any]] = []

    target_fraud = int(round(total_rows * fraud_rate))
    fraud_added = 0
    r_idx = 1
    while fraud_added < target_fraud:
        motif = motifs[(r_idx - 1) % len(motifs)]
        size = rng.randint(min_sz, max_sz)
        if fraud_added + size > target_fraud + 4 and (target_fraud - fraud_added) >= 3:
            size = target_fraud - fraud_added
        if size < 3:
            break
        ring_key = f"SR{r_idx:03d}"
        r_idx += 1
        r_rows = _gen_shift_ring(
            rng, motif, ring_key, size, start_dt, window_days,
            nonstd=nonstd, sub500=sub500, mixed_tz=mixed_tz, amt_jitter=amt_jitter, dense_pins=dense_pins,
        )
        records.extend(r_rows)
        fraud_added += len(r_rows)

    # Benign households
    for _ in range(max(4, total_rows // 300)):
        pin, bank = _pick_hub(rng, dense_pins)
        ifsc_h = _fmt_ifsc(rng, bank, nonstd)
        dev_h = _s_hex(rng, "sdhh_")
        t1 = start_dt + dt.timedelta(days=rng.randint(1, max(2, window_days - 35)), hours=11)
        t2 = t1 + dt.timedelta(days=rng.randint(10, 30))
        records.append(_make_row(rng, start_dt, window_days, nonstd=nonstd, sub500=sub500, mixed_tz=mixed_tz, dense_pins=dense_pins, ts_utc=t1, pin=pin, device_id=dev_h, ifsc_raw=ifsc_h))
        records.append(_make_row(rng, start_dt, window_days, nonstd=nonstd, sub500=sub500, mixed_tz=mixed_tz, dense_pins=dense_pins, ts_utc=t2, pin=pin, device_id=dev_h, ifsc_raw=ifsc_h))

    # Benign kiosks (sizes 6-30)
    for ksz in kiosk_sizes:
        k_dev = _s_hex(rng, "sdkiosk_")
        k_pin, k_bank = _pick_hub(rng, dense_pins)
        span_d = rng.randint(18, min(55, window_days - 2))
        base_d = rng.randint(0, max(0, window_days - span_d - 1))
        for k in range(ksz):
            day_off = base_d + int((k * span_d) / max(1, ksz - 1))
            ts_k = start_dt + dt.timedelta(days=day_off, hours=rng.randint(9, 19), minutes=rng.randint(0, 59))
            records.append(_make_row(rng, start_dt, window_days, nonstd=nonstd, sub500=sub500, mixed_tz=mixed_tz, dense_pins=dense_pins, ts_utc=ts_k, pin=k_pin, device_id=k_dev))

    # Benign salary-day spikes (same PIN + IFSC + round amount within 2h across unrelated people)
    if salary_spikes:
        for _ in range(3):
            s_pin, s_bank = _pick_hub(rng, dense_pins)
            s_ifsc = _fmt_ifsc(rng, s_bank, nonstd)
            s_amt = 250 if sub500 else 10000
            t_sal = start_dt + dt.timedelta(days=rng.choice([1, 31, 61]), hours=10)
            for m in range(rng.randint(5, 9)):
                ts_m = t_sal + dt.timedelta(minutes=m * rng.randint(8, 18))
                records.append(_make_row(rng, start_dt, window_days, nonstd=nonstd, sub500=sub500, mixed_tz=mixed_tz, dense_pins=dense_pins, ts_utc=ts_m, pin=s_pin, ifsc_raw=s_ifsc, amount=s_amt))

    # Background borrowers
    while len(records) < total_rows:
        rec = _make_row(rng, start_dt, window_days, nonstd=nonstd, sub500=sub500, mixed_tz=mixed_tz, dense_pins=dense_pins)
        if placeholder_noise > 0.0 and rng.random() < placeholder_noise:
            rec["device_id"] = "UNKNOWN_PLACEHOLDER"
        records.append(rec)

    rng.shuffle(records)
    app_to_ring: dict[str, str] = {}
    true_rings: dict[str, set[str]] = defaultdict(set)
    for idx, rec in enumerate(records, start=1):
        aid = f"SW_{spec['seed']}_{idx:05d}"
        rec["application_id"] = aid
        if rec["ring_key"]:
            app_to_ring[aid] = rec["ring_key"]
            true_rings[rec["ring_key"]].add(aid)

    return records, app_to_ring, dict(true_rings)


WORLD_SPECS: list[dict[str, Any]] = [
    {"name": "w01_zero_fraud_spikes", "seed": 9101, "rows": 2500, "fraud_rate": 0.00, "salary_spikes": True, "kiosk_sizes": [8, 18]},
    {"name": "w02_small_rings_3_5", "seed": 9102, "rows": 2500, "fraud_rate": 0.05, "ring_size_range": (3, 5)},
    {"name": "w03_large_rings_18_30", "seed": 9103, "rows": 3500, "fraud_rate": 0.07, "ring_size_range": (18, 30)},
    {"name": "w04_cross_pin_identity", "seed": 9104, "rows": 2500, "fraud_rate": 0.05, "motifs": ["cross_pin_identity", "burner_sim_farm"], "ring_size_range": (5, 14)},
    {"name": "w05_slow_payout_7_60d", "seed": 9105, "rows": 2500, "fraud_rate": 0.05, "motifs": ["slow_payout_funnel", "same_pin_synth_jitter"]},
    {"name": "w06_chain_and_cycle_mules", "seed": 9106, "rows": 2500, "fraud_rate": 0.06, "motifs": ["chain_cycle_mule"], "ring_size_range": (5, 14)},
    {"name": "w07_amount_jitter_5pct", "seed": 9107, "rows": 2500, "fraud_rate": 0.06, "amt_jitter": True, "motifs": ["jittered_burst", "same_pin_synth_jitter"]},
    {"name": "w08_salary_day_spikes", "seed": 9108, "rows": 3000, "fraud_rate": 0.04, "salary_spikes": True},
    {"name": "w09_dense_50k_few_pins", "seed": 9109, "rows": 50000, "fraud_rate": 0.04, "dense_pins": ["495001", "495677", "790001", "670001", "175001", "311001"], "salary_spikes": True},
    {"name": "w10_nonstandard_pin_ifsc", "seed": 9110, "rows": 2500, "fraud_rate": 0.06, "nonstd": True},
    {"name": "w11_mixed_timezones", "seed": 9111, "rows": 2500, "fraud_rate": 0.06, "mixed_tz": True},
    {"name": "w12_small_medium_kiosks", "seed": 9112, "rows": 2500, "fraud_rate": 0.05, "kiosk_sizes": [6, 9, 11, 22]},
    {"name": "w13_low_fraud_2pct", "seed": 9113, "rows": 3000, "fraud_rate": 0.02},
    {"name": "w14_high_fraud_10pct", "seed": 9114, "rows": 3000, "fraud_rate": 0.10},
    {"name": "w15_combo_jitter_nonstd", "seed": 9115, "rows": 2500, "fraud_rate": 0.06, "nonstd": True, "amt_jitter": True, "motifs": ["jittered_burst", "same_pin_synth_jitter", "slow_payout_funnel"]},
    {"name": "w16_combo_crosspin_slow", "seed": 9116, "rows": 2500, "fraud_rate": 0.06, "motifs": ["cross_pin_identity", "slow_payout_funnel", "chain_cycle_mule"]},
    {"name": "w17_combo_tz_salary", "seed": 9117, "rows": 2500, "fraud_rate": 0.05, "mixed_tz": True, "salary_spikes": True},
    {"name": "w18_combo_chains_smallkiosk", "seed": 9118, "rows": 2500, "fraud_rate": 0.06, "motifs": ["chain_cycle_mule", "burner_sim_farm"], "ring_size_range": (4, 12), "kiosk_sizes": [7, 10]},
    {"name": "w19_sub500_micro_loans", "seed": 9119, "rows": 2500, "fraud_rate": 0.06, "sub500": True, "amt_jitter": True},
    {"name": "w20_mixed_all_shifts_a", "seed": 9120, "rows": 3000, "fraud_rate": 0.06, "ring_size_range": (3, 20), "nonstd": True, "mixed_tz": True, "amt_jitter": True, "kiosk_sizes": [8, 20], "motifs": ["burner_sim_farm", "slow_payout_funnel", "chain_cycle_mule", "cross_pin_identity", "jittered_burst"]},
    {"name": "w21_mixed_all_shifts_b", "seed": 9121, "rows": 3000, "fraud_rate": 0.08, "ring_size_range": (4, 24), "nonstd": True, "mixed_tz": True, "amt_jitter": True, "salary_spikes": True, "motifs": ["slow_payout_funnel", "cross_pin_identity", "same_pin_synth_jitter", "jittered_burst"]},
    {"name": "w22_dirty_placeholders_25pct", "seed": 9122, "rows": 2500, "fraud_rate": 0.05, "placeholder_noise": 0.25},
]


def _write_csv(path: str, records: list[dict[str, Any]]) -> None:
    cols = list(pipeline_run.REQUIRED_COLS)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in records:
            w.writerow([r[c] for c in cols])


def run_shift_eval(model_dir: str, *, include_50k: bool = True) -> dict[str, Any]:
    worlds_out: dict[str, dict[str, Any]] = {}
    t_all = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        for spec in WORLD_SPECS:
            if not include_50k and spec["rows"] >= 20000:
                continue
            name = spec["name"]
            records, app_to_ring, true_rings = build_shift_world(spec)
            csv_path = os.path.join(td, f"{name}.csv")
            _write_csv(csv_path, records)

            t0 = time.perf_counter()
            loaded, _ = pipeline_run.load_applications(csv_path)
            preds, pipe = pipeline_run.run_pipeline(loaded, model_dir)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            pred_rings: dict[str, set[str]] = defaultdict(set)
            y_true: list[int] = []
            y_score: list[float] = []
            for aid, sc, rid in preds:
                y_true.append(1 if aid in app_to_ring else 0)
                y_score.append(sc)
                if rid:
                    pred_rings[rid].add(aid)

            if true_rings:
                rm = lofo_eval.evaluate_ring_matching(true_rings, dict(pred_rings), jaccard_threshold=0.5)
                r2 = lofo_eval.compute_recall_at_fpr(y_true, y_score, max_fpr=0.02)
                worlds_out[name] = {
                    "rows": len(loaded),
                    "true_rings": rm["true_rings"],
                    "pred_rings": rm["pred_rings"],
                    "matched_rings": rm["matched_rings"],
                    "recall_at_2pct_fpr": round(r2, 4),
                    "ring_precision": round(rm["ring_precision"], 4),
                    "ring_recall": round(rm["ring_recall"], 4),
                    "ring_f1": round(rm["ring_f1"], 4),
                    "latency_ms": round(elapsed_ms, 1),
                    "is_zero_fraud": False,
                }
            else:
                worlds_out[name] = {
                    "rows": len(loaded),
                    "true_rings": 0,
                    "pred_rings": len(pred_rings),
                    "matched_rings": 0,
                    "max_score": round(max(y_score, default=0.0), 4),
                    "latency_ms": round(elapsed_ms, 1),
                    "is_zero_fraud": True,
                }

    fraud_worlds = [v for v in worlds_out.values() if not v["is_zero_fraud"]]
    mean_r2 = sum(v["recall_at_2pct_fpr"] for v in fraud_worlds) / len(fraud_worlds)
    mean_f1 = sum(v["ring_f1"] for v in fraud_worlds) / len(fraud_worlds)
    min_r2 = min(v["recall_at_2pct_fpr"] for v in fraud_worlds)
    min_f1 = min(v["ring_f1"] for v in fraud_worlds)
    zero_fp_rings = sum(v["pred_rings"] for v in worlds_out.values() if v["is_zero_fraud"])

    return {
        "summary": {
            "worlds_total": len(worlds_out),
            "fraud_worlds": len(fraud_worlds),
            "mean_recall_at_2pct_fpr": round(mean_r2, 4),
            "mean_ring_f1": round(mean_f1, 4),
            "worst_recall_at_2pct_fpr": round(min_r2, 4),
            "worst_ring_f1": round(min_f1, 4),
            "zero_fraud_fp_rings": zero_fp_rings,
            "total_ms": round((time.perf_counter() - t_all) * 1000.0, 1),
        },
        "worlds": worlds_out,
    }


def check_gate(baseline: dict[str, Any], candidate: dict[str, Any], max_drop: float = 0.02) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    bs, cs = baseline["summary"], candidate["summary"]
    if cs["mean_recall_at_2pct_fpr"] <= bs["mean_recall_at_2pct_fpr"]:
        reasons.append(
            f"mean R@2%FPR did not improve ({bs['mean_recall_at_2pct_fpr']:.4f} -> {cs['mean_recall_at_2pct_fpr']:.4f})"
        )
    if cs["mean_ring_f1"] <= bs["mean_ring_f1"]:
        reasons.append(
            f"mean Ring-F1 did not improve ({bs['mean_ring_f1']:.4f} -> {cs['mean_ring_f1']:.4f})"
        )
    if cs["zero_fraud_fp_rings"] > bs["zero_fraud_fp_rings"]:
        reasons.append(
            f"zero-fraud FP rings increased ({bs['zero_fraud_fp_rings']} -> {cs['zero_fraud_fp_rings']})"
        )
    for wname, bw in baseline["worlds"].items():
        if bw.get("is_zero_fraud"):
            continue
        cw = candidate["worlds"][wname]
        if bw["recall_at_2pct_fpr"] - cw["recall_at_2pct_fpr"] > max_drop:
            reasons.append(
                f"{wname} R@2%FPR dropped > {max_drop}: {bw['recall_at_2pct_fpr']:.4f} -> {cw['recall_at_2pct_fpr']:.4f}"
            )
        if bw["ring_f1"] - cw["ring_f1"] > max_drop:
            reasons.append(
                f"{wname} Ring-F1 dropped > {max_drop}: {bw['ring_f1']:.4f} -> {cw['ring_f1']:.4f}"
            )
    return len(reasons) == 0, reasons


def main() -> int:
    ap = argparse.ArgumentParser(description="Run 22-world shifted generalization harness (P1-0).")
    ap.add_argument("--model-dir", default=os.path.join(ROOT_DIR, "models"))
    ap.add_argument("--save-baseline", default="")
    ap.add_argument("--compare", default="")
    ap.add_argument("--skip-50k", action="store_true")
    args = ap.parse_args()

    res = run_shift_eval(args.model_dir, include_50k=not args.skip_50k)
    s = res["summary"]
    print(
        f"Shift Harness ({s['worlds_total']} worlds, {s['fraud_worlds']} fraud): "
        f"Mean R@2%FPR={s['mean_recall_at_2pct_fpr']:.4f} (worst={s['worst_recall_at_2pct_fpr']:.4f}) | "
        f"Mean Ring-F1={s['mean_ring_f1']:.4f} (worst={s['worst_ring_f1']:.4f}) | "
        f"0%-fraud FP rings={s['zero_fraud_fp_rings']} | total={s['total_ms']:.1f}ms"
    )
    for wname, w in res["worlds"].items():
        if w["is_zero_fraud"]:
            print(f"  [{wname}] rows={w['rows']} pred_rings={w['pred_rings']} max_score={w['max_score']:.4f} ({w['latency_ms']}ms)")
        else:
            print(
                f"  [{wname}] rows={w['rows']} matched={w['matched_rings']}/{w['true_rings']} "
                f"(pred={w['pred_rings']}) R@2%FPR={w['recall_at_2pct_fpr']:.4f} "
                f"Ring-F1={w['ring_f1']:.4f} ({w['latency_ms']}ms)"
            )

    if args.save_baseline:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_baseline)), exist_ok=True)
        with open(args.save_baseline, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, sort_keys=True)
        print(f"Saved baseline JSON to {args.save_baseline}")

    if args.compare:
        with open(args.compare, encoding="utf-8") as f:
            base = json.load(f)
        ok, reasons = check_gate(base, res)
        print(f"GATE: {'PASS' if ok else 'FAIL'}")
        for r in reasons:
            print(f"  - {r}")
        return 0 if ok else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
