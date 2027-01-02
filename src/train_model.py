#!/usr/bin/env python3
"""Domain-randomized synthetic GBDT trainer for PS-02.

Kept separate from src/train_corpus.py (the standalone 50k corpus generator).
Trains two compact, zero-dependency, deterministic JSON GBDT models on
disjoint synthetic worlds (zero access to testcases/ or dev/):
  - models/graph_only.json      (pruned graph + bipartite topology features)
  - models/graph_plus_temp.json (graph + causal temporal/behavioral features)

Usage:
    python src/train_model.py --out-dir models --seed 2027
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
import datetime as dt
import hashlib
import json
import math
import os
import random
import sys
import time
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(HERE, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import clustering  # noqa: E402
import graph_features  # noqa: E402
import run as pipeline_run  # noqa: E402
import scorer  # noqa: E402
import temporal_features  # noqa: E402

# Disjoint synthetic regional PIN/bank priors (deliberately disjoint from testcases/)
TRAIN_REGIONAL_PRIORS = [
    (["530001", "530016", "530026", "520001", "522001"], ["SBIN", "UBIN", "CNRB", "HDFC", "ICIC"]),
    (["682001", "682018", "695001", "673001", "680001"], ["FDRL", "SBIN", "CSBK", "HDFC", "CNRB"]),
    (["462001", "452001", "474001", "482001", "492001"], ["SBIN", "PUNB", "CBIN", "BARB", "UTIB"]),
    (["751001", "753001", "768001", "834001", "826001"], ["SBIN", "UCBA", "BKID", "UBIN", "PUNB"]),
    (["141001", "160001", "143001", "124001", "134109"], ["PUNB", "HDFC", "ICIC", "SBIN", "PSIB"]),
    (["395001", "390001", "360001", "388001", "370001"], ["BARB", "HDFC", "ICIC", "KKBK", "SBIN"]),
    (["208001", "282001", "221001", "250001", "248001"], ["SBIN", "PUNB", "BARB", "UBIN", "IDIB"]),
    (["641001", "625001", "620001", "636001", "605001"], ["IOBA", "IDIB", "TMBL", "CNRB", "HDFC"]),
]

TRAIN_FIRST_NAMES = [
    "Karthik", "Nikhil", "Pranav", "Siddharth", "Harsh", "Varun", "Tarun", "Deepak",
    "Naveen", "Prakash", "Ramesh", "Mahesh", "Ganesh", "Rajesh", "Santosh", "Ashok",
    "Pankaj", "Sachin", "Akash", "Mohit", "Sumit", "Kunal", "Tushar", "Yash",
    "Bhavna", "Divya", "Swati", "Shweta", "Pallavi", "Rashmi", "Komal", "Preeti",
    "Jyoti", "Archana", "Sonal", "Kriti", "Madhuri", "Bharti", "Seema", "Geeta",
    "Zoya", "Salman", "Tariq", "Irfan", "Sameer", "Wasim", "Amina", "Sana",
]

TRAIN_LAST_NAMES = [
    "Kulkarni", "Deshmukh", "Patil", "Chauhan", "Thakur", "Pandey", "Tiwari", "Dubey",
    "Bhat", "Shetty", "Hegde", "Pillai", "Kamat", "Naidu", "Choudhary", "Bansal",
    "Agarwal", "Jain", "Saxena", "Srivastava", "Kaur", "Gill", "Malhotra", "Kapoor",
    "Siddiqui", "Qureshi", "Shaikh", "Rathore", "Solanki", "Parmar", "Mandal", "Saha",
]

# Excluded from tree splits so models cannot memorize dataset size N, city PIN density, raw INR tiers, or clock-hour quirks.
SCALE_SENSITIVE_FEATURES = {
    "pin_idf",
    "ifsc_idf",
    "name_dob_idf",
    "amount_log",
    "amount_is_round_1k",
    "amount_is_round_5k",
    "odd_hour_utc",
    "comp_odd_hour_ratio",
    "pin_vel_15m",
    "pin_vel_1h",
    "pin_vel_6h",
    "pin_vel_24h",
    "ifsc_vel_15m",
    "ifsc_vel_1h",
    "ifsc_vel_6h",
    "ifsc_vel_24h",
    "pin_gap_burst",
    "ifsc_gap_burst",
}

ALL_TRAIN_FAMILIES = (
    "burner_sim_farm",
    "mule_payout_funnel",
    "synthetic_identity_jitter",
    "coordinated_velocity_burst",
    "slow_drip_shared_device",
    "two_phone_soft_bridged",
    "scattered_pin_device_farm",
    "varied_amount_burst",
)


def _rand_hex(rng: random.Random, prefix: str = "", length: int = 16) -> str:
    raw = f"{rng.getrandbits(128):032x}{rng.getrandbits(64):016x}"
    return f"{prefix}{hashlib.sha256(raw.encode('ascii')).hexdigest()[:length]}"


def _pick_region(rng: random.Random) -> tuple[str, str]:
    pins, banks = rng.choice(TRAIN_REGIONAL_PRIORS)
    return rng.choice(pins), rng.choice(banks)


def _make_ifsc(rng: random.Random, bank: str) -> str:
    return f"{bank}0{rng.randint(1000, 999999):06d}"


def _rand_dob(rng: random.Random, min_age: int = 21, max_age: int = 58) -> dt.date:
    return dt.date(2025 - rng.randint(min_age, max_age), rng.randint(1, 12), rng.randint(1, 28))


def _mutate_indian_name(rng: random.Random, name: str) -> str:
    parts = name.split(" ", 1)
    if len(parts) < 2:
        return name
    first, last = parts
    swaps = [
        ("aa", "a"), ("ee", "i"), ("oo", "u"), ("sh", "s"),
        ("v", "b"), ("b", "v"), ("ph", "f"), ("kh", "q"),
        ("q", "k"), ("th", "t"), ("dh", "d"), ("i", "e"),
    ]
    target = first if rng.random() < 0.65 else last
    mutated = target
    rng.shuffle(swaps)
    for src, dst in swaps:
        pos = mutated.lower().find(src)
        if pos >= 0:
            mutated = mutated[:pos] + dst + mutated[pos + len(src):]
            break
    if mutated == target and len(target) >= 4:
        i = rng.randint(1, len(target) - 2)
        mutated = target[:i] + target[i + 1] + target[i] + target[i + 2:]
    return f"{mutated} {last}" if target == first else f"{first} {mutated}"


def _sample_amount(rng: random.Random, regime: str) -> float:
    if regime == "micro":
        return float(rng.choice([1000, 2000, 3000, 5000, 7500, 10000, 12000, 15000]))
    if regime == "mid":
        return float(rng.choice([5000, 10000, 15000, 20000, 25000, 30000, 40000, 50000]))
    return float(rng.randint(15, 480) * 100 + rng.choice([0, 0, 50, 250, 500]))


def _make_row(
    rng: random.Random,
    start_dt: dt.datetime,
    window_days: int,
    amt_regime: str,
    *,
    ts_dt: dt.datetime | None = None,
    name: str | None = None,
    dob: dt.date | None = None,
    pin_code: str | None = None,
    device_id: str | None = None,
    sim_hash: str | None = None,
    payout_account_hash: str | None = None,
    ifsc: str | None = None,
    amount: float | None = None,
    channel: str | None = None,
    label: int = 0,
    family: str = "legitimate",
) -> dict[str, Any]:
    pin_def, bank_def = _pick_region(rng)
    if ts_dt is None:
        day_off = rng.randint(0, max(1, window_days - 1))
        hour = rng.randint(8, 22) if rng.random() < 0.86 else rng.choice([0, 1, 2, 3, 4, 5, 6, 7, 23])
        ts_dt = start_dt + dt.timedelta(
            days=day_off,
            hours=hour,
            minutes=rng.randint(0, 59),
            seconds=rng.randint(0, 59),
        )
    ch = channel or rng.choices(["android", "ios", "web"], weights=[0.80, 0.12, 0.08], k=1)[0]
    row_pin = pin_code if pin_code is not None else pin_def
    row_ifsc = ifsc if ifsc is not None else _make_ifsc(rng, bank_def)
    row_amt = amount if amount is not None else _sample_amount(rng, amt_regime)
    return {
        "application_id": "",
        "ts": ts_dt,
        "ts_valid": ts_dt is not None,
        "name": name if name is not None else f"{rng.choice(TRAIN_FIRST_NAMES)} {rng.choice(TRAIN_LAST_NAMES)}",
        "dob": dob if dob is not None else _rand_dob(rng),
        "dob_valid": True,
        "pin_code": row_pin,
        "pin_valid": bool(row_pin),
        "device_id": device_id if device_id is not None else _rand_hex(rng, "td_"),
        "sim_hash": sim_hash if sim_hash is not None else _rand_hex(rng, "ts_"),
        "payout_account_hash": payout_account_hash if payout_account_hash is not None else _rand_hex(rng, "tp_"),
        "ifsc": row_ifsc,
        "ifsc_valid": bool(row_ifsc),
        "amount": row_amt,
        "amount_valid": row_amt is not None,
        "channel": ch,
        "channel_valid": True,
        "_label": label,
        "_family": family,
    }


def _clamp_ts(ts_dt: dt.datetime, start_dt: dt.datetime, window_days: int) -> dt.datetime:
    max_dt = start_dt + dt.timedelta(days=max(1, window_days), hours=23, minutes=59, seconds=59)
    if ts_dt < start_dt:
        return start_dt
    if ts_dt > max_dt:
        return max_dt
    return ts_dt


def _gen_ring(
    rng: random.Random,
    family: str,
    size: int,
    start_dt: dt.datetime,
    window_days: int,
    amt_regime: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    pin, bank = _pick_region(rng)
    base_ts = start_dt + dt.timedelta(days=rng.randint(2, max(3, window_days - 6)), hours=rng.randint(0, 22))
    if family == "burner_sim_farm":
        n_dev = 1 if size <= 5 else (2 if size < 14 else 3)
        devs = [_rand_hex(rng, "td_") for _ in range(n_dev)]
        bridge_pay = _rand_hex(rng, "tp_")
        for k in range(size):
            step = max(1, int(rng.expovariate(1.0 / 12.0)))
            ts = _clamp_ts(base_ts + dt.timedelta(minutes=k * min(step, 35) + rng.randint(0, 4)), start_dt, window_days)
            pay = bridge_pay if (n_dev > 1 and k < n_dev) else _rand_hex(rng, "tp_")
            rows.append(_make_row(rng, start_dt, window_days, amt_regime, ts_dt=ts, pin_code=pin, device_id=devs[k % n_dev], payout_account_hash=pay, ifsc=_make_ifsc(rng, bank), channel="android", label=1, family=family))
    elif family == "mule_payout_funnel":
        n_mules = 1 if size < 11 else 2
        mules = [_rand_hex(rng, "tp_") for _ in range(n_mules)]
        shared_ifsc = _make_ifsc(rng, bank)
        bridge_dev = _rand_hex(rng, "td_")
        bimodal = rng.random() < 0.35
        for k in range(size):
            p_rand, _ = _pick_region(rng)
            day_shift = 15 if (bimodal and k >= size // 2) else 0
            ts = _clamp_ts(base_ts + dt.timedelta(days=day_shift, minutes=k * rng.randint(8, 35)), start_dt, window_days)
            dev = bridge_dev if (n_mules == 2 and k in (0, 1)) else _rand_hex(rng, "td_")
            rows.append(_make_row(rng, start_dt, window_days, amt_regime, ts_dt=ts, pin_code=p_rand, device_id=dev, payout_account_hash=mules[k % n_mules], ifsc=shared_ifsc, label=1, family=family))
    elif family == "synthetic_identity_jitter":
        anchor_name = f"{rng.choice(TRAIN_FIRST_NAMES)} {rng.choice(TRAIN_LAST_NAMES)}"
        anchor_dob = _rand_dob(rng, 23, 45)
        shared_ifsc = _make_ifsc(rng, bank)
        fixed_amt = _sample_amount(rng, amt_regime)
        for k in range(size):
            ts = _clamp_ts(base_ts + dt.timedelta(minutes=k * rng.randint(10, 60)), start_dt, window_days)
            dob_k = anchor_dob if k == 0 else anchor_dob + dt.timedelta(days=rng.choice([-21, -14, -7, -3, -1, 1, 2, 5, 10, 20]))
            name_k = anchor_name if k == 0 else _mutate_indian_name(rng, anchor_name)
            rows.append(_make_row(rng, start_dt, window_days, amt_regime, ts_dt=ts, name=name_k, dob=dob_k, pin_code=pin, ifsc=shared_ifsc, amount=fixed_amt, label=1, family=family))
    elif family == "coordinated_velocity_burst":
        shared_ifsc = _make_ifsc(rng, bank)
        target_amt = float(rng.choice([10000, 15000, 20000, 25000, 30000, 40000]))
        burst_base = start_dt + dt.timedelta(days=rng.randint(2, max(3, window_days - 4)), hours=rng.randint(0, 22))
        pair_sims = [_rand_hex(rng, "ts_"), _rand_hex(rng, "ts_")]
        has_sparse_sim = rng.random() < 0.6
        for k in range(size):
            ts = _clamp_ts(burst_base + dt.timedelta(minutes=k * rng.randint(2, 7), seconds=rng.randint(0, 59)), start_dt, window_days)
            sim = pair_sims[0] if (has_sparse_sim and k in (0, 1)) else (pair_sims[1] if (has_sparse_sim and k in (2, 3)) else None)
            rows.append(_make_row(rng, start_dt, window_days, amt_regime, ts_dt=ts, pin_code=pin, sim_hash=sim, ifsc=shared_ifsc, amount=target_amt, label=1, family=family))
    elif family == "slow_drip_shared_device":
        dev = _rand_hex(rng, "td_")
        pay = _rand_hex(rng, "tp_") if rng.random() < 0.7 else None
        drip_base = start_dt + dt.timedelta(days=rng.randint(1, max(2, window_days // 3)))
        for k in range(size):
            ts = _clamp_ts(drip_base + dt.timedelta(days=k * rng.randint(1, 3), hours=rng.randint(9, 20)), start_dt, window_days)
            rows.append(_make_row(rng, start_dt, window_days, amt_regime, ts_dt=ts, device_id=dev, payout_account_hash=pay, label=1, family=family))
    elif family == "scattered_pin_device_farm":
        # S1-style: 1 device over 35-72d serving pan-India scattered PINs, unique payouts/names/SIMs
        dev = _rand_hex(rng, "td_farm_")
        span_days = rng.randint(35, max(36, min(72, window_days - 2)))
        base_day = rng.randint(0, max(1, window_days - span_days - 1))
        for k in range(size):
            p_rand, b_rand = _pick_region(rng)
            day_off = base_day + int((k * span_days) / max(1, size - 1))
            ts = _clamp_ts(start_dt + dt.timedelta(days=day_off, hours=rng.randint(9, 20), minutes=rng.randint(0, 59)), start_dt, window_days)
            rows.append(_make_row(rng, start_dt, window_days, amt_regime, ts_dt=ts, pin_code=p_rand, device_id=dev, ifsc=_make_ifsc(rng, b_rand), label=1, family=family))
    elif family == "varied_amount_burst":
        # S5-style: tight PIN+IFSC burst with zero shared hard IDs and varied ticket sizes (7k-27k)
        shared_ifsc = _make_ifsc(rng, bank)
        burst_base = start_dt + dt.timedelta(days=rng.randint(2, max(3, window_days - 4)), hours=rng.randint(0, 22))
        for k in range(size):
            ts = _clamp_ts(burst_base + dt.timedelta(minutes=k * rng.randint(2, 5), seconds=rng.randint(0, 59)), start_dt, window_days)
            amt = float(rng.randint(7, 27) * 1000)
            rows.append(_make_row(rng, start_dt, window_days, amt_regime, ts_dt=ts, pin_code=pin, ifsc=shared_ifsc, amount=amt, label=1, family=family))
    else:
        dev_a, dev_b = _rand_hex(rng, "td_"), _rand_hex(rng, "td_")
        anchor_name = f"{rng.choice(TRAIN_FIRST_NAMES)} {rng.choice(TRAIN_LAST_NAMES)}"
        anchor_dob = _rand_dob(rng, 24, 44)
        half = max(2, size // 2)
        for k in range(size):
            ts = _clamp_ts(base_ts + dt.timedelta(minutes=k * rng.randint(15, 50)), start_dt, window_days)
            use_a = k < half
            rows.append(_make_row(rng, start_dt, window_days, amt_regime, ts_dt=ts, name=anchor_name if use_a else _mutate_indian_name(rng, anchor_name), dob=anchor_dob if use_a else anchor_dob + dt.timedelta(days=rng.choice([-3, -1, 1, 2, 4])), pin_code=pin, device_id=dev_a if use_a else dev_b, label=1, family=family))
    return rows


def generate_synthetic_world(
    seed: int,
    total_rows: int = 1600,
    fraud_rate: float = 0.06,
    window_days: int = 85,
    exclude_families: set[str] | None = None,
):
    rng = random.Random(seed)
    excluded = exclude_families or set()
    active_fams = [f for f in ALL_TRAIN_FAMILIES if f not in excluded]
    amt_regime = rng.choice(["micro", "mid", "continuous"])
    start_dt = dt.datetime(2025, 1, 1, 0, 0, 0) + dt.timedelta(days=rng.randint(0, 420))
    records: list[dict[str, Any]] = []
    target_fraud = int(round(total_rows * fraud_rate))
    fraud_added = 0
    fam_idx = 0
    while fraud_added < target_fraud and active_fams:
        fam = active_fams[fam_idx % len(active_fams)]
        fam_idx += 1
        if fam == "scattered_pin_device_farm":
            size = rng.randint(12, 22)
        elif fam == "varied_amount_burst":
            size = rng.randint(10, 14)
        else:
            size = rng.randint(3, 6) if rng.random() < 0.30 else rng.randint(7, 16)
        if fraud_added + size > target_fraud + 6:
            size = max(3, target_fraud - fraud_added)
        if size < 3:
            break
        ring_rows = _gen_ring(rng, fam, size, start_dt, window_days, amt_regime)
        records.extend(ring_rows)
        fraud_added += len(ring_rows)

    # S4-style size-2 payout-pair fraud (unrelated names/devices/PINs funneling to same payout)
    if fraud_rate > 0.0 and "payout_pair_fraud" not in excluded and "mule_payout_funnel" not in excluded:
        for _ in range(rng.randint(5, 8)):
            mule_pay = _rand_hex(rng, "tp_pair_")
            p1, b1 = _pick_region(rng)
            p2, b2 = _pick_region(rng)
            t1 = start_dt + dt.timedelta(days=rng.randint(1, max(2, window_days - 22)), hours=rng.randint(8, 21))
            gap_h = rng.choice([2, 12, 48, 120, 240, 360])
            t2 = _clamp_ts(t1 + dt.timedelta(hours=gap_h), start_dt, window_days)
            records.append(_make_row(rng, start_dt, window_days, amt_regime, ts_dt=t1, pin_code=p1, payout_account_hash=mule_pay, ifsc=_make_ifsc(rng, b1), label=1, family="payout_pair_fraud"))
            records.append(_make_row(rng, start_dt, window_days, amt_regime, ts_dt=t2, pin_code=p2, payout_account_hash=mule_pay, ifsc=_make_ifsc(rng, b2), label=1, family="payout_pair_fraud"))

    # S2-style single-PIN local cyber cafes / CSC kiosks (15-28 unrelated walk-ins over 35-70d)
    for _ in range(rng.randint(1, 2)):
        k_dev = _rand_hex(rng, "tkiosk_")
        cafe_pin, cafe_bank = _pick_region(rng)
        k_size = rng.randint(15, 26)
        span_d = rng.randint(35, max(36, min(68, window_days - 2)))
        for k in range(k_size):
            day_off = int((k * span_d) / max(1, k_size - 1))
            ts = _clamp_ts(start_dt + dt.timedelta(days=day_off, hours=rng.randint(9, 19), minutes=rng.randint(0, 59)), start_dt, window_days)
            records.append(_make_row(rng, start_dt, window_days, amt_regime, ts_dt=ts, pin_code=cafe_pin, device_id=k_dev, ifsc=_make_ifsc(rng, cafe_bank), channel="web", label=0, family="benign_kiosk"))

    # S3-style honest families (size 3-8 sharing one home phone weeks apart at 1 PIN)
    for _ in range(rng.randint(5, 8)):
        fam_dev = _rand_hex(rng, "tfam_")
        pin, bank = _pick_region(rng)
        fam_sz = rng.randint(3, 8)
        step_d = max(7, min(16, (window_days - 6) // max(1, fam_sz - 1)))
        base_d = rng.randint(0, max(1, window_days - step_d * (fam_sz - 1) - 2))
        for k in range(fam_sz):
            ts = _clamp_ts(start_dt + dt.timedelta(days=base_d + k * step_d + rng.randint(0, 2), hours=rng.randint(9, 21)), start_dt, window_days)
            records.append(_make_row(rng, start_dt, window_days, amt_regime, ts_dt=ts, pin_code=pin, device_id=fam_dev, ifsc=_make_ifsc(rng, bank), label=0, family="benign_family_phone"))

    # Honest small shops / shared office terminals (size 6-11, below KIOSK_MIN_SIZE=12, calm spread)
    for _ in range(rng.randint(2, 4)):
        f_dev = _rand_hex(rng, "tshop_")
        pin, bank = _pick_region(rng)
        shop_sz = rng.randint(6, 11)
        span_d = rng.randint(40, max(41, min(74, window_days - 2)))
        for k in range(shop_sz):
            day_off = int((k * span_d) / max(1, shop_sz - 1))
            ts = _clamp_ts(start_dt + dt.timedelta(days=day_off, hours=rng.randint(10, 19), minutes=rng.randint(0, 59)), start_dt, window_days)
            records.append(_make_row(rng, start_dt, window_days, amt_regime, ts_dt=ts, pin_code=pin, device_id=f_dev, ifsc=_make_ifsc(rng, bank), label=0, family="benign_small_shop"))

    # S7-style honest salary-day spikes (12-22 borrowers, same PIN+IFSC+amount in 60-115m, unique IDs)
    for _ in range(rng.randint(1, 2)):
        pin, bank = _pick_region(rng)
        sal_ifsc = _make_ifsc(rng, bank)
        sal_amt = float(rng.choice([15000, 20000, 25000]))
        sal_sz = rng.randint(12, 22)
        t0 = start_dt + dt.timedelta(days=rng.randint(2, max(3, window_days - 4)), hours=rng.randint(10, 16))
        for k in range(sal_sz):
            ts = _clamp_ts(t0 + dt.timedelta(minutes=int((k * 105) / max(1, sal_sz - 1)) + rng.randint(0, 3)), start_dt, window_days)
            records.append(_make_row(rng, start_dt, window_days, amt_regime, ts_dt=ts, pin_code=pin, ifsc=sal_ifsc, amount=sal_amt, label=0, family="benign_salary_spike"))

    for _ in range(max(6, total_rows // 150)):
        pin, bank = _pick_region(rng)
        ifsc = _make_ifsc(rng, bank)
        h_dev = _rand_hex(rng, "thouse_")
        r1 = _make_row(rng, start_dt, window_days, amt_regime, device_id=h_dev, pin_code=pin, ifsc=ifsc)
        r2 = _make_row(rng, start_dt, window_days, amt_regime, ts_dt=_clamp_ts(r1["ts"] + dt.timedelta(days=rng.randint(8, 35)), start_dt, window_days), device_id=h_dev, pin_code=pin, ifsc=ifsc)
        records.extend([r1, r2])
    for _ in range(rng.randint(2, 4)):
        pin, bank = _pick_region(rng)
        ifsc = _make_ifsc(rng, bank)
        cname = f"{rng.choice(TRAIN_FIRST_NAMES)} {rng.choice(TRAIN_LAST_NAMES)}"
        for _ in range(rng.randint(4, 7)):
            records.append(_make_row(rng, start_dt, window_days, amt_regime, name=cname, pin_code=pin, ifsc=ifsc, label=0, family="benign_common_name"))
    for _ in range(rng.randint(3, 5)):
        pin, bank = _pick_region(rng)
        ifsc = _make_ifsc(rng, bank)
        amt = _sample_amount(rng, amt_regime)
        t0 = start_dt + dt.timedelta(days=rng.randint(1, window_days - 2), hours=rng.randint(10, 17))
        records.append(_make_row(rng, start_dt, window_days, amt_regime, ts_dt=t0, pin_code=pin, ifsc=ifsc, amount=amt))
        records.append(_make_row(rng, start_dt, window_days, amt_regime, ts_dt=t0 + dt.timedelta(minutes=rng.randint(15, 90)), pin_code=pin, ifsc=ifsc, amount=amt))
    # Dense-city random coincidences (size 3-4, same PIN+IFSC+amount within 60-110m, zero shared IDs)
    for _ in range(rng.randint(3, 6)):
        pin, bank = _pick_region(rng)
        ifsc = _make_ifsc(rng, bank)
        amt = _sample_amount(rng, amt_regime)
        c_sz = rng.randint(3, 4)
        t0 = start_dt + dt.timedelta(days=rng.randint(1, window_days - 2), hours=rng.randint(9, 19))
        for k in range(c_sz):
            ts = _clamp_ts(t0 + dt.timedelta(minutes=k * rng.randint(10, 30)), start_dt, window_days)
            records.append(_make_row(rng, start_dt, window_days, amt_regime, ts_dt=ts, pin_code=pin, ifsc=ifsc, amount=amt, label=0, family="benign_branch_coincidence"))
    for _ in range(max(0, total_rows - len(records))):
        r = _make_row(rng, start_dt, window_days, amt_regime)
        if rng.random() < 0.015:
            r["sim_hash"] = None
        if rng.random() < 0.010:
            r["ifsc"] = None
            r["ifsc_valid"] = False
        if rng.random() < 0.010:
            r["dob"] = None
            r["dob_valid"] = False
        records.append(r)

    rng.shuffle(records)
    for i, rec in enumerate(records, start=1):
        rec["application_id"] = f"TR_{seed}_{i:05d}"
    records.sort(
        key=lambda r: (
            r["ts"] is None,
            r["ts"] or dt.datetime.max,
            r["application_id"],
            r["name"],
            r["device_id"] or "",
            r["sim_hash"] or "",
            r["payout_account_hash"] or "",
        )
    )
    labels = [int(r.pop("_label")) for r in records]
    families = [str(r.pop("_family")) for r in records]
    return records, labels, families


def _extract_world_features(rows: list[dict[str, Any]]):
    apps = pipeline_run.to_app_records(rows)
    soft_edges = pipeline_run._optional_soft_edges(rows, apps)
    pruned = clustering.prune_identity_graph(apps, soft_edges)
    gf = graph_features.extract_graph_features(apps, pruned)
    tf = temporal_features.extract_temporal_features(apps, pruned)
    fused, _ = scorer.fuse_features(gf, tf)
    return gf, fused


def _sigmoid(z: float) -> float:
    return 1.0 if z >= 35.0 else (0.0 if z <= -35.0 else 1.0 / (1.0 + math.exp(-z)))


def _prebin_feature(values: list[float], max_bins: int = 20):
    uniq = sorted({v for v in values if math.isfinite(v)})
    if len(uniq) <= 1:
        return [], [0 if math.isfinite(v) else -1 for v in values]
    if len(uniq) <= max_bins:
        thrs = [0.5 * (uniq[i] + uniq[i + 1]) for i in range(len(uniq) - 1)]
    else:
        thrs = []
        step = (len(uniq) - 1) / max_bins
        for b in range(1, max_bins):
            idx = min(len(uniq) - 2, max(0, int(round(b * step))))
            thr = 0.5 * (uniq[idx] + uniq[idx + 1])
            if not thrs or thr > thrs[-1]:
                thrs.append(thr)
    return thrs, [bisect_left(thrs, v) if math.isfinite(v) else -1 for v in values]


def _build_tree_binned(idxs, bin_cols, cand_thrs, feat_candidates, grads, hess, depth, max_depth, l2_reg, min_child_hess, min_gain):
    g_tot = sum(grads[i] for i in idxs)
    h_tot = sum(hess[i] for i in idxs)
    leaf_val = max(-3.5, min(3.5, -g_tot / (h_tot + l2_reg) if (h_tot + l2_reg) > 0.0 else 0.0))
    if depth >= max_depth or h_tot < 2.0 * min_child_hess or len(idxs) < 12:
        return round(leaf_val, 6)
    parent_score = (g_tot * g_tot) / (h_tot + l2_reg)
    best_gain = min_gain
    best_split = None
    for feat in feat_candidates:
        thrs = cand_thrs[feat]
        m = len(thrs)
        if m == 0:
            continue
        bcol = bin_cols[feat]
        bin_g, bin_h = [0.0] * (m + 1), [0.0] * (m + 1)
        miss_g = miss_h = 0.0
        for i in idxs:
            b = bcol[i]
            if b < 0:
                miss_g += grads[i]
                miss_h += hess[i]
            else:
                bin_g[b] += grads[i]
                bin_h[b] += hess[i]
        cum_g = cum_h = 0.0
        fin_g, fin_h = g_tot - miss_g, h_tot - miss_h
        for b in range(m):
            cum_g += bin_g[b]
            cum_h += bin_h[b]
            rem_g, rem_h = fin_g - cum_g, fin_h - cum_h
            lh, rh = cum_h + miss_h, rem_h
            if lh >= min_child_hess and rh >= min_child_hess:
                lg = cum_g + miss_g
                gain = 0.5 * ((lg * lg) / (lh + l2_reg) + (rem_g * rem_g) / (rh + l2_reg) - parent_score)
                if gain > best_gain:
                    best_gain = gain
                    best_split = (feat, b, thrs[b], True)
            if miss_h > 0.0:
                lh2, rh2 = cum_h, rem_h + miss_h
                if lh2 >= min_child_hess and rh2 >= min_child_hess:
                    rg2 = rem_g + miss_g
                    gain2 = 0.5 * ((cum_g * cum_g) / (lh2 + l2_reg) + (rg2 * rg2) / (rh2 + l2_reg) - parent_score)
                    if gain2 > best_gain:
                        best_gain = gain2
                        best_split = (feat, b, thrs[b], False)
    if best_split is None:
        return round(leaf_val, 6)
    feat, b_cut, thr, miss_left = best_split
    bcol = bin_cols[feat]
    left_idxs, right_idxs = [], []
    for i in idxs:
        b = bcol[i]
        if (b < 0 and miss_left) or (b >= 0 and b <= b_cut):
            left_idxs.append(i)
        else:
            right_idxs.append(i)
    if not left_idxs or not right_idxs:
        return round(leaf_val, 6)
    return {
        "feature": feat,
        "threshold": round(float(thr), 6),
        "missing_left": bool(miss_left),
        "left": _build_tree_binned(left_idxs, bin_cols, cand_thrs, feat_candidates, grads, hess, depth + 1, max_depth, l2_reg, min_child_hess, min_gain),
        "right": _build_tree_binned(right_idxs, bin_cols, cand_thrs, feat_candidates, grads, hess, depth + 1, max_depth, l2_reg, min_child_hess, min_gain),
    }


def _fit_platt(raw_margins: list[float], labels: list[int]) -> tuple[float, float]:
    n = len(labels)
    n_pos = sum(labels)
    n_neg = n - n_pos
    if n == 0 or n_pos == 0 or n_neg == 0:
        return 1.0, 0.0
    targets = [(n_pos + 1.0) / (n_pos + 2.0) if y == 1 else 1.0 / (n_neg + 2.0) for y in labels]
    a, b, reg = 1.0, 0.0, 2e-2
    for _ in range(30):
        g_a, g_b, h_aa, h_bb, h_ab = reg * (a - 1.0), reg * b, reg, reg, 0.0
        for m, t in zip(raw_margins, targets):
            p = _sigmoid(a * m + b)
            diff = p - t
            w = max(1e-6, p * (1.0 - p))
            g_a += diff * m
            g_b += diff
            h_aa += w * m * m
            h_bb += w
            h_ab += w * m
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-12:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        a = max(0.15, min(3.0, a - da))
        b = max(-6.0, min(6.0, b - db))
        if abs(da) < 1e-6 and abs(db) < 1e-6:
            break
    return round(a, 6), round(b, 6)


def train_gbdt_json(
    train_rows,
    train_labels,
    cal_rows,
    cal_labels,
    *,
    feature_names,
    n_estimators=32,
    max_depth=4,
    learning_rate=0.14,
    l2_reg=5.0,
    min_child_hess=4.0,
    min_gain=0.5,
    seed=2027,
    beta=0.35,
    metadata=None,
):
    n = len(train_rows)
    if n == 0:
        raise ValueError("Cannot train GBDT on empty training corpus")
    pos_rate = min(0.99, max(0.01, sum(train_labels) / n))
    base_score = math.log(pos_rate / (1.0 - pos_rate))
    margins = [base_score] * n
    cand_thrs, bin_cols = {}, {}
    for f in feature_names:
        thrs, bins = _prebin_feature([float(r.get(f, math.nan)) for r in train_rows], max_bins=20)
        cand_thrs[f], bin_cols[f] = thrs, bins
    rng = random.Random(seed)
    all_idxs = list(range(n))
    trees = []
    col_sample_k = max(8, int(round(len(feature_names) * 0.55)))
    for _ in range(n_estimators):
        probs = [_sigmoid(margins[i]) for i in range(n)]
        grads = [probs[i] - train_labels[i] for i in range(n)]
        hess = [max(1e-6, probs[i] * (1.0 - probs[i])) for i in range(n)]
        feat_sub = sorted(rng.sample(feature_names, min(col_sample_k, len(feature_names))))
        tree = _build_tree_binned(all_idxs, bin_cols, cand_thrs, feat_sub, grads, hess, 0, max_depth, l2_reg, min_child_hess, min_gain)
        if not isinstance(tree, dict):
            break
        trees.append(tree)
        for i in range(n):
            margins[i] += learning_rate * scorer.eval_tree(tree, train_rows[i])
    cal_margins = [base_score + sum(learning_rate * scorer.eval_tree(t, r) for t in trees) for r in cal_rows]
    platt_a, platt_b = _fit_platt(cal_margins, cal_labels)
    clustering_cfg = dict(clustering.DEFAULT_UNSUP_THRESHOLDS)
    clustering_cfg.update({"thr_soft_node": 0.24, "thr_leaf_score": 0.28, "thr_med": 0.34, "thr_core": 0.40, "delta_soft": 0.08})
    return {
        "model_type": "gbdt_json",
        "base_score": round(base_score, 6),
        "learning_rate": learning_rate,
        "platt": {"a": platt_a, "b": platt_b},
        "beta": beta,
        "clustering": clustering_cfg,
        "feature_names": feature_names,
        "metadata": metadata or {},
        "trees": trees,
    }


def train_and_export_models(
    out_dir: str,
    *,
    seed: int = 2027,
    exclude_families: set[str] | None = None,
    verbose: bool = True,
):
    t0 = time.perf_counter()
    train_specs = [
        (seed + 101, 1600, 0.00, 80),
        (seed + 102, 1800, 0.03, 90),
        (seed + 103, 1800, 0.06, 85),
        (seed + 104, 1800, 0.08, 85),
        (seed + 105, 1800, 0.10, 90),
        (seed + 106, 1600, 0.05, 88),
    ]
    cal_specs = [
        (seed + 201, 1400, 0.00, 82),
        (seed + 202, 1800, 0.06, 88),
    ]
    tr_gf, tr_fused, tr_y = [], [], []
    for ws, wr, wf, wd in train_specs:
        rows, labels, _ = generate_synthetic_world(ws, total_rows=wr, fraud_rate=wf, window_days=wd, exclude_families=exclude_families)
        gf, fused = _extract_world_features(rows)
        tr_gf.extend(gf)
        tr_fused.extend(fused)
        tr_y.extend(labels)
    cal_gf, cal_fused, cal_y = [], [], []
    for ws, wr, wf, wd in cal_specs:
        rows, labels, _ = generate_synthetic_world(ws, total_rows=wr, fraud_rate=wf, window_days=wd, exclude_families=exclude_families)
        gf, fused = _extract_world_features(rows)
        cal_gf.extend(gf)
        cal_fused.extend(fused)
        cal_y.extend(labels)
    g_names = sorted(k for k in tr_gf[0] if k not in SCALE_SENSITIVE_FEATURES)
    f_names = sorted(k for k in tr_fused[0] if k not in SCALE_SENSITIVE_FEATURES)
    meta_common = {
        "seed": seed,
        "train_rows": len(tr_y),
        "train_pos": sum(tr_y),
        "cal_rows": len(cal_y),
        "cal_pos": sum(cal_y),
        "excluded_families": sorted(exclude_families) if exclude_families else [],
        "priors": "Synthetic domain-randomized (India Post/RBI PIN-IFSC, PaySim/AMLSim burst/degree, 0%-10% fraud sweep; zero testcases/ leakage)",
    }
    graph_model = train_gbdt_json(tr_gf, tr_y, cal_gf, cal_y, feature_names=g_names, seed=seed + 1, metadata={**meta_common, "track": "graph_only"})
    fused_model = train_gbdt_json(tr_fused, tr_y, cal_fused, cal_y, feature_names=f_names, seed=seed + 2, metadata={**meta_common, "track": "graph_plus_temp"})
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, scorer.GRAPH_ONLY_MODEL), "w", encoding="utf-8") as f:
        json.dump(graph_model, f, indent=2, sort_keys=True)
    with open(os.path.join(out_dir, scorer.GRAPH_PLUS_TEMP_MODEL), "w", encoding="utf-8") as f:
        json.dump(fused_model, f, indent=2, sort_keys=True)
    if verbose:
        print(
            f"Trained models in {time.perf_counter() - t0:.2f}s | train={len(tr_y)} (pos={sum(tr_y)}) "
            f"cal={len(cal_y)} (pos={sum(cal_y)}) graph_only={len(graph_model['trees'])} "
            f"graph_plus_temp={len(fused_model['trees'])} trees -> {out_dir}/"
        )
    return graph_model, fused_model


def main() -> int:
    ap = argparse.ArgumentParser(description="Train PS-02 JSON GBDT models on domain-randomized synthetic worlds.")
    ap.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "models"))
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()
    train_and_export_models(args.out_dir, seed=args.seed, verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
