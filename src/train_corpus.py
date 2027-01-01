#!/usr/bin/env python3
"""50k Domain-Random Training Corpus Generator for PS-02 (Node 6).

Generates an independent, zero-leakage synthetic training dataset (default 50,000
rows) with domain-randomized attack parameters, benign hard negatives (household
pairs, CSC kiosks, common-name coincidences), and disjoint ID/hash namespaces so
Node 20 (src/scorer.py / models/) never trains on or overlaps held-out testcases/.

Outputs (written to --out-dir, default dev/train_50k):
  - applications.csv : 11-column schema matching run.REQUIRED_COLS
  - labels.csv       : ring members only (application_id, ring_id)
  - metadata.csv     : full row labels (application_id, ring_id, attack_family, is_fraud)

Pure Python standard library only; deterministic given --seed.
"""
import argparse
from collections import Counter
import csv
import datetime as dt
import hashlib
import os
import random
import sys
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import generate_testcases as gt  # noqa: E402

DEFAULT_TRAIN_SEED = 20260901
DEFAULT_TOTAL_ROWS = 50000
DEFAULT_TARGET_FRAUD_RATE = 0.06
DEFAULT_WINDOW_DAYS = 89
DEFAULT_OUT_DIR = os.path.join(os.path.dirname(HERE), "dev", "train_50k")

EXTRA_FIRST_NAMES = [
    "Siddharth", "Karan", "Nikhil", "Pranav", "Harsh", "Varun", "Deepak", "Nitin",
    "Shubham", "Abhishek", "Tanvi", "Shruti", "Swati", "Komal", "Payal", "Simran",
    "Aarti", "Bhavna", "Pallavi", "Rashmi", "Zoya", "Ayesha", "Sana", "Sameer",
]
EXTRA_LAST_NAMES = [
    "Kulkarni", "Deshmukh", "Jain", "Agarwal", "Banerjee", "Chatterjee", "Bhattacharya",
    "Pillai", "Shetty", "Hegde", "Verma", "Tiwari", "Pandey", "Dubey", "Chauhan", "Rathore",
]

TRAIN_FIRST_NAMES = list(dict.fromkeys(gt.FIRST_NAMES + EXTRA_FIRST_NAMES))
TRAIN_LAST_NAMES = list(dict.fromkeys(gt.LAST_NAMES + EXTRA_LAST_NAMES))
TRAIN_CHANNELS = ["android", "ios", "web"]
APP_COLS = [
    "application_id",
    "ts",
    "name",
    "dob",
    "pin_code",
    "device_id",
    "sim_hash",
    "payout_account_hash",
    "ifsc",
    "amount",
    "channel",
]

SENTINEL_NOISE_POOL = ("", "null", "N/A", "0000", "unknown")


def _salted_hex_id(rng: random.Random, prefix: str = "", length: int = 16) -> str:
    """Domain-salted hash IDs guaranteed disjoint from held-out testcases."""
    raw = f"train_v1:{rng.getrandbits(128):032x}:{rng.getrandbits(64):016x}"
    digest = hashlib.sha256(raw.encode("ascii")).hexdigest()[:length]
    return f"{prefix}{digest}"


def _random_name(rng: random.Random) -> str:
    return f"{rng.choice(TRAIN_FIRST_NAMES)} {rng.choice(TRAIN_LAST_NAMES)}"


def _random_dob(rng: random.Random, base_year: int, min_age: int = 21, max_age: int = 58) -> str:
    year = base_year - rng.randint(min_age, max_age)
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    return f"{year:04d}-{month:02d}-{day:02d}"


def _random_ts(rng: random.Random, start_dt: dt.datetime, window_days: int, overnight_bias: bool = False) -> dt.datetime:
    day_offset = rng.randint(0, window_days)
    if overnight_bias:
        hour = rng.choice([0, 1, 2, 3, 4, 5])
    elif rng.random() < 0.85:
        hour = rng.randint(8, 22)
    else:
        hour = rng.choice([0, 1, 2, 3, 4, 5, 6, 7, 23])
    return start_dt + dt.timedelta(
        days=day_offset,
        hours=hour,
        minutes=rng.randint(0, 59),
        seconds=rng.randint(0, 59),
    )


def _clamp_dt(ts_dt: dt.datetime, start_dt: dt.datetime, window_days: int) -> dt.datetime:
    max_dt = start_dt + dt.timedelta(days=window_days, hours=23, minutes=59, seconds=59)
    if ts_dt < start_dt:
        return start_dt
    if ts_dt > max_dt:
        return max_dt
    return ts_dt


def _make_benign_record(
    rng: random.Random,
    start_dt: dt.datetime,
    window_days: int,
    channel_weights: list[float],
    *,
    shared_device: str | None = None,
    shared_pin: str | None = None,
    shared_ifsc: str | None = None,
    name: str | None = None,
    ts_dt: dt.datetime | None = None,
    family_tag: str = "legitimate",
) -> dict[str, Any]:
    pin, bank = gt.pick_region(rng)
    if shared_pin is not None:
        pin = shared_pin
    ifsc = shared_ifsc if shared_ifsc is not None else gt.make_ifsc(rng, bank)
    return {
        "ts_dt": _clamp_dt(ts_dt or _random_ts(rng, start_dt, window_days), start_dt, window_days),
        "name": name or _random_name(rng),
        "dob": _random_dob(rng, start_dt.year),
        "pin_code": pin,
        "device_id": shared_device if shared_device is not None else _salted_hex_id(rng, "td_"),
        "sim_hash": _salted_hex_id(rng, "ts_"),
        "payout_account_hash": _salted_hex_id(rng, "tp_"),
        "ifsc": ifsc,
        "amount": rng.choice(gt.LOAN_AMOUNTS),
        "channel": rng.choices(TRAIN_CHANNELS, weights=channel_weights, k=1)[0],
        "ring_key": None,
        "attack_family": family_tag,
    }


def _gen_burner_sim_farm(
    rng: random.Random,
    ring_key: str,
    size: int,
    start_dt: dt.datetime,
    window_days: int,
) -> list[dict[str, Any]]:
    """Burner SIM farm with domain-randomized device count, burst speed, and payout bridges."""
    pin, bank = gt.pick_region(rng)
    n_devices = 2 if size < 10 else (3 if size < 19 else 4)
    devices = [_salted_hex_id(rng, "td_") for _ in range(n_devices)]
    bridge_payout = _salted_hex_id(rng, "tp_")
    base_ts = start_dt + dt.timedelta(days=rng.randint(1, max(1, window_days - 4)), hours=rng.randint(0, 22))
    step_lo, step_hi = rng.choice([(2, 8), (5, 18), (15, 45)])
    rows: list[dict[str, Any]] = []
    for k in range(size):
        ts = _clamp_dt(
            base_ts + dt.timedelta(minutes=k * rng.randint(step_lo, step_hi), seconds=rng.randint(0, 59)),
            start_dt,
            window_days,
        )
        payout = bridge_payout if (k < n_devices or rng.random() < 0.15) else _salted_hex_id(rng, "tp_")
        rows.append(
            {
                "ts_dt": ts,
                "name": _random_name(rng),
                "dob": _random_dob(rng, start_dt.year),
                "pin_code": pin,
                "device_id": devices[k % n_devices],
                "sim_hash": _salted_hex_id(rng, "ts_"),
                "payout_account_hash": payout,
                "ifsc": gt.make_ifsc(rng, bank),
                "amount": rng.choice([3000, 5000, 8000, 10000, 15000, 20000]),
                "channel": "android" if rng.random() < 0.9 else "ios",
                "ring_key": ring_key,
                "attack_family": "burner_sim_farm",
            }
        )
    return rows


def _gen_mule_payout_funnel(
    rng: random.Random,
    ring_key: str,
    size: int,
    start_dt: dt.datetime,
    window_days: int,
) -> list[dict[str, Any]]:
    """Mule payout funnel supporting both single-wave and bimodal delayed funnels."""
    n_mules = 1 if size < 10 else (2 if size < 20 else 3)
    mules = [_salted_hex_id(rng, "tp_") for _ in range(n_mules)]
    _, bank = gt.pick_region(rng)
    shared_ifsc = gt.make_ifsc(rng, bank)
    bridge_devs = [_salted_hex_id(rng, "td_") for _ in range(max(1, n_mules - 1))]
    bimodal = rng.random() < 0.30
    base_ts = start_dt + dt.timedelta(days=rng.randint(1, max(2, window_days - 25)), hours=rng.randint(6, 20))
    wave_gap_days = rng.randint(10, 22) if bimodal else 0

    rows: list[dict[str, Any]] = []
    for k in range(size):
        pin, _ = gt.pick_region(rng)
        day_shift = wave_gap_days if (bimodal and k >= size // 2) else 0
        ts = _clamp_dt(
            base_ts + dt.timedelta(days=day_shift, minutes=k * rng.randint(8, 35), seconds=rng.randint(0, 59)),
            start_dt,
            window_days,
        )
        if n_mules >= 2 and k < n_mules:
            dev = bridge_devs[min(k, len(bridge_devs) - 1)]
        else:
            dev = _salted_hex_id(rng, "td_")
        rows.append(
            {
                "ts_dt": ts,
                "name": _random_name(rng),
                "dob": _random_dob(rng, start_dt.year),
                "pin_code": pin,
                "device_id": dev,
                "sim_hash": _salted_hex_id(rng, "ts_"),
                "payout_account_hash": mules[k % n_mules],
                "ifsc": shared_ifsc,
                "amount": rng.choice([10000, 15000, 20000, 25000, 30000]),
                "channel": rng.choices(["android", "web", "ios"], weights=[0.72, 0.20, 0.08], k=1)[0],
                "ring_key": ring_key,
                "attack_family": "mule_payout_funnel",
            }
        )
    return rows


def _gen_synthetic_identity_jitter(
    rng: random.Random,
    ring_key: str,
    size: int,
    start_dt: dt.datetime,
    window_days: int,
) -> list[dict[str, Any]]:
    """Rotated devices/SIMs/payouts with phonetic/typo name mutations and shifted DOBs."""
    pin, bank = gt.pick_region(rng)
    shared_ifsc = gt.make_ifsc(rng, bank)
    anchor_name = _random_name(rng)
    anchor_dob = _random_dob(rng, start_dt.year, 23, 44)
    base_ts = start_dt + dt.timedelta(days=rng.randint(1, max(1, window_days - 7)), hours=rng.randint(8, 21))
    fixed_amount = rng.choice([5000, 8000, 10000, 15000, 20000, 25000])
    rows: list[dict[str, Any]] = []
    for k in range(size):
        ts = _clamp_dt(
            base_ts + dt.timedelta(minutes=k * rng.randint(12, 60), seconds=rng.randint(0, 59)),
            start_dt,
            window_days,
        )
        rows.append(
            {
                "ts_dt": ts,
                "name": anchor_name if k == 0 else gt.mutate_name(rng, anchor_name),
                "dob": anchor_dob if k == 0 else gt.shift_dob(rng, anchor_dob),
                "pin_code": pin,
                "device_id": _salted_hex_id(rng, "td_"),
                "sim_hash": _salted_hex_id(rng, "ts_"),
                "payout_account_hash": _salted_hex_id(rng, "tp_"),
                "ifsc": shared_ifsc,
                "amount": fixed_amount,
                "channel": rng.choices(["android", "ios"], weights=[0.88, 0.12], k=1)[0],
                "ring_key": ring_key,
                "attack_family": "synthetic_identity_jitter",
            }
        )
    return rows


def _gen_coordinated_velocity_burst(
    rng: random.Random,
    ring_key: str,
    size: int,
    start_dt: dt.datetime,
    window_days: int,
) -> list[dict[str, Any]]:
    """Synchronized narrow-window burst sharing PIN + IFSC + amount + sparse size-2 bridges."""
    pin, bank = gt.pick_region(rng)
    shared_ifsc = gt.make_ifsc(rng, bank)
    burst_hour = rng.choice([1, 2, 3, 4, 5, 23]) if rng.random() < 0.75 else rng.randint(9, 19)
    base_ts = start_dt + dt.timedelta(days=rng.randint(1, max(1, window_days - 3)), hours=burst_hour)
    target_amount = rng.choice([15000, 20000, 25000, 30000, 50000])
    pair_sims = [_salted_hex_id(rng, "ts_"), _salted_hex_id(rng, "ts_")]
    rows: list[dict[str, Any]] = []
    for k in range(size):
        ts = _clamp_dt(
            base_ts + dt.timedelta(minutes=k * rng.randint(1, 7), seconds=rng.randint(0, 59)),
            start_dt,
            window_days,
        )
        sim = pair_sims[0] if k in (0, 1) else (pair_sims[1] if k in (2, 3) and size >= 6 else _salted_hex_id(rng, "ts_"))
        rows.append(
            {
                "ts_dt": ts,
                "name": _random_name(rng),
                "dob": _random_dob(rng, start_dt.year, 21, 36),
                "pin_code": pin,
                "device_id": _salted_hex_id(rng, "td_"),
                "sim_hash": sim,
                "payout_account_hash": _salted_hex_id(rng, "tp_"),
                "ifsc": shared_ifsc,
                "amount": target_amount,
                "channel": "web" if k % 3 == 0 else "android",
                "ring_key": ring_key,
                "attack_family": "coordinated_velocity_burst",
            }
        )
    return rows


TRAIN_ATTACK_BUILDERS = (
    ("burner_sim_farm", _gen_burner_sim_farm),
    ("mule_payout_funnel", _gen_mule_payout_funnel),
    ("synthetic_identity_jitter", _gen_synthetic_identity_jitter),
    ("coordinated_velocity_burst", _gen_coordinated_velocity_burst),
)


def _inject_optional_noise(rng: random.Random, records: list[dict[str, Any]], noise_rate: float) -> None:
    """Optionally inject realistic sentinel noise on non-critical fields for robustness."""
    if noise_rate <= 0.0:
        return
    for rec in records:
        if rng.random() < noise_rate:
            field = rng.choice(("sim_hash", "ifsc", "dob"))
            rec[field] = rng.choice(SENTINEL_NOISE_POOL)


def build_training_corpus(
    seed: int = DEFAULT_TRAIN_SEED,
    total_rows: int = DEFAULT_TOTAL_ROWS,
    target_fraud_rate: float = DEFAULT_TARGET_FRAUD_RATE,
    start_date: str = "2026-09-01",
    window_days: int = DEFAULT_WINDOW_DAYS,
    noise_rate: float = 0.0,
) -> list[dict[str, Any]]:
    """Build a domain-randomized, zero-leakage training corpus (default 50,000 rows)."""
    if total_rows < 100:
        raise ValueError(f"total_rows must be >= 100, got {total_rows}")
    if not (0.0 <= target_fraud_rate <= 0.25):
        raise ValueError(f"target_fraud_rate must be in [0.0, 0.25], got {target_fraud_rate}")

    rng = random.Random(seed)
    start_dt = dt.datetime.fromisoformat(f"{start_date}T00:00:00")

    # Domain-randomized channel mix per corpus run
    android_w = rng.uniform(0.76, 0.86)
    ios_w = rng.uniform(0.08, 0.14)
    web_w = max(0.04, 1.0 - android_w - ios_w)
    channel_weights = [android_w, ios_w, web_w]

    records: list[dict[str, Any]] = []

    # 1. Domain-randomized attack rings across all 4 families
    target_fraud_rows = int(round(total_rows * target_fraud_rate))
    ring_idx = 1
    fraud_added = 0
    family_cycle = 0
    while fraud_added < target_fraud_rows:
        _, builder = TRAIN_ATTACK_BUILDERS[family_cycle % len(TRAIN_ATTACK_BUILDERS)]
        family_cycle += 1
        # Mix small (4-7), medium (8-16), and large (17-25) rings for generalization
        tier = rng.random()
        if tier < 0.25:
            size = rng.randint(4, 7)
        elif tier < 0.80:
            size = rng.randint(8, 16)
        else:
            size = rng.randint(17, 25)
        remaining_fraud = target_fraud_rows - fraud_added
        if remaining_fraud < 4:
            break
        if size > remaining_fraud and remaining_fraud >= 4:
            size = remaining_fraud
        ring_key = f"TR_{ring_idx:04d}"
        ring_idx += 1
        ring_rows = builder(rng, ring_key, size, start_dt, window_days)
        records.extend(ring_rows)
        fraud_added += len(ring_rows)

    # 2. Benign hard negatives scaled with dataset size
    scale = total_rows / 5000.0
    n_households = max(2, int(round(16 * scale)))
    for _ in range(n_households):
        pin, bank = gt.pick_region(rng)
        ifsc = gt.make_ifsc(rng, bank)
        fam_dev = _salted_hex_id(rng, "td_hh_")
        t1 = _random_ts(rng, start_dt, max(10, window_days - 20))
        t2 = t1 + dt.timedelta(days=rng.randint(10, 35), hours=rng.randint(0, 12))
        records.append(
            _make_benign_record(
                rng, start_dt, window_days, channel_weights,
                shared_device=fam_dev, shared_pin=pin, shared_ifsc=ifsc,
                ts_dt=t1, family_tag="hard_neg_household",
            )
        )
        records.append(
            _make_benign_record(
                rng, start_dt, window_days, channel_weights,
                shared_device=fam_dev, shared_pin=pin, shared_ifsc=ifsc,
                ts_dt=t2, family_tag="hard_neg_household",
            )
        )

    # Benign CSC / cyber-cafe kiosks (size >= 12, span >= 14d, <=25% in 24h, unique payouts >= 90%)
    n_kiosks = max(1, int(round(1.5 * scale))) if total_rows >= 2000 else 0
    for _ in range(n_kiosks):
        kiosk_dev = _salted_hex_id(rng, "td_kiosk_")
        kiosk_size = rng.randint(14, 28)
        span_days = rng.randint(20, max(21, min(60, window_days)))
        base_day = rng.randint(0, max(0, window_days - span_days))
        for k in range(kiosk_size):
            day_off = base_day + int((k * span_days) / max(1, kiosk_size - 1))
            ts_k = start_dt + dt.timedelta(days=day_off, hours=rng.randint(9, 20), minutes=rng.randint(0, 59))
            records.append(
                _make_benign_record(
                    rng, start_dt, window_days, channel_weights,
                    shared_device=kiosk_dev, ts_dt=ts_k, family_tag="hard_neg_kiosk",
                )
            )

    # Coincident common names at busy PIN + branch IFSC spaced over 90 days
    n_common_clusters = max(1, int(round(3 * scale)))
    common_names = ["Rahul Sharma", "Priya Singh", "Amit Kumar", "Anjali Das", "Pooja Verma"]
    for _ in range(n_common_clusters):
        pin, bank = gt.pick_region(rng)
        common_ifsc = gt.make_ifsc(rng, bank)
        cname = rng.choice(common_names)
        for _ in range(rng.randint(4, 7)):
            records.append(
                _make_benign_record(
                    rng, start_dt, window_days, channel_weights,
                    shared_pin=pin, shared_ifsc=common_ifsc, name=cname,
                    family_tag="hard_neg_common_name",
                )
            )

    # 3. Fill remaining capacity up to exact total_rows with legitimate background borrowers
    remaining = total_rows - len(records)
    if remaining < 0:
        raise ValueError(f"Generated rows ({len(records)}) exceed total_rows ({total_rows})")
    for _ in range(remaining):
        records.append(_make_benign_record(rng, start_dt, window_days, channel_weights))

    _inject_optional_noise(rng, records, noise_rate)

    # 4. Shuffle deterministically and assign disjoint TRN IDs
    rng.shuffle(records)
    for idx, rec in enumerate(records, start=1):
        rec["application_id"] = f"TRN{idx:06d}"
        rec["ts"] = rec["ts_dt"].strftime("%Y-%m-%dT%H:%M:%S")
        rec["is_fraud"] = 1 if rec["ring_key"] is not None else 0

    return records


def write_training_corpus(records: list[dict[str, Any]], out_dir: str = DEFAULT_OUT_DIR) -> dict[str, Any]:
    """Write applications.csv, labels.csv, and metadata.csv into out_dir and return stats."""
    os.makedirs(out_dir, exist_ok=True)

    apps_path = os.path.join(out_dir, "applications.csv")
    with open(apps_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(APP_COLS)
        for r in records:
            writer.writerow([r[col] for col in APP_COLS])

    ring_rows = [r for r in records if r["ring_key"] is not None]
    labels_path = os.path.join(out_dir, "labels.csv")
    with open(labels_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["application_id", "ring_id"])
        for r in ring_rows:
            writer.writerow([r["application_id"], r["ring_key"]])

    meta_path = os.path.join(out_dir, "metadata.csv")
    with open(meta_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["application_id", "ring_id", "attack_family", "is_fraud"])
        for r in records:
            writer.writerow([r["application_id"], r["ring_key"] or "", r["attack_family"], r["is_fraud"]])

    fam_counts = Counter(r["attack_family"] for r in records)
    unique_rings = len({r["ring_key"] for r in ring_rows})
    total = len(records)
    return {
        "total_rows": total,
        "fraud_rows": len(ring_rows),
        "fraud_rate": (len(ring_rows) / total) if total else 0.0,
        "rings": unique_rings,
        "family_counts": dict(sorted(fam_counts.items())),
        "out_dir": out_dir,
    }


def generate_and_save(
    seed: int = DEFAULT_TRAIN_SEED,
    total_rows: int = DEFAULT_TOTAL_ROWS,
    target_fraud_rate: float = DEFAULT_TARGET_FRAUD_RATE,
    out_dir: str = DEFAULT_OUT_DIR,
    noise_rate: float = 0.0,
) -> dict[str, Any]:
    """Convenience entry point to build and persist the training corpus."""
    records = build_training_corpus(
        seed=seed,
        total_rows=total_rows,
        target_fraud_rate=target_fraud_rate,
        noise_rate=noise_rate,
    )
    return write_training_corpus(records, out_dir=out_dir)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build 50k domain-random training corpus (Node 6).")
    ap.add_argument("--seed", type=int, default=DEFAULT_TRAIN_SEED)
    ap.add_argument("--rows", type=int, default=DEFAULT_TOTAL_ROWS)
    ap.add_argument("--fraud-rate", type=float, default=DEFAULT_TARGET_FRAUD_RATE)
    ap.add_argument("--noise-rate", type=float, default=0.0)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    stats = generate_and_save(
        seed=args.seed,
        total_rows=args.rows,
        target_fraud_rate=args.fraud_rate,
        out_dir=args.out_dir,
        noise_rate=args.noise_rate,
    )
    pct = 100.0 * stats["fraud_rate"]
    print(
        f"Generated {stats['total_rows']} training rows "
        f"({stats['fraud_rows']} fraud = {pct:.2f}% across {stats['rings']} rings) "
        f"in {stats['out_dir']}"
    )
    for fam, cnt in stats["family_counts"].items():
        print(f"  {fam}: {cnt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
