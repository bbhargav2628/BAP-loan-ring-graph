#!/usr/bin/env python3
"""Deterministic synthetic generator for PS-02: One Person, Many Phones.

Generates:
  - testcases/applications.csv (5,000 rows, compliant 11-column schema, 90-day window)
  - testcases/labels.csv       (ring members only: 2%-10% of rows, >= 3 rings)
  - dev/attack_families.csv    (internal ground-truth family map for LOFO evaluation)

Zero external dependencies (Python standard library only).
"""
import argparse
import csv
import datetime as dt
import hashlib
import os
import random

# Publicly grounded Indian Tier 2-4 regional hubs: (pin_codes, bank_prefixes)
REGIONAL_HUBS = [
    (["784001", "785001", "786001", "788001", "783301", "782001"], ["SBIN", "UBIN", "PUNB", "BARB", "UCBA"]),  # Assam Tier 2-4 (Tezpur, Jorhat, Dibrugarh, Silchar, Kokrajhar, Nagaon)
    (["576101", "577001", "585101", "591304", "571401"], ["HDFC", "ICIC", "SBIN", "CNRB", "KKBK"]),           # Karnataka Tier 2-4 (Udupi, Davangere, Kalaburagi, Gokak, Mandya)
    (["444001", "431001", "416001", "422001", "442401"], ["HDFC", "ICIC", "UTIB", "MAHB", "SBIN"]),           # Maharashtra Tier 2-4 (Akola, Chh. Sambhajinagar, Kolhapur, Nashik, Chandrapur)
    (["248001", "263139", "173212", "134109", "244001"], ["HDFC", "ICIC", "PUNB", "SBIN", "UTIB"]),           # North Tier 2-4 (Dehradun, Haldwani, Solan, Ambala/Mohali border, Moradabad)
    (["851101", "845401", "824101", "273001", "232101"], ["SBIN", "CBIN", "BARB", "PUNB", "UBIN"]),           # Bihar/UP Tier 2-4 (Begusarai, Motihari, Aurangabad, Gorakhpur, Chandauli)
    (["342001", "334001", "313001", "360001", "370001"], ["BARB", "SBIN", "ICIC", "HDFC", "IDIB"]),           # Raj/Gujarat Tier 2-4 (Jodhpur, Bikaner, Udaipur, Rajkot, Bhuj)
    (["625001", "620001", "522001", "533101", "734001"], ["IDIB", "IOBA", "CNRB", "SBIN", "HDFC"]),           # South/East Tier 2-4 (Madurai, Trichy, Guntur, Rajahmundry, Siliguri)
]

FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Sai", "Reyansh", "Ayaan",
    "Krishna", "Ishaan", "Rohan", "Rahul", "Amit", "Suresh", "Vikram", "Manoj",
    "Ajay", "Gaurav", "Imran", "Farhan", "Ananya", "Diya", "Priya", "Neha",
    "Kavya", "Pooja", "Rupali", "Meena", "Nisha", "Fatima", "Anjali", "Deepa",
    "Lakshmi", "Sneha", "Shreya", "Ritu", "Kiran", "Komal", "Sunita", "Reena",
]

LAST_NAMES = [
    "Sharma", "Verma", "Gupta", "Kumar", "Singh", "Patel", "Das", "Ghosh",
    "Nair", "Menon", "Mishra", "Yadav", "Reddy", "Rao", "Joshi", "Iyer",
    "Khan", "Ansari", "Baruah", "Kalita", "Saikia", "Bora", "Choudhury", "Mehta",
]

LOAN_AMOUNTS = [1000, 2000, 3000, 5000, 8000, 10000, 15000, 20000, 25000, 30000, 40000, 50000]
CHANNELS = ["android", "ios", "web"]
CHANNEL_WEIGHTS = [0.82, 0.11, 0.07]

START_DT = dt.datetime(2026, 9, 1, 0, 0, 0)
WINDOW_DAYS = 89  # strictly within 90-day constraint: (max - min).days <= 90


def hex_id(rng: random.Random, prefix: str = "", length: int = 16) -> str:
    raw = f"{rng.getrandbits(128):032x}{rng.getrandbits(64):016x}"
    digest = hashlib.sha256(raw.encode("ascii")).hexdigest()[:length]
    return f"{prefix}{digest}"


def make_ifsc(rng: random.Random, bank_prefix: str) -> str:
    # Reserve 000xxx-style branch codes for realistic branch clustering
    branch_num = rng.randint(1000, 999999)
    return f"{bank_prefix}0{branch_num:06d}"


def random_dob(rng: random.Random, min_age: int = 21, max_age: int = 58) -> str:
    year = 2026 - rng.randint(min_age, max_age)
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    return f"{year:04d}-{month:02d}-{day:02d}"


def random_normal_ts(rng: random.Random) -> dt.datetime:
    day_offset = rng.randint(0, WINDOW_DAYS)
    # Peak daytime/evening IST hours (08:00 - 22:59), fewer overnight
    if rng.random() < 0.88:
        hour = rng.randint(8, 22)
    else:
        hour = rng.choice([0, 1, 2, 3, 4, 5, 6, 7, 23])
    minute = rng.randint(0, 59)
    second = rng.randint(0, 59)
    return START_DT + dt.timedelta(days=day_offset, hours=hour, minutes=minute, seconds=second)


def pick_region(rng: random.Random):
    pins, banks = rng.choice(REGIONAL_HUBS)
    return rng.choice(pins), rng.choice(banks)


def mutate_name(rng: random.Random, name: str) -> str:
    """Apply realistic Indian phonetic/OCR/typo jitter to a full name."""
    first, last = name.split(" ", 1)
    swaps = [
        ("aa", "a"), ("ee", "i"), ("oo", "u"), ("sh", "s"),
        ("v", "b"), ("b", "v"), ("ph", "f"), ("k", "q"),
        ("a", ""), ("i", "e"), ("u", "o"),
    ]
    part = first if rng.random() < 0.6 else last
    mutated = part
    for src, dst in swaps:
        if src in mutated.lower():
            idx = mutated.lower().find(src)
            if idx > 0:  # keep initial character intact for realism
                mutated = mutated[:idx] + dst + mutated[idx + len(src):]
                break
    if mutated == part and len(part) >= 4:
        # Fallback: drop one internal vowel or swap two adjacent letters
        i = rng.randint(1, len(part) - 2)
        mutated = part[:i] + part[i + 1] + part[i] + part[i + 2:]
    return f"{mutated} {last}" if part == first else f"{first} {mutated}"


def shift_dob(rng: random.Random, dob_str: str) -> str:
    d = dt.date.fromisoformat(dob_str)
    delta = rng.choice([-45, -14, -7, -3, -2, -1, 1, 2, 3, 7, 14, 30])
    shifted = d + dt.timedelta(days=delta)
    return shifted.isoformat()


def make_legitimate_app(rng: random.Random, shared_device=None, shared_pin=None, shared_ifsc=None):
    pin, bank = pick_region(rng)
    if shared_pin is not None:
        pin = shared_pin
    ifsc = shared_ifsc if shared_ifsc is not None else make_ifsc(rng, bank)
    return {
        "ts_dt": random_normal_ts(rng),
        "name": f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
        "dob": random_dob(rng),
        "pin_code": pin,
        "device_id": shared_device if shared_device is not None else hex_id(rng, "d_"),
        "sim_hash": hex_id(rng),
        "payout_account_hash": hex_id(rng),
        "ifsc": ifsc,
        "amount": rng.choice(LOAN_AMOUNTS),
        "channel": rng.choices(CHANNELS, weights=CHANNEL_WEIGHTS, k=1)[0],
        "ring_key": None,
        "attack_family": "legitimate",
    }


def generate_burner_sim_farm_ring(rng: random.Random, ring_key: str, size: int):
    """Family 1: 2-3 devices cycling burner SIMs, bridged via shared payout (or 1 device for tiny rings)."""
    pin, bank = pick_region(rng)
    n_devices = 1 if size <= 4 else (2 if size < 9 else 3)
    devices = [hex_id(rng, "d_") for _ in range(n_devices)]
    bridge_payout = hex_id(rng)
    base_ts = START_DT + dt.timedelta(days=rng.randint(2, WINDOW_DAYS - 3), hours=rng.randint(8, 21))
    rows = []
    for k in range(size):
        dev = devices[k % n_devices]
        ts = base_ts + dt.timedelta(minutes=k * rng.randint(5, 18), seconds=rng.randint(0, 59))
        payout = bridge_payout if (n_devices > 1 and k < n_devices) else hex_id(rng)
        rows.append({
            "ts_dt": ts,
            "name": f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
            "dob": random_dob(rng),
            "pin_code": pin,
            "device_id": dev,
            "sim_hash": hex_id(rng),
            "payout_account_hash": payout,
            "ifsc": make_ifsc(rng, bank),
            "amount": rng.choice([5000, 8000, 10000, 15000, 20000]),
            "channel": "android",
            "ring_key": ring_key,
            "attack_family": "burner_sim_farm",
        })
    return rows


def generate_mule_payout_funnel_ring(rng: random.Random, ring_key: str, size: int):
    """Family 2: Distinct devices/SIMs funneling slow-drip or burst loans into 1-2 mule payouts."""
    n_mules = 1 if size < 8 else 2
    mules = [hex_id(rng) for _ in range(n_mules)]
    _, bank = pick_region(rng)
    shared_ifsc = make_ifsc(rng, bank)
    bridge_dev = hex_id(rng, "d_")
    slow_drip = rng.random() < 0.5
    base_ts = START_DT + dt.timedelta(days=rng.randint(2, WINDOW_DAYS - 25), hours=rng.randint(8, 20))
    rows = []
    for k in range(size):
        pin, _ = pick_region(rng)
        if slow_drip:
            ts = base_ts + dt.timedelta(days=k * rng.randint(1, 3), minutes=rng.randint(0, 180))
        else:
            ts = base_ts + dt.timedelta(minutes=k * rng.randint(12, 35), seconds=rng.randint(0, 59))
        dev = bridge_dev if (n_mules == 2 and k in (0, 1)) else hex_id(rng, "d_")
        rows.append({
            "ts_dt": ts,
            "name": f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
            "dob": random_dob(rng),
            "pin_code": pin,
            "device_id": dev,
            "sim_hash": hex_id(rng),
            "payout_account_hash": mules[k % n_mules],
            "ifsc": shared_ifsc,
            "amount": rng.choice([10000, 15000, 20000, 30000]),
            "channel": rng.choices(["android", "web"], weights=[0.8, 0.2], k=1)[0],
            "ring_key": ring_key,
            "attack_family": "mule_payout_funnel",
        })
    return rows


def generate_synthetic_identity_jitter_ring(rng: random.Random, ring_key: str, size: int):
    """Family 3: Rotated devices/SIMs/payouts with mutated Name + shifted DOB (including cross-PIN variants)."""
    pin, bank = pick_region(rng)
    shared_ifsc = make_ifsc(rng, bank)
    anchor_name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    anchor_dob = random_dob(rng, 24, 42)
    base_ts = START_DT + dt.timedelta(days=rng.randint(2, WINDOW_DAYS - 5), hours=rng.randint(9, 21))
    fixed_amount = rng.choice([8000, 10000, 15000, 20000])
    cross_pin = rng.random() < 0.25
    rows = []
    for k in range(size):
        ts = base_ts + dt.timedelta(minutes=k * rng.randint(15, 45), seconds=rng.randint(0, 59))
        row_pin = pick_region(rng)[0] if cross_pin else pin
        row_name = anchor_name if (k == 0 or cross_pin) else mutate_name(rng, anchor_name)
        row_dob = anchor_dob if (k == 0 or cross_pin) else shift_dob(rng, anchor_dob)
        amt_k = int(round(fixed_amount * rng.uniform(0.95, 1.05)))
        rows.append({
            "ts_dt": ts,
            "name": row_name,
            "dob": row_dob,
            "pin_code": row_pin,
            "device_id": hex_id(rng, "d_"),
            "sim_hash": hex_id(rng),
            "payout_account_hash": hex_id(rng),
            "ifsc": shared_ifsc,
            "amount": amt_k,
            "channel": "android",
            "ring_key": ring_key,
            "attack_family": "synthetic_identity_jitter",
        })
    return rows


def generate_coordinated_velocity_burst_ring(rng: random.Random, ring_key: str, size: int):
    """Family 4: Synchronized daytime/overnight bursts sharing PIN + IFSC + exact/near amount + SIM bridges."""
    pin, bank = pick_region(rng)
    shared_ifsc = make_ifsc(rng, bank)
    burst_hour = rng.randint(10, 19) if rng.random() < 0.5 else rng.randint(1, 5)
    base_ts = START_DT + dt.timedelta(days=rng.randint(2, WINDOW_DAYS - 3), hours=burst_hour)
    target_amount = rng.choice([20000, 25000, 30000, 50000])
    pair_sims = [hex_id(rng), hex_id(rng)]
    rows = []
    for k in range(size):
        ts = base_ts + dt.timedelta(minutes=k * rng.randint(2, 6), seconds=rng.randint(0, 59))
        sim = pair_sims[0] if k in (0, 1) else (pair_sims[1] if (size >= 4 and k in (2, 3)) else hex_id(rng))
        amt_k = int(round(target_amount * rng.uniform(0.98, 1.02))) if rng.random() < 0.5 else target_amount
        rows.append({
            "ts_dt": ts,
            "name": f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
            "dob": random_dob(rng, 22, 35),
            "pin_code": pin,
            "device_id": hex_id(rng, "d_"),
            "sim_hash": sim,
            "payout_account_hash": hex_id(rng),
            "ifsc": shared_ifsc,
            "amount": amt_k,
            "channel": "web" if k % 3 == 0 else "android",
            "ring_key": ring_key,
            "attack_family": "coordinated_velocity_burst",
        })
    return rows


def generate_multi_hop_chain_ring(rng: random.Random, ring_key: str, size: int):
    """Family 5: Stealthy multi-hop device -> SIM -> payout chain (evades single-field baselines)."""
    pin, bank = pick_region(rng)
    shared_ifsc = make_ifsc(rng, bank)
    base_ts = START_DT + dt.timedelta(days=rng.randint(2, WINDOW_DAYS - 5), hours=rng.randint(9, 20))
    devs = [hex_id(rng, "d_") for _ in range(size)]
    sims = [hex_id(rng) for _ in range(size)]
    pays = [hex_id(rng) for _ in range(size)]
    rows = []
    for k in range(size):
        ts = base_ts + dt.timedelta(minutes=k * rng.randint(15, 45), seconds=rng.randint(0, 59))
        # Consecutive overlap cycling across SIM -> device -> payout so every hop is connected
        dev_k = devs[k - 1] if (k > 0 and k % 3 == 1) else devs[k]
        sim_k = sims[k - 1] if (k > 0 and k % 3 == 2) else sims[k]
        pay_k = pays[k - 1] if (k > 0 and k % 3 == 0) else pays[k]
        if k == size - 1 and size >= 4:
            sim_k = sims[0]
        rows.append({
            "ts_dt": ts,
            "name": f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
            "dob": random_dob(rng, 22, 46),
            "pin_code": pin,
            "device_id": dev_k,
            "sim_hash": sim_k,
            "payout_account_hash": pay_k,
            "ifsc": shared_ifsc,
            "amount": rng.choice([5000, 10000, 15000, 20000]),
            "channel": "android",
            "ring_key": ring_key,
            "attack_family": "multi_hop_chain",
        })
    return rows


ATTACK_BUILDERS = [
    ("burner_sim_farm", generate_burner_sim_farm_ring),
    ("mule_payout_funnel", generate_mule_payout_funnel_ring),
    ("synthetic_identity_jitter", generate_synthetic_identity_jitter_ring),
    ("coordinated_velocity_burst", generate_coordinated_velocity_burst_ring),
    ("multi_hop_chain", generate_multi_hop_chain_ring),
]


def build_dataset(seed: int = 42, total_rows: int = 5000, rings_per_family: int = 8, include_kiosk: bool = True):
    rng = random.Random(seed)
    records = []

    # 1. Inject 40 rings across 5 attack families (8 rings each, sizes 3-12, ~250 fraud rows = ~5%)
    ring_idx = 1
    target_sizes = [3, 4, 5, 5, 6, 7, 8, 11]  # sums to 49 per family * 5 = 245..255 with jitter
    for fam_name, builder in ATTACK_BUILDERS:
        fam_sizes = list(target_sizes)
        rng.shuffle(fam_sizes)
        for base_sz in fam_sizes:
            size = max(3, min(12, base_sz + rng.choice([0, 0, 1, -1]) if base_sz > 3 else base_sz))
            ring_key = f"R{ring_idx:03d}"
            ring_idx += 1
            records.extend(builder(rng, ring_key, size))

    # 2. Inject ~420 benign "hard negatives" across 4 realistic patterns:
    # 2a. Households sharing a device weeks apart (~75 pairs = 150 rows)
    for _ in range(75):
        pin, bank = pick_region(rng)
        ifsc = make_ifsc(rng, bank)
        fam_dev = hex_id(rng, "d_")
        r1 = make_legitimate_app(rng, shared_device=fam_dev, shared_pin=pin, shared_ifsc=ifsc)
        r2 = make_legitimate_app(rng, shared_device=fam_dev, shared_pin=pin, shared_ifsc=ifsc)
        r2["ts_dt"] = min(START_DT + dt.timedelta(days=WINDOW_DAYS, hours=22), r1["ts_dt"] + dt.timedelta(days=rng.randint(10, 35)))
        records.extend([r1, r2])

    # 2b. Common names at busy PIN + branch IFSC (12 clusters * 6 = 72 rows across normal DOBs + 8 close-DOB pairs = 16 rows)
    for _ in range(12):
        pin, bank = pick_region(rng)
        common_ifsc = make_ifsc(rng, bank)
        common_name = rng.choice(["Rahul Sharma", "Priya Singh", "Amit Kumar", "Anjali Das", "Pooja Verma", "Vikram Gupta"])
        for _ in range(6):
            r = make_legitimate_app(rng, shared_pin=pin, shared_ifsc=common_ifsc)
            r["name"] = common_name
            records.append(r)
    for _ in range(8):
        pin, bank = pick_region(rng)
        common_ifsc = make_ifsc(rng, bank)
        common_name = rng.choice(["Rahul Sharma", "Priya Singh", "Amit Kumar", "Anjali Das"])
        base_dob = dt.date.fromisoformat(random_dob(rng, 25, 36))
        for m in range(2):
            r = make_legitimate_app(rng, shared_pin=pin, shared_ifsc=common_ifsc)
            r["name"] = common_name
            r["dob"] = (base_dob + dt.timedelta(days=m * rng.randint(3, 20))).isoformat()
            records.append(r)

    # 2c. Hostel / employer PIN salary-day loan bursts at equal amounts (6 clusters * 4-5 = 27 rows + 10 pairs = 20 rows)
    for _ in range(6):
        pin, bank = pick_region(rng)
        sal_ifsc = make_ifsc(rng, bank)
        sal_amt = rng.choice([5000, 10000, 15000, 20000])
        t_sal = START_DT + dt.timedelta(days=rng.choice([1, 2, 31, 61]), hours=rng.randint(10, 16))
        for m in range(rng.choice([4, 5])):
            r = make_legitimate_app(rng, shared_pin=pin, shared_ifsc=sal_ifsc)
            r["ts_dt"] = t_sal + dt.timedelta(minutes=m * rng.randint(10, 22), seconds=rng.randint(0, 59))
            r["amount"] = sal_amt
            records.append(r)
    for _ in range(10):
        pin, bank = pick_region(rng)
        sal_ifsc = make_ifsc(rng, bank)
        sal_amt = rng.choice([5000, 10000, 15000])
        t_sal = START_DT + dt.timedelta(days=rng.choice([1, 31, 61]), hours=rng.randint(10, 16))
        for m in range(2):
            r = make_legitimate_app(rng, shared_pin=pin, shared_ifsc=sal_ifsc)
            r["ts_dt"] = t_sal + dt.timedelta(minutes=m * rng.randint(15, 60))
            r["amount"] = sal_amt
            records.append(r)

    # 2d. Benign CSC / local agent kiosks (sizes 14-28 across local Tier 2-4 PIN + 1 small 9-user shop = 139 rows)
    if include_kiosk:
        for ksz in (28, 25, 22, 20, 18, 16, 9):
            kiosk_dev = hex_id(rng, "d_kiosk_")
            k_pin, _ = pick_region(rng)
            span_d = rng.randint(24, 60)
            base_d = rng.randint(0, max(0, WINDOW_DAYS - span_d - 1))
            for k in range(ksz):
                day_off = base_d + int((k * span_d) / max(1, ksz - 1))
                r = make_legitimate_app(rng, shared_device=kiosk_dev, shared_pin=k_pin)
                r["ts_dt"] = START_DT + dt.timedelta(days=day_off, hours=rng.randint(9, 19), minutes=rng.randint(0, 59))
                r["channel"] = "web"
                r["attack_family"] = "benign_kiosk"
                records.append(r)

    # 3. Fill remaining rows up to exact total_rows (5,000) with legitimate background borrowers
    remaining = total_rows - len(records)
    if remaining < 0:
        raise ValueError(f"Ring + hard-negative count ({len(records)}) exceeds total_rows ({total_rows})")
    for _ in range(remaining):
        records.append(make_legitimate_app(rng))

    # 4. Shuffle deterministically and assign clean sequential application_ids (zero label clues)
    rng.shuffle(records)
    for idx, rec in enumerate(records, start=1):
        rec["application_id"] = f"A{idx:05d}"
        rec["ts"] = rec["ts_dt"].strftime("%Y-%m-%dT%H:%M:%S")

    return records


def write_outputs(records, out_dir: str, meta_path: str | None = None):
    os.makedirs(out_dir, exist_ok=True)
    app_cols = [
        "application_id", "ts", "name", "dob", "pin_code",
        "device_id", "sim_hash", "payout_account_hash", "ifsc", "amount", "channel",
    ]
    apps_path = os.path.join(out_dir, "applications.csv")
    with open(apps_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(app_cols)
        for r in records:
            w.writerow([r[c] for c in app_cols])

    labels_path = os.path.join(out_dir, "labels.csv")
    ring_rows = [r for r in records if r["ring_key"] is not None]
    with open(labels_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["application_id", "ring_id"])
        for r in ring_rows:
            w.writerow([r["application_id"], r["ring_key"]])

    if meta_path:
        os.makedirs(os.path.dirname(meta_path), exist_ok=True)
        with open(meta_path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["application_id", "ring_id", "attack_family"])
            for r in records:
                w.writerow([r["application_id"], r["ring_key"] or "", r["attack_family"]])

    return len(records), len(ring_rows)


def main():
    ap = argparse.ArgumentParser(description="Generate PS-02 synthetic loan applications and labels.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="testcases")
    ap.add_argument("--meta-out", default="dev/attack_families.csv")
    ap.add_argument("--no-kiosk", action="store_true", help="Omit benign CSC kiosk hard negatives")
    args = ap.parse_args()

    records = build_dataset(seed=args.seed, include_kiosk=not args.no_kiosk)
    total, ring_count = write_outputs(records, args.out_dir, args.meta_out)
    pct = 100.0 * ring_count / total
    print(f"Generated {total} applications ({ring_count} ring members = {pct:.2f}%) in {args.out_dir}/")


if __name__ == "__main__":
    main()
