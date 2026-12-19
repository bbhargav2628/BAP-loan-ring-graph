#!/usr/bin/env python3
"""PS-02 One Person, Many Phones: inference entry point.

Currently implements Node 7 (defensive CSV ingestion) wired into a temporary
exact-match baseline so the repo stays runnable while downstream modules are built.

    python run.py --input applications.csv --output scores.csv
"""
import argparse
import csv
import datetime as dt
import math
import re
import sys
import time

REQUIRED_COLS = (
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
)

# Common placeholder strings treated as missing so unrelated rows never merge on them.
SENTINEL_VALUES = {
    "",
    "null",
    "none",
    "na",
    "n/a",
    "nan",
    "nil",
    "unknown",
    "undef",
    "undefined",
    "-",
    "--",
    "0",
    "0000",
}

VALID_CHANNELS = {"android", "ios", "web"}
PIN_RE = re.compile(r"^[1-9][0-9]{5}$")
IFSC_RE = re.compile(r"^[A-Z]{4}0[A-Z0-9]{6}$")
CURRENCY_PREFIX_RE = re.compile(r"^(?:₹|rs\.?|inr)\s*", re.IGNORECASE)
CURRENCY_SUFFIX_RE = re.compile(r"\s*(?:₹|rs\.?|inr)$", re.IGNORECASE)
APP_ID_SENTINELS = SENTINEL_VALUES - {"0", "0000"}


def _clean_text(value: str | None) -> str:
    return value.strip() if value is not None else ""


def _clean_identifier(value: str | None) -> tuple[str | None, bool]:
    text = _clean_text(value)
    if text.lower() in SENTINEL_VALUES:
        return None, (text != "")
    return text, False


def _parse_ts(value: str | None) -> dt.datetime | None:
    text = _clean_text(value)
    if text.lower() in SENTINEL_VALUES:
        return None
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(dt.timezone.utc).replace(tzinfo=None)
    return parsed


def _parse_dob(value: str | None) -> dt.date | None:
    text = _clean_text(value)
    if text.lower() in SENTINEL_VALUES:
        return None
    # Tolerate accidental timestamp suffixes like 1992-05-10T00:00:00
    if "T" in text or " " in text:
        text = re.split(r"[T ]", text, maxsplit=1)[0]
    try:
        return dt.date.fromisoformat(text)
    except ValueError:
        return None


def _parse_amount(value: str | None) -> float | None:
    text = _clean_text(value)
    if text.lower() in SENTINEL_VALUES:
        return None
    text = CURRENCY_PREFIX_RE.sub("", text)
    text = CURRENCY_SUFFIX_RE.sub("", text).replace(",", "").strip()
    try:
        amount = float(text)
    except ValueError:
        return None
    if not math.isfinite(amount) or amount < 0:
        return None
    return amount


def load_applications(path: str) -> tuple[list[dict], dict]:
    """Read, sanitize, and canonically sort loan applications from CSV.

    Handles UTF-8 BOM, extra columns, blank lines, dirty casing/whitespace,
    mixed ISO timestamp offsets (normalized to naive UTC), and sentinel IDs.
    """
    stats = {
        "rows_loaded": 0,
        "blank_rows_skipped": 0,
        "duplicate_ids": 0,
        "invalid_ts": 0,
        "invalid_dob": 0,
        "invalid_pin": 0,
        "invalid_ifsc": 0,
        "invalid_amount": 0,
        "invalid_channel": 0,
        "sentinel_ids_masked": 0,
        "missing_app_ids": 0,
    }

    rows: list[dict] = []

    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        try:
            raw_header = next(reader)
        except StopIteration:
            return [], stats

        header = [col.strip() for col in raw_header]
        col_index: dict[str, int] = {}
        for idx, name in enumerate(header):
            if name not in col_index:
                col_index[name] = idx

        missing = [c for c in REQUIRED_COLS if c not in col_index]
        if missing:
            raise ValueError(f"Input CSV missing required column(s): {', '.join(missing)}")

        def get(raw_row: list[str], col: str) -> str:
            i = col_index[col]
            return raw_row[i] if i < len(raw_row) else ""

        for raw_row in reader:
            if not any(cell.strip() for cell in raw_row):
                stats["blank_rows_skipped"] += 1
                continue

            app_id = _clean_text(get(raw_row, "application_id"))
            if not app_id or app_id.lower() in APP_ID_SENTINELS:
                stats["missing_app_ids"] += 1
                if app_id:
                    stats["sentinel_ids_masked"] += 1
                continue

            ts = _parse_ts(get(raw_row, "ts"))
            if ts is None:
                stats["invalid_ts"] += 1

            dob = _parse_dob(get(raw_row, "dob"))
            if dob is None:
                stats["invalid_dob"] += 1

            name = " ".join(_clean_text(get(raw_row, "name")).split())

            pin_raw = _clean_text(get(raw_row, "pin_code"))
            pin_code = None if pin_raw.lower() in SENTINEL_VALUES else pin_raw
            pin_valid = bool(pin_code and PIN_RE.match(pin_code))
            if not pin_valid:
                stats["invalid_pin"] += 1

            device_id, d_masked = _clean_identifier(get(raw_row, "device_id"))
            sim_hash, s_masked = _clean_identifier(get(raw_row, "sim_hash"))
            payout_hash, p_masked = _clean_identifier(get(raw_row, "payout_account_hash"))
            stats["sentinel_ids_masked"] += int(d_masked) + int(s_masked) + int(p_masked)

            ifsc_raw = _clean_text(get(raw_row, "ifsc")).upper()
            ifsc = None if ifsc_raw.lower() in SENTINEL_VALUES else ifsc_raw
            ifsc_valid = bool(ifsc and IFSC_RE.match(ifsc))
            if not ifsc_valid:
                stats["invalid_ifsc"] += 1

            amount = _parse_amount(get(raw_row, "amount"))
            if amount is None:
                stats["invalid_amount"] += 1

            ch_raw = _clean_text(get(raw_row, "channel")).lower()
            channel_valid = ch_raw in VALID_CHANNELS
            channel = ch_raw if channel_valid else "other"
            if not channel_valid:
                stats["invalid_channel"] += 1

            rows.append(
                {
                    "application_id": app_id,
                    "ts": ts,
                    "ts_valid": ts is not None,
                    "name": name,
                    "dob": dob,
                    "dob_valid": dob is not None,
                    "pin_code": pin_code,
                    "pin_valid": pin_valid,
                    "device_id": device_id,
                    "sim_hash": sim_hash,
                    "payout_account_hash": payout_hash,
                    "ifsc": ifsc,
                    "ifsc_valid": ifsc_valid,
                    "amount": amount,
                    "amount_valid": amount is not None,
                    "channel": channel,
                    "channel_valid": channel_valid,
                }
            )

    # Sort canonically first, then deduplicate so duplicate handling is shuffle-invariant.
    rows.sort(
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
    deduped: list[dict] = []
    seen_ids: set[str] = set()
    for r in rows:
        if r["application_id"] in seen_ids:
            stats["duplicate_ids"] += 1
            continue
        seen_ids.add(r["application_id"])
        deduped.append(r)

    stats["rows_loaded"] = len(deduped)
    return deduped, stats


def _baseline_score(rows: list[dict]) -> list[tuple[str, float, str]]:
    """Temporary exact-match baseline (replaced once Nodes 11-23 are implemented)."""
    n = len(rows)
    if n == 0:
        return []

    parent = list(range(n))
    comp_size = [1] * n

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if comp_size[ra] < comp_size[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        comp_size[ra] += comp_size[rb]

    first_seen: dict[tuple[str, str], int] = {}
    for i, r in enumerate(rows):
        for field in ("device_id", "sim_hash", "payout_account_hash"):
            val = r[field]
            if val is None:  # Never link rows on missing/sentinel IDs.
                continue
            key = (field, val)
            if key in first_seen:
                union(i, first_seen[key])
            else:
                first_seen[key] = i

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    # Name rings by smallest application_id in the component so labels stay shuffle-invariant.
    group_label = {}
    for root, members in groups.items():
        if len(members) >= 3:
            anchor_id = min(rows[m]["application_id"] for m in members)
            group_label[root] = f"G_{anchor_id}"
        else:
            group_label[root] = ""

    preds = []
    for i, r in enumerate(rows):
        root = find(i)
        size = len(groups[root])
        preds.append((r["application_id"], min(1.0, (size - 1) / 10.0), group_label[root]))

    preds.sort(key=lambda item: item[0])
    return preds


def main():
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser(description="Run PS-02 loan fraud ring detector.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    rows, stats = load_applications(args.input)
    preds = _baseline_score(rows)

    with open(args.output, "w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["application_id", "fraud_score", "ring_id"])
        for app_id, score, ring_id in preds:
            writer.writerow([app_id, f"{score:.6f}", ring_id])

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"ingested={stats['rows_loaded']} sentinel_masked={stats['sentinel_ids_masked']} "
        f"invalid_ts={stats['invalid_ts']} elapsed_ms={elapsed_ms:.1f}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
