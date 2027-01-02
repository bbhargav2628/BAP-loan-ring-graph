#!/usr/bin/env python3
"""PS-02 One Person, Many Phones: deterministic CPU inference entry point.

Wires Node 7 (defensive CSV ingest) through:
  - optional Member 3 soft entity resolution (src/entity_resolution.py)
  - Node 11 bipartite kiosk filtering & bridge pruning (src/clustering.py)
  - Nodes 13-15 pruned graph features (src/graph_features.py)
  - optional Member 2 temporal features (src/temporal_features.py)
  - Nodes 19-21 two-channel noisy-OR / JSON GBDT scorer (src/scorer.py)
  - Nodes 22-23 score-gated ring emission (src/clustering.py)

    python run.py --input applications.csv --output scores.csv
"""
import argparse
import copy
import csv
from dataclasses import dataclass
import datetime as dt
import math
import os
import re
import sys
import time
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(HERE, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import clustering  # noqa: E402
import graph_features  # noqa: E402
import scorer  # noqa: E402

try:
    import entity_resolution  # noqa: E402
except ImportError:
    entity_resolution = None

try:
    import temporal_features  # noqa: E402
except ImportError:
    temporal_features = None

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
PIN_FLOAT_SUFFIX_RE = re.compile(r"^([1-9][0-9]{5})\.0+$")
IFSC_RE = re.compile(r"^[A-Z]{4}0[A-Z0-9]{6}$")
NAME_CLEAN_RE = re.compile(r"[^a-z\s]")
CURRENCY_PREFIX_RE = re.compile(r"^(?:₹|rs\.?|inr)\s*", re.IGNORECASE)
CURRENCY_SUFFIX_RE = re.compile(r"\s*(?:₹|rs\.?|inr)$", re.IGNORECASE)
APP_ID_SENTINELS = SENTINEL_VALUES - {"0", "0000"}
_UTC_EPOCH = dt.datetime(1970, 1, 1)


@dataclass
class AppRecord:
    idx: int
    application_id: str
    ts_min: float | None
    dob_days: int | None
    name_clean: str
    pin_code: str | None
    device_id: str | None
    sim_hash: str | None
    payout_account_hash: str | None
    ifsc: str | None
    amount: float | None
    channel: str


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
    if "T" in text or " " in text:
        text = re.split(r"[T ]", text, maxsplit=1)[0]
    try:
        return dt.date.fromisoformat(text)
    except ValueError:
        pass
    # Accept Indian DD/MM/YYYY or DD-MM-YYYY exports (e.g., Excel/pandas CSVs).
    m = re.match(r"^(\d{2})[/-](\d{2})[/-](\d{4})$", text)
    if m:
        day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1900 <= year <= 2030:
            try:
                return dt.date(year, month, day)
            except ValueError:
                return None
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
    if not math.isfinite(amount) or amount <= 0.0:
        return None
    return amount


def load_applications(path: str) -> tuple[list[dict], dict]:
    """Read, sanitize, and canonically sort loan applications from CSV."""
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
            if pin_raw.lower() in SENTINEL_VALUES:
                pin_code = None
            else:
                m_pin = PIN_FLOAT_SUFFIX_RE.match(pin_raw)
                pin_code = m_pin.group(1) if m_pin else pin_raw
            pin_valid = bool(pin_code and PIN_RE.match(pin_code))
            if not pin_valid:
                stats["invalid_pin"] += 1
                pin_code = None

            device_id, d_masked = _clean_identifier(get(raw_row, "device_id"))
            sim_hash, s_masked = _clean_identifier(get(raw_row, "sim_hash"))
            payout_hash, p_masked = _clean_identifier(get(raw_row, "payout_account_hash"))
            stats["sentinel_ids_masked"] += int(d_masked) + int(s_masked) + int(p_masked)

            ifsc_raw = _clean_text(get(raw_row, "ifsc")).upper()
            ifsc = None if ifsc_raw.lower() in SENTINEL_VALUES else ifsc_raw
            ifsc_valid = bool(ifsc and IFSC_RE.match(ifsc))
            if not ifsc_valid:
                stats["invalid_ifsc"] += 1
                ifsc = None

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


def to_app_records(rows: list[dict]) -> list[AppRecord]:
    """Convert sanitized Node 7 dicts to compact attribute records used by src/ modules."""
    records: list[AppRecord] = []
    for idx, r in enumerate(rows):
        ts_val = r["ts"]
        # Use explicit UTC epoch delta instead of .timestamp() to avoid local-TZ skew.
        ts_min = (ts_val - _UTC_EPOCH).total_seconds() / 60.0 if ts_val is not None else None
        dob_val = r["dob"]
        dob_days = dob_val.toordinal() if dob_val is not None else None
        name_clean = " ".join(NAME_CLEAN_RE.sub(" ", r["name"].lower()).split())
        records.append(
            AppRecord(
                idx=idx,
                application_id=r["application_id"],
                ts_min=ts_min,
                dob_days=dob_days,
                name_clean=name_clean,
                pin_code=r["pin_code"],
                device_id=r["device_id"],
                sim_hash=r["sim_hash"],
                payout_account_hash=r["payout_account_hash"],
                ifsc=r["ifsc"],
                amount=r["amount"],
                channel=r["channel"],
            )
        )
    return records


def _node_app_id(node: Any) -> str | None:
    if isinstance(node, dict):
        return node.get("application_id")
    return getattr(node, "application_id", None)


def _normalize_soft_edges(
    raw_edges: dict[Any, Any],
    apps: list[AppRecord],
    src_nodes: list[Any] | None = None,
) -> dict[tuple[int, int], Any]:
    """Adapt teammate edges safely into canonical soft-only (u, v) indices.

    Never assumes teammate integer indices match apps order when src_nodes is provided.
    Drops self-loops, unknown IDs, and hard edges; keeps max weight on duplicate pairs.
    """
    n = len(apps)
    id_to_idx = {a.application_id: i for i, a in enumerate(apps)}
    cleaned: dict[tuple[int, int], Any] = {}

    for pair, edge in raw_edges.items():
        if getattr(edge, "hard_types", None):
            continue
        if not getattr(edge, "soft_types", None):
            continue

        u_raw, v_raw = pair
        if isinstance(u_raw, str) and isinstance(v_raw, str):
            u_idx = id_to_idx.get(u_raw)
            v_idx = id_to_idx.get(v_raw)
            if u_idx is None or v_idx is None:
                continue
        elif isinstance(u_raw, int) and isinstance(v_raw, int):
            if src_nodes is not None:
                if not (0 <= u_raw < len(src_nodes) and 0 <= v_raw < len(src_nodes)):
                    raise ValueError(f"entity_resolution edge index out of bounds: {(u_raw, v_raw)}")
                u_id = _node_app_id(src_nodes[u_raw])
                v_id = _node_app_id(src_nodes[v_raw])
                if not u_id or not v_id:
                    raise ValueError("entity_resolution nodes must carry application_id")
                u_idx = id_to_idx.get(u_id)
                v_idx = id_to_idx.get(v_id)
                if u_idx is None or v_idx is None:
                    continue
            else:
                if not (0 <= u_raw < n and 0 <= v_raw < n):
                    raise ValueError(f"build_soft_edges index out of bounds: {(u_raw, v_raw)}")
                u_idx, v_idx = u_raw, v_raw
        else:
            continue

        if u_idx == v_idx:
            continue
        raw_w = getattr(edge, "weight", 0.0)
        if isinstance(raw_w, bool):
            continue
        try:
            w = float(raw_w)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(w) or w <= 0.0:
            continue

        key = (u_idx, v_idx) if u_idx < v_idx else (v_idx, u_idx)
        prev = cleaned.get(key)
        if prev is None or w > prev.weight:
            cloned = copy.copy(edge)
            cloned.u, cloned.v = key
            cloned.weight = w
            cleaned[key] = cloned

    return cleaned


def _optional_soft_edges(rows: list[dict], apps: list[AppRecord]) -> dict[tuple[int, int], Any]:
    """Call Member 3's entity_resolution module if implemented; otherwise return empty."""
    if entity_resolution is None:
        return {}
    if hasattr(entity_resolution, "build_soft_edges"):
        return _normalize_soft_edges(entity_resolution.build_soft_edges(apps), apps, src_nodes=None)
    if hasattr(entity_resolution, "build_identity_graph"):
        nodes, edges = entity_resolution.build_identity_graph(rows)
        return _normalize_soft_edges(edges, apps, src_nodes=nodes)
    return {}


def _optional_temporal_features(apps: list[AppRecord], pruned: clustering.PrunedGraph) -> list[dict[str, float]] | None:
    """Call Member 2's temporal_features module if implemented; sanitize infinities to NaN."""
    if temporal_features is None or not hasattr(temporal_features, "extract_temporal_features"):
        return None
    raw = temporal_features.extract_temporal_features(apps, pruned)
    if raw is None or len(raw) != len(apps):
        return None
    sanitized: list[dict[str, float]] = []
    for d in raw:
        clean_d = {}
        for k, v in d.items():
            if v is None or isinstance(v, bool):
                fv = math.nan
            else:
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    fv = math.nan
            clean_d[k] = fv if math.isfinite(fv) else math.nan
        sanitized.append(clean_d)
    return sanitized


def run_pipeline(rows: list[dict], model_dir: str) -> tuple[list[tuple[str, float, str]], dict[str, Any]]:
    """Execute the deterministic end-to-end pipeline and return predictions + timing stats."""
    if not rows:
        return [], {
            "prune_ms": 0.0,
            "feat_ms": 0.0,
            "score_ms": 0.0,
            "cluster_ms": 0.0,
            "rings": 0,
            "kiosk_devices": 0,
            "used_temp": False,
            "used_soft_edges": 0,
        }

    apps = to_app_records(rows)
    app_ids = [a.application_id for a in apps]

    t1 = time.perf_counter()
    soft_edges = _optional_soft_edges(rows, apps)
    pruned = clustering.prune_identity_graph(apps, soft_edges)
    t2 = time.perf_counter()

    graph_feats = graph_features.extract_graph_features(apps, pruned)
    temp_feats = _optional_temporal_features(apps, pruned)
    t3 = time.perf_counter()

    has_temp = (
        temp_feats is not None
        and len(temp_feats) == len(apps)
        and any(bool(d) for d in temp_feats)
    )
    scores = scorer.predict_fraud_scores(app_ids, graph_feats, temp_feats, model_dir=model_dir)
    t4 = time.perf_counter()

    thresholds = scorer.get_clustering_thresholds(model_dir, has_temp)
    ring_ids, summaries = clustering.extract_rings(apps, pruned, scores, thresholds=thresholds)
    t5 = time.perf_counter()

    preds = sorted(zip(app_ids, scores, ring_ids), key=lambda item: item[0])
    metrics = {
        "prune_ms": (t2 - t1) * 1000.0,
        "feat_ms": (t3 - t2) * 1000.0,
        "score_ms": (t4 - t3) * 1000.0,
        "cluster_ms": (t5 - t4) * 1000.0,
        "rings": len(summaries),
        "kiosk_devices": len(pruned.kiosk_devices),
        "used_temp": has_temp,
        "used_soft_edges": len(soft_edges),
    }
    return preds, metrics


def main():
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser(description="Run PS-02 loan fraud ring detector.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model-dir", default=os.path.join(HERE, "models"))
    args = ap.parse_args()

    rows, ingest_stats = load_applications(args.input)
    ingest_ms = (time.perf_counter() - t0) * 1000.0

    preds, pipe = run_pipeline(rows, args.model_dir)

    out_parent = os.path.dirname(os.path.abspath(args.output))
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)
    with open(args.output, "w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["application_id", "fraud_score", "ring_id"])
        for app_id, score, ring_id in preds:
            writer.writerow([app_id, scorer.format_score(score), ring_id])

    total_ms = (time.perf_counter() - t0) * 1000.0
    n = ingest_stats["rows_loaded"]
    per_app_ms = (total_ms / n) if n else 0.0
    print(
        f"rows={n} rings={pipe['rings']} kiosks={pipe['kiosk_devices']} "
        f"soft_edges={pipe['used_soft_edges']} temp={int(pipe['used_temp'])} "
        f"sentinel_masked={ingest_stats['sentinel_ids_masked']} "
        f"ingest_ms={ingest_ms:.1f} prune_ms={pipe['prune_ms']:.1f} "
        f"feat_ms={pipe['feat_ms']:.1f} score_ms={pipe['score_ms']:.1f} "
        f"cluster_ms={pipe['cluster_ms']:.1f} total_ms={total_ms:.1f} "
        f"per_app_ms={per_app_ms:.4f}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
