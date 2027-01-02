"""Automated human-readable ring reason-code explainer (Node 27).

Produces JSON-serializable ring dossiers designed so a non-expert analyst
can understand why any flagged ring_id exists in under 30 seconds.

Can be imported by ui/app.py or run directly:
    python src/explainer.py --input testcases/applications.csv --scores scores.csv --output explain.json
"""
import argparse
from collections import Counter, defaultdict
import csv
import datetime as dt
import json
import math
import os
import statistics
import sys
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import clustering  # noqa: E402
import run as pipeline_run  # noqa: E402

_UTC_EPOCH = dt.datetime(1970, 1, 1)


def _ts_iso(ts_min: float | None) -> str:
    if ts_min is None:
        return "unknown"
    try:
        fv = float(ts_min)
    except (TypeError, ValueError):
        return "unknown"
    if not math.isfinite(fv):
        return "unknown"
    try:
        return (_UTC_EPOCH + dt.timedelta(minutes=fv)).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (OverflowError, ValueError):
        return "unknown"


def _max_24h_count(sorted_ts: list[float]) -> int:
    if not sorted_ts:
        return 0
    best = 1
    left = 0
    for right in range(len(sorted_ts)):
        while sorted_ts[right] - sorted_ts[left] > 1440.0:
            left += 1
        span = right - left + 1
        if span > best:
            best = span
    return best


def _fmt_duration(span_hours: float) -> str:
    if span_hours < 1.0:
        return f"{int(round(span_hours * 60))} minutes"
    if span_hours < 48.0:
        return f"{span_hours:.1f} hours"
    return f"{span_hours / 24.0:.1f} days"


def _short_id(val: str | None) -> str:
    if not val:
        return "missing"
    return val if len(val) <= 12 else f"{val[:10]}.."


def _build_ring_dossier(
    ring_id: str,
    member_idxs: list[int],
    apps: list[Any],
    pruned: Any,
    scores: list[float],
) -> dict[str, Any]:
    members = sorted(member_idxs, key=lambda i: (apps[i].ts_min is None, apps[i].ts_min or 0.0, apps[i].application_id))
    member_set = set(members)
    size = len(members)

    amounts = [
        float(apps[i].amount)
        for i in members
        if apps[i].amount is not None
        and not isinstance(apps[i].amount, bool)
        and math.isfinite(float(apps[i].amount))
        and float(apps[i].amount) > 0.0
    ]
    total_amt = sum(amounts)
    avg_amt = (total_amt / len(amounts)) if amounts else 0.0
    ring_scores = [
        float(scores[i]) if (scores[i] is not None and math.isfinite(float(scores[i]))) else 0.0
        for i in members
    ]
    med_score = float(statistics.median(ring_scores)) if ring_scores else 0.0
    max_score = max(ring_scores) if ring_scores else 0.0

    ts_vals = sorted(
        float(apps[i].ts_min)
        for i in members
        if apps[i].ts_min is not None and math.isfinite(float(apps[i].ts_min))
    )
    span_hours = ((ts_vals[-1] - ts_vals[0]) / 60.0) if len(ts_vals) >= 2 else 0.0
    peak_24h = _max_24h_count(ts_vals)

    dev_counts = Counter(apps[i].device_id for i in members if apps[i].device_id and apps[i].device_id not in pruned.kiosk_devices)
    sim_counts = Counter(apps[i].sim_hash for i in members if apps[i].sim_hash)
    pay_counts = Counter(apps[i].payout_account_hash for i in members if apps[i].payout_account_hash)
    pin_counts = Counter(apps[i].pin_code for i in members if apps[i].pin_code)
    ifsc_counts = Counter(apps[i].ifsc for i in members if apps[i].ifsc)
    channels = Counter(apps[i].channel for i in members if apps[i].channel)

    shared_devs = {k: c for k, c in dev_counts.items() if c >= 2}
    shared_sims = {k: c for k, c in sim_counts.items() if c >= 2}
    shared_pays = {k: c for k, c in pay_counts.items() if c >= 2}

    soft_links = []
    for (u, v) in sorted(pruned.kept_soft_edges):
        if u in member_set and v in member_set:
            soft_links.append(pruned.kept_soft_edges[(u, v)])

    max_pay_c = max(shared_pays.values(), default=0)
    max_dev_c = max(shared_devs.values(), default=0)
    max_sim_c = max(shared_sims.values(), default=0)
    soft_tags = {t for e in soft_links for t in getattr(e, "soft_types", ())}

    if shared_pays and len(dev_counts) >= max(2, len(shared_pays) + 1) and max_pay_c > max_dev_c:
        pattern = "Mule Payout Funnel"
    elif shared_devs and len(sim_counts) >= max(3, len(shared_devs) + 2):
        pattern = "SIM-Box / Device Farm"
    elif soft_links and max_pay_c < 3 and max_dev_c < 3 and max_sim_c < 3 and len(soft_links) >= size:
        if "name_dob_pin" in soft_tags:
            pattern = "Synthetic Identity / Name-DOB Jitter"
        else:
            pattern = "Coordinated Velocity Burst"
    elif soft_links and not (shared_devs or shared_sims or shared_pays):
        if "name_dob_pin" in soft_tags:
            pattern = "Synthetic Identity / Name-DOB Jitter"
        else:
            pattern = "Coordinated Velocity Burst"
    elif shared_devs or shared_sims or shared_pays:
        pattern = "Shared-Identifier Collusion Ring"
    else:
        pattern = "Coordinated Collusion Ring"

    _TAG_PLAIN = {
        "name_dob_pin": "similar name & DOB",
        "burst": "close timing & amount",
    }

    reasons: list[str] = []
    if shared_pays:
        top_p, top_c = min(shared_pays.items(), key=lambda kv: (-kv[1], kv[0]))
        reasons.append(
            f"{top_c}/{size} applications send money to the same bank account ({_short_id(top_p)}) "
            f"across {len(dev_counts)} phone(s) and {len(pin_counts)} area PIN code(s)."
        )
    if shared_devs:
        top_d, top_c = min(shared_devs.items(), key=lambda kv: (-kv[1], kv[0]))
        reasons.append(
            f"{top_c}/{size} applications reuse the same phone ({_short_id(top_d)}) "
            f"with {len(sim_counts)} different SIM ID(s)."
        )
    if shared_sims:
        top_s, top_c = min(shared_sims.items(), key=lambda kv: (-kv[1], kv[0]))
        reasons.append(f"{top_c}/{size} applications share SIM ID {_short_id(top_s)}.")
    if soft_links:
        tag_cnt = Counter(t for e in soft_links for t in getattr(e, "soft_types", ()))
        top_tags = sorted(tag_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        tag_str = ", ".join(f"{_TAG_PLAIN.get(k, k)} ({v})" for k, v in top_tags)
        reasons.append(f"{len(soft_links)} matching timing/identity connection(s): {tag_str}.")
    if ts_vals:
        reasons.append(
            f"Total loan amount ₹{total_amt:,.0f} over {_fmt_duration(span_hours)} "
            f"(up to {peak_24h} applications in 24 hours)."
        )
    if len(amounts) >= 2 and len(set(amounts)) == 1:
        reasons.append(f"All applications ask for the exact same amount: ₹{amounts[0]:,.0f}.")
    if len(ifsc_counts) == 1 and len(pin_counts) > 1:
        only_ifsc = next(iter(ifsc_counts))
        reasons.append(f"All applications target one bank branch ({only_ifsc}) from {len(pin_counts)} different areas.")

    # Pick strongest shared entity to spotlight in the graph (payout > device > sim).
    primary_entity_id = ""
    if shared_pays:
        top_p_id, _ = min(shared_pays.items(), key=lambda kv: (-kv[1], kv[0]))
        primary_entity_id = f"payout:{top_p_id}"
    elif shared_devs:
        top_d_id, _ = min(shared_devs.items(), key=lambda kv: (-kv[1], kv[0]))
        primary_entity_id = f"device:{top_d_id}"
    elif shared_sims:
        top_s_id, _ = min(shared_sims.items(), key=lambda kv: (-kv[1], kv[0]))
        primary_entity_id = f"sim:{top_s_id}"

    # Analyst suggestion (never an automatic block) + plain-English headline.
    recommendation = "Escalate" if (shared_pays or med_score >= 0.85) else "Hold for review"
    unique_names = len({apps[i].name_clean for i in members if apps[i].name_clean})
    if shared_pays:
        headline = (
            f"{size} applications, {unique_names} different names, "
            f"{len(shared_pays)} shared bank account(s) — {recommendation.lower()}"
        )
    elif shared_devs and len(sim_counts) >= max(3, len(shared_devs) + 2):
        headline = (
            f"{size} applications from {len(shared_devs)} phone(s) rotating "
            f"{len(sim_counts)} SIM IDs in {_fmt_duration(span_hours)} — {recommendation.lower()}"
        )
    elif len(amounts) >= 2 and len(set(amounts)) == 1 and len(pin_counts) == 1:
        headline = (
            f"{size} applications, same area, same ₹{amounts[0]:,.0f}, "
            f"within {_fmt_duration(span_hours)} — {recommendation.lower()}"
        )
    elif soft_links and "name_dob_pin" in soft_tags:
        headline = (
            f"{size} applications, similar names & birth dates in the same area "
            f"within {_fmt_duration(span_hours)} — {recommendation.lower()}"
        )
    else:
        headline = f"{size} linked applications totaling ₹{total_amt:,.0f} over {_fmt_duration(span_hours)} — {recommendation.lower()}"

    # One honest counter-signal so analysts weigh legitimate explanations.
    if not (shared_pays or shared_devs or shared_sims):
        counter_signal = "No shared bank account, phone, or SIM ID — linked by timing, area, or similar details only."
    elif not shared_pays and unique_names >= max(3, int(size * 0.85)) and span_hours >= 24.0 * 7:
        counter_signal = "Names all differ and span is over a week — check if this is a shared cyber café, shop, or office."
    elif not shared_pays and len(pin_counts) == 1 and span_hours >= 24.0 * 14:
        counter_signal = "Same local area spread across weeks with separate bank accounts — verify household/local sharing."
    elif span_hours >= 24.0 * 14:
        counter_signal = f"Spread over {_fmt_duration(span_hours)} — slower than a typical same-day attack burst."
    elif len(set(amounts)) > 1:
        counter_signal = "Requested loan amounts vary across applications."
    else:
        counter_signal = "Review borrower KYC documents before final decision."

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    seen_entities: set[str] = set()

    for i in members:
        a = apps[i]
        sc_i = float(scores[i]) if (scores[i] is not None and math.isfinite(float(scores[i]))) else 0.0
        amt_i = float(a.amount) if (a.amount is not None and not isinstance(a.amount, bool) and math.isfinite(float(a.amount)) and float(a.amount) > 0.0) else 0.0
        nodes.append(
            {
                "id": a.application_id,
                "label": a.application_id,
                "type": "app",
                "score": round(sc_i, 6),
                "amount": amt_i,
                "ts_iso": _ts_iso(a.ts_min),
                "pin_code": a.pin_code or "",
                "ifsc": a.ifsc or "",
                "channel": a.channel or "",
            }
        )

    _ETYPE_LABEL = {"device": "PHONE", "sim": "SIM ID", "payout": "BANK ACCT"}
    for etype, counter_map, attr in (
        ("device", shared_devs, "device_id"),
        ("sim", shared_sims, "sim_hash"),
        ("payout", shared_pays, "payout_account_hash"),
    ):
        for val in sorted(counter_map):
            eid = f"{etype}:{val}"
            if eid not in seen_entities:
                seen_entities.add(eid)
                nodes.append({"id": eid, "label": f"{_ETYPE_LABEL[etype]}: {_short_id(val)}", "type": etype})
            for i in members:
                if getattr(apps[i], attr, None) == val:
                    edges.append(
                        {
                            "source": apps[i].application_id,
                            "target": eid,
                            "kind": "hard",
                            "label": f"shared_{etype}",
                            "weight": 1.0,
                        }
                    )

    for e in soft_links:
        edges.append(
            {
                "source": apps[e.u].application_id,
                "target": apps[e.v].application_id,
                "kind": "soft",
                "label": ", ".join(sorted(e.soft_types)) if getattr(e, "soft_types", None) else "soft_link",
                "weight": round(float(getattr(e, "weight", 0.5)), 3),
            }
        )

    timeline = [
        {
            "application_id": apps[i].application_id,
            "ts_min": float(apps[i].ts_min) if (apps[i].ts_min is not None and math.isfinite(float(apps[i].ts_min))) else 0.0,
            "ts_iso": _ts_iso(apps[i].ts_min),
            "amount": float(apps[i].amount) if (apps[i].amount is not None and not isinstance(apps[i].amount, bool) and math.isfinite(float(apps[i].amount)) and float(apps[i].amount) > 0.0) else 0.0,
            "score": round(float(scores[i]) if (scores[i] is not None and math.isfinite(float(scores[i]))) else 0.0, 6),
            "channel": apps[i].channel or "",
            "pin_code": apps[i].pin_code or "",
            "ifsc": apps[i].ifsc or "",
        }
        for i in members
    ]

    return {
        "ring_id": ring_id,
        "pattern": pattern,
        "headline": headline,
        "recommendation": recommendation,
        "counter_signal": counter_signal,
        "primary_entity_id": primary_entity_id,
        "size": size,
        "total_amount_inr": round(total_amt, 2),
        "avg_amount_inr": round(avg_amt, 2),
        "median_score": round(med_score, 6),
        "max_score": round(max_score, 6),
        "time_start_iso": _ts_iso(ts_vals[0]) if ts_vals else "unknown",
        "time_end_iso": _ts_iso(ts_vals[-1]) if ts_vals else "unknown",
        "span_hours": round(span_hours, 2),
        "peak_24h_count": peak_24h,
        "unique_devices": len(dev_counts),
        "unique_sims": len(sim_counts),
        "unique_payouts": len(pay_counts),
        "unique_pins": len(pin_counts),
        "channels": dict(channels),
        "top_reasons": reasons[:5],
        "nodes": nodes,
        "edges": edges,
        "timeline": timeline,
    }


def explain_rings(
    apps: list[Any],
    pruned: Any,
    scores: list[float],
    ring_ids: list[str],
) -> list[dict[str, Any]]:
    """Build analyst-ready ring dossiers sorted by total exposure then ring_id."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, rid in enumerate(ring_ids):
        if rid:
            groups[rid].append(i)

    dossiers = [
        _build_ring_dossier(rid, groups[rid], apps, pruned, scores)
        for rid in sorted(groups)
    ]
    dossiers.sort(key=lambda d: (-d["median_score"], -d["total_amount_inr"], d["ring_id"]))
    return dossiers


def _load_scores_csv(path: str) -> tuple[dict[str, float], dict[str, str]]:
    scores: dict[str, float] = {}
    rings: dict[str, str] = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or ())
        if "application_id" not in fieldnames or "fraud_score" not in fieldnames:
            raise ValueError("scores CSV must contain 'application_id' and 'fraud_score' columns")
        for row in reader:
            aid = (row.get("application_id") or "").strip()
            if not aid:
                continue
            try:
                sc = float((row.get("fraud_score") or "").strip())
            except ValueError:
                sc = 0.0
            scores[aid] = sc if math.isfinite(sc) else 0.0
            rings[aid] = (row.get("ring_id") or "").strip()
    return scores, rings


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate explain.json for the 30-sec Ring View UI.")
    ap.add_argument("--input", required=True, help="applications.csv path")
    ap.add_argument("--scores", required=True, help="scores.csv path from run.py")
    ap.add_argument("--output", default="explain.json", help="Output JSON path")
    args = ap.parse_args()

    rows, _ = pipeline_run.load_applications(args.input)
    apps = pipeline_run.to_app_records(rows)
    soft_edges = pipeline_run._optional_soft_edges(rows, apps)
    pruned = clustering.prune_identity_graph(apps, soft_edges)

    score_map, ring_map = _load_scores_csv(args.scores)
    scores = [score_map.get(a.application_id, 0.0) for a in apps]
    ring_ids = [ring_map.get(a.application_id, "") for a in apps]

    dossiers = explain_rings(apps, pruned, scores, ring_ids)
    payload = {
        "total_applications": len(apps),
        "total_rings": len(dossiers),
        "total_flagged_apps": sum(d["size"] for d in dossiers),
        "total_exposure_inr": round(sum(d["total_amount_inr"] for d in dossiers), 2),
        "rings": dossiers,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(dossiers)} ring dossier(s) to {args.output}")


if __name__ == "__main__":
    main()
