"""Temporal, burst, and behavioral features (Nodes 16-18).

Matches run.py contract:
    extract_temporal_features(apps, pruned) -> list[dict[str, float]]

Note on causality:
    Per-row velocity windows (pin_vel_*, ifsc_vel_*, comp_vel_*) and prev-gaps
    are strictly past-only (ts_j <= ts_i), whereas component aggregates
    (comp_span_hours, comp_max_24h_share, comp_amount_cv, etc.) summarize the
    full batch component passed in by run.py. Use src/replay_eval.py for strict
    prefix-causal (ts <= ts_i) pre-disbursal evaluation.
"""
from collections import Counter, defaultdict
import math
from typing import Any

WINDOWS_MIN = (
    ("15m", 15.0),
    ("1h", 60.0),
    ("6h", 360.0),
    ("24h", 1440.0),
)


def _log_norm(x: float, cap: float) -> float:
    if x <= 0.0 or cap <= 0.0:
        return 0.0
    val = math.log1p(x) / math.log1p(cap)
    return 1.0 if val >= 1.0 else val


def _causal_window_counts(
    apps: list[Any],
    groups: dict[Any, list[int]],
) -> tuple[dict[str, list[float]], list[float]]:
    """Compute strictly past-only window counts (ts_j <= ts_i) and prev gap per group."""
    n = len(apps)
    counts: dict[str, list[float]] = {label: [0.0] * n for label, _ in WINDOWS_MIN}
    prev_gap: list[float] = [-1.0] * n

    for key in sorted(groups, key=lambda k: str(k)):
        valid = [
            i
            for i in groups[key]
            if apps[i].ts_min is not None
            and not isinstance(apps[i].ts_min, bool)
            and math.isfinite(float(apps[i].ts_min))
        ]
        if not valid:
            continue
        valid.sort(key=lambda i: (float(apps[i].ts_min), apps[i].application_id, i))
        ts_list = [float(apps[i].ts_min) for i in valid]

        for pos in range(1, len(valid)):
            prev_gap[valid[pos]] = max(0.0, ts_list[pos] - ts_list[pos - 1])
        # Symmetric 0.0 gap for tied timestamps (order-independent)
        for pos in range(len(valid) - 1):
            if ts_list[pos] == ts_list[pos + 1]:
                prev_gap[valid[pos]] = 0.0

        for label, win_min in WINDOWS_MIN:
            out = counts[label]
            left = 0
            right_end = 0
            m = len(valid)
            for pos in range(m):
                cur_ts = ts_list[pos]
                while cur_ts - ts_list[left] > win_min:
                    left += 1
                while right_end + 1 < m and ts_list[right_end + 1] <= cur_ts:
                    right_end += 1
                out[valid[pos]] = float(right_end - left)

    return counts, prev_gap


def _max_24h_share(sorted_ts: list[float], total_size: int) -> float:
    if not sorted_ts or total_size <= 0:
        return 0.0
    best = 1
    left = 0
    for right in range(len(sorted_ts)):
        while sorted_ts[right] - sorted_ts[left] > 1440.0:
            left += 1
        span = right - left + 1
        if span > best:
            best = span
    return best / total_size


def _gap_burst_score(gap_min: float) -> float:
    """Monotonic burst score in [0, 1] (~1.0 when gap is 0 min, ~0.37 at 60 min)."""
    if gap_min < 0.0:
        return 0.0
    return math.exp(-gap_min / 60.0)


def extract_temporal_features(apps: list[Any], pruned: Any) -> list[dict[str, float]]:
    """Return one deterministic finite float dict per application (aligned with apps)."""
    n = len(apps)
    if n == 0:
        return []

    pin_groups: dict[str, list[int]] = defaultdict(list)
    ifsc_groups: dict[str, list[int]] = defaultdict(list)
    comp_groups: dict[int, list[int]] = defaultdict(list)
    comp_of = [0] * n

    for cid, members in enumerate(pruned.components):
        for idx in members:
            comp_of[idx] = cid
            comp_groups[cid].append(idx)

    for i, a in enumerate(apps):
        if a.pin_code:
            pin_groups[a.pin_code].append(i)
        if a.ifsc:
            ifsc_groups[a.ifsc].append(i)

    pin_cnts, pin_gap = _causal_window_counts(apps, pin_groups)
    ifsc_cnts, ifsc_gap = _causal_window_counts(apps, ifsc_groups)
    comp_cnts, comp_gap = _causal_window_counts(apps, comp_groups)

    comp_stats: list[dict[str, float]] = []
    comp_dom_pin: list[str | None] = []
    for cid in range(len(pruned.components)):
        members = comp_groups[cid]
        k = len(members)
        ts_vals = sorted(
            float(apps[i].ts_min)
            for i in members
            if apps[i].ts_min is not None
            and not isinstance(apps[i].ts_min, bool)
            and math.isfinite(float(apps[i].ts_min))
        )
        if len(ts_vals) >= 2:
            span_hours = max(0.0, (ts_vals[-1] - ts_vals[0]) / 60.0)
            gaps = [ts_vals[p] - ts_vals[p - 1] for p in range(1, len(ts_vals))]
            mean_gap = sum(gaps) / len(gaps)
            median_gap = sorted(gaps)[len(gaps) // 2]
            burst_ratio = sum(1 for g in gaps if g <= 60.0) / len(gaps)
        else:
            span_hours = 0.0
            mean_gap = -1.0
            median_gap = -1.0
            burst_ratio = 0.0

        peak_24h_share = _max_24h_share(ts_vals, k)
        odd_cnt = sum(
            1
            for i in members
            if apps[i].ts_min is not None
            and not isinstance(apps[i].ts_min, bool)
            and math.isfinite(float(apps[i].ts_min))
            and (int(float(apps[i].ts_min) // 60) % 24) < 6
        )
        valid_ts_cnt = len(ts_vals)
        odd_ratio = (odd_cnt / valid_ts_cnt) if valid_ts_cnt else 0.0

        amts = [
            float(apps[i].amount)
            for i in members
            if apps[i].amount is not None
            and not isinstance(apps[i].amount, bool)
            and math.isfinite(float(apps[i].amount))
            and float(apps[i].amount) > 0.0
        ]
        if len(amts) >= 2:
            mean_amt = sum(amts) / len(amts)
            var_amt = sum((x - mean_amt) ** 2 for x in amts) / len(amts)
            amt_cv = (math.sqrt(var_amt) / mean_amt) if mean_amt > 0.0 else 0.0
            amt_tightness = 1.0 / (1.0 + amt_cv)
            amt_unique_ratio = len(set(amts)) / len(amts)
        else:
            amt_cv = 0.0
            amt_tightness = 0.0
            amt_unique_ratio = 1.0 if amts else 0.0

        pins = [apps[i].pin_code for i in members if apps[i].pin_code]
        if pins:
            pin_cnt = Counter(pins)
            dom_pin = min(pin_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        else:
            dom_pin = None
        comp_dom_pin.append(dom_pin)

        pin_ifsc_pairs = {
            (apps[i].pin_code, apps[i].ifsc)
            for i in members
            if apps[i].pin_code and apps[i].ifsc
        }
        channels = {apps[i].channel for i in members if apps[i].channel}

        comp_stats.append(
            {
                "comp_span_hours": span_hours,
                "comp_span_log": _log_norm(span_hours, cap=24.0 * 30.0),
                "comp_mean_gap_min": mean_gap if mean_gap >= 0.0 else 0.0,
                "comp_median_gap_min": median_gap if median_gap >= 0.0 else 0.0,
                "comp_burst_gap_ratio_1h": burst_ratio,
                "comp_max_24h_share": peak_24h_share,
                "comp_odd_hour_ratio": odd_ratio,
                "comp_amount_cv": amt_cv,
                "comp_amount_tightness": amt_tightness,
                "comp_amount_unique_ratio": amt_unique_ratio,
                "comp_pin_ifsc_pairs": float(len(pin_ifsc_pairs)),
                "comp_channel_count": float(len(channels)),
            }
        )

    features: list[dict[str, float]] = []
    for i, a in enumerate(apps):
        cid = comp_of[i]
        cs = comp_stats[cid]

        if (
            a.ts_min is not None
            and not isinstance(a.ts_min, bool)
            and math.isfinite(float(a.ts_min))
        ):
            hour_utc = int(float(a.ts_min) // 60) % 24
            odd_hour = 1.0 if hour_utc < 6 else 0.0
        else:
            odd_hour = 0.0

        amt = (
            float(a.amount)
            if (
                a.amount is not None
                and not isinstance(a.amount, bool)
                and math.isfinite(float(a.amount))
                and float(a.amount) > 0.0
            )
            else -1.0
        )
        amount_log = math.log1p(amt) if amt >= 0.0 else 0.0
        round_1k = 1.0 if (amt >= 1000.0 and amt % 1000.0 == 0.0) else 0.0
        round_5k = 1.0 if (amt >= 5000.0 and amt % 5000.0 == 0.0) else 0.0

        dom_pin = comp_dom_pin[cid]
        pin_mismatch = 1.0 if (dom_pin and a.pin_code and a.pin_code != dom_pin) else 0.0

        row: dict[str, float] = {
            "pin_vel_15m": pin_cnts["15m"][i],
            "pin_vel_1h": pin_cnts["1h"][i],
            "pin_vel_6h": pin_cnts["6h"][i],
            "pin_vel_24h": pin_cnts["24h"][i],
            "ifsc_vel_15m": ifsc_cnts["15m"][i],
            "ifsc_vel_1h": ifsc_cnts["1h"][i],
            "ifsc_vel_6h": ifsc_cnts["6h"][i],
            "ifsc_vel_24h": ifsc_cnts["24h"][i],
            "comp_vel_15m": comp_cnts["15m"][i],
            "comp_vel_1h": comp_cnts["1h"][i],
            "comp_vel_6h": comp_cnts["6h"][i],
            "comp_vel_24h": comp_cnts["24h"][i],
            "pin_gap_burst": _gap_burst_score(pin_gap[i]),
            "ifsc_gap_burst": _gap_burst_score(ifsc_gap[i]),
            "comp_gap_burst": _gap_burst_score(comp_gap[i]),
            "odd_hour_utc": odd_hour,
            "amount_log": amount_log,
            "amount_is_round_1k": round_1k,
            "amount_is_round_5k": round_5k,
            "pin_mismatch_in_comp": pin_mismatch,
        }
        row.update(cs)

        for k, v in row.items():
            if not math.isfinite(v):
                row[k] = 0.0
        features.append(row)

    return features
