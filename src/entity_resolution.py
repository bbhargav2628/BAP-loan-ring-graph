"""Soft & hard entity resolution for PS-02 (Nodes 8, 9, 10).

Implements:
  - Node 8: Text normalization, Indian phonetic encoding, and UTC timestamp parsing.
  - Node 9: Hard ID linking (device_id, sim_hash, payout_account_hash) with sentinel safety.
  - Node 10: Soft linking (name+dob+pin phonetic/fuzzy match, and PIN+IFSC+amount burst).

Pure Python standard library only; strictly deterministic and O(N) on realistic buckets.
"""
from collections import defaultdict
from dataclasses import dataclass, field
import datetime as dt
import math
import re
from typing import Any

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

_NAME_CLEAN_RE = re.compile(r"[^a-z\s]")
_UTC_EPOCH = dt.datetime(1970, 1, 1)

# Thresholds aligned with clustering.py (SOFT_MIN_WEIGHT=0.55, SOFT_STRONG_BRIDGE_WEIGHT=0.75)
MAX_DOB_GAP_DAYS = 45
MAX_NAME_EDIT_DIST = 2
MIN_NAME_SIMILARITY = 0.75
BURST_WINDOW_MIN = 120.0
TIGHT_BURST_MIN = 30.0
MAX_BUCKET_FANOUT = 25
MAX_BURST_NEIGHBORS = 12
MAX_DOB_WINDOW_CHECKS = 200
CROSS_PIN_MIN_IDF = 2.5
CROSS_PIN_WEIGHT = 0.65


@dataclass
class EdgeData:
    u: int
    v: int
    hard_types: set[str] = field(default_factory=set)
    soft_types: set[str] = field(default_factory=set)
    weight: float = 0.0
    reasons: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Node 8: Text, Indian Phonetics & UTC Normalization
# ---------------------------------------------------------------------------

def normalize_text(value: str | None) -> str:
    """Lowercase, strip non-ASCII-alpha characters, and collapse whitespace."""
    if not value:
        return ""
    cleaned = _NAME_CLEAN_RE.sub(" ", value.lower())
    return " ".join(cleaned.split())


def clean_identifier(value: str | None) -> str | None:
    """Return stripped identifier or None if empty/sentinel."""
    if value is None:
        return None
    text = value.strip()
    if text.lower() in SENTINEL_VALUES:
        return None
    return text


def parse_utc_minutes(value: Any) -> float | None:
    """Normalize an ISO timestamp, datetime, or float minute value to UTC epoch minutes."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        fv = float(value)
        return fv if math.isfinite(fv) else None
    if isinstance(value, dt.datetime):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        if text.lower() in SENTINEL_VALUES:
            return None
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = dt.datetime.fromisoformat(text)
        except ValueError:
            return None
    else:
        return None

    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(dt.timezone.utc).replace(tzinfo=None)
    return (parsed - _UTC_EPOCH).total_seconds() / 60.0


def parse_dob_days(value: Any) -> int | None:
    """Normalize a DOB date/ISO string/ordinal to integer ordinal days."""
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, dt.datetime):
        return value.date().toordinal()
    if isinstance(value, dt.date):
        return value.toordinal()
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in SENTINEL_VALUES:
            return None
        if "T" in text or " " in text:
            text = re.split(r"[T ]", text, maxsplit=1)[0]
        try:
            return dt.date.fromisoformat(text).toordinal()
        except ValueError:
            return None
    return None


def indian_phonetic_token(token: str) -> str:
    """Fold common Indian English transliteration & OCR variants into a canonical key."""
    if not token:
        return ""
    s = token.lower()
    # Fold single-char equivalents that precede 'h' (e.g. qh -> kh -> k) before digraphs
    s = s.replace("q", "k")
    # Multi-char digraphs first
    replacements = (
        ("sh", "s"),
        ("ch", "c"),
        ("ph", "f"),
        ("gh", "g"),
        ("kh", "k"),
        ("th", "t"),
        ("dh", "d"),
        ("bh", "b"),
        ("jh", "j"),
        ("aa", "a"),
        ("ee", "i"),
        ("oo", "u"),
        ("v", "b"),
        ("w", "b"),
        ("q", "k"),
        ("z", "j"),
        ("y", "i"),
    )
    for src, dst in replacements:
        s = s.replace(src, dst)

    # Collapse consecutive duplicate characters
    deduped: list[str] = []
    for ch in s:
        if not deduped or deduped[-1] != ch:
            deduped.append(ch)
    if len(deduped) <= 2:
        return "".join(deduped)

    # Keep leading character, drop internal weak vowels for consonant skeleton
    head = deduped[0]
    tail = [ch for ch in deduped[1:] if ch not in {"a", "e", "i", "o", "u"}]
    return head + "".join(tail)


def phonetic_name_key(name_clean: str) -> str:
    """Compute a sorted phonetic signature for a normalized full name."""
    tokens = [indian_phonetic_token(t) for t in name_clean.split() if t]
    tokens = [t for t in tokens if t]
    if not tokens:
        return ""
    return " ".join(sorted(tokens))


def damerau_levenshtein(a: str, b: str, max_dist: int = MAX_NAME_EDIT_DIST) -> int:
    """Bounded Damerau-Levenshtein distance (returns max_dist + 1 if exceeded)."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if la == 0:
        return lb
    if lb == 0:
        return la

    prev2: list[int] = []
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        row_min = curr[0]
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cb = b[j - 1]
            cost = 0 if ca == cb else 1
            val = min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + cost,
            )
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                val = min(val, prev2[j - 2] + 1)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev2 = prev
        prev = curr
    return prev[lb]


def _names_match_soft(name_a: str, phon_a: str, name_b: str, phon_b: str) -> tuple[bool, float]:
    """Return (matched, similarity_score) for two normalized names."""
    if not name_a or not name_b:
        return False, 0.0
    if name_a == name_b:
        return True, 1.0
    if phon_a and phon_a == phon_b:
        return True, 0.92

    # Token-level comparison handles swapped or mutated first/last names
    ta = name_a.split()
    tb = name_b.split()
    if len(ta) != len(tb):
        dist = damerau_levenshtein(name_a, name_b, MAX_NAME_EDIT_DIST)
        if dist <= MAX_NAME_EDIT_DIST:
            sim = 1.0 - (dist / max(len(name_a), len(name_b), 1))
            return sim >= MIN_NAME_SIMILARITY, sim
        return False, 0.0

    # Pairwise edit distance across aligned tokens
    total_dist = 0
    total_len = 0
    for wa, wb in zip(ta, tb):
        if wa == wb:
            total_len += len(wa)
            continue
        pa, pb = indian_phonetic_token(wa), indian_phonetic_token(wb)
        if pa and pa == pb:
            total_dist += 1
            total_len += max(len(wa), len(wb))
            continue
        d = damerau_levenshtein(wa, wb, MAX_NAME_EDIT_DIST)
        if d > MAX_NAME_EDIT_DIST:
            return False, 0.0
        total_dist += d
        total_len += max(len(wa), len(wb))

    if total_dist > MAX_NAME_EDIT_DIST:
        return False, 0.0
    sim = 1.0 - (total_dist / max(total_len, 1))
    return sim >= MIN_NAME_SIMILARITY, sim


# ---------------------------------------------------------------------------
# Edge helpers
# ---------------------------------------------------------------------------

def _get_attr(app: Any, key: str, default: Any = None) -> Any:
    if isinstance(app, dict):
        return app.get(key, default)
    return getattr(app, key, default)


def _add_edge(
    edges: dict[tuple[int, int], EdgeData],
    u: int,
    v: int,
    *,
    hard_type: str | None = None,
    soft_type: str | None = None,
    weight: float = 0.0,
    reason: str = "",
) -> None:
    if u == v:
        return
    a, b = (u, v) if u < v else (v, u)
    edge = edges.get((a, b))
    if edge is None:
        edge = EdgeData(u=a, v=b)
        edges[(a, b)] = edge
    if hard_type:
        edge.hard_types.add(hard_type)
    if soft_type:
        edge.soft_types.add(soft_type)
    edge.weight = max(edge.weight, weight) if soft_type and not hard_type else (edge.weight + weight)
    if reason and reason not in edge.reasons:
        edge.reasons.append(reason)


# ---------------------------------------------------------------------------
# Node 9: Link Hard IDs (device_id, sim_hash, payout_account_hash)
# ---------------------------------------------------------------------------

HARD_LINK_WEIGHTS = {
    "device": ("device_id", 0.90),
    "sim": ("sim_hash", 0.85),
    "payout": ("payout_account_hash", 1.00),
}


def link_hard_ids(
    apps: list[Any],
    edges: dict[tuple[int, int], EdgeData] | None = None,
    max_bucket_size: int = 100,
) -> dict[tuple[int, int], EdgeData]:
    """Create deterministic hard identity edges for shared device, SIM, or payout."""
    if edges is None:
        edges = {}

    for tag, (attr, weight) in HARD_LINK_WEIGHTS.items():
        buckets: dict[str, list[int]] = defaultdict(list)
        for idx, app in enumerate(apps):
            val = clean_identifier(_get_attr(app, attr))
            if val is not None:
                buckets[val].append(idx)

        for val in sorted(buckets):
            # Canonicalize by application_id so star-anchor selection is shuffle-invariant
            members = sorted(
                buckets[val],
                key=lambda i: (str(_get_attr(apps[i], "application_id", "")), i),
            )
            if len(members) < 2:
                continue
            # Cap quadratic clique emission on mega-kiosks; clustering.py handles full buckets.
            if len(members) > max_bucket_size:
                anchor = members[0]
                for other in members[1:]:
                    _add_edge(
                        edges,
                        anchor,
                        other,
                        hard_type=tag,
                        weight=weight,
                        reason=f"shared_{tag}",
                    )
            else:
                for i in range(len(members)):
                    u = members[i]
                    for j in range(i + 1, len(members)):
                        _add_edge(
                            edges,
                            u,
                            members[j],
                            hard_type=tag,
                            weight=weight,
                            reason=f"shared_{tag}",
                        )
    return edges


# ---------------------------------------------------------------------------
# Node 10: Link Soft (name+dob+pin, and PIN+IFSC+amount burst)
# ---------------------------------------------------------------------------

def build_soft_edges(apps: list[Any]) -> dict[tuple[int, int], EdgeData]:
    """Build deterministic soft-only edges for AppRecord / MockApp / dict lists.

    Called directly by run.py when entity_resolution is available.
    """
    edges: dict[tuple[int, int], EdgeData] = {}
    n = len(apps)
    if n < 2:
        return edges

    # Precompute normalized attributes once in O(N)
    app_ids: list[str] = []
    names: list[str] = []
    phons: list[str] = []
    dobs: list[int | None] = []
    pins: list[str | None] = []
    ifscs: list[str | None] = []
    amounts: list[float | None] = []
    ts_mins: list[float | None] = []

    pin_buckets: dict[str, list[int]] = defaultdict(list)
    dob_buckets: dict[int, list[int]] = defaultdict(list)
    name_dob_counts: dict[tuple[str, int], int] = defaultdict(int)
    burst_buckets: dict[tuple[str, str, int], list[int]] = defaultdict(list)

    for idx, app in enumerate(apps):
        app_ids.append(str(_get_attr(app, "application_id", "")))
        raw_name = _get_attr(app, "name_clean", None)
        if raw_name is None:
            raw_name = _get_attr(app, "name", "")
        nc = normalize_text(raw_name)
        names.append(nc)
        phons.append(phonetic_name_key(nc))

        dob_val = _get_attr(app, "dob_days", None)
        if dob_val is None:
            dob_val = _get_attr(app, "dob", None)
        dob_days = parse_dob_days(dob_val)
        dobs.append(dob_days)

        pin = clean_identifier(_get_attr(app, "pin_code", None))
        pins.append(pin)

        ifsc_raw = clean_identifier(_get_attr(app, "ifsc", None))
        ifsc = ifsc_raw.upper() if ifsc_raw else None
        ifscs.append(ifsc)

        amt_raw = _get_attr(app, "amount", None)
        if isinstance(amt_raw, (int, float)) and not isinstance(amt_raw, bool):
            amt_f = float(amt_raw)
            amt = amt_f if (math.isfinite(amt_f) and amt_f > 0.0) else None
        else:
            amt = None
        amounts.append(amt)

        ts_raw = _get_attr(app, "ts_min", None)
        if ts_raw is None:
            ts_raw = _get_attr(app, "ts", None)
        ts_min = parse_utc_minutes(ts_raw)
        ts_mins.append(ts_min)

        if pin and nc and dob_days is not None:
            pin_buckets[pin].append(idx)

        if nc and dob_days is not None:
            dob_buckets[dob_days].append(idx)
            name_dob_counts[(nc, dob_days)] += 1

        if pin and ifsc and amt is not None and ts_min is not None:
            amt_band = int(round(amt / 1000.0))
            burst_buckets[(pin, ifsc, amt_band)].append(idx)

    # 1. Soft identity edges: name + dob + pin
    for pin in sorted(pin_buckets):
        members = pin_buckets[pin]
        if len(members) < 2:
            continue
        # Sort by dob_days so sliding window avoids O(k^2) on large PIN buckets
        members.sort(key=lambda i: (dobs[i] or 0, app_ids[i], i))
        for pos_i in range(len(members)):
            u = members[pos_i]
            dob_u = dobs[u]
            assert dob_u is not None
            matches_added = 0
            checks = 0
            for pos_j in range(pos_i + 1, len(members)):
                v = members[pos_j]
                dob_v = dobs[v]
                assert dob_v is not None
                dob_gap = dob_v - dob_u
                if dob_gap > MAX_DOB_GAP_DAYS:
                    break
                checks += 1
                if checks > MAX_DOB_WINDOW_CHECKS:
                    break
                matched, sim = _names_match_soft(names[u], phons[u], names[v], phons[v])
                if not matched:
                    continue

                # Weight calibrated to clear SOFT_MIN_WEIGHT (0.55) and reward tight matches
                dob_bonus = 0.12 if dob_gap <= 14 else (0.06 if dob_gap <= 30 else 0.0)
                amt_bonus = 0.06 if (amounts[u] is not None and amounts[u] == amounts[v]) else 0.0
                weight = min(0.95, 0.52 + 0.25 * sim + dob_bonus + amt_bonus)
                _add_edge(
                    edges,
                    u,
                    v,
                    soft_type="name_dob_pin",
                    weight=round(weight, 4),
                    reason="soft_name_dob_pin",
                )
                matches_added += 1
                if matches_added >= MAX_BUCKET_FANOUT:
                    break

    # 1b. Cross-PIN exact DOB + equal phonetic name (rare identities only: IDF >= 2.5)
    for dob_val in sorted(dob_buckets):
        members = dob_buckets[dob_val]
        if len(members) < 2:
            continue
        phon_groups: dict[str, list[int]] = defaultdict(list)
        for idx in members:
            pk = phons[idx]
            if pk:
                phon_groups[pk].append(idx)
        for pk in sorted(phon_groups):
            grp = phon_groups[pk]
            if len(grp) < 2:
                continue
            grp.sort(key=lambda i: (app_ids[i], i))
            if len(grp) > MAX_BUCKET_FANOUT:
                continue
            for pos_i in range(len(grp)):
                u = grp[pos_i]
                nd_cnt_u = name_dob_counts.get((names[u], dob_val), 1)
                idf_u = math.log((n + 1.0) / (nd_cnt_u + 1.0)) + 1.0
                if idf_u < CROSS_PIN_MIN_IDF:
                    continue
                for pos_j in range(pos_i + 1, len(grp)):
                    v = grp[pos_j]
                    if pins[u] and pins[v] and pins[u] == pins[v]:
                        continue
                    if (u, v) in edges or (v, u) in edges:
                        continue
                    nd_cnt_v = name_dob_counts.get((names[v], dob_val), 1)
                    idf_v = math.log((n + 1.0) / (nd_cnt_v + 1.0)) + 1.0
                    if min(idf_u, idf_v) < CROSS_PIN_MIN_IDF:
                        continue
                    _add_edge(
                        edges,
                        u,
                        v,
                        soft_type="name_dob_pin",
                        weight=CROSS_PIN_WEIGHT,
                        reason="soft_cross_pin_name_dob",
                    )

    # 2. Coordinated velocity burst edges: same PIN + IFSC + amount band within 120 min
    for bkey in sorted(burst_buckets):
        members = burst_buckets[bkey]
        if len(members) < 2:
            continue
        members.sort(key=lambda i: (ts_mins[i] or 0.0, app_ids[i], i))
        for pos_i in range(len(members)):
            u = members[pos_i]
            ts_u = ts_mins[u]
            assert ts_u is not None
            nbr_count = 0
            for pos_j in range(pos_i + 1, len(members)):
                v = members[pos_j]
                ts_v = ts_mins[v]
                assert ts_v is not None
                dt_min = ts_v - ts_u
                if dt_min > BURST_WINDOW_MIN:
                    break
                weight = 0.78 if dt_min <= TIGHT_BURST_MIN else 0.62
                _add_edge(
                    edges,
                    u,
                    v,
                    soft_type="burst",
                    weight=weight,
                    reason="soft_pin_ifsc_burst",
                )
                nbr_count += 1
                if nbr_count >= MAX_BURST_NEIGHBORS:
                    break

    return edges


def build_identity_graph(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[tuple[int, int], EdgeData]]:
    """Full ER entry point returning (nodes, hard + soft edges) from sanitized rows."""
    edges: dict[tuple[int, int], EdgeData] = {}
    link_hard_ids(rows, edges=edges)
    soft_edges = build_soft_edges(rows)
    for pair, se in soft_edges.items():
        existing = edges.get(pair)
        if existing is None:
            edges[pair] = se
        else:
            existing.soft_types.update(se.soft_types)
            existing.weight = max(existing.weight, se.weight)
            for r in se.reasons:
                if r not in existing.reasons:
                    existing.reasons.append(r)
    return rows, edges
