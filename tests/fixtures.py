"""Tiny synthetic fixture harness for isolated testing of src/ modules.

Lets clustering, graph_features, and scorer modules verify determinism,
latency, edge-case handling, and tie-freeness before teammate integration.
Never train shipped models on these fixtures.
"""
from dataclasses import dataclass, field
import time
from typing import Any, Callable


@dataclass
class MockApp:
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


@dataclass
class MockEdge:
    u: int
    v: int
    hard_types: set[str] = field(default_factory=set)
    soft_types: set[str] = field(default_factory=set)
    weight: float = 0.0
    reasons: list[str] = field(default_factory=list)


# Anchor timestamp in minutes (2026-10-01T00:00:00 UTC)
_BASE_MIN = 29_847_360.0
_BASE_DOB = 727_000  # ~1991


def _add_edge(
    edges: dict[tuple[int, int], MockEdge],
    u: int,
    v: int,
    *,
    hard: tuple[str, ...] = (),
    soft: tuple[str, ...] = (),
    weight: float = 1.0,
    reason: str = "",
) -> None:
    if u == v:
        return
    a, b = (u, v) if u < v else (v, u)
    e = edges.get((a, b))
    if e is None:
        e = MockEdge(u=a, v=b)
        edges[(a, b)] = e
    e.hard_types.update(hard)
    e.soft_types.update(soft)
    e.weight += weight
    if reason and reason not in e.reasons:
        e.reasons.append(reason)


def _make_app(idx: int, app_id: str, **overrides: Any) -> MockApp:
    defaults: dict[str, Any] = {
        "ts_min": _BASE_MIN + idx * 60.0,
        "dob_days": _BASE_DOB + idx * 300,
        "name_clean": f"user {idx}",
        "pin_code": f"{110001 + (idx % 90):06d}",
        "device_id": f"d_u{idx:03d}",
        "sim_hash": f"s_u{idx:03d}",
        "payout_account_hash": f"p_u{idx:03d}",
        "ifsc": f"SBIN0{100000 + idx:06d}",
        "amount": 10000.0,
        "channel": "android",
    }
    defaults.update(overrides)
    return MockApp(idx=idx, application_id=app_id, **defaults)


def build_combined_fixture() -> tuple[list[MockApp], dict[tuple[int, int], MockEdge], dict[str, dict[str, str]]]:
    """Build 8 micro-scenarios (52 apps) covering normal, adversarial, and null cases."""
    apps: list[MockApp] = []
    edges: dict[tuple[int, int], MockEdge] = {}
    meta: dict[str, dict[str, str]] = {}

    def push(app_id: str, scenario: str, true_ring: str = "", **kw: Any) -> int:
        idx = len(apps)
        apps.append(_make_app(idx, app_id, **kw))
        meta[app_id] = {"scenario": scenario, "true_ring": true_ring}
        return idx

    # 1. Benign singleton (1 app)
    push("S1_01", "benign_singleton", amount=8000.0)

    # 2. Benign household pair sharing 1 device 20 days apart (must NOT form a ring)
    p1 = push("S2_01", "benign_household_pair", device_id="d_home", pin_code="781001", ts_min=_BASE_MIN)
    p2 = push(
        "S2_02",
        "benign_household_pair",
        device_id="d_home",
        pin_code="781001",
        ts_min=_BASE_MIN + 20 * 1440,
    )
    _add_edge(edges, p1, p2, hard=("device",), weight=1.0, reason="shared_device")

    # 3. Dense hard-linked ring (5 apps sharing device + payout inside 30 min)
    dense_ids = [
        push(
            f"S3_0{k}",
            "dense_hard_ring",
            true_ring="R_DENSE",
            device_id="d_farm3",
            payout_account_hash="p_mule3",
            pin_code="560001",
            ts_min=_BASE_MIN + 1000 + k * 6,
            amount=15000.0,
        )
        for k in range(1, 6)
    ]
    for i in range(len(dense_ids)):
        for j in range(i + 1, len(dense_ids)):
            _add_edge(
                edges,
                dense_ids[i],
                dense_ids[j],
                hard=("device", "payout"),
                weight=1.8,
                reason="shared_device+payout",
            )

    # 4. Two dense 4-node rings joined by 1 weak soft bridge (Node 11 should split them)
    twin_a = [
        push(
            f"S4A_0{k}",
            "weak_bridge_twins",
            true_ring="R_TWIN_A",
            device_id="d_twinA",
            pin_code="400001",
            ifsc="HDFC0001001",
            ts_min=_BASE_MIN + 3000 + k * 5,
            amount=20000.0,
        )
        for k in range(1, 5)
    ]
    twin_b = [
        push(
            f"S4B_0{k}",
            "weak_bridge_twins",
            true_ring="R_TWIN_B",
            payout_account_hash="p_twinB",
            pin_code="400001",
            ifsc="HDFC0001001",
            ts_min=_BASE_MIN + 3090 + k * 5,
            amount=20000.0,
        )
        for k in range(1, 5)
    ]
    for i in range(len(twin_a)):
        for j in range(i + 1, len(twin_a)):
            _add_edge(edges, twin_a[i], twin_a[j], hard=("device",), weight=1.0, reason="shared_device")
    for i in range(len(twin_b)):
        for j in range(i + 1, len(twin_b)):
            _add_edge(edges, twin_b[i], twin_b[j], hard=("payout",), weight=1.1, reason="shared_payout")
    # Weak single soft bridge linking the two separate clusters
    _add_edge(edges, twin_a[-1], twin_b[0], soft=("burst_branch_amt",), weight=0.45, reason="weak_branch_burst")

    # 5. Real 2-device ring joined by 1 strong hard payout bridge (must STAY 1 ring)
    sub_a = [
        push(
            f"S5A_0{k}",
            "hard_bridged_ring",
            true_ring="R_BRIDGED",
            device_id="d_brA",
            pin_code="302001",
            ts_min=_BASE_MIN + 6000 + k * 8,
            amount=10000.0,
        )
        for k in range(1, 5)
    ]
    sub_b = [
        push(
            f"S5B_0{k}",
            "hard_bridged_ring",
            true_ring="R_BRIDGED",
            device_id="d_brB",
            pin_code="302001",
            ts_min=_BASE_MIN + 6035 + k * 8,
            amount=10000.0,
        )
        for k in range(1, 5)
    ]
    for grp in (sub_a, sub_b):
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                _add_edge(edges, grp[i], grp[j], hard=("device",), weight=1.0, reason="shared_device")
    apps[sub_a[0]].payout_account_hash = "p_bridge5"
    apps[sub_b[0]].payout_account_hash = "p_bridge5"
    _add_edge(edges, sub_a[0], sub_b[0], hard=("payout",), weight=1.1, reason="shared_payout")

    # 6. Noisy mega-hub (1 center + 19 unrelated leaf applicants spread over 80 days)
    hub_ids = [
        push(
            f"S6_{k:02d}",
            "noisy_mega_hub",
            device_id="d_kiosk_hub",
            pin_code=f"{700001 + k:06d}",
            ifsc=f"ICIC0{200000 + k:06d}",
            ts_min=_BASE_MIN + k * 4 * 1440,
            amount=float(2000 + (k % 5) * 3000),
            channel="web",
        )
        for k in range(1, 21)
    ]
    for leaf in hub_ids[1:]:
        # Star-only low-weight links mimicking a dampened generic shared kiosk
        _add_edge(edges, hub_ids[0], leaf, hard=("device",), weight=0.45, reason="shared_device")

    # 7. Dense soft-only coordinated burst ring (5 apps, zero shared hard IDs)
    soft_ids = [
        push(
            f"S7_0{k}",
            "soft_only_burst_ring",
            true_ring="R_SOFT",
            pin_code="800001",
            ifsc="PUNB0007777",
            dob_days=_BASE_DOB + k * 2,
            name_clean="aarav sharma" if k == 1 else "arav shrma",
            ts_min=_BASE_MIN + 10000 + k * 4,
            amount=25000.0,
        )
        for k in range(1, 6)
    ]
    for i in range(len(soft_ids)):
        for j in range(i + 1, len(soft_ids)):
            _add_edge(
                edges,
                soft_ids[i],
                soft_ids[j],
                soft=("name_dob_pin", "burst_branch_amt"),
                weight=1.35,
                reason="name_dob_pin+burst",
            )

    # 8. Missing / null-field rows (must never crash or link together)
    push(
        "S8_01",
        "missing_field_rows",
        ts_min=None,
        dob_days=None,
        pin_code=None,
        device_id=None,
        sim_hash=None,
        payout_account_hash=None,
        ifsc=None,
        amount=None,
        channel="other",
    )
    push("S8_02", "missing_field_rows", device_id=None, sim_hash=None, amount=None)
    push("S8_03", "missing_field_rows", ts_min=None, payout_account_hash=None, ifsc=None)

    return apps, edges, meta


def build_mock_temporal_features(apps: list[MockApp]) -> list[dict[str, float]]:
    """Minimal Member-2-contract stub so scorer.py can be tested before integration."""
    out = []
    for app in apps:
        out.append(
            {
                "vel_15m": 0.0,
                "vel_1h": 0.0,
                "vel_6h": 0.0,
                "vel_24h": 0.0,
                "burst_rank": 0.5,
                "pin_ifsc_mismatch": 0.0,
                "amount_dispersion": 0.0,
            }
        )
    return out


def assert_deterministic(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    first = fn(*args, **kwargs)
    second = fn(*args, **kwargs)
    assert first == second, f"{fn.__name__} returned different results across two identical calls"
    return first


def assert_tie_free(scores: list[float], min_unique_ratio: float = 0.95) -> None:
    assert all(0.0 <= s <= 1.0 for s in scores), "fraud_score values must lie in [0.0, 1.0]"
    if not scores:
        return
    ratio = len(set(scores)) / len(scores)
    assert ratio >= min_unique_ratio, (
        f"Too many tied fraud_score values: {len(set(scores))}/{len(scores)} unique ({ratio:.2%})"
    )


def assert_latency_under(fn: Callable[..., Any], max_ms: float, *args: Any, **kwargs: Any) -> tuple[Any, float]:
    t0 = time.perf_counter()
    res = fn(*args, **kwargs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms <= max_ms, f"{fn.__name__} took {elapsed_ms:.1f} ms (limit {max_ms:.1f} ms)"
    return res, elapsed_ms
