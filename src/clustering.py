"""Graph pruning and ring clustering for PS-02 (Node 11; Nodes 22-23 added next).

Runs strictly in O(V + E) over a bipartite (app <-> entity bucket) graph plus
sparse soft app-app edges, avoiding both K_n clique blowup and arbitrary
first-seen anchor bias. Raw bucket statistics are preserved alongside the
pruned graph so downstream scoring sees both raw_* and pruned_* signals.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
from typing import Any

# Default thresholds tuned for CPU-only precision/recall balance.
KIOSK_MIN_SIZE = 12
KIOSK_MIN_SPAN_DAYS = 14.0
KIOSK_MAX_24H_SHARE = 0.25
KIOSK_MIN_UNIQUE_PAYOUT_RATIO = 0.85
KIOSK_MIN_UNIQUE_IDENTITY_RATIO = 0.85
KIOSK_MAX_GEO_DOMINANCE = 0.35

SOFT_MIN_WEIGHT = 0.55
SOFT_STRONG_BRIDGE_WEIGHT = 0.75
SOFT_BRIDGE_MAX_GAP_DAYS = 7.0
SOFT_LEAF_MIN_WEIGHT = 0.70

HARD_FIELDS = (
    ("device", "device_id"),
    ("sim", "sim_hash"),
    ("payout", "payout_account_hash"),
)


@dataclass
class PrunedGraph:
    n_apps: int
    active_buckets: dict[tuple[str, str], list[int]] = field(default_factory=dict)
    raw_buckets: dict[tuple[str, str], list[int]] = field(default_factory=dict)
    kiosk_devices: set[str] = field(default_factory=set)
    kept_soft_edges: dict[tuple[int, int], Any] = field(default_factory=dict)
    dropped_soft_edges: dict[tuple[int, int], Any] = field(default_factory=dict)
    pruned_soft_bridges: list[tuple[int, int]] = field(default_factory=list)
    soft_adj: dict[int, list[int]] = field(default_factory=dict)
    node_stats: list[dict[str, float]] = field(default_factory=list)
    components: list[list[int]] = field(default_factory=list)


def _edge_key(u: int, v: int) -> tuple[int, int]:
    return (u, v) if u < v else (v, u)


def _max_24h_count(sorted_ts_mins: list[float]) -> int:
    """Sliding 24-hour (1440-min) peak count on sorted timestamps."""
    if not sorted_ts_mins:
        return 0
    best = 1
    left = 0
    for right in range(len(sorted_ts_mins)):
        while sorted_ts_mins[right] - sorted_ts_mins[left] > 1440.0:
            left += 1
        cur = right - left + 1
        if cur > best:
            best = cur
    return best


def _dominant_share(values: list[str | None]) -> float:
    valid = [v for v in values if v]
    if not valid:
        return 0.0
    most_common = Counter(valid).most_common(1)[0][1]
    return most_common / len(values)


def is_benign_kiosk_device_bucket(apps: list[Any], idxs: list[int]) -> bool:
    """Return True only when a large device_id bucket looks like a shared kiosk.

    Never applied to payout_account_hash (a mule payout reused weeks apart is
    still fraud). Requires long span, high time-entropy (no 24h spike), high
    payout/identity diversity, and low PIN/IFSC concentration.
    """
    k = len(idxs)
    if k < KIOSK_MIN_SIZE:
        return False

    ts_vals = sorted(apps[i].ts_min for i in idxs if apps[i].ts_min is not None)
    if len(ts_vals) < 2:
        return False
    span_days = (ts_vals[-1] - ts_vals[0]) / 1440.0
    if span_days <= KIOSK_MIN_SPAN_DAYS:
        return False

    peak_24h_share = _max_24h_count(ts_vals) / k
    if peak_24h_share >= KIOSK_MAX_24H_SHARE:
        return False

    payouts = [apps[i].payout_account_hash for i in idxs if apps[i].payout_account_hash]
    if not payouts or (len(set(payouts)) / k) < KIOSK_MIN_UNIQUE_PAYOUT_RATIO:
        return False

    identities = [
        (apps[i].name_clean, apps[i].dob_days)
        for i in idxs
        if apps[i].name_clean or apps[i].dob_days is not None
    ]
    if not identities or (len(set(identities)) / k) < KIOSK_MIN_UNIQUE_IDENTITY_RATIO:
        return False

    pin_dom = _dominant_share([apps[i].pin_code for i in idxs])
    ifsc_dom = _dominant_share([apps[i].ifsc for i in idxs])
    if pin_dom > KIOSK_MAX_GEO_DOMINANCE or ifsc_dom > KIOSK_MAX_GEO_DOMINANCE:
        return False

    return True


def _extract_soft_edges(edges: dict[tuple[int, int], Any]) -> dict[tuple[int, int], Any]:
    """Keep only soft-only edges from a mixed edge dict; hard links come from buckets."""
    soft_only: dict[tuple[int, int], Any] = {}
    for pair in sorted(edges):
        e = edges[pair]
        if getattr(e, "hard_types", None):
            continue
        if getattr(e, "soft_types", None):
            soft_only[_edge_key(e.u, e.v)] = e
    return soft_only


def _identity_idf_scores(apps: list[Any]) -> dict[tuple[str, int | None], float]:
    """IDF weight for (name_clean, dob_days) pairs so rare matches survive pruning."""
    n = max(1, len(apps))
    freq = Counter((a.name_clean, a.dob_days) for a in apps if a.name_clean and a.dob_days is not None)
    return {k: math.log((n + 1.0) / (c + 1.0)) + 1.0 for k, c in freq.items()}


def _is_rare_identity_match(a: Any, b: Any, idf_map: dict[tuple[str, int | None], float]) -> bool:
    if not a.name_clean or a.dob_days is None or not b.name_clean or b.dob_days is None:
        return False
    # High specificity: very close DOB and at least one side is rare in this dataset.
    if abs(a.dob_days - b.dob_days) > 45:
        return False
    if a.pin_code and b.pin_code and a.pin_code != b.pin_code:
        return False
    idf_a = idf_map.get((a.name_clean, a.dob_days), 0.0)
    idf_b = idf_map.get((b.name_clean, b.dob_days), 0.0)
    return min(idf_a, idf_b) >= 2.5


def _find_soft_bridges_bipartite(
    n_apps: int,
    active_buckets: dict[tuple[str, str], list[int]],
    soft_edges: dict[tuple[int, int], Any],
) -> set[tuple[int, int]]:
    """Iterative Tarjan bridge finder on the bipartite + soft graph in O(V + E)."""
    bucket_keys = sorted(active_buckets)
    total_nodes = n_apps + len(bucket_keys)
    adj: list[list[int]] = [[] for _ in range(total_nodes)]

    for b_idx, key in enumerate(bucket_keys):
        entity_node = n_apps + b_idx
        for app_idx in active_buckets[key]:
            adj[app_idx].append(entity_node)
            adj[entity_node].append(app_idx)

    for u, v in sorted(soft_edges):
        adj[u].append(v)
        adj[v].append(u)

    for nbrs in adj:
        nbrs.sort()

    disc = [-1] * total_nodes
    low = [0] * total_nodes
    parent = [-1] * total_nodes
    timer = 0
    bridges: set[tuple[int, int]] = set()

    # Iterative DFS avoids RecursionError on large 50k+ datasets.
    for start in range(total_nodes):
        if disc[start] != -1 or not adj[start]:
            continue
        disc[start] = low[start] = timer
        timer += 1
        stack: list[tuple[int, int]] = [(start, 0)]
        while stack:
            u, ni = stack[-1]
            if ni < len(adj[u]):
                stack[-1] = (u, ni + 1)
                v = adj[u][ni]
                if disc[v] == -1:
                    parent[v] = u
                    disc[v] = low[v] = timer
                    timer += 1
                    stack.append((v, 0))
                elif v != parent[u]:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                stack.pop()
                p = parent[u]
                if p != -1:
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] > disc[p] and u < n_apps and p < n_apps:
                        pair = _edge_key(p, u)
                        if pair in soft_edges:
                            bridges.add(pair)

    return bridges


def _connected_components(
    n_apps: int,
    active_buckets: dict[tuple[str, str], list[int]],
    soft_edges: dict[tuple[int, int], Any],
) -> list[list[int]]:
    parent = list(range(n_apps))
    comp_size = [1] * n_apps

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if comp_size[ra] < comp_size[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        comp_size[ra] += comp_size[rb]

    for key in sorted(active_buckets):
        members = active_buckets[key]
        first = members[0]
        for m in members[1:]:
            union(first, m)

    for u, v in sorted(soft_edges):
        union(u, v)

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n_apps):
        groups[find(i)].append(i)

    comps = [sorted(members) for members in groups.values()]
    comps.sort(key=lambda c: c[0])
    return comps


def prune_identity_graph(apps: list[Any], edges: dict[tuple[int, int], Any]) -> PrunedGraph:
    """Prune noisy kiosk device hubs and weak uncorroborated soft edges/bridges.

    Preserves raw bucket sizes and kiosk flags in node_stats so Stage 3
    features keep visibility into both raw and pruned topology.
    """
    n = len(apps)
    result = PrunedGraph(n_apps=n)
    if n == 0:
        return result

    # 1. Build exact bipartite entity buckets directly from normalized app fields.
    raw_buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
    for app in apps:
        for tag, attr in HARD_FIELDS:
            val = getattr(app, attr, None)
            if val:
                raw_buckets[(tag, val)].append(app.idx)

    for key in sorted(raw_buckets):
        idxs = sorted(raw_buckets[key])
        if len(idxs) < 2:
            continue
        result.raw_buckets[key] = idxs
        tag, val = key
        # Only device_id buckets can be flagged as benign kiosks (never payout accounts).
        if tag == "device" and is_benign_kiosk_device_bucket(apps, idxs):
            result.kiosk_devices.add(val)
        else:
            result.active_buckets[key] = idxs

    # 2. Filter soft-only edges using shared neighbors or rare name+dob specificity.
    soft_only = _extract_soft_edges(edges)
    raw_soft_nbrs: dict[int, set[int]] = defaultdict(set)
    for u, v in soft_only:
        raw_soft_nbrs[u].add(v)
        raw_soft_nbrs[v].add(u)

    idf_map = _identity_idf_scores(apps)
    candidate_soft: dict[tuple[int, int], Any] = {}
    for pair in sorted(soft_only):
        e = soft_only[pair]
        u, v = pair
        if e.weight < SOFT_MIN_WEIGHT:
            result.dropped_soft_edges[pair] = e
            continue
        shared = len(raw_soft_nbrs[u] & raw_soft_nbrs[v])
        rare_id = ("name_dob_pin" in e.soft_types) and _is_rare_identity_match(apps[u], apps[v], idf_map)
        # Strong standalone soft edge or corroborated by >=1 common neighbor or rare identity.
        if shared >= 1 or rare_id or e.weight >= SOFT_STRONG_BRIDGE_WEIGHT:
            candidate_soft[pair] = e
        else:
            result.dropped_soft_edges[pair] = e

    # 3. Cut weak soft bridges in O(V+E) over the bipartite + candidate-soft graph.
    bridges = _find_soft_bridges_bipartite(n, result.active_buckets, candidate_soft)
    for pair in sorted(candidate_soft):
        e = candidate_soft[pair]
        if pair in bridges and e.weight < SOFT_STRONG_BRIDGE_WEIGHT:
            u, v = pair
            a, b = apps[u], apps[v]
            same_pin = bool(a.pin_code and b.pin_code and a.pin_code == b.pin_code)
            same_ifsc = bool(a.ifsc and b.ifsc and a.ifsc == b.ifsc)
            gap_days = (
                abs(a.ts_min - b.ts_min) / 1440.0
                if (a.ts_min is not None and b.ts_min is not None)
                else float("inf")
            )
            if (not same_pin and not same_ifsc) or gap_days > SOFT_BRIDGE_MAX_GAP_DAYS:
                result.dropped_soft_edges[pair] = e
                result.pruned_soft_bridges.append(pair)
                continue
        result.kept_soft_edges[pair] = e

    # 4. Build clean adjacency + per-node raw vs. pruned stats.
    soft_adj: dict[int, list[int]] = {i: [] for i in range(n)}
    for u, v in sorted(result.kept_soft_edges):
        soft_adj[u].append(v)
        soft_adj[v].append(u)
    for u in soft_adj:
        soft_adj[u].sort()
    result.soft_adj = soft_adj

    raw_size_by_app: dict[tuple[str, int], int] = {
        (tag, i): len(idxs) for (tag, _), idxs in result.raw_buckets.items() for i in idxs
    }
    dropped_bridge_cnt: Counter[int] = Counter()
    for u, v in result.pruned_soft_bridges:
        dropped_bridge_cnt[u] += 1
        dropped_bridge_cnt[v] += 1

    for app in apps:
        i = app.idx
        result.node_stats.append(
            {
                "attached_to_kiosk_device": 1.0 if (app.device_id in result.kiosk_devices) else 0.0,
                "raw_device_bucket_size": float(raw_size_by_app.get(("device", i), 1)),
                "raw_sim_bucket_size": float(raw_size_by_app.get(("sim", i), 1)),
                "raw_payout_bucket_size": float(raw_size_by_app.get(("payout", i), 1)),
                "raw_soft_degree": float(len(raw_soft_nbrs.get(i, ()))),
                "pruned_soft_degree": float(len(soft_adj[i])),
                "dropped_soft_bridges": float(dropped_bridge_cnt[i]),
            }
        )

    result.components = _connected_components(n, result.active_buckets, result.kept_soft_edges)
    return result


def prune_weak_soft_leaves(
    pruned: PrunedGraph,
    min_leaf_weight: float = SOFT_LEAF_MIN_WEIGHT,
) -> list[list[int]]:
    """Strip degree-1 soft-only leaves below min_leaf_weight before ring emission.

    Prevents stray weak leaves from pushing a small 3-5 node ring below
    the Jaccard >= 0.5 evaluation threshold.
    """
    hard_members: set[int] = set()
    for idxs in pruned.active_buckets.values():
        hard_members.update(idxs)

    active_soft = dict(pruned.kept_soft_edges)
    changed = True
    while changed:
        changed = False
        deg: Counter[int] = Counter()
        inc: dict[int, tuple[int, int]] = {}
        for pair in sorted(active_soft):
            u, v = pair
            deg[u] += 1
            deg[v] += 1
            inc[u] = pair
            inc[v] = pair
        for node in sorted(deg):
            if node in hard_members or deg[node] != 1:
                continue
            pair = inc[node]
            if active_soft[pair].weight < min_leaf_weight:
                del active_soft[pair]
                changed = True

    return _connected_components(pruned.n_apps, pruned.active_buckets, active_soft)
