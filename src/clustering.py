"""Graph pruning and ring clustering for PS-02 (Node 11; Nodes 22-23 added next).

Runs strictly in O(V + E) over a bipartite (app <-> entity bucket) graph plus
sparse soft app-app edges, avoiding both K_n clique blowup and arbitrary
first-seen anchor bias. Raw bucket statistics are preserved alongside the
pruned graph so downstream scoring sees both raw_* and pruned_* signals.
"""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
import math
import statistics
from typing import Any

# Default thresholds tuned for CPU-only precision/recall balance.
KIOSK_MIN_SIZE = 12
KIOSK_MIN_SPAN_DAYS = 14.0
KIOSK_MAX_24H_SHARE = 0.25
KIOSK_MIN_UNIQUE_PAYOUT_RATIO = 0.85
KIOSK_MIN_UNIQUE_IDENTITY_RATIO = 0.85
KIOSK_MIN_PIN3_DOMINANCE = 0.60
KIOSK_MAX_DOB_CLUSTER_SHARE = 0.40
KIOSK_MIN_UNIQUE_PHONETIC_RATIO = 0.70

SOFT_MIN_WEIGHT = 0.55
SOFT_STRONG_BRIDGE_WEIGHT = 0.75
SOFT_BRIDGE_MAX_GAP_DAYS = 7.0
SOFT_LEAF_MIN_WEIGHT = 0.70

# Fallback Nodes 22-23 defaults when no trained model JSON supplies a "clustering" section.
RING_MIN_SIZE = 3
RING_THR_SOFT_NODE = 0.22
RING_THR_LEAF = 0.25
RING_THR_MED = 0.28
RING_THR_CORE = 0.32
RING_DELTA_SOFT = 0.08
RING_ATTACH_RATIO = 0.70
RING_MIN_HARD_RATIO = 0.50
RING_MIN_SOFT_DENSITY = 0.50
RING_MIN_AVG_SOFT_DEG = 2.0
RING_STRONG_SOFT_EDGE_W = 0.80
RING_HARD_NBR_EDGE_W = 0.75

DEFAULT_UNSUP_THRESHOLDS = {
    "min_ring_size": RING_MIN_SIZE,
    "thr_soft_node": RING_THR_SOFT_NODE,
    "thr_leaf_score": RING_THR_LEAF,
    "thr_leaf_weight": SOFT_LEAF_MIN_WEIGHT,
    "thr_med": RING_THR_MED,
    "thr_core": RING_THR_CORE,
    "delta_soft": RING_DELTA_SOFT,
    "attach_ratio": RING_ATTACH_RATIO,
    "hard_ratio_min": RING_MIN_HARD_RATIO,
    "soft_density_min": RING_MIN_SOFT_DENSITY,
    "avg_soft_deg_min": RING_MIN_AVG_SOFT_DEG,
    "strong_soft_edge_weight": RING_STRONG_SOFT_EDGE_W,
    "hard_neighbor_edge_weight": RING_HARD_NBR_EDGE_W,
}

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


def _edge_weight(edge: Any, default: float = math.nan) -> float:
    raw = getattr(edge, "weight", default)
    if isinstance(raw, bool):
        return default
    try:
        w = float(raw)
    except (TypeError, ValueError):
        return default
    return w if math.isfinite(w) else default


def _max_window_count(sorted_vals: list[float], window: float) -> int:
    """Sliding-window peak count on sorted finite values."""
    if not sorted_vals:
        return 0
    best = 1
    left = 0
    for right in range(len(sorted_vals)):
        while sorted_vals[right] - sorted_vals[left] > window:
            left += 1
        cur = right - left + 1
        if cur > best:
            best = cur
    return best


def _max_24h_count(sorted_ts_mins: list[float]) -> int:
    """Sliding 24-hour (1440-min) peak count on sorted timestamps."""
    return _max_window_count(sorted_ts_mins, 1440.0)


def _simple_phonetic_key(name_clean: str) -> str:
    """Lightweight phonetic signature preserving numeric tokens (no circular ER import)."""
    if not name_clean:
        return ""
    tokens: list[str] = []
    for tok in name_clean.lower().split():
        if any(ch.isdigit() for ch in tok):
            tokens.append(tok)
            continue
        s = tok.replace("q", "k")
        for src, dst in (
            ("sh", "s"), ("ch", "c"), ("ph", "f"), ("gh", "g"), ("kh", "k"),
            ("th", "t"), ("dh", "d"), ("bh", "b"), ("jh", "j"),
            ("aa", "a"), ("ee", "i"), ("oo", "u"),
            ("v", "b"), ("w", "b"), ("z", "j"), ("y", "i"),
        ):
            s = s.replace(src, dst)
        dedup: list[str] = []
        for ch in s:
            if not dedup or dedup[-1] != ch:
                dedup.append(ch)
        if len(dedup) <= 2:
            tokens.append("".join(dedup))
        else:
            tokens.append(dedup[0] + "".join(c for c in dedup[1:] if c not in "aeiou"))
    return " ".join(sorted(t for t in tokens if t))


def _dominant_share(values: list[str | None]) -> float:
    valid = [v for v in values if v]
    if not valid:
        return 0.0
    most_common = Counter(valid).most_common(1)[0][1]
    return most_common / len(values)


def is_benign_kiosk_device_bucket(apps: list[Any], idxs: list[int]) -> bool:
    """Return True only when a large device_id bucket looks like a local shared kiosk/cafe.

    Never applied to payout_account_hash (a mule payout reused weeks apart is
    still fraud). Requires long span, high time-entropy (no 24h spike), high
    payout/identity/phonetic diversity, dispersed DOBs (rejecting same-PIN
    synthetic-ID jitter rings), and local postal-district (PIN-3) concentration
    (rejecting remote pan-India scattered-PIN device farms).
    """
    k = len(idxs)
    if k < KIOSK_MIN_SIZE:
        return False

    ts_vals = sorted(
        float(apps[i].ts_min)
        for i in idxs
        if apps[i].ts_min is not None
        and not isinstance(apps[i].ts_min, bool)
        and math.isfinite(float(apps[i].ts_min))
    )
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

    # Local physical cafe/CSC kiosk must serve one postal sorting zone (PIN[:3]), not pan-India PINs.
    pin3_vals = [
        apps[i].pin_code[:3] if (apps[i].pin_code and len(apps[i].pin_code) >= 3) else None
        for i in idxs
    ]
    pin3_dom = _dominant_share(pin3_vals)
    if pin3_dom < KIOSK_MIN_PIN3_DOMINANCE:
        return False

    # Reject same-PIN slow-drip synthetic-ID rings (tight DOB cluster or phonetic name mutations).
    dob_vals = sorted(
        float(apps[i].dob_days)
        for i in idxs
        if apps[i].dob_days is not None and not isinstance(apps[i].dob_days, bool)
    )
    if len(dob_vals) >= 4:
        if (_max_window_count(dob_vals, 90.0) / len(dob_vals)) >= KIOSK_MAX_DOB_CLUSTER_SHARE:
            return False

    phon_names = [_simple_phonetic_key(apps[i].name_clean) for i in idxs if apps[i].name_clean]
    if len(phon_names) >= 4 and (len(set(phon_names)) / len(phon_names)) < KIOSK_MIN_UNIQUE_PHONETIC_RATIO:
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
    for i, app in enumerate(apps):
        for tag, attr in HARD_FIELDS:
            val = getattr(app, attr, None)
            if val:
                raw_buckets[(tag, val)].append(i)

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
        w = _edge_weight(e)
        if not math.isfinite(w) or w < SOFT_MIN_WEIGHT:
            result.dropped_soft_edges[pair] = e
            continue
        nu, nv = raw_soft_nbrs[u], raw_soft_nbrs[v]
        small, big = (nu, nv) if len(nu) <= len(nv) else (nv, nu)
        has_shared_nbr = any(x in big for x in small)
        rare_id = ("name_dob_pin" in e.soft_types) and _is_rare_identity_match(apps[u], apps[v], idf_map)
        # Strong standalone soft edge or corroborated by >=1 common neighbor or rare identity.
        if has_shared_nbr or rare_id or w >= SOFT_STRONG_BRIDGE_WEIGHT:
            candidate_soft[pair] = e
        else:
            result.dropped_soft_edges[pair] = e

    # 3. Cut weak soft bridges in O(V+E) over the bipartite + candidate-soft graph.
    bridges = _find_soft_bridges_bipartite(n, result.active_buckets, candidate_soft)
    for pair in sorted(candidate_soft):
        e = candidate_soft[pair]
        if pair in bridges and _edge_weight(e, 0.0) < SOFT_STRONG_BRIDGE_WEIGHT:
            u, v = pair
            a, b = apps[u], apps[v]
            same_pin = bool(a.pin_code and b.pin_code and a.pin_code == b.pin_code)
            same_ifsc = bool(a.ifsc and b.ifsc and a.ifsc == b.ifsc)
            gap_days = (
                abs(float(a.ts_min) - float(b.ts_min)) / 1440.0
                if (
                    a.ts_min is not None
                    and b.ts_min is not None
                    and math.isfinite(float(a.ts_min))
                    and math.isfinite(float(b.ts_min))
                )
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

    for i, app in enumerate(apps):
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
    scores: list[float] | None = None,
    thr_leaf: float = RING_THR_LEAF,
    active_soft_in: dict[tuple[int, int], Any] | None = None,
) -> tuple[list[list[int]], dict[tuple[int, int], Any]]:
    """Strip degree-1 soft-only leaves in O(V + E) using a deterministic deque.

    Never trims non-kiosk hard-linked nodes so 4-node single-anchor rings stay intact.
    """
    hard_members: set[int] = set()
    for idxs in pruned.active_buckets.values():
        hard_members.update(idxs)

    active_soft = dict(pruned.kept_soft_edges if active_soft_in is None else active_soft_in)
    adj_edges: dict[int, set[tuple[int, int]]] = defaultdict(set)
    for pair in sorted(active_soft):
        u, v = pair
        adj_edges[u].add(pair)
        adj_edges[v].add(pair)

    queue: deque[int] = deque(
        node for node in sorted(adj_edges) if node not in hard_members and len(adj_edges[node]) == 1
    )
    while queue:
        node = queue.popleft()
        if node in hard_members or len(adj_edges[node]) != 1:
            continue
        pair = next(iter(adj_edges[node]))
        if pair not in active_soft:
            continue
        weak_weight = _edge_weight(active_soft[pair], 0.0) < min_leaf_weight
        weak_score = scores is not None and scores[node] < thr_leaf
        if not (weak_weight or weak_score):
            continue
        del active_soft[pair]
        u, v = pair
        other = v if u == node else u
        adj_edges[node].discard(pair)
        adj_edges[other].discard(pair)
        if other not in hard_members and len(adj_edges[other]) == 1:
            queue.append(other)

    return _connected_components(pruned.n_apps, pruned.active_buckets, active_soft), active_soft


def _local_subcomponents(
    nodes: list[int],
    active_buckets: dict[tuple[str, str], list[int]],
    kept_soft_pairs: list[tuple[int, int]],
    bucket_index_by_node: dict[int, list[tuple[str, str]]],
) -> list[list[int]]:
    """Recompute connected components strictly within one trimmed component in O(V_c + E_c)."""
    allowed = set(nodes)
    parent = {u: u for u in nodes}
    comp_size = {u: 1 for u in nodes}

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

    seen_buckets: set[tuple[str, str]] = set()
    for u in nodes:
        for bkey in bucket_index_by_node.get(u, ()):
            if bkey in seen_buckets:
                continue
            seen_buckets.add(bkey)
            members = [m for m in active_buckets[bkey] if m in allowed]
            for m in members[1:]:
                union(members[0], m)

    for u, v in kept_soft_pairs:
        if u in allowed and v in allowed:
            union(u, v)

    groups: dict[int, list[int]] = defaultdict(list)
    for u in nodes:
        groups[find(u)].append(u)
    subs = [sorted(m) for m in groups.values()]
    subs.sort(key=lambda c: c[0])
    return subs


def extract_rings(
    apps: list[Any],
    pruned: PrunedGraph,
    scores: list[float],
    *,
    thresholds: dict[str, Any] | None = None,
    min_size: int | None = None,
    thr_soft_node: float | None = None,
    thr_leaf: float | None = None,
    min_leaf_weight: float | None = None,
    thr_med: float | None = None,
    thr_core: float | None = None,
    delta_soft: float | None = None,
    attach_ratio: float | None = None,
    min_hard_ratio: float | None = None,
    min_soft_density: float | None = None,
    min_avg_soft_deg: float | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Emit deterministic ring_id labels in O(V + E) (Nodes 22-23).

    Steps:
      0. Drop weak soft-only nodes unless strongly multi-linked (>=2 edges >= strong_soft_edge_weight).
      1. Queue-based iterative degree-1 soft-leaf trimming.
      2. Hard-core perimeter trimming (drops low-score soft nodes loosely attached to a hard core).
      3. Median + core_count score gate + hard/soft two-track structural gate.
      4. Shuffle-invariant ring_id assignment sorted by smallest member application_id.
    """
    n = len(apps)
    if n == 0:
        return [], []
    if len(scores) != n:
        raise ValueError(f"Expected {n} scores, got {len(scores)}")
    scores = [float(s) if (s is not None and math.isfinite(float(s))) else 0.0 for s in scores]

    cfg = dict(DEFAULT_UNSUP_THRESHOLDS)
    if thresholds:
        cfg.update(thresholds)
    min_size = int(cfg["min_ring_size"] if min_size is None else min_size)
    thr_soft_node = float(cfg["thr_soft_node"] if thr_soft_node is None else thr_soft_node)
    thr_leaf = float(cfg["thr_leaf_score"] if thr_leaf is None else thr_leaf)
    min_leaf_weight = float(cfg["thr_leaf_weight"] if min_leaf_weight is None else min_leaf_weight)
    thr_med = float(cfg["thr_med"] if thr_med is None else thr_med)
    thr_core = float(cfg["thr_core"] if thr_core is None else thr_core)
    delta_soft = float(cfg["delta_soft"] if delta_soft is None else delta_soft)
    attach_ratio = float(cfg["attach_ratio"] if attach_ratio is None else attach_ratio)
    min_hard_ratio = float(cfg["hard_ratio_min"] if min_hard_ratio is None else min_hard_ratio)
    min_soft_density = float(cfg["soft_density_min"] if min_soft_density is None else min_soft_density)
    min_avg_soft_deg = float(cfg["avg_soft_deg_min"] if min_avg_soft_deg is None else min_avg_soft_deg)
    strong_soft_w = float(cfg["strong_soft_edge_weight"])
    hard_nbr_w = float(cfg["hard_neighbor_edge_weight"])

    hard_members: set[int] = set()
    buckets_of_node: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for bkey in sorted(pruned.active_buckets):
        idxs = pruned.active_buckets[bkey]
        hard_members.update(idxs)
        for i in idxs:
            buckets_of_node[i].append(bkey)

    # Step 0: Drop weak soft-only nodes unless anchored by >= 2 strong soft edges.
    strong_soft_deg: Counter[int] = Counter()
    for (u, v), e in pruned.kept_soft_edges.items():
        if _edge_weight(e, 0.0) >= strong_soft_w:
            strong_soft_deg[u] += 1
            strong_soft_deg[v] += 1

    dropped_soft_nodes = {
        i
        for i in range(n)
        if i not in hard_members and scores[i] < thr_soft_node and strong_soft_deg[i] < 2
    }
    step0_soft = {
        pair: e
        for pair, e in pruned.kept_soft_edges.items()
        if pair[0] not in dropped_soft_nodes and pair[1] not in dropped_soft_nodes
    }

    # Step 1: O(V + E) queue-based degree-1 soft-leaf trimming.
    clean_comps, active_soft = prune_weak_soft_leaves(
        pruned,
        min_leaf_weight=min_leaf_weight,
        scores=scores,
        thr_leaf=thr_leaf,
        active_soft_in=step0_soft,
    )

    comp_of = [0] * n
    for cid, comp in enumerate(clean_comps):
        for idx in comp:
            comp_of[idx] = cid

    comp_soft_pairs: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for pair in sorted(active_soft):
        u, v = pair
        if comp_of[u] == comp_of[v]:
            comp_soft_pairs[comp_of[u]].append(pair)

    # Step 2.5: Hard-core perimeter trimming (re-splits component locally if any node dropped).
    final_candidates: list[tuple[list[int], list[tuple[int, int]]]] = []
    for cid, comp in enumerate(clean_comps):
        if len(comp) < min_size:
            continue
        pairs = comp_soft_pairs.get(cid, [])
        hard_nodes = [i for i in comp if i in hard_members]
        if len(hard_nodes) >= 2:
            hard_med = float(statistics.median(scores[i] for i in hard_nodes))
            attach_floor = max(thr_med, attach_ratio * hard_med)
            strong_hard_nbrs: Counter[int] = Counter()
            comp_soft_deg: Counter[int] = Counter()
            for u, v in pairs:
                comp_soft_deg[u] += 1
                comp_soft_deg[v] += 1
                w = _edge_weight(active_soft[(u, v)], 0.0)
                if w >= hard_nbr_w:
                    if u in hard_members and v not in hard_members:
                        strong_hard_nbrs[v] += 1
                    elif v in hard_members and u not in hard_members:
                        strong_hard_nbrs[u] += 1
            dropped_perim = {
                u
                for u in comp
                if u not in hard_members
                and scores[u] < attach_floor
                and strong_hard_nbrs[u] < 2
                and not (scores[u] >= thr_med and comp_soft_deg[u] >= 3)
            }
            if dropped_perim:
                kept_nodes = [u for u in comp if u not in dropped_perim]
                kept_pairs = [
                    (u, v) for (u, v) in pairs if u not in dropped_perim and v not in dropped_perim
                ]
                for sub in _local_subcomponents(kept_nodes, pruned.active_buckets, kept_pairs, buckets_of_node):
                    sub_set = set(sub)
                    sub_pairs = [(u, v) for (u, v) in kept_pairs if u in sub_set and v in sub_set]
                    final_candidates.append((sub, sub_pairs))
                continue
        final_candidates.append((comp, pairs))

    # Step 3: Score gate + two-track structural sanity gate.
    accepted: list[tuple[str, list[int], dict[str, Any]]] = []
    for comp, pairs in final_candidates:
        k = len(comp)
        if k < min_size:
            continue

        comp_scores = [scores[i] for i in comp]
        med = float(statistics.median(comp_scores))
        mean_val = sum(comp_scores) / k
        core_count = sum(1 for s in comp_scores if s >= thr_core)
        if med < thr_med or core_count < 2:
            continue

        hard_ratio = sum(1 for i in comp if i in hard_members) / k
        e_soft = len(pairs)
        soft_density = (2.0 * e_soft) / (k * (k - 1))
        avg_soft_deg = (2.0 * e_soft) / k

        passes_hard = hard_ratio >= min_hard_ratio
        passes_soft = (
            (soft_density >= min_soft_density or avg_soft_deg >= min_avg_soft_deg)
            and med >= (thr_med + delta_soft)
        )
        if not passes_hard and not passes_soft:
            continue

        track = "hard" if passes_hard else "soft"
        member_ids = sorted(apps[i].application_id for i in comp)
        accepted.append(
            (
                member_ids[0],
                comp,
                {
                    "size": k,
                    "median_score": med,
                    "mean_score": mean_val,
                    "core_count": core_count,
                    "track": track,
                    "hard_ratio": hard_ratio,
                    "soft_density": soft_density,
                    "avg_soft_deg": avg_soft_deg,
                    "member_ids": member_ids,
                },
            )
        )

    # Step 4: Sort by smallest application_id in each ring so IDs stay shuffle-invariant.
    accepted.sort(key=lambda item: item[0])
    ring_ids = [""] * n
    summaries: list[dict[str, Any]] = []
    for r_num, (_, comp, info) in enumerate(accepted, start=1):
        rid = f"R{r_num:03d}"
        for idx in comp:
            ring_ids[idx] = rid
        entry = {"ring_id": rid}
        entry.update(info)
        summaries.append(entry)

    return ring_ids, summaries
