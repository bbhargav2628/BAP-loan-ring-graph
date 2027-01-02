"""Pruned-graph topology, bipartite fan-out/fan-in, and rarity features (Nodes 13-15).

Computes strictly O(V + E) deterministic features from PrunedGraph over the
supplied batch without materializing K_n projected cliques. Note that batch
mode aggregates all rows in the input CSV (including later timestamps); use
src/replay_eval.py for strict prefix-causal (ts <= ts_i) evaluation.
"""
from collections import Counter
import math
from typing import Any

from clustering import PrunedGraph, _max_24h_count

SOFT_CC_DEG_CAP = 64


def _idf_table(values: list[Any], n: int) -> dict[Any, float]:
    freq = Counter(v for v in values if v is not None and v != "")
    return {k: math.log((n + 1.0) / (c + 1.0)) + 1.0 for k, c in freq.items()}


def _soft_clustering_coeff(node: int, soft_adj: dict[int, list[int]], nbr_sets: dict[int, set[int]]) -> float:
    nbrs = soft_adj.get(node, ())
    deg = len(nbrs)
    if deg < 2 or deg > SOFT_CC_DEG_CAP:
        return 0.0
    triangles_x2 = 0
    for i in range(deg):
        ni_set = nbr_sets[nbrs[i]]
        for j in range(i + 1, deg):
            if nbrs[j] in ni_set:
                triangles_x2 += 1
    return triangles_x2 / (deg * (deg - 1) / 2.0)


def _max_share(values: list[Any], total: int) -> float:
    valid = [v for v in values if v is not None and v != ""]
    if not valid or total <= 0:
        return 0.0
    return Counter(valid).most_common(1)[0][1] / total


def extract_graph_features(apps: list[Any], pruned: PrunedGraph) -> list[dict[str, float]]:
    """Return one deterministic numeric feature dict per app (aligned with apps)."""
    n = len(apps)
    if n == 0:
        return []

    # --- Node 13: Component lookup, hard-bucket stats, and soft edge stats ---
    comp_id_of = [0] * n
    for cid, members in enumerate(pruned.components):
        for idx in members:
            comp_id_of[idx] = cid

    active_size_of: dict[tuple[str, int], int] = {}
    for (tag, _), idxs in pruned.active_buckets.items():
        sz = len(idxs)
        for i in idxs:
            active_size_of[(tag, i)] = sz

    soft_w_sum = [0.0] * n
    soft_w_max = [0.0] * n
    soft_w_cnt = [0] * n
    comp_soft_edges: Counter[int] = Counter()
    comp_identity_soft: Counter[int] = Counter()
    for (u, v) in sorted(pruned.kept_soft_edges):
        raw_w = pruned.kept_soft_edges[(u, v)].weight
        if isinstance(raw_w, bool):
            raw_w = 0.0
        try:
            w = float(raw_w)
        except (TypeError, ValueError):
            w = 0.0
        if not math.isfinite(w) or w < 0.0:
            w = 0.0
        soft_w_sum[u] += w
        soft_w_sum[v] += w
        soft_w_cnt[u] += 1
        soft_w_cnt[v] += 1
        if w > soft_w_max[u]:
            soft_w_max[u] = w
        if w > soft_w_max[v]:
            soft_w_max[v] = w
        stypes = getattr(pruned.kept_soft_edges[(u, v)], "soft_types", None) or ()
        if comp_id_of[u] == comp_id_of[v]:
            comp_soft_edges[comp_id_of[u]] += 1
            if "name_dob_pin" in stypes:
                comp_identity_soft[comp_id_of[u]] += 1

    # Excess (k - 1) links per active bucket summed per component for density proxy.
    comp_excess_entities: Counter[int] = Counter()
    for _, idxs in pruned.active_buckets.items():
        if idxs:
            comp_excess_entities[comp_id_of[idxs[0]]] += len(idxs) - 1

    # --- Node 14: Bipartite fan-out / fan-in strictly on non-kiosk active buckets ---
    dev_fan: dict[str, tuple[int, int, int, int, int, int, float, float]] = {}
    sim_fan: dict[str, tuple[int, int]] = {}
    pay_fan: dict[str, tuple[int, int, int, int]] = {}
    for (tag, val), idxs in pruned.active_buckets.items():
        if tag == "device":
            u_sims = len({apps[i].sim_hash for i in idxs if apps[i].sim_hash})
            u_pays = len({apps[i].payout_account_hash for i in idxs if apps[i].payout_account_hash})
            u_names = len({apps[i].name_clean for i in idxs if apps[i].name_clean})
            u_pins = len({apps[i].pin_code for i in idxs if apps[i].pin_code})
            u_pin3 = len(
                {apps[i].pin_code[:3] for i in idxs if apps[i].pin_code and len(apps[i].pin_code) >= 3}
            )
            ts_vals = sorted(
                float(apps[i].ts_min)
                for i in idxs
                if apps[i].ts_min is not None
                and not isinstance(apps[i].ts_min, bool)
                and math.isfinite(float(apps[i].ts_min))
            )
            d_span_days = ((ts_vals[-1] - ts_vals[0]) / 1440.0) if len(ts_vals) >= 2 else 0.0
            d_peak24 = _max_24h_count(ts_vals) if ts_vals else 1
            d_peak24_ratio = d_peak24 / len(idxs)
            dev_fan[val] = (u_sims, u_pays, u_names, u_pins, u_pin3, d_peak24, d_peak24_ratio, d_span_days)
        elif tag == "sim":
            u_devs = len({apps[i].device_id for i in idxs if apps[i].device_id})
            u_pays = len({apps[i].payout_account_hash for i in idxs if apps[i].payout_account_hash})
            sim_fan[val] = (u_devs, u_pays)
        elif tag == "payout":
            u_devs = len({apps[i].device_id for i in idxs if apps[i].device_id})
            u_sims = len({apps[i].sim_hash for i in idxs if apps[i].sim_hash})
            u_pins = len({apps[i].pin_code for i in idxs if apps[i].pin_code})
            u_names = len({apps[i].name_clean for i in idxs if apps[i].name_clean})
            pay_fan[val] = (u_devs, u_sims, u_pins, u_names)

    # Exact multi-anchor pair overlap counts (ignoring kiosk devices for device pairs).
    dp_cnt: Counter[tuple[str, str]] = Counter()
    ds_cnt: Counter[tuple[str, str]] = Counter()
    sp_cnt: Counter[tuple[str, str]] = Counter()
    for a in apps:
        dev_ok = a.device_id if (a.device_id and a.device_id not in pruned.kiosk_devices) else None
        if dev_ok and a.payout_account_hash:
            dp_cnt[(dev_ok, a.payout_account_hash)] += 1
        if dev_ok and a.sim_hash:
            ds_cnt[(dev_ok, a.sim_hash)] += 1
        if a.sim_hash and a.payout_account_hash:
            sp_cnt[(a.sim_hash, a.payout_account_hash)] += 1

    # Component-level diversity and dominant-entity shares.
    comp_stats: list[dict[str, float]] = []
    for cid, members in enumerate(pruned.components):
        csz = len(members)
        devs = [apps[i].device_id for i in members]
        sims = [apps[i].sim_hash for i in members]
        pays = [apps[i].payout_account_hash for i in members]
        pins = [apps[i].pin_code for i in members]
        ifscs = [apps[i].ifsc for i in members]

        hard_apps = sum(
            1
            for i in members
            if ("device", i) in active_size_of
            or ("sim", i) in active_size_of
            or ("payout", i) in active_size_of
        )
        soft_den = (
            (2.0 * comp_soft_edges[cid]) / (csz * (csz - 1))
            if csz >= 2
            else 0.0
        )
        u_dev = len({v for v in devs if v})
        u_sim = len({v for v in sims if v})
        u_pay = len({v for v in pays if v})
        u_pin = len({v for v in pins if v})
        u_ifsc = len({v for v in ifscs if v})

        comp_stats.append(
            {
                "comp_size": float(csz),
                "log1p_comp_size": math.log1p(csz),
                "comp_hard_app_ratio": hard_apps / csz,
                "comp_shared_entity_ratio": comp_excess_entities[cid] / csz,
                "comp_soft_density": soft_den,
                "comp_unique_devices": float(u_dev),
                "comp_unique_sims": float(u_sim),
                "comp_unique_payouts": float(u_pay),
                "comp_unique_pins": float(u_pin),
                "comp_unique_ifscs": float(u_ifsc),
                "comp_device_to_app_ratio": u_dev / csz,
                "comp_payout_to_app_ratio": u_pay / csz,
                "comp_max_device_share": _max_share(devs, csz),
                "comp_max_sim_share": _max_share(sims, csz),
                "comp_max_payout_share": _max_share(pays, csz),
                "comp_has_identity_soft": 1.0 if comp_identity_soft[cid] > 0 else 0.0,
            }
        )

    # --- Node 15: Dataset-relative IDF rarity & sparse soft triangles ---
    pin_idf = _idf_table([a.pin_code for a in apps], n)
    ifsc_idf = _idf_table([a.ifsc for a in apps], n)
    name_dob_keys = [
        (a.name_clean, a.dob_days) if (a.name_clean and a.dob_days is not None) else None
        for a in apps
    ]
    nd_idf = _idf_table(name_dob_keys, n)
    nbr_sets = {i: set(pruned.soft_adj.get(i, ())) for i in range(n)}

    features: list[dict[str, float]] = []
    for i, a in enumerate(apps):
        ns = pruned.node_stats[i]
        cs = comp_stats[comp_id_of[i]]

        dev_extra = active_size_of.get(("device", i), 1) - 1
        sim_extra = active_size_of.get(("sim", i), 1) - 1
        pay_extra = active_size_of.get(("payout", i), 1) - 1
        hard_types = int(dev_extra > 0) + int(sim_extra > 0) + int(pay_extra > 0)

        dev_ok = a.device_id if (a.device_id and a.device_id not in pruned.kiosk_devices) else None
        d_sims, d_pays, d_names, d_pins, d_pin3, d_peak24, d_peak24_ratio, d_span_days = dev_fan.get(
            dev_ok or "",
            (
                int(bool(a.sim_hash)) if dev_ok else 0,
                int(bool(a.payout_account_hash)) if dev_ok else 0,
                int(bool(a.name_clean)) if dev_ok else 0,
                int(bool(a.pin_code)) if dev_ok else 0,
                int(bool(a.pin_code and len(a.pin_code) >= 3)) if dev_ok else 0,
                1 if dev_ok else 0,
                1.0 if dev_ok else 0.0,
                0.0,
            ),
        )
        s_devs, s_pays = sim_fan.get(
            a.sim_hash or "",
            (int(bool(a.device_id)) if a.sim_hash else 0, int(bool(a.payout_account_hash)) if a.sim_hash else 0),
        )
        p_devs, p_sims, p_pins, p_names = pay_fan.get(
            a.payout_account_hash or "",
            (
                int(bool(a.device_id)) if a.payout_account_hash else 0,
                int(bool(a.sim_hash)) if a.payout_account_hash else 0,
                int(bool(a.pin_code)) if a.payout_account_hash else 0,
                int(bool(a.name_clean)) if a.payout_account_hash else 0,
            ),
        )

        pair_max = max(
            dp_cnt.get((dev_ok, a.payout_account_hash), 0) if (dev_ok and a.payout_account_hash) else 0,
            ds_cnt.get((dev_ok, a.sim_hash), 0) if (dev_ok and a.sim_hash) else 0,
            sp_cnt.get((a.sim_hash, a.payout_account_hash), 0) if (a.sim_hash and a.payout_account_hash) else 0,
        )

        scnt = soft_w_cnt[i]
        row_feat = {
            # Node 13
            "attached_to_kiosk_device": ns["attached_to_kiosk_device"],
            "raw_device_bucket_size": ns["raw_device_bucket_size"],
            "raw_sim_bucket_size": ns["raw_sim_bucket_size"],
            "raw_payout_bucket_size": ns["raw_payout_bucket_size"],
            "raw_soft_degree": ns["raw_soft_degree"],
            "pruned_soft_degree": ns["pruned_soft_degree"],
            "dropped_soft_bridges": ns["dropped_soft_bridges"],
            "active_hard_types_count": float(hard_types),
            "active_hard_bucket_sum": float(dev_extra + sim_extra + pay_extra),
            "active_hard_bucket_max": float(max(dev_extra, sim_extra, pay_extra)),
            "active_device_bucket_size": float(dev_extra + 1),
            "active_sim_bucket_size": float(sim_extra + 1),
            "active_payout_bucket_size": float(pay_extra + 1),
            "soft_weight_sum": soft_w_sum[i],
            "soft_weight_max": soft_w_max[i],
            "soft_weight_mean": (soft_w_sum[i] / scnt) if scnt else 0.0,
            # Node 14
            "device_unique_sims": float(d_sims),
            "device_unique_payouts": float(d_pays),
            "device_unique_names": float(d_names),
            "device_unique_pins": float(d_pins),
            "device_unique_pin3": float(d_pin3),
            "device_peak_24h_count": float(d_peak24),
            "device_peak_24h_ratio": float(d_peak24_ratio),
            "device_span_days": float(d_span_days),
            "sim_unique_devices": float(s_devs),
            "sim_unique_payouts": float(s_pays),
            "payout_unique_devices": float(p_devs),
            "payout_unique_sims": float(p_sims),
            "payout_unique_pins": float(p_pins),
            "payout_unique_names": float(p_names),
            "pair_overlap_max": float(pair_max),
            # Node 15
            "pin_idf": pin_idf.get(a.pin_code, 0.0),
            "ifsc_idf": ifsc_idf.get(a.ifsc, 0.0),
            "name_dob_idf": nd_idf.get(name_dob_keys[i], 0.0) if name_dob_keys[i] is not None else 0.0,
            "soft_clustering_coeff": _soft_clustering_coeff(i, pruned.soft_adj, nbr_sets),
        }
        row_feat.update(cs)
        features.append(row_feat)

    return features
