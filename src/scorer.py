"""Feature fusion, JSON GBDT evaluation, noisy-OR blending, and tie-free scoring (Nodes 19-21).

Inference is 100% pure Python stdlib (zero pickle/OpenMP nondeterminism).
Uses fixed, domain-anchored monotonic scaling instead of sparse percentile ranks
so 0%-fraud, 6%-fraud, and 10%-fraud datasets all stay well behaved.
"""
from collections import defaultdict
import hashlib
import json
import math
import os
from typing import Any

DEFAULT_BETA = 0.45  # Noisy-OR weight on s_unsup (tuned later via LOFO / stress suite)
SOFT_GAMMA = 0.65    # Ceiling on soft-only channel so soft cliques never leapfrog strong hard rings
GRAPH_ONLY_MODEL = "graph_only.json"
GRAPH_PLUS_TEMP_MODEL = "graph_plus_temp.json"


def _finite(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default
    return fv if math.isfinite(fv) else default


def _log_norm(x: float, cap: float) -> float:
    if not math.isfinite(x) or not math.isfinite(cap) or x <= 0.0 or cap <= 0.0:
        return 0.0
    val = math.log1p(x) / math.log1p(cap)
    return 1.0 if val >= 1.0 else val


def _norm_idf(idf_val: float, n_apps: int) -> float:
    """Convert raw IDF (log((N+1)/(df+1)) + 1) analytically into [0, 1]."""
    if idf_val <= 0.0 or n_apps <= 0:
        return 0.0
    denom = math.log(n_apps + 1.0)
    if denom <= 0.0:
        return 0.0
    val = (idf_val - 1.0) / denom
    if val <= 0.0:
        return 0.0
    return 1.0 if val >= 1.0 else val


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def fuse_features(
    graph_feats: list[dict[str, float]],
    temp_feats: list[dict[str, float]] | None = None,
) -> tuple[list[dict[str, float]], bool]:
    """Merge graph and optional temporal features without mutating either input."""
    has_temp = (
        temp_feats is not None
        and len(temp_feats) == len(graph_feats)
        and any(bool(d) for d in temp_feats)
    )
    fused: list[dict[str, float]] = []
    for i, gf in enumerate(graph_feats):
        if has_temp and temp_feats is not None:
            merged = dict(gf)
            merged.update(temp_feats[i])
            fused.append(merged)
        else:
            fused.append(dict(gf))
    return fused, has_temp


def compute_unsupervised_score(gf: dict[str, float], n_apps: int) -> float:
    """Absolute, domain-anchored graph anomaly score in [0, 1].

    Avoids per-dataset percentile ranking so sparse zeros never distort the tail
    and all-benign datasets stay naturally near zero.
    """
    comp_size = _finite(gf.get("comp_size", 1.0), 1.0)
    hard_types = _finite(gf.get("active_hard_types_count", 0.0), 0.0)
    hard_bucket_sum = _finite(gf.get("active_hard_bucket_sum", 0.0), 0.0)
    pair_overlap = _finite(gf.get("pair_overlap_max", 0.0), 0.0)
    soft_deg = _finite(gf.get("pruned_soft_degree", 0.0), 0.0)
    soft_density = _finite(gf.get("comp_soft_density", 0.0), 0.0)
    soft_cc = _finite(gf.get("soft_clustering_coeff", 0.0), 0.0)
    soft_w_max = _finite(gf.get("soft_weight_max", 0.0), 0.0)

    size_sig = _log_norm(max(0.0, comp_size - 1.0), cap=12.0)
    types_sig = min(1.0, max(0.0, hard_types) / 3.0)
    bucket_sig = _log_norm(hard_bucket_sum, cap=15.0)
    fan_sig = max(
        _log_norm(max(0.0, _finite(gf.get("device_unique_sims", 0.0), 0.0) - 1.0), cap=10.0),
        _log_norm(max(0.0, _finite(gf.get("device_unique_payouts", 0.0), 0.0) - 1.0), cap=6.0),
        _log_norm(max(0.0, _finite(gf.get("payout_unique_devices", 0.0), 0.0) - 1.0), cap=10.0),
        _log_norm(max(0.0, _finite(gf.get("sim_unique_devices", 0.0), 0.0) - 1.0), cap=6.0),
    )
    pair_sig = _log_norm(max(0.0, pair_overlap - 1.0), cap=6.0)

    # Hard channel strictly sums to 1.0 (zero when no active hard links exist).
    if hard_types > 0.0:
        s_hard = (
            0.20 * size_sig
            + 0.22 * types_sig
            + 0.16 * bucket_sig
            + 0.26 * fan_sig
            + 0.16 * pair_sig
        )
    else:
        s_hard = 0.0

    # Multiplicative soft channel scaled by edge weight and component size to avoid size-3 inflation.
    if soft_deg >= 1.0 and comp_size >= 3.0:
        w_factor = min(1.0, max(0.0, soft_w_max) / 1.2)
        cohesion = 0.60 * min(1.0, max(0.0, soft_density)) + 0.40 * min(1.0, max(0.0, soft_cc))
        s_soft = w_factor * size_sig * cohesion
    else:
        s_soft = 0.0

    # Two-channel noisy-OR keeps combined hard+soft rings smooth without hard 1.0 clamping.
    score = 1.0 - (1.0 - s_hard) * (1.0 - SOFT_GAMMA * s_soft)

    # Gentle dampening for isolated size-2 household-style single-anchor shares.
    if comp_size == 2.0 and hard_types <= 1.0 and s_soft == 0.0:
        score *= 0.55

    if score <= 0.0:
        return 0.0
    return 1.0 if score >= 1.0 else score


def load_json_model(model_dir: str, has_temp: bool) -> dict[str, Any] | None:
    """Select graph_plus_temp.json when temporal features exist, else graph_only.json."""
    if not model_dir or not os.path.isdir(model_dir):
        return None
    candidates = (GRAPH_PLUS_TEMP_MODEL, GRAPH_ONLY_MODEL) if has_temp else (GRAPH_ONLY_MODEL,)
    for name in candidates:
        path = os.path.join(model_dir, name)
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as f:
                    model = json.load(f)
            except (OSError, json.JSONDecodeError, ValueError):
                continue
            if isinstance(model, dict) and model.get("model_type") == "gbdt_json":
                return model
    return None


def get_clustering_thresholds(model_dir: str, has_temp: bool) -> dict[str, Any] | None:
    """Return clustering thresholds bundled inside the active model JSON, if present."""
    model = load_json_model(model_dir, has_temp)
    if model is not None and isinstance(model.get("clustering"), dict):
        return dict(model["clustering"])
    return None


def eval_tree(node: Any, row: dict[str, float]) -> float:
    """Evaluate one exported decision tree node iteratively in pure Python."""
    cur = node
    while isinstance(cur, dict):
        feat = cur["feature"]
        val = row.get(feat)
        if val is None or isinstance(val, bool):
            is_missing = True
            fv = 0.0
        else:
            try:
                fv = float(val)
                is_missing = not math.isfinite(fv)
            except (TypeError, ValueError):
                is_missing = True
                fv = 0.0
        thr = _finite(cur.get("threshold"), 0.0)
        if is_missing:
            cur = cur["left"] if cur.get("missing_left", True) else cur["right"]
        else:
            cur = cur["left"] if fv <= thr else cur["right"]
    return _finite(cur, 0.0)


def eval_gbdt_model(model: dict[str, Any], row: dict[str, float]) -> float:
    """Evaluate a JSON-serialized shallow GBDT with optional Platt calibration."""
    margin = _finite(model.get("base_score", 0.0), 0.0)
    lr = _finite(model.get("learning_rate", 1.0), 1.0)
    for tree in model.get("trees", ()):
        margin += lr * eval_tree(tree, row)
    raw_platt = model.get("platt")
    platt = raw_platt if isinstance(raw_platt, dict) else {}
    a = _finite(platt.get("a", 1.0), 1.0)
    b = _finite(platt.get("b", 0.0), 0.0)
    return _sigmoid(a * margin + b)


def _pre_id_tie_break(gf: dict[str, float], s_unsup: float, n_apps: int) -> float:
    """Signal-first tie-breaker ladder (~1e-4 down to 1e-7) before exact intra-tie ranking."""
    tb_unsup = min(1.0, max(0.0, _finite(s_unsup, 0.0))) * 1e-4
    tb_hard = min(1.0, max(0.0, _finite(gf.get("active_hard_types_count", 0.0), 0.0)) / 3.0) * 1e-5
    tb_bucket = _log_norm(_finite(gf.get("active_hard_bucket_sum", 0.0), 0.0), cap=30.0) * 1e-6
    tb_rarity = max(
        _norm_idf(_finite(gf.get("pin_idf", 0.0), 0.0), n_apps),
        _norm_idf(_finite(gf.get("ifsc_idf", 0.0), 0.0), n_apps),
        _norm_idf(_finite(gf.get("name_dob_idf", 0.0), 0.0), n_apps),
    ) * 1e-7
    return tb_unsup + tb_hard + tb_bucket + tb_rarity


def predict_fraud_scores(
    app_ids: list[str],
    graph_feats: list[dict[str, float]],
    temp_feats: list[dict[str, float]] | None = None,
    model_dir: str = "models",
    beta: float | None = None,
) -> list[float]:
    """Return deterministic, strictly tie-free calibrated fraud scores in [0.0, 1.0].

    Uses noisy-OR fusion: 1 - (1 - p_sup) * (1 - beta * s_unsup) when a trained
    JSON model is present in model_dir; otherwise falls back cleanly to s_unsup.
    Exact ties after signal-first tie-breaking receive unbiased sha256 intra-tie ranks
    inside [0, 1e-8) so even 50k+ identical clones remain strictly unique at :.14f.
    """
    n = len(app_ids)
    if n == 0:
        return []
    if len(graph_feats) != n:
        raise ValueError(f"Expected {n} graph feature rows, got {len(graph_feats)}")

    fused, has_temp = fuse_features(graph_feats, temp_feats)
    model = load_json_model(model_dir, has_temp)
    eff_beta = DEFAULT_BETA if beta is None else _finite(beta, DEFAULT_BETA)
    if model is not None and beta is None and "beta" in model:
        eff_beta = _finite(model["beta"], DEFAULT_BETA)
    eff_beta = min(1.0, max(0.0, eff_beta))

    pre_scores: list[float] = []
    groups: dict[float, list[int]] = defaultdict(list)

    for i in range(n):
        gf = graph_feats[i]
        s_unsup = compute_unsupervised_score(gf, n)
        if not math.isfinite(s_unsup):
            s_unsup = 0.0
        if model is not None:
            p_sup = eval_gbdt_model(model, fused[i])
            if not math.isfinite(p_sup):
                p_sup = 0.0
            base = 1.0 - (1.0 - p_sup) * (1.0 - eff_beta * s_unsup)
        else:
            base = s_unsup

        if not math.isfinite(base):
            base = 0.0
        # Slight compression leaves clean headroom for 1e-4..1e-8 tie-breakers inside [0, 1].
        compressed = min(1.0 - 2e-4, max(0.0, base * 0.999))
        pre = compressed + _pre_id_tie_break(gf, s_unsup, n)
        pre_scores.append(pre)
        groups[round(pre, 10)].append(i)

    scores = [0.0] * n
    for key in sorted(groups):
        idxs = groups[key]
        if len(idxs) == 1:
            idx = idxs[0]
            scores[idx] = min(1.0, max(0.0, pre_scores[idx]))
            continue
        idxs.sort(key=lambda i: hashlib.sha256(app_ids[i].encode("utf-8")).digest())
        step = 1e-8 / (len(idxs) + 1)
        for rank, idx in enumerate(idxs, start=1):
            val = pre_scores[idx] + rank * step
            scores[idx] = min(1.0, max(0.0, val if math.isfinite(val) else 0.0))

    return scores


def format_score(score: float) -> str:
    """Format to 14 decimals (~45x float64 ulp near 1.0) so intra-tie ranks never collide."""
    return f"{score:.14f}"
