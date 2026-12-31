#!/usr/bin/env python3
"""Leave-One-Family-Out (LOFO) & Ring-Jaccard evaluation for PS-02 (Node 25).

Evaluates ring detection (Jaccard >= 0.50), ring F1, and row-level ROC-AUC / PR-AUC
overall and per attack family without external ML dependencies.

Usage:
    python src/lofo_eval.py
    python src/lofo_eval.py --input testcases/applications.csv --labels testcases/labels.csv
"""
import argparse
from collections import defaultdict
import csv
import os
import sys
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(HERE, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import generate_testcases  # noqa: E402
import run as pipeline_run  # noqa: E402

ATTACK_FAMILIES = (
    "burner_sim_farm",
    "mule_payout_funnel",
    "synthetic_identity_jitter",
    "coordinated_velocity_burst",
)


def compute_roc_auc(y_true: list[int], y_score: list[float]) -> float:
    """Exact Mann-Whitney U ROC-AUC in pure Python."""
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    paired = sorted(zip(y_score, y_true), key=lambda x: x[0])
    rank_sum = 0.0
    i = 0
    n = len(paired)
    while i < n:
        j = i + 1
        while j < n and paired[j][0] == paired[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        pos_in_tie = sum(y for _, y in paired[i:j])
        rank_sum += pos_in_tie * avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_pr_auc(y_true: list[int], y_score: list[float]) -> float:
    """Average-precision PR-AUC in pure Python."""
    n_pos = sum(y_true)
    if n_pos == 0:
        return 0.0
    paired = sorted(zip(y_score, y_true), key=lambda x: -x[0])
    tp = 0
    fp = 0
    ap = 0.0
    prev_recall = 0.0
    for _, label in paired:
        if label == 1:
            tp += 1
        else:
            fp += 1
        precision = tp / (tp + fp)
        recall = tp / n_pos
        ap += precision * (recall - prev_recall)
        prev_recall = recall
    return ap


def evaluate_ring_matching(
    true_rings: dict[str, set[str]],
    pred_rings: dict[str, set[str]],
    jaccard_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute per-ring best Jaccard and Ring-level Precision/Recall/F1."""
    true_best_jaccard: dict[str, float] = {}
    matched_pred_ids: set[str] = set()
    tp_rings = 0

    for tid, tmembers in sorted(true_rings.items()):
        best_j = 0.0
        best_pid = None
        for pid, pmembers in pred_rings.items():
            inter = len(tmembers & pmembers)
            if inter == 0:
                continue
            union = len(tmembers | pmembers)
            j = inter / union if union else 0.0
            if j > best_j:
                best_j = j
                best_pid = pid
        true_best_jaccard[tid] = best_j
        if best_j >= jaccard_threshold and best_pid is not None:
            tp_rings += 1
            matched_pred_ids.add(best_pid)

    n_true = len(true_rings)
    n_pred = len(pred_rings)
    precision = tp_rings / n_pred if n_pred else 0.0
    recall = tp_rings / n_true if n_true else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mean_j = sum(true_best_jaccard.values()) / n_true if n_true else 0.0

    return {
        "true_rings": n_true,
        "pred_rings": n_pred,
        "matched_rings": tp_rings,
        "ring_precision": precision,
        "ring_recall": recall,
        "ring_f1": f1,
        "mean_best_jaccard": mean_j,
        "per_ring_jaccard": true_best_jaccard,
    }


def _load_attack_families(meta_path: str) -> dict[str, str]:
    """Load ring_id -> attack_family mapping from dev/attack_families.csv if present."""
    ring_family: dict[str, str] = {}
    if not os.path.isfile(meta_path):
        return ring_family
    with open(meta_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rid = (row.get("ring_id") or "").strip()
            fam = (row.get("attack_family") or "").strip()
            if rid and fam and fam != "benign":
                ring_family[rid] = fam
    return ring_family


def _load_labels(labels_path: str) -> tuple[dict[str, str], dict[str, set[str]]]:
    app_to_ring: dict[str, str] = {}
    ring_to_apps: dict[str, set[str]] = defaultdict(set)
    with open(labels_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            aid = row["application_id"].strip()
            rid = row["ring_id"].strip()
            if aid and rid:
                app_to_ring[aid] = rid
                ring_to_apps[rid].add(aid)
    return app_to_ring, dict(ring_to_apps)


def run_lofo_eval(
    input_csv: str,
    labels_csv: str,
    model_dir: str,
    meta_csv: str | None = None,
    jaccard_threshold: float = 0.5,
) -> dict[str, Any]:
    """Run full + Leave-One-Family-Out evaluation on the held-out dataset."""
    rows, _ = pipeline_run.load_applications(input_csv)
    app_to_ring, true_rings = _load_labels(labels_csv)

    ring_family: dict[str, str] = {}
    if meta_csv:
        ring_family = _load_attack_families(meta_csv)

    # Fallback: recover ring_id -> attack_family from deterministic seed=42 generator if meta absent
    if not ring_family:
        gen_records = generate_testcases.build_dataset(seed=42)
        for rec in gen_records:
            rk = rec.get("ring_key")
            fam = rec.get("attack_family")
            if rk and fam and fam != "benign":
                ring_family[rk] = fam

    preds, metrics = pipeline_run.run_pipeline(rows, model_dir)
    pred_rings: dict[str, set[str]] = defaultdict(set)
    y_true: list[int] = []
    y_score: list[float] = []
    for aid, score, rid in preds:
        y_true.append(1 if aid in app_to_ring else 0)
        y_score.append(score)
        if rid:
            pred_rings[rid].add(aid)

    overall = evaluate_ring_matching(true_rings, dict(pred_rings), jaccard_threshold=jaccard_threshold)
    overall["roc_auc"] = compute_roc_auc(y_true, y_score)
    overall["pr_auc"] = compute_pr_auc(y_true, y_score)
    overall["pipeline_metrics"] = metrics

    # Per-family ring recall & Jaccard, plus LOFO slice (all rings except held-out family)
    per_family: dict[str, dict[str, Any]] = {}
    for fam in ATTACK_FAMILIES:
        fam_rings = {rid: members for rid, members in true_rings.items() if ring_family.get(rid) == fam}
        if not fam_rings:
            continue
        fam_res = evaluate_ring_matching(fam_rings, dict(pred_rings), jaccard_threshold=jaccard_threshold)

        # LOFO check: evaluate on dataset with held-out family rows removed from background+other rings
        kept_rows = [
            r for r in rows
            if ring_family.get(app_to_ring.get(r["application_id"], ""), "") != fam
        ]
        lofo_preds, _ = pipeline_run.run_pipeline(kept_rows, model_dir)
        lofo_pred_rings: dict[str, set[str]] = defaultdict(set)
        for aid, _, rid in lofo_preds:
            if rid:
                lofo_pred_rings[rid].add(aid)
        other_true_rings = {rid: m for rid, m in true_rings.items() if ring_family.get(rid) != fam}
        lofo_res = evaluate_ring_matching(other_true_rings, dict(lofo_pred_rings), jaccard_threshold=jaccard_threshold)

        per_family[fam] = {
            "family_rings": fam_res["true_rings"],
            "family_matched": fam_res["matched_rings"],
            "family_recall": fam_res["ring_recall"],
            "family_mean_jaccard": fam_res["mean_best_jaccard"],
            "lofo_other_f1": lofo_res["ring_f1"],
            "lofo_other_mean_jaccard": lofo_res["mean_best_jaccard"],
        }

    overall["per_family"] = per_family
    return overall


def main() -> int:
    ap = argparse.ArgumentParser(description="Run LOFO & Ring-Jaccard evaluation (Node 25).")
    ap.add_argument("--input", default=os.path.join(ROOT_DIR, "testcases", "applications.csv"))
    ap.add_argument("--labels", default=os.path.join(ROOT_DIR, "testcases", "labels.csv"))
    ap.add_argument("--meta", default=os.path.join(ROOT_DIR, "dev", "attack_families.csv"))
    ap.add_argument("--model-dir", default=os.path.join(ROOT_DIR, "models"))
    ap.add_argument("--jaccard", type=float, default=0.50)
    args = ap.parse_args()

    res = run_lofo_eval(
        args.input,
        args.labels,
        args.model_dir,
        meta_csv=args.meta,
        jaccard_threshold=args.jaccard,
    )
    print(
        f"Overall: rings={res['matched_rings']}/{res['true_rings']} "
        f"(pred={res['pred_rings']}) | Ring-P={res['ring_precision']:.3f} "
        f"Ring-R={res['ring_recall']:.3f} Ring-F1={res['ring_f1']:.3f} "
        f"MeanJaccard={res['mean_best_jaccard']:.3f} | "
        f"ROC-AUC={res['roc_auc']:.4f} PR-AUC={res['pr_auc']:.4f}"
    )
    for fam, fstats in res["per_family"].items():
        print(
            f"  [{fam}] matched={fstats['family_matched']}/{fstats['family_rings']} "
            f"recall={fstats['family_recall']:.3f} mean_j={fstats['family_mean_jaccard']:.3f} "
            f"| LOFO_other_F1={fstats['lofo_other_f1']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
