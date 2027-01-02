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
import tempfile
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(HERE, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import generate_testcases  # noqa: E402
import run as pipeline_run  # noqa: E402

try:
    import train_model  # noqa: E402
except ImportError:
    train_model = None

ATTACK_FAMILIES = (
    "burner_sim_farm",
    "mule_payout_funnel",
    "synthetic_identity_jitter",
    "coordinated_velocity_burst",
    "scattered_pin_device_farm",
    "slow_mule_payout_funnel",
    "varied_amount_burst",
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


def compute_recall_at_fpr(
    y_true: list[int],
    y_score: list[float],
    max_fpr: float = 0.02,
) -> float:
    """Exact Recall at FPR <= max_fpr with conservative tie handling."""
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0:
        return 0.0
    if n_neg == 0:
        return 1.0
    paired = sorted(zip(y_score, y_true), key=lambda x: -x[0])
    max_fp = int(max_fpr * n_neg)
    tp = 0
    fp = 0
    best_tp = 0
    i = 0
    n = len(paired)
    while i < n:
        j = i + 1
        while j < n and paired[j][0] == paired[i][0]:
            j += 1
        # Evaluate threshold after including the entire tied score block
        for k in range(i, j):
            if paired[k][1] == 1:
                tp += 1
            else:
                fp += 1
        if fp <= max_fp:
            best_tp = tp
        else:
            break
        i = j
    return best_tp / n_pos


def evaluate_ring_matching(
    true_rings: dict[str, set[str]],
    pred_rings: dict[str, set[str]],
    jaccard_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute per-ring best Jaccard and 1-to-1 greedy Ring Precision/Recall/F1."""
    true_best_jaccard: dict[str, float] = {tid: 0.0 for tid in sorted(true_rings)}
    candidates: list[tuple[float, str, str]] = []

    for tid, tmembers in sorted(true_rings.items()):
        for pid, pmembers in sorted(pred_rings.items()):
            inter = len(tmembers & pmembers)
            if inter == 0:
                continue
            union = len(tmembers | pmembers)
            j = inter / union if union else 0.0
            if j > true_best_jaccard[tid]:
                true_best_jaccard[tid] = j
            if j >= jaccard_threshold:
                candidates.append((j, tid, pid))

    # Strict 1-to-1 greedy assignment so one merged predicted ring cannot match two true rings.
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    matched_true_ids: set[str] = set()
    matched_pred_ids: set[str] = set()
    for _, tid, pid in candidates:
        if tid in matched_true_ids or pid in matched_pred_ids:
            continue
        matched_true_ids.add(tid)
        matched_pred_ids.add(pid)
    tp_rings = len(matched_true_ids)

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
    retrain_lofo: bool = False,
) -> dict[str, Any]:
    """Run full + Leave-One-Family-Out evaluation on the held-out dataset."""
    rows, _ = pipeline_run.load_applications(input_csv)
    app_to_ring, true_rings = _load_labels(labels_csv)

    ring_family: dict[str, str] = {}
    if meta_csv:
        ring_family = _load_attack_families(meta_csv)

    # Fallback only for the default seed=42 testcase path when meta CSV is absent.
    default_tc = os.path.normcase(os.path.abspath(os.path.join(ROOT_DIR, "testcases", "applications.csv")))
    if not ring_family and os.path.normcase(os.path.abspath(input_csv)) == default_tc:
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
    overall["recall_at_2pct_fpr"] = compute_recall_at_fpr(y_true, y_score, max_fpr=0.02)
    overall["pipeline_metrics"] = metrics

    # Per-family ring recall & Jaccard, plus LOFO slice (all rings except held-out family)
    per_family: dict[str, dict[str, Any]] = {}
    present_fams = {ring_family.get(rid, "") for rid in true_rings if ring_family.get(rid, "")}
    ordered_fams = [f for f in ATTACK_FAMILIES if f in present_fams] + sorted(present_fams - set(ATTACK_FAMILIES))
    for fam in ordered_fams:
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

        entry: dict[str, Any] = {
            "family_rings": fam_res["true_rings"],
            "family_matched": fam_res["matched_rings"],
            "family_recall": fam_res["ring_recall"],
            "family_mean_jaccard": fam_res["mean_best_jaccard"],
            "lofo_other_f1": lofo_res["ring_f1"],
            "lofo_other_mean_jaccard": lofo_res["mean_best_jaccard"],
        }
        if retrain_lofo and train_model is not None:
            with tempfile.TemporaryDirectory() as td:
                train_model.train_and_export_models(
                    td, seed=3030, exclude_families={fam}, verbose=False
                )
                rt_preds, _ = pipeline_run.run_pipeline(rows, td)
                rt_pred_rings: dict[str, set[str]] = defaultdict(set)
                rt_y_true: list[int] = []
                rt_y_score: list[float] = []
                for aid, score, rid in rt_preds:
                    rt_y_true.append(1 if aid in app_to_ring else 0)
                    rt_y_score.append(score)
                    if rid:
                        rt_pred_rings[rid].add(aid)
                rt_fam = evaluate_ring_matching(
                    fam_rings, dict(rt_pred_rings), jaccard_threshold=jaccard_threshold
                )
                rt_all = evaluate_ring_matching(
                    true_rings, dict(rt_pred_rings), jaccard_threshold=jaccard_threshold
                )
                entry["true_lofo_holdout_matched"] = rt_fam["matched_rings"]
                entry["true_lofo_holdout_recall"] = rt_fam["ring_recall"]
                entry["true_lofo_holdout_mean_j"] = rt_fam["mean_best_jaccard"]
                entry["true_lofo_overall_f1"] = rt_all["ring_f1"]
                entry["true_lofo_recall_at_2pct_fpr"] = compute_recall_at_fpr(
                    rt_y_true, rt_y_score, max_fpr=0.02
                )
        per_family[fam] = entry

    overall["per_family"] = per_family
    return overall


def main() -> int:
    ap = argparse.ArgumentParser(description="Run LOFO & Ring-Jaccard evaluation (Node 25).")
    ap.add_argument("--input", default=os.path.join(ROOT_DIR, "testcases", "applications.csv"))
    ap.add_argument("--labels", default=os.path.join(ROOT_DIR, "testcases", "labels.csv"))
    ap.add_argument("--meta", default=os.path.join(ROOT_DIR, "dev", "attack_families.csv"))
    ap.add_argument("--model-dir", default=os.path.join(ROOT_DIR, "models"))
    ap.add_argument("--jaccard", type=float, default=0.50)
    ap.add_argument(
        "--retrain-lofo",
        action="store_true",
        help="Retrain models excluding each attack family to measure true unseen-family generalization",
    )
    args = ap.parse_args()

    res = run_lofo_eval(
        args.input,
        args.labels,
        args.model_dir,
        meta_csv=args.meta,
        jaccard_threshold=args.jaccard,
        retrain_lofo=args.retrain_lofo,
    )
    print(
        f"Overall: rings={res['matched_rings']}/{res['true_rings']} "
        f"(pred={res['pred_rings']}) | Ring-P={res['ring_precision']:.3f} "
        f"Ring-R={res['ring_recall']:.3f} Ring-F1={res['ring_f1']:.3f} "
        f"MeanJaccard={res['mean_best_jaccard']:.3f} | "
        f"Recall@2%FPR={res['recall_at_2pct_fpr']:.4f} "
        f"ROC-AUC={res['roc_auc']:.4f} PR-AUC={res['pr_auc']:.4f}"
    )
    for fam, fstats in res["per_family"].items():
        line = (
            f"  [{fam}] matched={fstats['family_matched']}/{fstats['family_rings']} "
            f"recall={fstats['family_recall']:.3f} mean_j={fstats['family_mean_jaccard']:.3f} "
            f"| LOFO_other_F1={fstats['lofo_other_f1']:.3f}"
        )
        if "true_lofo_holdout_recall" in fstats:
            line += (
                f" | TRUE_LOFO holdout={fstats['true_lofo_holdout_matched']}/{fstats['family_rings']} "
                f"(rec={fstats['true_lofo_holdout_recall']:.3f}, j={fstats['true_lofo_holdout_mean_j']:.3f}, "
                f"R@2%FPR={fstats['true_lofo_recall_at_2pct_fpr']:.4f})"
            )
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
