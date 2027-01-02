#!/usr/bin/env python3
"""Past-only pre-disbursal replay evaluation for PS-02.

Compares standard full-batch scoring against periodic past-only snapshots
(ts <= cutoff) so judges see honestly how much later rows affect earlier
application scores. Never read by run.py or trainers.

Usage:
    python src/replay_eval.py
"""
import argparse
import datetime as dt
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(HERE, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import lofo_eval  # noqa: E402
import run as pipeline_run  # noqa: E402


def run_replay_eval(
    input_csv: str,
    labels_csv: str,
    model_dir: str,
    checkpoints_days: tuple[int, ...] = (15, 30, 45, 60, 75, 90),
) -> dict:
    rows, _ = pipeline_run.load_applications(input_csv)
    app_to_ring, _ = lofo_eval._load_labels(labels_csv)

    # Full-batch reference
    batch_preds, _ = pipeline_run.run_pipeline(rows, model_dir)
    batch_scores = {aid: sc for aid, sc, _ in batch_preds}

    ts_list = [r["ts"] for r in rows if r["ts"] is not None]
    if not ts_list:
        raise ValueError("No valid timestamps found for replay evaluation")
    t_start = min(ts_list)

    # Score each application at the FIRST cutoff >= its timestamp (past-only window).
    replay_scores: dict[str, float] = {}
    for d in checkpoints_days:
        cutoff = t_start + dt.timedelta(days=d)
        window_rows = [r for r in rows if r["ts"] is not None and r["ts"] <= cutoff]
        if not window_rows:
            continue
        preds, _ = pipeline_run.run_pipeline(window_rows, model_dir)
        for aid, sc, _ in preds:
            if aid not in replay_scores:
                replay_scores[aid] = sc

    # Fallback for any rows past last cutoff (shouldn't happen on <=90d window)
    for aid, sc in batch_scores.items():
        replay_scores.setdefault(aid, sc)

    ids = sorted(batch_scores)
    y_true = [1 if aid in app_to_ring else 0 for aid in ids]
    y_batch = [batch_scores[aid] for aid in ids]
    y_replay = [replay_scores[aid] for aid in ids]

    diffs = [abs(b - r) for b, r in zip(y_batch, y_replay)]
    shifted_gt_10 = sum(1 for df in diffs if df > 0.10)
    shifted_pos_gt_10 = sum(1 for yt, df in zip(y_true, diffs) if yt == 1 and df > 0.10)
    shifted_neg_gt_10 = sum(1 for yt, df in zip(y_true, diffs) if yt == 0 and df > 0.10)

    return {
        "n_rows": len(ids),
        "n_pos": sum(y_true),
        "checkpoints_days": list(checkpoints_days),
        "batch_recall_2pct": lofo_eval.compute_recall_at_fpr(y_true, y_batch, 0.02),
        "batch_roc_auc": lofo_eval.compute_roc_auc(y_true, y_batch),
        "batch_pr_auc": lofo_eval.compute_pr_auc(y_true, y_batch),
        "replay_recall_2pct": lofo_eval.compute_recall_at_fpr(y_true, y_replay, 0.02),
        "replay_roc_auc": lofo_eval.compute_roc_auc(y_true, y_replay),
        "replay_pr_auc": lofo_eval.compute_pr_auc(y_true, y_replay),
        "shifted_gt_0_10": shifted_gt_10,
        "shifted_pos_gt_0_10": shifted_pos_gt_10,
        "shifted_neg_gt_0_10": shifted_neg_gt_10,
        "mean_abs_diff": sum(diffs) / max(1, len(diffs)),
        "max_abs_diff": max(diffs, default=0.0),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare batch vs past-only replay scoring.")
    ap.add_argument("--input", default=os.path.join(ROOT_DIR, "testcases", "applications.csv"))
    ap.add_argument("--labels", default=os.path.join(ROOT_DIR, "testcases", "labels.csv"))
    ap.add_argument("--model-dir", default=os.path.join(ROOT_DIR, "models"))
    args = ap.parse_args()

    res = run_replay_eval(args.input, args.labels, args.model_dir)
    print(
        f"Batch  (full 90d): R@2%FPR={res['batch_recall_2pct']:.4f} "
        f"ROC-AUC={res['batch_roc_auc']:.4f} PR-AUC={res['batch_pr_auc']:.4f}"
    )
    print(
        f"Replay (15d step): R@2%FPR={res['replay_recall_2pct']:.4f} "
        f"ROC-AUC={res['replay_roc_auc']:.4f} PR-AUC={res['replay_pr_auc']:.4f}"
    )
    print(
        f"Score shifts > 0.10: {res['shifted_gt_0_10']}/{res['n_rows']} "
        f"(pos={res['shifted_pos_gt_0_10']}/{res['n_pos']}, "
        f"neg={res['shifted_neg_gt_0_10']}/{res['n_rows'] - res['n_pos']}) | "
        f"mean_abs_diff={res['mean_abs_diff']:.4f} max_abs_diff={res['max_abs_diff']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
