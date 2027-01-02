#!/usr/bin/env python3
"""Strict prefix-causal replay evaluation vs. batch scoring for PS-02 (P0-4).

In default batch mode (`run.py`), entity buckets, component spans, and peak-24h
shares summarize all rows in the input CSV. Here we evaluate true pre-disbursal
scoring on a deterministic stratified sample of applications by scoring each
target application `i` using ONLY rows with `ts <= ts_i`.

Usage:
    python src/replay_eval.py
    python src/replay_eval.py --sample-pos 60 --sample-neg 140
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import datetime as dt
import os
import random
import sys
import time
from typing import Any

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
    *,
    sample_pos: int = 60,
    sample_neg: int = 140,
    seed: int = 2027,
) -> dict[str, Any]:
    rows, _ = pipeline_run.load_applications(input_csv)
    app_to_ring, true_rings = lofo_eval._load_labels(labels_csv)

    # Order rows canonically by timestamp (load_applications already sorts by ts, application_id)
    ordered = sorted(
        rows,
        key=lambda r: (r["ts"] is None, r["ts"] or dt.datetime.max, r["application_id"]),
    )
    id_to_pos = {r["application_id"]: idx for idx, r in enumerate(ordered)}

    # Batch baseline on the exact same dataset
    t0 = time.perf_counter()
    batch_preds, _ = pipeline_run.run_pipeline(ordered, model_dir)
    batch_ms = (time.perf_counter() - t0) * 1000.0
    batch_map = {aid: (sc, rid) for aid, sc, rid in batch_preds}

    # Group ring members by arrival order inside each ring so early vs mid/late are represented.
    pos_early: list[str] = []
    pos_later: list[str] = []
    for rid, members in sorted(true_rings.items()):
        m_sorted = sorted(members, key=lambda aid: id_to_pos[aid])
        if m_sorted:
            pos_early.append(m_sorted[0])
            if len(m_sorted) > 1:
                pos_later.append(m_sorted[len(m_sorted) // 2])
            if len(m_sorted) > 2:
                pos_later.append(m_sorted[-1])

    rng = random.Random(seed)
    all_pos_cands = list(dict.fromkeys(pos_early + pos_later))
    if len(all_pos_cands) > sample_pos:
        # Keep stratified mix of early and later positions
        keep_early = pos_early[: min(len(pos_early), max(1, sample_pos // 3))]
        rem_pool = [aid for aid in all_pos_cands if aid not in set(keep_early)]
        rng.shuffle(rem_pool)
        sampled_pos = keep_early + rem_pool[: max(0, sample_pos - len(keep_early))]
    else:
        sampled_pos = all_pos_cands

    neg_pool = [r["application_id"] for r in ordered if r["application_id"] not in app_to_ring]
    rng.shuffle(neg_pool)
    sampled_neg = neg_pool[: min(sample_neg, len(neg_pool))]

    early_set = set(pos_early)
    sampled_ids = sampled_pos + sampled_neg

    # Map each sampled app to the end of its timestamp block (ts <= ts_i)
    ts_end_by_pos: dict[int, int] = {}
    n = len(ordered)
    pos = 0
    while pos < n:
        end = pos + 1
        while end < n and ordered[end]["ts"] == ordered[pos]["ts"]:
            end += 1
        for k in range(pos, end):
            ts_end_by_pos[k] = end
        pos = end

    # Group sampled queries by identical prefix end so tied timestamps run once.
    by_prefix_end: dict[int, list[str]] = defaultdict(list)
    for aid in sampled_ids:
        p_idx = id_to_pos[aid]
        by_prefix_end[ts_end_by_pos[p_idx]].append(aid)

    replay_scores: dict[str, tuple[float, str]] = {}
    t_rep = time.perf_counter()
    for end_idx in sorted(by_prefix_end):
        prefix_rows = ordered[:end_idx]
        preds, _ = pipeline_run.run_pipeline(prefix_rows, model_dir)
        pred_map = {aid: (sc, rid) for aid, sc, rid in preds}
        for aid in by_prefix_end[end_idx]:
            replay_scores[aid] = pred_map[aid]
    replay_ms = (time.perf_counter() - t_rep) * 1000.0

    y_true = [1 if aid in app_to_ring else 0 for aid in sampled_ids]
    y_batch = [batch_map[aid][0] for aid in sampled_ids]
    y_replay = [replay_scores[aid][0] for aid in sampled_ids]

    early_ids = [aid for aid in sampled_pos if aid in early_set]
    later_ids = [aid for aid in sampled_pos if aid not in early_set]

    def _flagged_rate(ids: list[str], score_map: dict[str, tuple[float, str]]) -> float:
        if not ids:
            return 0.0
        return sum(1 for aid in ids if score_map[aid][1]) / len(ids)

    def _recall_against_sampled_neg(pos_ids: list[str], score_map: dict[str, tuple[float, str]]) -> float:
        if not pos_ids:
            return 0.0
        yt = [1] * len(pos_ids) + [0] * len(sampled_neg)
        ys = [score_map[aid][0] for aid in pos_ids] + [score_map[aid][0] for aid in sampled_neg]
        return lofo_eval.compute_recall_at_fpr(yt, ys, max_fpr=0.02)

    return {
        "total_rows": n,
        "sample_pos": len(sampled_pos),
        "sample_neg": len(sampled_neg),
        "early_pos_count": len(early_ids),
        "later_pos_count": len(later_ids),
        "batch_ms": round(batch_ms, 1),
        "replay_ms": round(replay_ms, 1),
        "batch_sample_recall_at_2pct_fpr": lofo_eval.compute_recall_at_fpr(y_true, y_batch, max_fpr=0.02),
        "replay_sample_recall_at_2pct_fpr": lofo_eval.compute_recall_at_fpr(y_true, y_replay, max_fpr=0.02),
        "batch_sample_roc_auc": lofo_eval.compute_roc_auc(y_true, y_batch),
        "replay_sample_roc_auc": lofo_eval.compute_recall_at_fpr if False else lofo_eval.compute_roc_auc(y_true, y_replay),
        "replay_early_recall_at_2pct_fpr": _recall_against_sampled_neg(early_ids, replay_scores),
        "replay_later_recall_at_2pct_fpr": _recall_against_sampled_neg(later_ids, replay_scores),
        "replay_early_ring_flag_rate": _flagged_rate(early_ids, replay_scores),
        "replay_later_ring_flag_rate": _flagged_rate(later_ids, replay_scores),
        "batch_sample_ring_flag_rate": _flagged_rate(sampled_pos, batch_map),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Strict causal prefix-replay evaluation (P0-4).")
    ap.add_argument("--input", default=os.path.join(ROOT_DIR, "testcases", "applications.csv"))
    ap.add_argument("--labels", default=os.path.join(ROOT_DIR, "testcases", "labels.csv"))
    ap.add_argument("--model-dir", default=os.path.join(ROOT_DIR, "models"))
    ap.add_argument("--sample-pos", type=int, default=60)
    ap.add_argument("--sample-neg", type=int, default=140)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    res = run_replay_eval(
        args.input,
        args.labels,
        args.model_dir,
        sample_pos=args.sample_pos,
        sample_neg=args.sample_neg,
        seed=args.seed,
    )
    print(
        f"Sample ({res['sample_pos']} pos [{res['early_pos_count']} ring-first, "
        f"{res['later_pos_count']} mid/late], {res['sample_neg']} neg):"
    )
    print(
        f"  Batch (full CSV):          R@2%FPR={res['batch_sample_recall_at_2pct_fpr']:.4f} "
        f"ROC-AUC={res['batch_sample_roc_auc']:.4f} RingFlag={res['batch_sample_ring_flag_rate']:.3f} "
        f"({res['batch_ms']:.1f}ms)"
    )
    print(
        f"  Causal Replay (ts<=ts_i):  R@2%FPR={res['replay_sample_recall_at_2pct_fpr']:.4f} "
        f"ROC-AUC={res['replay_sample_roc_auc']:.4f} ({res['replay_ms']:.1f}ms)"
    )
    print(
        f"    Ring-first arrival:      R@2%FPR={res['replay_early_recall_at_2pct_fpr']:.4f} "
        f"RingFlag={res['replay_early_ring_flag_rate']:.3f}"
    )
    print(
        f"    Mid/late ring arrival:   R@2%FPR={res['replay_later_recall_at_2pct_fpr']:.4f} "
        f"RingFlag={res['replay_later_ring_flag_rate']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
