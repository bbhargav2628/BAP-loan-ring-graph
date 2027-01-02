# PS-02 · One Person, Many Phones

Team ID: TB-___ *(UNKNOWN — confirm team ID before submission)*

## How to run

Zero third-party runtime dependencies (Python 3.11+ standard library only, CPU-only, deterministic).

```bash
# Score applications (writes application_id, fraud_score, ring_id)
python run.py --input testcases/applications.csv --output scores.csv

# Export human-readable ring reason codes
python src/explainer.py --input testcases/applications.csv --scores scores.csv --output report/explain.json

# Launch the 30-second Analyst Ring View UI (or export standalone offline HTML)
python ui/app.py --input testcases/applications.csv --scores scores.csv
python ui/app.py --input testcases/applications.csv --scores scores.csv --static-out report/ring_view.html

# Retrain shipped JSON GBDT models on disjoint domain-randomized worlds
python src/train_model.py --out-dir models --seed 2027

# Optional: generate standalone 50k synthetic corpus (Node 6; NOT used to train models/*.json)
python src/train_corpus.py --rows 50000 --out-dir dev/train_50k

# Verify
python -m unittest discover -s tests -v
python src/lofo_eval.py --retrain-lofo
python src/stress_eval.py
```

## What we built

A pre-disbursal, compliant loan fraud-ring detector using strictly the 11 published application fields (`application_id`, `ts`, `name`, `dob`, `pin_code`, `device_id`, `sim_hash`, `payout_account_hash`, `ifsc`, `amount`, `channel` — no contacts, call logs, or SMS):

1. **Defensive ingest (`run.py`):** Masks sentinel placeholders, nulls regex-invalid India Post `pin_code` / RBI `ifsc`, rejects non-positive/non-finite amounts, normalizes ISO/IST timestamps to UTC, and sorts/deduplicates canonically for row-shuffle invariance.
2. **Hard & soft entity resolution (`src/entity_resolution.py`):** Links shared `device_id`, `sim_hash`, and `payout_account_hash`; adds Indian phonetic/Damerau-Levenshtein `name+dob+pin` links (bounded by `MAX_BUCKET_FANOUT = 25` and `MAX_DOB_WINDOW_CHECKS = 200`) and `PIN+IFSC+amount` burst links (`q/kh → k`, `ph → f`, `v/w → b`).
3. **Bipartite pruning & clustering (`src/clustering.py`):** Prunes likely shared kiosks (`device_id` only — never payout accounts), cuts weak soft bridges in `O(V + E)` via iterative Tarjan, protects dense soft burst clusters, and emits score-gated `ring_id` labels.
4. **Graph & temporal features (`src/graph_features.py`, `src/temporal_features.py`):** Bipartite fan-out/fan-in, sparse soft clustering, IDF rarity, past-only (`ts_j <= ts_i`) velocity/burst counts, and batch component aggregates (note: default `run.py` batch mode uses the full input CSV; run `src/replay_eval.py` for strict prefix-causal `ts <= ts_i` evaluation).
5. **Two-channel calibrated scorer (`src/scorer.py`, `src/train_model.py`):** Pure-Python JSON GBDTs (`models/graph_only.json`, `models/graph_plus_temp.json`) trained on disjoint domain-randomized worlds (dropping scale-sensitive raw-ID/INR/clock-hour features), blended with an unsupervised graph anomaly score via noisy-OR and deterministic tie-breaking (`:.14f`).
6. **Analyst Ring View (`src/explainer.py`, `ui/app.py`):** Offline single-screen dashboard with KPI header, scrollable bipartite entity graph, burst timeline, accurate pattern badges (`20/20`), reason bullets, CSP headers, and HTML/JSON XSS escaping.

## Training scripts vs. benchmark (no leakage)

| Script | Role | Used to train `models/*.json`? |
|---|---|---|
| `src/generate_testcases.py` | Produces held-out `testcases/applications.csv` (5,000 rows, 20 rings, 4 families, `seed=42`). | **No** |
| `src/train_corpus.py` | Node 6 standalone 50,000-row corpus generator (`dev/train_50k/`); reuses helper lists/functions from `generate_testcases.py`. | **No** |
| `src/train_model.py` | Trains `models/graph_only.json` & `models/graph_plus_temp.json` from scratch on 7 disjoint synthetic worlds (8,000 train + 2,800 cal rows, disjoint PINs/banks/names, 6 families, `seed=2027`). | **Yes** |

## Verified Results (`testcases/applications.csv`, 5,000 rows, commit `46db658`)

- **Latency Budget:** `< 5.0 s` for 5,000 rows on CPU; observed ~439 ms total (~0.088 ms/application).
- **Ingest ID Policy:** Every unique non-empty/non-sentinel `application_id` appears once in `scores.csv` (even when other fields are malformed); empty/sentinel or duplicate `application_id` rows are skipped/deduplicated canonically (verify against launch-day starter checker if provided).
- **Detection:** `20/20` rings matched (1-to-1 greedy), `Ring-P = 1.000`, `Ring-R = 1.000`, `Ring-F1 = 1.000`, `MeanJaccard = 1.000`, `Recall@2%FPR = 1.0000`, `ROC-AUC = 1.0000`, `PR-AUC = 1.0000`.
- **Explainer Badges:** `20/20` exact pattern classifications (`5` each: `Mule Payout Funnel`, `SIM-Box / Device Farm`, `Synthetic Identity / Name-DOB Jitter`, `Coordinated Velocity Burst`).
- **Leave-One-Family-Out (`--retrain-lofo`):** Strict LOFO (removing near-copies `slow_drip_shared_device` / `two_phone_soft_bridged`) hits `4/5` on `burner_sim_farm` and `5/5` on the other 3 families (`report/results.md`).
- **Stress Suite (`src/stress_eval.py`):** `8/8 PASS` (0% fraud, 10% high-fraud, TZ shift, row shuffle, sentinels, 1-PIN local CSC kiosk pruned, pan-India device farm kept, malformed/empty/1-row CSVs).
- **Tests:** `53/53` unit & regression tests passing (`tests/test_hardening.py` locks down all P0/P1 audit fixes and `scores.csv` ID uniqueness).

> **Honest generalization caveat:** Synthetic `1.000` batch scores measure clean execution on known attack-family concepts—not expected real-world accuracy. Hidden organiser/partner datasets with unseen attack patterns, small shared offices (`6–11` users), dense velocity bursts, sub-₹500 loan bands, or non-RBI IFSC formats will likely score lower. Additionally, strict causal replay (`src/replay_eval.py`) shows `0.6500` Recall@2%FPR (`0.0667` on ring-first arrivals vs. `1.0000` on mid/late arrivals). See `report/assumptions.md` and `report/results.md` for full priors, tables, and limitations.

## Data, models & documentation

- **Synthetic data only:** Zero real or personal customer data. Assumptions, public-source framing, and verification flags live in `report/assumptions.md` and `report/summary.md`.
- **Models:** Self-trained pure-Python JSON GBDTs in `models/` (`graph_only.json`, `graph_plus_temp.json`), zero external pretrained weights or runtime packages.
