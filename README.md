# PS-02 · One Person, Many Phones

Team ID: TB-___

## How to run

Zero third-party runtime dependencies (Python 3.11+ standard library only, CPU-only, deterministic).

```bash
# Score applications (writes application_id, fraud_score, ring_id)
python run.py --input applications.csv --output scores.csv

# Launch the 30-second Analyst Ring View UI (or export standalone HTML)
python ui/app.py --input applications.csv --scores scores.csv
python ui/app.py --input applications.csv --scores scores.csv --static-out report/ring_view.html

# Export human-readable ring reason codes
python src/explainer.py --input applications.csv --scores scores.csv --output report/explain.json

# Retrain JSON GBDT models on disjoint domain-randomized synthetic worlds
python src/train_model.py --out-dir models --seed 2027

# Verify
python -m unittest discover -s tests -v
python src/lofo_eval.py --retrain-lofo
python src/stress_eval.py
```

## What we built

A pre-disbursal, compliant loan fraud ring detector using only the 11 published application fields (`application_id`, `ts`, `name`, `dob`, `pin_code`, `device_id`, `sim_hash`, `payout_account_hash`, `ifsc`, `amount`, `channel` — no contacts, call logs, or SMS):

1. **Defensive ingest (`run.py`):** Masks placeholder sentinels, nulls regex-invalid `pin_code`/`ifsc`, rejects non-positive/non-finite amounts, and sorts/deduplicates canonically for strict shuffle invariance.
2. **Hard & soft entity resolution (`src/entity_resolution.py`):** Links shared `device_id`, `sim_hash`, and `payout_account_hash`; adds soft phonetic/Damerau-Levenshtein `name+dob+pin` and `PIN+IFSC+amount` burst links with Indian transliteration folding (`q/kh -> k`, `ph -> f`, etc.).
3. **Bipartite pruning & clustering (`src/clustering.py`):** Identifies benign shared kiosks (never applied to payout accounts), prunes weak soft bridges in `O(V + E)` via iterative Tarjan, protects dense burst clusters, and emits score-gated `ring_id` labels.
4. **Graph & causal temporal features (`src/graph_features.py`, `src/temporal_features.py`):** Bipartite fan-out/fan-in, sparse soft clustering, IDF rarity, and order-independent past-only velocity/burst features.
5. **Two-channel calibrated scorer (`src/scorer.py`, `src/train_model.py`):** Pure-Python JSON GBDTs (`models/graph_only.json`, `models/graph_plus_temp.json`) trained on disjoint domain-randomized synthetic worlds (excluding scale-sensitive raw-ID/INR features), blended with an unsupervised graph anomaly channel via noisy-OR and deterministic tie-breaking.
6. **Analyst Ring View (`src/explainer.py`, `ui/app.py`):** Single-screen offline dashboard with bipartite entity graph, burst timeline, reason codes, CSP headers, and full HTML/JSON XSS escaping.

## Verified Results (`testcases/applications.csv`, 5,000 rows)

- **Latency:** ~435 ms total (~0.087 ms/application) on CPU.
- **Detection:** `20/20` rings matched (1-to-1 greedy), `Ring-P = 1.000`, `Ring-R = 1.000`, `Ring-F1 = 1.000`, `MeanJaccard = 1.000`, `Recall@2%FPR = 1.0000`, `ROC-AUC = 1.0000`, `PR-AUC = 1.0000`.
- **True Leave-One-Family-Out (`--retrain-lofo`):** `5/5` (`recall=1.000`, `j=1.000`, `Recall@2%FPR=1.0000`) on each held-out family.
- **Stress Suite (`src/stress_eval.py`):** `7/7 PASS` (0% fraud, 10% high-fraud, TZ shift, row shuffle, sentinels, benign kiosk, malformed/empty/1-row CSVs).
- **Tests:** `43/43` unit & regression tests passing.

## Data, models and tools used

- **Synthetic data only** — zero real or personal customer data. Regional PIN-to-IFSC groupings modeled after public India Post / RBI IFSC structure; burst and bipartite ring motifs inspired by PaySim / AMLSim literature.
- **Models:** Self-trained pure-Python JSON GBDTs in `models/` (`src/train_model.py`), no external pretrained weights or runtime packages.
