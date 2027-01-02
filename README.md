# PS-02 · One Person, Many Phones

Team ID: TB-___

## How to run

Zero third-party runtime dependencies (Python 3.11+ standard library only, CPU-only, deterministic).
**Latency budget:** `< 5.0 s` per `5,000` applications (`< 1.0 ms/app`) on a single CPU core. Measured: **`462.5 ms`** (`0.0925 ms/app`) on `5,000` rows, and **`6.96 s`** (`0.1392 ms/app`) on `50,000` rows.

```bash
# Score applications (writes application_id, fraud_score, ring_id)
python run.py --input testcases/applications.csv --output scores.csv

# Export plain-English ring dossiers
python src/explainer.py --input testcases/applications.csv --scores scores.csv --output report/explain.json

# Launch the 30-second Analyst Ring View UI (or export standalone offline HTML)
python ui/app.py --input testcases/applications.csv --scores scores.csv
python ui/app.py --input testcases/applications.csv --scores scores.csv --static-out report/ring_view.html

# Retrain shipped JSON GBDT models on disjoint domain-randomized worlds
python src/train_model.py --out-dir models --seed 2027

# Optional: standalone 50k corpus generator (Node 6; NOT used to train models/*.json)
python src/train_corpus.py --rows 50000 --out-dir dev/train_50k

# Verify
python -m unittest discover -s tests -v
python src/lofo_eval.py --retrain-lofo
python src/stress_eval.py
python src/replay_eval.py
```

## What we built

A pre-disbursal, compliant loan fraud-ring detector using strictly the 11 published application fields (`application_id`, `ts`, `name`, `dob`, `pin_code`, `device_id`, `sim_hash`, `payout_account_hash`, `ifsc`, `amount`, `channel` — no contacts, call logs, or SMS):

1. **Defensive ingest (`run.py`):** Masks sentinels, normalizes float PINs (`"560001.0"`) and Indian `DD/MM/YYYY` DOBs, nulls regex-invalid India Post `pin_code` / RBI `ifsc`, rejects non-positive/non-finite amounts, normalizes ISO/IST timestamps to UTC, and sorts/deduplicates canonically for shuffle invariance.
2. **Hard & soft entity resolution (`src/entity_resolution.py`):** Links shared `device_id`, `sim_hash`, and `payout_account_hash`; adds bounded Indian phonetic / Damerau-Levenshtein `name+dob+pin` links (`MAX_BUCKET_FANOUT = 25`, `MAX_DOB_WINDOW_CHECKS = 200`) and `PIN+IFSC+amount` burst links.
3. **Local kiosk pruning & clustering (`src/clustering.py`):** Prunes likely local single-district cafés (`KIOSK_MIN_PIN3_DOMINANCE = 0.60`, dispersed DOBs, phonetic diversity; **never** applied to payout accounts), keeps scattered-PIN remote device farms active, cuts weak soft bridges via iterative `O(V + E)` Tarjan, and emits score-gated `ring_id` labels.
4. **Graph & causal temporal features (`src/graph_features.py`, `src/temporal_features.py`):** `51` graph features + `32` past-only temporal features (`83` fused). All `10` raw PIN/IFSC background-density features are **excluded from GBDT splits** so dense cities never trigger false scores on isolated borrowers.
5. **Evidence-ranked calibrated scorer (`src/scorer.py`, `src/train_model.py`):** Shared payout accounts rank above corroborated shared devices and calm family phones. Pure-Python JSON GBDTs (`models/graph_only.json`: `48` features; `models/graph_plus_temp.json`: `65` features; `32` depth-`4` trees, Platt-calibrated, `beta = 0.35`) blend via confidence-scaled noisy-OR (strong hard anomalies `s_unsup > 0.50` cannot be suppressed by conservative models).
6. **30-Second Analyst Ring View (`src/explainer.py`, `ui/app.py`):** Plain-English verdict headline, `Hold for review` / `Escalate` suggestion badge, strongest-link highlighting, collapsed burst summary, honest counter-signals, collapsible ER rule summary, risk/exposure sort, CSP headers, and full HTML/JSON XSS escaping.

## Training scripts vs. benchmark (no leakage)

| Script | Role | Used to train `models/*.json`? |
|---|---|---|
| `src/generate_testcases.py` | Produces held-out `testcases/applications.csv` (5,000 rows, 21 rings, 7 families, `seed=42`). | **No** |
| `src/train_corpus.py` | Node 6 standalone 50,000-row corpus generator (used for scale testing). | **No** |
| `src/train_model.py` | Trains `models/graph_only.json` & `models/graph_plus_temp.json` from scratch on 8 disjoint synthetic worlds (10,400 train + 3,200 cal rows, disjoint PINs/banks/names, harder look-alikes, `seed=2027`). | **Yes** |

## Verified Results

- **Harder 7-family Tier 2–4 benchmark (`testcases/`, 5,000 rows, 5.42% fraud, zero PIN overlap with train):** `18/21` rings (`pred=18`, **`Ring-P = 1.000`**, `Ring-R = 0.857`, `Ring-F1 = 0.923`, `MeanJaccard = 0.857`, **`Recall@2%FPR = 0.9262`**, `ROC-AUC = 0.9617`, `PR-AUC = 0.9377`), **`0/4,729` benign rows ringed**. Honest miss: `varied_amount_burst` (`0/3`).
- **Past-only replay (`src/replay_eval.py`, 15d checkpoints):** `R@2%FPR = 0.9225` (`-0.0037` vs batch; `19/5,000` rows shifted `> 0.10`, `mean_abs_diff = 0.0021`).
- **True Leave-One-Family-Out (`--retrain-lofo`):** `3/3` on `burner_sim_farm`, `mule_payout_funnel`, `slow_mule_payout_funnel`, and `scattered_pin_device_farm`; honest `0/3` misses on soft-only `synthetic_identity_jitter`, `coordinated_velocity_burst`, and `varied_amount_burst`.
- **17 Adversarial / Unseen Scenarios (`S1–S7` + `U1–U10`):** **`0` false rings across all 17 scenarios** (details in `report/evaluation.md`), including dense 3-PIN city (`U1`: `0/2,000` FP), 1-PIN café (`S2`), honest families (`S3`), salary-day spikes (`S7`), payout pairs (`S4`: `R@2% = 1.000`), and slow scattered-PIN farms (`S1`: `25/25`).
- **50,000-row scale test:** `6.96 s` (`0.1392 ms/app`), `250/250` rings (`Ring-R = 1.000`, `Ring-P = 0.909`, `R@2%FPR = 1.0000`).
- **Unit & stress suites:** `55/55` unit/regression tests OK · `8/8` `stress_eval.py` checks PASS.

## Documentation & references

- [report/assumptions.md](report/assumptions.md) — Verified RBI/Google Play/FACE/literature URLs, generator priors, and feature reconciliation.
- [report/evaluation.md](report/evaluation.md) — Full per-family, LOFO, adversarial, latency, and batch-vs-replay results.
- [report/summary.md](report/summary.md) — Executive summary (<= 150 words).
- [report/demo_script.md](report/demo_script.md) — 3–5 minute demo walkthrough script.
- **Synthetic data only:** Zero real or personal customer data. No external pretrained weights or runtime packages.
