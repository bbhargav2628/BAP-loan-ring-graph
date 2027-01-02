# Evaluation Report — Benchmark, LOFO & Adversarial Stress Testing

## 1. Runtime & Latency Budget

- **Target CPU budget:** `< 5.0 seconds` per `5,000` applications (`< 1.0 ms/application`) on a single CPU core, Python 3.11+ standard library only, zero external packages, strictly deterministic.
- **Measured latency (`HEAD` after Part A+B, `32` depth-`4` trees):** **`543.9 ms`** (`0.1088 ms/app`) on `5,000` rows — **>9x headroom below budget**.
- **Asymptotic complexity:** `O(V + E)` bipartite bucket pruning, iterative Tarjan bridge cutting, and graph feature extraction; `O(N log N)` causal temporal sorting; bounded soft-matching (`MAX_BUCKET_FANOUT = 25`, `MAX_DOB_WINDOW_CHECKS = 200`, `MAX_BURST_NEIGHBORS = 12`).

## 2. Batch vs. Real-Time Pre-Disbursal Disclosure

- **Strictly causal (past-only) features (`src/temporal_features.py`):** All rolling velocity windows (`15m`, `1h`, `6h`, `24h`) and previous-gap scores strictly enforce `ts_j <= ts_i`, so later submissions never leak backward into an earlier row's velocity count.
- **Batch-window graph context (`run.py`):** In the competition's offline 90-day CSV scoring mode, entity buckets (`device_id`, `sim_hash`, `payout_account_hash`), kiosk pruning checks, component topology (`comp_size`, `comp_span_hours`, `device_peak_24h_count`), and dataset IDF tie-breakers are computed over the full submitted batch.
- **Production pre-disbursal implication:** In live online disbursal, only applications up to `ts_i` exist in the graph, so the first 1–2 applications of a brand-new ring will score lower until corroborating applications arrive (mitigated in production via a short pre-disbursal hold window or streaming graph re-evaluation before payout release).

## 3. Harder 7-Family Benchmark (`testcases/applications.csv`, 5,000 rows, 90-day window)

Includes `21` rings (`270` ring members = `5.40%`) across `7` attack families plus realistic honest look-alikes: `12` household pairs, `10` honest families (size `4–6`), `3` calm small shops (`6–9`), `2` single-PIN local cyber-cafes (`22–28`), `2` daytime salary-day spikes (`16–20`), and `4` common-name clusters. **Zero benign rows (`0/4,730`) were falsely placed in a ring.**

| Attack Family | Ring Count | Model ON Matched | Ring Recall | Mean Best Jaccard | True LOFO Holdout (`--retrain-lofo`) | Known Behaviour / Honest Misses |
|---|---:|---:|---:|---:|---:|---|
| `burner_sim_farm` | 3 | `3/3` | `1.000` | `1.000` | `3/3` (`rec=1.000`, `j=1.000`, `R@2%=0.9926`) | Strong hard device + SIM-rotation + bridge payout signal. |
| `mule_payout_funnel` | 3 | `3/3` | `1.000` | `1.000` | `3/3` (`rec=1.000`, `j=1.000`, `R@2%=0.9926`) | Highest-priority shared payout funnel; never kiosk-pruned. |
| `synthetic_identity_jitter` | 3 | `3/3` | `1.000` | `1.000` | `3/3` (`rec=1.000`, `j=1.000`, `R@2%=0.9926`) | Caught via Indian phonetic + DOB-window `name_dob_pin` soft links. |
| `coordinated_velocity_burst` | 3 | `3/3` | `1.000` | `1.000` | **`1/3`** (`rec=0.333`, `j=0.333`, `R@2%=0.9926`) | Caught when trained on burst motifs; **partial miss under LOFO** because without seeing burst trees, 2/3 rings fall just under the ring gate while still ranking inside top 2% FPR. |
| `scattered_pin_device_farm` | 3 | `3/3` | `1.000` | `1.000` | **`0/3`** (`rec=0.000`, `j=0.000`, `R@2%=0.9926`) | Caught when trained on slow scattered-PIN farms; **honest LOFO ring miss** (`0/3` ringed without seeing slow-farm examples, though still ranked inside top 2% FPR). |
| `slow_mule_payout_funnel` | 3 | `3/3` | `1.000` | `1.000` | `3/3` (`rec=1.000`, `j=1.000`, `R@2%=0.9926`) | Slow 45–65d mule payout reuse; never pruned, ranks above calm family devices. |
| `varied_amount_burst` | 3 | **`0/3`** | **`0.000`** | **`0.083`** | **`0/3`** (`rec=0.000`, `j=0.083`, `R@2%=0.9074`) | **Honest miss:** zero shared hard IDs + varied ₹7k–₹27k amounts fragment into two 3-row clusters (`R003`, `R020`, Jaccard < 0.50, causing `pred=20` / `Ring-P=0.900`). We refuse to overfit clock-hour or widen amount bands because doing so spikes false positives on busy honest branches. |
| **Overall (`testcases/`)** | **21** | **`18/21` (`pred=20`)** | **`0.857`** | **`0.869`** | **`Ring-P=0.900`, `Ring-F1=0.878`, `R@2%FPR=0.9926`, `ROC-AUC=0.9957`, `PR-AUC=0.9934`** | **`0` benign rows falsely ringed.** Two unmatched predictions (`R003`, `R020`) are 3-row fragments of `varied_amount_burst`. |

## 4. Unseen Adversarial Stress Scenarios (`S1–S7`): Baseline vs. Upgraded Detector

Measured on synthetic adversarial scenarios outside `train_model.py` and `testcases/`:

| Scenario | Description | `HEAD 8e4d111` (Before) | After Part A+B Model OFF (`s_unsup`) | After Part A+B Model ON (Retrained GBDT) | Honest Assessment |
|---|---|---:|---:|---:|---|
| **S1** | 1 device, 25 apps/60d, scattered pan-India PINs, unique payouts/names | `0/25` ringed (`f_med=0.021`, pruned) | `25/25` ringed, `R@2%=1.000` (`f_med=0.749`) | **`25/25` ringed, `R@2%=1.000` (`f_med=0.999`)** | Fixed by flipping kiosk geo check to require local PIN-3 dominance (`>= 0.60`). |
| **S2** | 30 honest walk-ins, 1-PIN local cyber cafe, 60d | `30/30` FP ringed | `0/30` FP ringed (`p98=0.000`) | **`0/30` FP ringed (`p98=0.000`)** | Fixed: pruned cleanly as a local 1-PIN kiosk while rejecting same-PIN synthetic-ID rings via DOB/phonetic diversity checks. |
| **S3** | 30 honest families × 5 apps (150 rows), shared phone 14d apart | ON: `0/150` ringed (`150/150 > p98`); OFF: `150/150` FP | `0/150` ringed (`p98=0.115`) | **`0/150` ringed (`p98=0.067`, lower than OFF)** | Fixed: uncorroborated calm single-PIN shared devices are damped in both `s_unsup` and GBDT. |
| **S4** | S3 families + 20 size-2 fraud payout pairs (40 rows, unrelated names/devs/PINs) | `0/40` ringed, **`R@2%=0.000`** (`0.054` vs `0.220`) | `0/40` ringed, `R@2%=1.000` (`0.457` vs `0.115`) | **`0/40` ringed, `R@2%=1.000` (`f_min=0.994` vs `p98=0.067`)** | **Ranking fixed; ring miss by design:** payout pairs decisively outrank 5-person families by `+0.927` margin for `Recall@2%FPR`, while staying un-ringed because `min_ring_size = 3`. |
| **S5** | 4 bursts × 12 apps, zero shared IDs, varied amounts ₹7k–₹27k | `19/48` ringed, `R@2%=0.854` | lower un-ringed baseline | **`19/48` ringed, `R@2%=1.000` (`f_med=0.989`, `0` FP)** | **Partial ring recall (honest miss on 29/48 unlinked singletons):** GBDT lifts `R@2%` to `1.000` on amount-band clusters without flooding salary-day spikes (**S7**). |
| **S6** | Slow mule payout, 12 apps/60d | `12/12` ringed, `R@2%=1.000` | `12/12` ringed, `R@2%=1.000` | **`12/12` ringed, `R@2%=1.000` (`f_med=0.996`)** | Payout buckets are never kiosk-pruned; remains fully detected. |
| **S7** | Salary-day spike: 20 honest borrowers, same PIN/IFSC/₹20k in 2h, unique IDs | `20/20` FP ringed | `0/20` FP ringed | **`0/20` FP ringed (`p98=0.000`)** | Fixed: pure circumstantial bursts are discounted and trained as hard negatives. |

## 5. Fundamental Remaining Blind Spots

1. **Same-PIN slow-drip farm with unrelated identities & unique payouts:** If an operator runs 15+ unique real/stolen identities from one PIN on one device at `< 25%` 24h velocity with unique bank accounts, it is information-theoretically identical to a 1-PIN local CSC kiosk under the 11 allowed fields.
2. **Size-2 fraud pairs (`ring_id` vs. `fraud_score`):** Caught by `fraud_score` (`Recall@2%FPR = 1.000`), intentionally omitted from `ring_id` because the ring definition requires `>= 3` members.
3. **Cross-city households:** Two legitimate borrowers living in different PIN zones sharing one device remain elevated (by design, to catch scattered-PIN farms like **S1**).
4. **Pure circumstantial bursts (`S5` / `varied_amount_burst`):** Any rule aggressive enough to cluster all 12 unlinked varied-amount applicants into a ring risks mass false positives on legitimate branch traffic (**S7**).
