# Evaluation Report — Benchmark, LOFO & Adversarial Stress Testing

## 1. Runtime & Latency Budget

- **Target CPU budget:** `< 5.0 seconds` per `5,000` applications (`< 1.0 ms/application`) on a single CPU core, Python 3.11+ standard library only, zero external packages, strictly deterministic.
- **Measured latency (`32` depth-`4` trees, component-intrinsic temporal features):** **`462.5 ms`** (`0.0925 ms/app`) on `5,000` rows — **>10x headroom below budget**.
- **Asymptotic complexity:** `O(V + E)` bipartite bucket pruning, iterative Tarjan bridge cutting, and graph feature extraction; `O(N log N)` causal temporal sorting; bounded soft-matching (`MAX_BUCKET_FANOUT = 25`, `MAX_DOB_WINDOW_CHECKS = 200`, `MAX_BURST_NEIGHBORS = 12`).

## 2. Batch vs. Real-Time Pre-Disbursal Disclosure

- **Strictly causal (past-only) features (`src/temporal_features.py`):** All rolling velocity windows (`15m`, `1h`, `6h`, `24h`) and previous-gap scores strictly enforce `ts_j <= ts_i`. Raw population-density features (`pin_vel_*`, `ifsc_vel_*`, `pin_gap_burst`, `ifsc_gap_burst`) are **excluded from GBDT splits** so dense city datasets never inflate isolated borrowers.
- **Batch-window graph context (`run.py`):** In the competition's offline 90-day CSV scoring mode, entity buckets (`device_id`, `sim_hash`, `payout_account_hash`), kiosk pruning checks, component topology, and dataset IDF tie-breakers are computed over the full submitted batch.
- **Production pre-disbursal implication:** In live online disbursal, only applications up to `ts_i` exist in the graph, so the first 1–2 applications of a brand-new ring will score lower until corroborating applications arrive (mitigated via a short pre-disbursal hold window or streaming graph re-evaluation before payout release).
- **Measured past-only replay (`src/replay_eval.py`, 15-day checkpoints `15, 30, 45, 60, 75, 90` on Tier 2–4 `testcases/`):**
  - Batch (full 90d): `R@2%FPR = 0.9262`, `ROC-AUC = 0.9617`, `PR-AUC = 0.9377`
  - Past-only Replay (`ts <= cutoff`): `R@2%FPR = 0.9225`, `ROC-AUC = 0.9574`, `PR-AUC = 0.9299` (**`-0.0037`** delta)
  - Score shifts `> 0.10`: **`19 / 5,000`** (`pos = 1/271`, `neg = 18/4,729`), `mean_abs_diff = 0.0021`, `max_abs_diff = 0.9840` (early kiosk/family rows before later applications arrive).

## 3. Harder 7-Family Tier 2–4 Benchmark (`testcases/applications.csv`, 5,000 rows, 90-day window)

Includes `21` rings (`271` ring members = `5.42%`) across `7` attack families using strictly disjoint **Tier 2–4 PIN codes** (`35` test PINs vs `40` train PINs, `0` overlap) plus realistic honest look-alikes: `12` household pairs, `10` honest families (size `4–6`), `3` calm small shops (`6–9`), `2` single-PIN local cyber-cafés (`22–28`), `2` daytime salary-day spikes (`16–20`), and `4` common-name clusters. **Zero benign rows (`0/4,729`) were falsely ringed, and `Ring-P = 1.000` (`pred=18`, `matched=18`).**

| Attack Family | Ring Count | Model ON Matched | Ring Recall | Mean Best Jaccard | True LOFO Holdout (`--retrain-lofo`) | Known Behaviour / Honest Misses |
|---|---:|---:|---:|---:|---:|---|
| `burner_sim_farm` | 3 | `3/3` | `1.000` | `1.000` | `3/3` (`rec=1.000`, `j=1.000`, `R@2%=0.9185`) | Strong hard device + SIM-rotation + bridge payout signal. |
| `mule_payout_funnel` | 3 | `3/3` | `1.000` | `1.000` | `3/3` (`rec=1.000`, `j=1.000`, `R@2%=0.9185`) | Highest-priority shared payout funnel; never kiosk-pruned. |
| `synthetic_identity_jitter` | 3 | `3/3` | `1.000` | `1.000` | **`0/3`** (`rec=0.000`, `j=0.000`, `R@2%=0.9185`) | Caught cleanly when trained on identity-jitter graphs; **honest LOFO miss** when held out because soft-only components stay below the hard-anomaly rescue floor (`0.50`). |
| `coordinated_velocity_burst` | 3 | `3/3` | `1.000` | `1.000` | **`0/3`** (`rec=0.000`, `j=0.000`, `R@2%=0.9185`) | Caught cleanly when trained with component burst signals; **honest LOFO miss** without seeing burst trees (raw PIN/IFSC density intentionally excluded to protect dense cities like **U1**). |
| `scattered_pin_device_farm` | 3 | `3/3` | `1.000` | `1.000` | `3/3` (`rec=1.000`, `j=1.000`, `R@2%=0.9185`) | Rescued even unseen under LOFO via confidence-scaled noisy-OR (`s_unsup = 0.75`). |
| `slow_mule_payout_funnel` | 3 | `3/3` | `1.000` | `1.000` | `3/3` (`rec=1.000`, `j=1.000`, `R@2%=0.9111`) | Slow 45–65d mule payout reuse; never pruned, ranks above calm family devices. |
| `varied_amount_burst` | 3 | **`0/3`** | **`0.000`** | **`0.000`** | **`0/3`** (`rec=0.000`, `j=0.000`, `R@2%=0.8852`) | **Honest miss:** zero shared hard IDs + varied ₹7k–₹27k amounts do not form strong links. We refuse to overfit clock-hour or widen amount bands because doing so floods false positives on dense cities (**U1**) and salary-day spikes (**S7**). |
| **Overall (`testcases/`)** | **21** | **`18/21` (`pred=18`)** | **`0.857`** | **`0.857`** | **`Ring-P=1.000`, `Ring-F1=0.923`, `R@2%FPR=0.9262`, `ROC-AUC=0.9617`, `PR-AUC=0.9377`** | **`0` benign rows falsely ringed; `0` fragmented false rings.** |

## 4. 17 Adversarial & Unseen Stress Scenarios (`S1–S7` + `U1–U10`) — Zero False Rings

| Scenario | Description | Result (Model ON) | Status |
|---|---|---:|---|
| **S1** | 1 device, 25 apps/60d, scattered pan-India PINs | `25/25` ringed, `R@2%=1.000` (`f_med=0.998`) | PASS |
| **S2** | 30 honest walk-ins, 1-PIN local cyber cafe, 60d | `0/30` FP ringed (`p98=0.001`) | PASS |
| **S3** | 30 honest families × 5 apps (150 rows), 14d apart | `0/150` FP ringed (`m=1` drops `p98`: `0.115 → 0.042`) | PASS |
| **S4** | S3 families + 20 size-2 payout-pair frauds (40 rows) | `0/40` ringed (`min_size=3`), **`R@2%=1.000`** (`0.995` vs `0.042`) | PASS (ranking) |
| **S5** | 4 bursts × 12 apps, zero shared IDs, varied ₹7k–₹27k | `0/48` ringed, `R@2%=0.854` (`0` FP) | Honest partial |
| **S6** | Slow mule payout, 12 apps/60d | `12/12` ringed, `R@2%=1.000` (`f_med=0.997`) | PASS |
| **S7** | Salary-day spike: 20 honest, same PIN/IFSC/₹20k, 2h | `0/20` FP ringed (`p98=0.001`) | PASS |
| **U1** | Dense city: 2,000 **honest** apps in only **3 PINs / 6 IFSCs** (30d) | **`0/2,000` FP ringed** (`bg_p98: 0.995 → 0.297`, `>=0.50: 709 → 0` loners!) | PASS |
| **U2** | Rotating 3-dev, 1-SIM slow ring (20 apps/45d) | `20/20` ringed, `R@2%=1.000` (`f_med=0.989`) | PASS |
| **U3** | Synthetic-ID with 0–108d DOB drift (>45d cap) | `10/10` ringed, `R@2%=1.000` (`f_med=0.990`) | PASS |
| **U4** | 1,500 honest sub-₹500 micro-loans | `0/1,500` FP ringed (`bg_p98=0.001`) | PASS |
| **U5** | Big 50-app 2-mule payout funnel (20d) | `50/50` ringed, `R@2%=1.000` (`f_med=0.997`) | PASS |
| **U6** | Non-RBI fake IFSC (`BANK007`) burst, no shared IDs | `0/10` ringed (`0` FP; strict RBI IFSC regex) | Honest miss |
| **U7** | 15 honest coworkers, 1-PIN office device, 60d | `0/15` FP ringed (`bg_p98=0.001`) | PASS |
| **U8** | 10 honest families (10d) vs 10 dev-farms (15m) | `60/60` farms, `0/60` families, `R@2%=1.000` (`bg_p98=0.046`) | PASS |
| **U9** | 10 tiny 3-app payout rings (21d) | `30/30` ringed, `R@2%=1.000` (`f_med=0.976`) | PASS |
| **U10** | 2-dev, 16 apps, 4h apart, NO bridge payout | `16/16` ringed, `R@2%=1.000` (`f_med=0.911`) | PASS |

## 5. Fundamental Remaining Blind Spots

1. **Same-PIN slow-drip farm with unrelated identities & unique payouts:** Indistinguishable from a 1-PIN local CSC kiosk under the 11 allowed fields.
2. **Size-2 fraud pairs (`ring_id` vs. `fraud_score`):** Caught by `fraud_score` (`Recall@2%FPR = 1.000`), omitted from `ring_id` (`min_ring_size = 3`).
3. **Pure circumstantial bursts (`S5` / `varied_amount_burst`):** Any rule aggressive enough to ring 12 unlinked varied-amount applicants spikes false rings on dense city datasets (**U1**) and salary-day spikes (**S7**).
4. **Non-RBI synthetic IFSC formats (`U6`):** Safely nulled to prevent false merges on malformed data, trading recall on non-standard IFSC bursts.
