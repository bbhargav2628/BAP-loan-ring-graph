# Synthetic Data, Entity-Resolution & Evaluation Assumptions

> **Compliance & Privacy Notice:** Zero real borrower records, personal PII, or proprietary lender datasets are used anywhere in this repository. All identifiers (`device_id`, `sim_hash`, `payout_account_hash`) are deterministic salted SHA-256 hex stubs generated synthetically.

## 1. Field Scope & Regulatory Boundary

Inference (`run.py`) accepts strictly the 11 published application fields:
`application_id`, `ts`, `name`, `dob`, `pin_code`, `device_id`, `sim_hash`, `payout_account_hash`, `ifsc`, `amount`, `channel`.
Contacts, call logs, SMS content, installed-app lists, and media/files are never ingested or derived.

- **Reserve Bank of India (Digital Lending) Directions, 2025** — `RBI/2025-26/36` (`DOR.STR.REC.19/21.07.001/2025-26`), issued **8 May 2025**: consolidates digital lending rules including direct disbursal into the borrower's bank account (making payout-account reuse the hardest identifier for a ring to hide) and strict data-minimization expectations.
  - Official RBI Master Directions: https://www.rbi.org.in/Scripts/BS_ViewMasCirculardetails.aspx?id=12848
  - Official Press Release: https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=58890
- **Google Play Personal Loans & Financial Services Policies**: Personal loan apps are prohibited from accessing sensitive device permissions such as contacts, photos, videos, external storage, and call logs.
  - Personal Loans / Restricted Permissions: https://support.google.com/googleplay/android-developer/answer/9876821
  - Financial Services Policy: https://support.google.com/googleplay/android-developer/answer/10858702
  - Permissions Policy: https://support.google.com/googleplay/android-developer/answer/9047303
- **RBI Indian Financial System Code (IFSC) Format**: Validated with `^[A-Z]{4}0[A-Z0-9]{6}$` (4-letter bank code, reserved `0` in position 5, 6-character branch code).
  - Official RBI IFSC Portal: https://m.rbi.org.in/Scripts/IFSCDetails.aspx
  - Official NEFT Branch Data: https://rbi.org.in/Scripts/bs_viewcontent.aspx?Id=2009
- **India Post Postal Index Number (PIN) Format**: Validated with `^[1-9][0-9]{5}$` (6 digits; leading digit `1–9` for India's 8 geographic zones + Army Postal Service zone `9`, rejecting `0`-prefixed placeholders). Float-formatted exports (`"560001.0"`) are normalized to `"560001"` before validation.
- **Missing / sentinel masking**: Common placeholders (`""`, `"null"`, `"none"`, `"na"`, `"n/a"`, `"nan"`, `"nil"`, `"unknown"`, `"undef"`, `"undefined"`, `"-"`, `"--"`, `"0"`, `"0000"`), regex-invalid PIN/IFSC values, and non-positive/non-finite amounts are nulled prior to linking so unrelated rows never merge on missing data.

## 2. Synthetic Generator Assumptions & Base-Rate Priors

The repository contains three distinct synthetic data paths (kept intentionally separate):

| File | Purpose | Seed / Size | Overlap |
|---|---|---|---|
| `src/generate_testcases.py` | Held-out evaluation benchmark (`testcases/applications.csv`) | `seed=42`, `5,000` rows, 90-day window (`2026-09-01` to `2026-11-29`) | Benchmark only; never read by `src/train_model.py` |
| `src/train_corpus.py` | Standalone 50k synthetic corpus generator (Node 6, used for scale testing) | `seed=20260901`, `50,000` rows | Imports helper lists/functions from `generate_testcases.py`; **not** used to train `models/*.json` |
| `src/train_model.py` | Trains shipped `models/graph_only.json` & `models/graph_plus_temp.json` | `seed=2027`, `10,400` train + `3,200` cal rows across 8 worlds | Disjoint regional PIN/bank priors (`8` regions, `40` PINs) and disjoint name lists; `8` ring families + size-2 payout-pair fraud + harder honest look-alikes |

### Key Parameter Priors

| Dimension | Implemented Value | Source / Rationale & Caveat |
|---|---|---|
| **Fraud ring share** | `5.40%` (`270/5,000`, `21` rings across `7` families) in `testcases/`; `0%–10%` sweep in `train_model.py` | **Design choice inside the competition's 2%–10% label rule**, not a cited real-world application-fraud base rate (no single authoritative public Indian digital-loan application-fraud base rate is cited). |
| **Loan amounts** | Discrete tiers INR `1,000–50,000` (`testcases/`); `train_model.py` adds continuous `INR 1,500–48,500` | Centered near the **FACE / CRIF High Mark Q1 FY27 (Apr–Jun 2026)** digital NBFC personal-loan average ticket of **₹18,802** (scope: digital NBFCs only; traditional NBFCs and banks are larger): https://faceofindia.org/wp-content/uploads/2026/09/Digital-Personal-Loans_-Q1FY26-27.pdf |
| **Time window** | `89` offset days (`<= 90` calendar days); UTC/ISO normalization (`+05:30` IST and `Z` handled identically); Indian `DD/MM/YYYY` & `DD-MM-YYYY` DOBs supported | Matches the 90-day evaluation window. Naive timestamps are treated as UTC. |
| **Channel mix** | `android` 82%, `ios` 11%, `web` 7% (`testcases/`) | Directional mobile-first modeling assumption (unsourced exact OS percentage). |
| **Time-of-day pattern** | `88%` benign apps `08:00–22:59`; burst rings skewed `01:00–05:59` | Modeling assumption. Clock-hour features (`odd_hour_utc`, `comp_odd_hour_ratio`) are **excluded** from GBDT splits so models cannot memorize timestamp quirks. |
| **Applicant DOB & age** | Ages `21–58`, days `1–28`; jitter shifts `-45` to `+30` days in synthetic-ID attacks | Standard adult lending band; day `29–31` omitted for calendar simplicity. |
| **Benign hard negatives** | `12` household pairs (same phone, weeks apart), `10` honest families (size `4–6`), `3` calm small shops (`6–9`), `2` single-PIN local cyber-cafés (`22–28`), `2` daytime salary-day spikes (`16–20`), `4` common-name clusters | Tests resistance against realistic Indian shared-device and busy-branch look-alikes. |

## 3. Literature-Inspired Graph & Attack Motifs

No external datasets or code were copied; attack topologies are conceptually inspired by public financial-crime simulation literature:

- **PaySim** (Lopez-Rojas, Elmir & Axelsson, *EMSS 2016*): synthetic mobile-money simulator motivating aggregate velocity/burst simulation without exposing customer logs.
  - Paper: https://www.diva-portal.org/smash/record.jsf?pid=diva2:1063385
  - Code: https://github.com/EdgarLopezPhD/PaySim
- **AMLworld** (Altman et al., *NeurIPS 2023 Datasets & Benchmarks*, `arXiv:2306.16424`): realistic synthetic multi-bank AML transaction graphs.
  - Paper: https://arxiv.org/abs/2306.16424
- **IBM AMLSim**: synthetic graph motifs — fan-in (**mule payout funnel**), fan-out (**burner SIM / device farm**), chains, and coordinated bursts.
  - Code: https://github.com/IBM/AMLSim
- **Elliptic** (Weber et al., *2019*, `arXiv:1908.02591`): temporal illicit-entity graph benchmarking motivating causal past-only features and structural topology over raw ID memorization.
  - Paper: https://arxiv.org/abs/1908.02591

## 4. Entity-Resolution, Pruning & Scoring Rules

- **Indian phonetic transliteration & typo matching (`src/entity_resolution.py`):** Folds `q→k` before digraphs (`sh→s`, `ch→c`, `ph→f`, `gh→g`, `kh→k`, `th→t`, `dh→d`, `bh→b`, `jh→j`, `aa→a`, `ee→i`, `oo→u`, `v/w→b`, `z→j`, `y→i`), collapses repeats, keeps consonant skeleton. Bounded Damerau-Levenshtein requires `edit_dist <= 2` and `similarity >= 0.75`, within same `pin_code` and `|DOB gap| <= 45` days (`MAX_BUCKET_FANOUT = 25` matches, `MAX_DOB_WINDOW_CHECKS = 200` comparisons per anchor).
- **Coordinated burst edges (`src/entity_resolution.py`):** Pairs sharing `(pin_code, ifsc, round(amount / 1000))` within `120` min (`weight = 0.78` if `<= 30` min, else `0.62`), capped at `12` forward neighbors; non-positive and non-finite amounts excluded.
- **Local kiosk vs. scattered-PIN farm pruning (`src/clustering.py`):** Applied **only** to `device_id` buckets — **never** `payout_account_hash`. A device is pruned as a benign local kiosk/café only when ALL hold: size `>= 12`, span `> 14` days, peak 24h share `< 0.25`, unique payout ratio `>= 0.85`, unique `(name, dob)` ratio `>= 0.85`, **local postal-district concentration `KIOSK_MIN_PIN3_DOMINANCE = 0.60`** (rejects remote pan-India scattered-PIN device farms), **90-day DOB cluster `< 0.40`**, and **phonetic name diversity `>= 0.70`** (rejects same-PIN slow-drip synthetic-ID jitter rings).
- **Evidence hierarchy (`src/scorer.py`):** `s_hard` combines four explicit channels: **shared payout account** (highest priority; even size-2 pairs are never household-damped) > **shared SIM** > **shared device** (damped to `0.18×` unless corroborated by burst timing, scattered PINs, identity repetition, or shared payout) > **multi-anchor overlap**. Pure circumstantial bursts (zero hard links and zero `name_dob_pin` links) receive a `0.55` discount.
- **Calibrated JSON GBDT + confidence-scaled noisy-OR (`src/scorer.py`, `src/train_model.py`):**
  - Feature reconciliation: `51` graph features + `32` temporal features = **`83` total fused features**.
  - `18` scale-sensitive / density features excluded from GBDT splits (`SCALE_SENSITIVE_FEATURES`): `pin_idf`, `ifsc_idf`, `name_dob_idf`, `amount_log`, `amount_is_round_1k`, `amount_is_round_5k`, `odd_hour_utc`, `comp_odd_hour_ratio`, `pin_vel_15m/1h/6h/24h`, `ifsc_vel_15m/1h/6h/24h`, `pin_gap_burst`, `ifsc_gap_burst`.
  - Shipped models (`32` trees, max depth `4`, Platt-calibrated, `beta = 0.35`): **`models/graph_only.json` uses `48` features** (`51 - 3` raw IDFs); **`models/graph_plus_temp.json` uses `65` features** (`83 - 18` excluded).
  - Strong unsupervised hard anomalies (`s_unsup > 0.50`) smoothly boost effective noisy-OR weight up to `0.85` so conservative models cannot suppress unseen hard-linked attacks.

## 5. Known Limitations

1. **Same-PIN slow-drip farm with unrelated identities & unique payouts:** Indistinguishable from a 1-PIN local CSC kiosk under the 11 allowed fields.
2. **Size-2 fraud pairs (`ring_id` vs. `fraud_score`):** Caught by `fraud_score` (`Recall@2%FPR = 1.000` on S4), omitted from `ring_id` because rings require `>= 3` members.
3. **Pure circumstantial bursts (`varied_amount_burst` / S5):** Without shared IDs or matching amounts, clustering 12 strangers into a ring risks mass false rings on dense cities (**U1**) and salary-day spikes (**S7**).
4. **Non-RBI synthetic IFSC formats (`U6`):** Safely nulled to prevent false merges on malformed data, trading recall on non-standard IFSC bursts.
5. **Batch vs. live streaming pre-disbursal:** See `report/evaluation.md` for measured past-only replay comparison (`src/replay_eval.py`).
