# Synthetic Data, Entity-Resolution & Evaluation Assumptions

> **Compliance & Privacy Notice:** Zero real borrower records, personal PII, or proprietary lender datasets are used anywhere in this repository. All identifiers (`device_id`, `sim_hash`, `payout_account_hash`) are deterministic salted SHA-256 hex stubs generated synthetically. Items marked **`UNKNOWN`** indicate external real-world rates where no reliable public benchmark was verified.

## 1. Field Scope & Regulatory Boundary

Inference (`run.py`) accepts strictly the 11 published application fields:
`application_id`, `ts`, `name`, `dob`, `pin_code`, `device_id`, `sim_hash`, `payout_account_hash`, `ifsc`, `amount`, `channel`.
Contacts, call logs, SMS content, installed-app lists, and media/files are never ingested or derived.

- **Reserve Bank of India (Digital Lending) Directions, 2025** (`RBI/2025-26/36`, `DOR.STR.REC.19/21.07.001/2025-26`, dated 8 May 2025; https://www.rbi.org.in/Scripts/BS_ViewMasCirculardetails.aspx?id=12848): Shapes both our data-minimization boundary and fraud-graph premise—loan disbursals by Regulated Entities must go directly into the borrower's bank account (with narrow exceptions such as co-lending flows, specific end-use direct-to-end-beneficiary disbursals, or statutory mandates), making the payout account a structural choke point for fraud rings.
- **Google Play Financial Services / Personal Loans policy** (Google Play Console Help Answer `9876821`, https://support.google.com/googleplay/android-developer/answer/9876821): Personal loan apps are prohibited from accessing sensitive device permissions/data including contacts and photos (as well as call logs/SMS). Our pipeline operates purely on application-time form fields and hashed technical identifiers.
- **India Post Postal Index Number (PIN) format**: Validated with `^[1-9][0-9]{5}$` (6 digits; leading digit `1–9` covering the 8 geographic postal zones plus Army Postal Service zone `9`, rejecting `0`-prefixed placeholders).
- **RBI Indian Financial System Code (IFSC) format**: Validated with `^[A-Z]{4}0[A-Z0-9]{6}$` (4-letter bank code, reserved `0` in position 5, 6-character branch code).
- **Missing / sentinel masking**: Common placeholders (`""`, `"null"`, `"none"`, `"na"`, `"n/a"`, `"nan"`, `"nil"`, `"unknown"`, `"undef"`, `"undefined"`, `"-"`, `"--"`, `"0"`, `"0000"`) plus regex-invalid PIN/IFSC values and non-positive/non-finite amounts are nulled prior to linking so unrelated rows never merge on missing data.

## 2. Synthetic Generator Assumptions & Base-Rate Priors

The repository contains three distinct synthetic data paths (kept intentionally separate):

| File | Purpose | Seed / Size | Overlap |
|---|---|---|---|
| `src/generate_testcases.py` | Held-out evaluation benchmark (`testcases/applications.csv`) | `seed=42`, `5,000` rows, 90-day window (`2026-09-01` to `2026-11-29`) | Benchmark only; never read by trainers |
| `src/train_corpus.py` | Standalone 50k domain-randomized training corpus generator (Node 6) | `seed=20260901`, `50,000` rows | Imports helper lists/functions (`FIRST_NAMES`, `LAST_NAMES`, `pick_region`, `make_ifsc`, `LOAN_AMOUNTS`, `mutate_name`, `shift_dob`) from `generate_testcases.py`; **not** used to train `models/*.json` |
| `src/train_model.py` | Trains shipped `models/graph_only.json` & `models/graph_plus_temp.json` | `seed=2027`, `8,000` train + `2,800` cal rows across 7 worlds | Uses disjoint regional PIN/bank priors (`8` regions, `40` PINs) and disjoint name lists; adds 2 extra attack families (`slow_drip_shared_device`, `two_phone_soft_bridged`) |

### Key Parameter Priors

| Dimension | Implemented Value | Rationale & Caveat |
|---|---|---|
| **Fraud ring share** | `~6%` in `testcases/` (`20` rings × `11–18` apps); `0%–10%` sweep in `train_model.py`; hardness gate allows `2%–10%` | **`UNKNOWN` (real-world base rate):** No reliable public Indian digital-loan application-fraud ring base rate was verified. The `6%` rate is a synthetic design choice inside the competition's `2%–10%` test rule, not a real-world rate. |
| **Time window** | `89` offset days (`<= 90` calendar days); UTC/ISO normalization (`+05:30` IST and `Z` handled identically) | Matches the 90-day evaluation window. Naive timestamps are treated as UTC; mixed naive/offset inputs within one CSV can shift relative gaps. |
| **Loan amounts** | Discrete tiers INR `1,000` to `50,000` in `generate_testcases.py`; `train_model.py` adds a `continuous` regime (`INR 1,500–48,500`) | Covers the competition's `₹1,000–50,000` micro-loan range. For industry context, FACE (*Digital Personal Loans: Q1FY26-27*, Apr–Jun 2026, https://faceofindia.org/wp-content/uploads/2026/09/Digital-Personal-Loans_-Q1FY26-27.pdf) reports an average ticket size of `₹18,802`—scoped specifically to **digital NBFCs only** (not all banks/fintechs). Raw amount features (`amount_log`, `amount_is_round_1k`, `amount_is_round_5k`) are excluded from GBDT splits. |
| **Channel mix** | `android` 82%, `ios` 11%, `web` 7% (`testcases/`); randomized around `76%–86%` Android in `train_corpus.py` | **`UNKNOWN` (verified India lending OS split):** Unsourced heuristic proxy reflecting mobile-first lending; not cited as an empirical industry statistic. |
| **Time-of-day pattern** | `88%` of benign apps between `08:00–22:59` (`testcases/`); burst rings skewed to `01:00–05:59` | Behavioral modeling assumption. Clock-hour features (`odd_hour_utc`, `comp_odd_hour_ratio`) are excluded from GBDT splits so models cannot memorize timestamp offsets or timezone shifts. |
| **Applicant DOB & age** | Ages `21–58`, days `1–28` (avoids invalid calendar dates); jitter shifts of `-45` to `+30` days in synthetic-ID attacks | Standard adult lending band; day `29–31` omitted purely for calendar simplicity. |
| **Regional PIN–IFSC hubs** | `7` metro/regional hubs in `generate_testcases.py`; `8` disjoint regional groups in `train_model.py` | Illustrative real Indian PIN prefixes mapped to plausible major bank codes; not population-weighted to India Post/RBI branch counts. |
| **Benign hard negatives** | `18` household pairs (shared device, `10–35` days apart), `4` common-name clusters (`6` apps each, same PIN+IFSC across 90 days), opt-in shared kiosk (`24` apps via `--include-kiosk`) | Penalizes naive device-sharing and common-name over-merging. Known gap: physical single-PIN kiosks and size `6–11` small-shop hubs are under-represented (see Section 5). |

## 3. Literature-Inspired Graph & Attack Motifs

No external datasets or code were copied; attack topologies are conceptually inspired by public financial-fraud simulation literature:

- **PaySim** — Lopez-Rojas, E. A., Elmir, A., & Axelsson, S. (2016), *"PaySim: A Financial Mobile Money Simulator for Fraud Detection"*, 28th European Modeling and Simulation Symposium (EMSS 2016), Larnaca, Cyprus, pp. 249–255: Motivates modeling aggregate velocity/amount-band bursts and multi-entity synthetic simulation with explicit assumptions rather than exposing real customer logs.
- **AMLSim** — IBM Research (`https://github.com/IBM/AMLSim`): Motivates canonical graph motifs—fan-in (**mule payout funnel**), fan-out (**burner SIM / device farm**), and coordinated temporal bursts—plus multi-hop bridge structure.
- **AMLworld** — Altman, E., Blanuša, J., von Niederhäusern, L., Egressy, B., Anghel, A., & Atasu, K. (2023), *"Realistic Synthetic Financial Transactions for Anti-Money Laundering Models"*, NeurIPS 2023 Datasets and Benchmarks Track (`https://arxiv.org/abs/2306.16424`): Motivates multi-entity laundering cycles and benchmark design without private data.
- **Elliptic** — Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., & Leiserson, C. E. (2019), *"Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics"*, `https://arxiv.org/abs/1908.02591`: Motivates evaluating structural graph signals and checking strict temporal replay (`src/replay_eval.py`) instead of raw entity memorization.

Attack families modeled in `testcases/`:
1. `burner_sim_farm`: 2–3 devices rotating fresh SIM hashes rapidly with a bridge payout account.
2. `mule_payout_funnel`: Distinct devices, SIMs, and mismatched borrower PINs funneling into 1–2 mule payout accounts sharing one branch IFSC.
3. `synthetic_identity_jitter`: Fresh device/SIM/payout IDs per row with phonetic/OCR name mutations, shifted DOBs, shared PIN, and identical loan amount.
4. `coordinated_velocity_burst`: Tight early-morning burst sharing PIN, branch IFSC, exact amount band, and sparse size-2 SIM bridges.

## 4. Entity-Resolution, Pruning & Scoring Assumptions

- **Indian phonetic transliteration & typo matching (`src/entity_resolution.py`):** Folds `q→k` prior to digraph folding (`sh→s`, `ch→c`, `ph→f`, `gh→g`, `kh→k`, `th→t`, `dh→d`, `bh→b`, `jh→j`, `aa→a`, `ee→i`, `oo→u`, `v/w→b`, `z→j`, `y→i`), collapses duplicate characters, and preserves a consonant skeleton (retaining the leading character). Bounded Damerau-Levenshtein requires `edit_dist <= 2` and `similarity >= 0.75`, scoped strictly within the same `pin_code` and `|DOB gap| <= 45` days (capped at `MAX_BUCKET_FANOUT = 25` matches and `MAX_DOB_WINDOW_CHECKS = 200` comparisons per anchor).
- **Coordinated burst edges (`src/entity_resolution.py`):** Pairs sharing `(pin_code, ifsc, round(amount / 1000))` within `120` minutes (`weight = 0.78` if `<= 30` min, else `0.62`), capped at `12` forward neighbors; non-positive (`<= 0.0`) and non-finite amounts are excluded.
- **Kiosk vs. mule pruning (`src/clustering.py`):** Applied **only** to `device_id` buckets, never `payout_account_hash` (a mule payout reused across weeks remains high-risk). Requires size `>= 12`, span `> 14` days, peak 24h share `< 0.25`, unique payout ratio `>= 0.85`, unique `(name, dob)` ratio `>= 0.85`, local postal-district (`PIN[:3]`) dominance `>= 0.60` (`KIOSK_MIN_PIN3_DOMINANCE = 0.60`, pruning local single-PIN CSC cafes while retaining pan-India scattered-PIN remote device farms), 90-day DOB cluster share `< 0.40`, and unique phonetic-name ratio `>= 0.70`.
- **Tarjan bridge pruning & ring gating (`src/clustering.py`):** Iterative `O(V + E)` bipartite Tarjan cuts weak soft bridges (`weight < 0.75`) that span `> 7` days or cross both PIN and IFSC. `extract_rings()` enforces `min_size >= 3`, median + `core_count >= 2`, and either `hard_ratio >= 0.50` or (`soft_density >= 0.50` or `avg_soft_deg >= 2.0`) with `median >= thr_med + 0.08`. Step 2.5 preserves dense soft burst members (`scores[u] >= thr_med` and `comp_soft_deg[u] >= 3`).
- **Feature counts & calibrated GBDT + noisy-OR (`src/graph_features.py`, `src/temporal_features.py`, `src/scorer.py`):** `graph_features.py` computes **51** graph features (`35` node/bucket/rarity + `16` component features), and `temporal_features.py` computes **32** temporal features (`20` causal window/gap/amount + `12` component features) = **83** total. Training (`src/train_model.py`) excludes **8** scale-sensitive features (`pin_idf`, `ifsc_idf`, `name_dob_idf` from graph; `amount_log`, `amount_is_round_1k`, `amount_is_round_5k`, `odd_hour_utc`, `comp_odd_hour_ratio` from temporal). Note: shipped `models/graph_only.json` (`38` features) and `models/graph_plus_temp.json` (`65` features) were trained prior to commit `fa5dfc7` (which added `10` graph features); retraining exports `48` and `75` features respectively. Pure-Python JSON GBDTs (`24` trees, depth `3`, Platt-calibrated, `beta = 0.40`) combine via noisy-OR `1 - (1 - p_sup) * (1 - beta * s_unsup)` with soft-channel cap `SOFT_GAMMA = 0.65`, `w_factor = min(1, soft_w_max / 1.2)`, size-2 household dampening `0.55`, and deterministic tie-breaking (`1e-4` to `1e-8`, formatted at `:.14f`).

## 5. Known Limitations & Honest Generalization Caveats

1. **Synthetic `1.000` scores overstate real-world performance:** `testcases/applications.csv` shares conceptual attack definitions with our pipeline design even though IDs, names, PINs, and training worlds are disjoint. Unseen partner/team datasets with novel fraud patterns, noisier labels, or different distributions will likely score substantially lower.
2. **LOFO retraining caveat:** `src/lofo_eval.py --retrain-lofo` removes each target family and its structural near-copies (`slow_drip_shared_device`, `two_phone_soft_bridged`) from `src/train_model.py`, while our hand-tuned entity-resolution / clustering thresholds were designed with all four motifs in mind.
3. **Small shared offices & non-kiosk hubs (`6–11` users):** While local single-PIN CSC kiosks (`>= 12` users, `PIN[:3]` dominance `>= 0.60`) are pruned cleanly, legitimate shared office/agent phones with `6–11` borrowers fall below `KIOSK_MIN_SIZE = 12` and remain susceptible to flagging.
4. **Scale-dependent velocity & burst buckets:** Raw causal velocity counts (`pin_vel_*`, `ifsc_vel_*`, `pin_gap_burst`, `ifsc_gap_burst`) remain in the GBDT; much denser datasets (50k+ rows in few PINs or salary-day spikes) or sub-`₹500` micro-loans (where `round(amt / 1000)` collapses to `0`) can elevate false positives.
5. **Strict PIN/IFSC regexes:** Non-RBI synthetic IFSCs (e.g., `"BANK001"`) or float-formatted PINs (`"560001.0"`) are safely nulled rather than crashing, which disables soft burst linking on datasets that deviate from India Post/RBI formats.
6. **Batch vs. strict causal replay:** Default `run.py` aggregates component features and entity buckets over the full CSV batch; strict prefix-causal replay (`src/replay_eval.py`) shows lower recall on ring-first arrivals (`0.0667` at 2% FPR) because the first borrower in a ring has zero prior shared-entity history.

## 6. Open Source / Verification Checklist

- [x] **RBI (Digital Lending) Directions, 2025** (`RBI/2025-26/36`, 8 May 2025) — verified.
- [x] **Google Play Personal Loans policy** (Answer `9876821`) — verified.
- [x] **FACE Q1FY26-27 digital NBFC ticket size (`₹18,802`)** — verified (scoped to digital NBFCs).
- [x] **PaySim (EMSS 2016), AMLSim, AMLworld (NeurIPS 2023), Elliptic (arXiv:1908.02591)** — verified.
- [ ] **`UNKNOWN` real-world fraud base rate & India lending OS share** — kept explicitly as synthetic/heuristic design assumptions rather than citing unverified figures.
