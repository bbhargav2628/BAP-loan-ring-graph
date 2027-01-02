# PS-02 Demo Video Script (3–5 Minutes)

**Project:** *One Person, Many Phones* — Compliant Pre-Disbursal Loan Fraud-Ring Detector  
**Target Length:** ~4 minutes (`0:00 – 4:00`)

---

## 0:00 – 0:45 | Problem & Compliance Framing
- **Hook:** Instant digital micro-loans (₹1,000–50,000) fail when sign-up checks evaluate one application at a time—a single fraud ring can submit 15–50 applications with rotated devices, burner SIMs, or slightly tweaked names.
- **Regulatory Boundary:** Show `report/assumptions.md` Section 1:
  - **RBI (Digital Lending) Directions, 2025** (`RBI/2025-26/36`): loans disburse directly into the borrower's bank account, making the **payout account** a structural choke point.
  - **Google Play Personal Loans policy**: zero contacts, call logs, SMS, or photos—we strictly use the 11 published application-time fields.

## 0:45 – 1:45 | Synthetic Data & Entity Resolution Rules
- Show `src/generate_testcases.py` & `testcases/README.md`:
  - 5,000 compliant synthetic rows over a 90-day window across Tier 2–4 Indian PIN hubs, plus realistic benign hard negatives (household shared phones, local CSC kiosks, common-name/salary-day coincidences).
- Explain the written **Entity Resolution Rules** (`src/entity_resolution.py` & `src/clustering.py`):
  - **Hard links:** exact shared `device_id`, `sim_hash`, or `payout_account_hash` (sentinel-masked).
  - **Soft links:** Indian phonetic folding + bounded Damerau-Levenshtein (`name+dob+pin`) and `(PIN, IFSC, amount-tolerance)` temporal bursts.
  - **Kiosk vs. Farm rule:** prune large slow-drip single-district (`PIN[:3]`) shared devices with distinct identities/payouts, while **never** pruning shared payout accounts or pan-India scattered-PIN farms.

## 1:45 – 2:45 | Live Detector Run, Evaluation & Honest Caveats
- Run `python run.py --input testcases/applications.csv --output scores.csv` in terminal (~0.4–0.5 s total, zero external dependencies).
- Show `report/results.md` (`lofo_eval.py`):
  - In-sample and strict held-out LOFO results across `full`, `supervised_only`, and `unsupervised_only` (reporting honest misses when structural near-copies are removed).
  - Briefly contrast batch scoring vs. strict prefix-causal replay (`src/replay_eval.py`), noting why ring-first arrivals have lower causal score before subsequent ring applications arrive.
- Show `python src/stress_eval.py` and `python -m unittest discover -s tests`.

## 2:45 – 3:45 | 30-Second Analyst Ring View (`ui/app.py`)
- Open the local Ring View UI (`python ui/app.py --input testcases/applications.csv --scores scores.csv`).
- Pick one flagged ring and walk through it in 30 seconds:
  1. Plain-English headline + recommended analyst action (`Escalate` / `Hold for review`).
  2. Counter-signal check (e.g., whether names differ like a shared kiosk or cluster tightly).
  3. Bipartite entity graph highlighting the strongest shared hub (`payout` / `device` / `SIM`).
  4. Submission burst timeline and member table.

## 3:45 – 4:15 | Wrap-Up
- Recap zero third-party dependencies, deterministic CPU execution well under the 5-second budget, and cross-team generalization stress testing (`src/shift_eval.py`).
