# PS-02 Demo Video Script (~4 min 15 sec)

1. **`0:00–0:35` · Problem & Compliance Boundary** *(Show `README.md` top + 11-column CSV header)*
   - Fraud rings hide across fresh phones, burner SIMs, and typo-mutated identities, but compliant digital lenders cannot touch contacts, call logs, or SMS.
   - Our detector is pure Python 3.11+ stdlib, CPU-only, deterministic, using only the 11 published fields (`RBI/2025-26/36` & Google Play Personal Loans compliance).

2. **`0:35–1:25` · Architecture & Evidence Ranking** *(Walk `run.py` → `src/`)*
   - Defensive ingest (sentinels, float PINs, Indian DOBs, RBI IFSC/PIN validation).
   - Hard + soft entity resolution (Indian phonetic folding, bounded Damerau-Levenshtein, `PIN+IFSC+amount` bursts).
   - Local PIN-3 kiosk pruning (prunes 1-PIN cafés, keeps scattered-PIN farms, **never** prunes payout accounts).
   - Evidence hierarchy: shared payout > corroborated device > calm shared family phone.
   - Calibrated JSON GBDTs (`src/train_model.py`, raw PIN/IFSC density excluded!) + confidence-scaled noisy-OR.

3. **`1:25–2:15` · Live CLI Proof** *(Run `run.py`, `stress_eval.py`, `lofo_eval.py`, `replay_eval.py`)*
   - `5,000` rows in `~463 ms` (`0.09 ms/app`), `50,000` rows in `~7 s`.
   - Harder 7-family benchmark: `18/21` rings (`Ring-P = 1.000`, `0` benign false rings), honest miss on `varied_amount_burst` (`0/3`).
   - `0` false rings across 17 adversarial/unseen scenarios including dense 3-PIN city, 1-PIN café, families, and salary-day spikes.
   - Show `replay_eval.py` side-by-side batch vs. past-only pre-disbursal scores.

4. **`2:15–3:25` · 30-Second Analyst Ring View** *(Open `report/ring_view.html` offline)*
   - Sort by Risk or ₹ Exposure.
   - Click a **Mule Payout Funnel**: read the 1-line verdict headline, `ESCALATE` badge, highlighted shared bank account, counter-signal, and timeline.
   - Click a **Coordinated Velocity Burst**: dense timing lines collapsed cleanly into one group — zero visual clutter, zero jargon.
   - Open the collapsible **How links are matched** rule summary.

5. **`3:25–4:15` · Honest Limits & Wrap-Up** *(Show `report/evaluation.md` + `report/assumptions.md`)*
   - Highlight honest LOFO misses (`synthetic_identity_jitter`, `coordinated_velocity_burst`, `varied_amount_burst`) and fundamental 11-field blind spots.
   - Note verified public citations (`RBI/2025-26/36`, Google Play policy, FACE Q1 FY27 ₹18,802 average ticket, PaySim, AMLworld, AMLSim, Elliptic).
   - Zero installs, reproducible out of the box.
