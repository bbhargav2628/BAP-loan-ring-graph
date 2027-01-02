# How We Built Our Synthetic Test Cases

We generated 5,000 compliant Indian digital micro-loan applications across a single 90-day window (`2026-09-01` to `2026-11-29`) using a deterministic Python generator (`src/generate_testcases.py`). Background borrowers (~94.6%) follow strictly **Tier 2–4 Indian regional PIN-to-bank-IFSC groupings** (disjoint from `src/train_model.py`'s PIN pools), ticket tiers of INR 1,000–50,000 centered near the Q1 FY27 digital NBFC average ticket of ₹18,802, mobile-heavy channel shares (`android` 82%, `ios` 11%, `web` 7%), and daytime-skewed timestamps.

To catch out weaker detectors, we inject realistic **benign hard negatives** (size-2 household pairs, honest families of 4–6 sharing one phone weeks apart, calm small shops of 6–9, single-PIN local cyber-cafés of 22–28, daytime salary-day spikes of 16–20, and common-name branch coincidences).

We embed **21 fraud rings across 7 attack families** (~5.4% of rows):
- `burner_sim_farm` — 2–3 devices cycling fresh SIM hashes rapidly, bridged via a shared payout account.
- `mule_payout_funnel` — Distinct devices, SIMs, and mismatched PINs funneling into 1–2 mule payout accounts.
- `synthetic_identity_jitter` — Rotated IDs disguising one actor using phonetic/typo name mutations, shifted DOBs, shared PIN, and identical amount.
- `coordinated_velocity_burst` — Synchronized burst sharing PIN, IFSC branch, amount band, and sparse size-2 SIM bridges.
- `scattered_pin_device_farm` — Slow 50–70 day 1-device farm across scattered pan-India PINs.
- `slow_mule_payout_funnel` — Slow 45–65 day mule payout reuse across distinct devices and PINs.
- `varied_amount_burst` — Low-link burst with zero shared hard IDs and varied ₹7k–₹27k amounts.
