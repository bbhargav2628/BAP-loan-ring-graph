# How We Built Our Synthetic Test Cases

We generated 5,000 compliant Indian digital micro-loan applications across a single 90-day window (`2026-09-01` to `2026-11-29`) using a deterministic Python generator (`src/generate_testcases.py`). Background borrowers (~94%) follow Indian regional PIN-to-bank-IFSC groupings (India Post / RBI IFSC structure), realistic ticket tiers (INR 1,000–50,000), mobile-heavy channel shares (`android` 82%, `ios` 11%, `web` 7%), and daytime-skewed timestamps. We also inject benign hard negatives—legitimate size-2 household device shares spaced weeks apart and coincident common names at busy branches—to penalize over-merging.

We embed 20 fraud rings across four distinct operational attack families (~6% of rows), designed to test both hard identity linking and soft/temporal entity resolution:

Attack family: burner_sim_farm — Operators cycle fresh SIM hashes rapidly across 2–3 shared Android devices in tight windows, bridged via occasional shared payout accounts.
Attack family: mule_payout_funnel — Distinct devices, SIMs, and mismatched PIN codes funnel loans into 1–2 mule payout accounts sharing a bank branch IFSC.
Attack family: synthetic_identity_jitter — Cleanly rotated devices, SIMs, and payouts disguise one actor using phonetic/typo name mutations, shifted DOBs, shared PINs, and similar loan amounts.
Attack family: coordinated_velocity_burst — Synchronized early-morning submission bursts across channels sharing PIN, IFSC branch, identical amount bands, and sparse size-2 SIM bridges.
