# How We Built Our Synthetic Test Cases

We generated 5,000 compliant Indian digital micro-loan applications across a single 90-day window (`2026-09-01` to `2026-11-29`) using a deterministic Python generator (`src/generate_testcases.py`, `seed=42`). Background borrowers (~87%) follow Tier 2–4 Indian regional PIN-to-bank-IFSC groupings (India Post / RBI IFSC structure), realistic ticket tiers (INR 1,000–50,000), mobile-heavy channel shares (`android` 82%, `ios` 11%, `web` 7%), and daytime-skewed timestamps. We also inject ~425 benign hard-negative rows—75 size-2 household device shares spaced weeks apart, 7 local CSC/agent kiosks (sizes 9–28), hostel/employer salary-day equal-amount loan bursts, and common-name clusters (including close-DOB coincidences)—to penalize over-merging and naive rules.

We embed 40 fraud rings (sizes 3–12, ~5% of rows) across five distinct attack families designed to test hard linking, soft/temporal entity resolution, and multi-hop graph structure:

- `burner_sim_farm`: 1–3 devices cycling fresh burner SIM hashes in tight bursts, bridged via a shared payout account when multi-device.
- `mule_payout_funnel`: Distinct devices, SIMs, and mismatched Tier 2–4 PIN codes funneling slow-drip (1–3 days apart) or burst loans into 1–2 mule payout accounts sharing one branch IFSC.
- `synthetic_identity_jitter`: Rotated devices, SIMs, and payouts disguising one actor using phonetic/typo name mutations, shifted DOBs, ±5% amount jitter, and ~25% cross-PIN variants.
- `coordinated_velocity_burst`: Synchronized daytime and early-morning submission bursts sharing PIN, IFSC branch, exact/near amount bands, and sparse size-2 SIM bridges.
- `multi_hop_chain`: Stealthy consecutive `device -> SIM -> payout -> device` chains where no single identifier spans the entire ring.
