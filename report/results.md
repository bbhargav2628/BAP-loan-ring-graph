# PS-02 Per-Attack-Family Evaluation Results

- **Commit:** `cd5f12a`
- **Dataset:** `testcases\applications.csv` (seed `42 (default testcases)`)
- **Model Dir:** `models` (LOFO retrain seed `3030`)
- **Full Pipeline Latency:** `427.1 ms`

## In-Sample Results

### Variant: `full`

Overall: matched `40/40` rings (pred `47`, FP rings `7`) | Ring-P `0.851` | Ring-R `1.000` | Ring-F1 `0.920` | Recall@2%FPR `1.0000`

| family | rings | rows | Recall@2%FPR | ring precision | ring recall | missed rings |
|---|---:|---:|---:|---:|---:|---|
| `burner_sim_farm` | 8 | 51 | 1.0000 | 1.000 | 1.000 | None |
| `mule_payout_funnel` | 8 | 51 | 1.0000 | 1.000 | 1.000 | None |
| `synthetic_identity_jitter` | 8 | 51 | 1.0000 | 1.000 | 1.000 | None |
| `coordinated_velocity_burst` | 8 | 48 | 1.0000 | 1.000 | 1.000 | None |
| `multi_hop_chain` | 8 | 47 | 1.0000 | 1.000 | 1.000 | None |

### Variant: `supervised_only`

Overall: matched `40/40` rings (pred `47`, FP rings `7`) | Ring-P `0.851` | Ring-R `1.000` | Ring-F1 `0.920` | Recall@2%FPR `1.0000`

| family | rings | rows | Recall@2%FPR | ring precision | ring recall | missed rings |
|---|---:|---:|---:|---:|---:|---|
| `burner_sim_farm` | 8 | 51 | 1.0000 | 1.000 | 1.000 | None |
| `mule_payout_funnel` | 8 | 51 | 1.0000 | 1.000 | 1.000 | None |
| `synthetic_identity_jitter` | 8 | 51 | 1.0000 | 1.000 | 1.000 | None |
| `coordinated_velocity_burst` | 8 | 48 | 1.0000 | 1.000 | 1.000 | None |
| `multi_hop_chain` | 8 | 47 | 1.0000 | 1.000 | 1.000 | None |

### Variant: `unsupervised_only`

Overall: matched `32/40` rings (pred `32`, FP rings `0`) | Ring-P `1.000` | Ring-R `0.800` | Ring-F1 `0.889` | Recall@2%FPR `1.0000`

| family | rings | rows | Recall@2%FPR | ring precision | ring recall | missed rings |
|---|---:|---:|---:|---:|---:|---|
| `burner_sim_farm` | 8 | 51 | 1.0000 | 1.000 | 0.875 | R007 |
| `mule_payout_funnel` | 8 | 51 | 1.0000 | 1.000 | 1.000 | None |
| `synthetic_identity_jitter` | 8 | 51 | 1.0000 | 1.000 | 0.375 | R017, R018, R019, R020, R024 |
| `coordinated_velocity_burst` | 8 | 48 | 1.0000 | 1.000 | 0.875 | R031 |
| `multi_hop_chain` | 8 | 47 | 1.0000 | 1.000 | 0.875 | R038 |

## Held-Out Leave-One-Family-Out (LOFO) Results

> **Honesty Note:** When holding out each target family, structural near-copies (`slow_drip_shared_device`, `two_phone_soft_bridged`) are also excluded from GBDT retraining (`src/train_model.py`). However, hand-written entity-resolution and clustering rules (`src/entity_resolution.py`, `src/clustering.py`) were designed with all 4 benchmark attack families known.

### Held-Out Variant: `full`

| family | rings | rows | Recall@2%FPR | ring precision | ring recall | missed rings | excluded from train |
|---|---:|---:|---:|---:|---:|---|---|
| `burner_sim_farm` | 8 | 51 | 1.0000 | 1.000 | 0.125 | R001, R002, R003, R005, R006, R007, R008 | `burner_sim_farm, slow_drip_shared_device, two_phone_soft_bridged` |
| `mule_payout_funnel` | 8 | 51 | 1.0000 | 1.000 | 0.500 | R010, R011, R013, R015 | `mule_payout_funnel, slow_drip_shared_device` |
| `synthetic_identity_jitter` | 8 | 51 | 1.0000 | 1.000 | 1.000 | None | `synthetic_identity_jitter, two_phone_soft_bridged` |
| `coordinated_velocity_burst` | 8 | 48 | 1.0000 | 1.000 | 0.500 | R025, R027, R029, R031 | `coordinated_velocity_burst` |
| `multi_hop_chain` | 8 | 47 | 1.0000 | 1.000 | 1.000 | None | `multi_hop_chain` |

### Held-Out Variant: `supervised_only`

| family | rings | rows | Recall@2%FPR | ring precision | ring recall | missed rings | excluded from train |
|---|---:|---:|---:|---:|---:|---|---|
| `burner_sim_farm` | 8 | 51 | 1.0000 | 1.000 | 0.125 | R001, R002, R003, R005, R006, R007, R008 | `burner_sim_farm, slow_drip_shared_device, two_phone_soft_bridged` |
| `mule_payout_funnel` | 8 | 51 | 1.0000 | 1.000 | 0.500 | R010, R011, R013, R015 | `mule_payout_funnel, slow_drip_shared_device` |
| `synthetic_identity_jitter` | 8 | 51 | 1.0000 | 1.000 | 1.000 | None | `synthetic_identity_jitter, two_phone_soft_bridged` |
| `coordinated_velocity_burst` | 8 | 48 | 1.0000 | 1.000 | 0.500 | R025, R027, R029, R031 | `coordinated_velocity_burst` |
| `multi_hop_chain` | 8 | 47 | 1.0000 | 1.000 | 1.000 | None | `multi_hop_chain` |

### Held-Out Variant: `unsupervised_only`

| family | rings | rows | Recall@2%FPR | ring precision | ring recall | missed rings | excluded from train |
|---|---:|---:|---:|---:|---:|---|---|
| `burner_sim_farm` | 8 | 51 | 1.0000 | 1.000 | 0.875 | R007 | `burner_sim_farm, slow_drip_shared_device, two_phone_soft_bridged` |
| `mule_payout_funnel` | 8 | 51 | 1.0000 | 1.000 | 1.000 | None | `mule_payout_funnel, slow_drip_shared_device` |
| `synthetic_identity_jitter` | 8 | 51 | 1.0000 | 1.000 | 0.375 | R017, R018, R019, R020, R024 | `synthetic_identity_jitter, two_phone_soft_bridged` |
| `coordinated_velocity_burst` | 8 | 48 | 1.0000 | 1.000 | 0.875 | R031 | `coordinated_velocity_burst` |
| `multi_hop_chain` | 8 | 47 | 1.0000 | 1.000 | 0.875 | R038 | `multi_hop_chain` |
