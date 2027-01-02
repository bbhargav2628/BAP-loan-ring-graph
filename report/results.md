# PS-02 Per-Attack-Family Evaluation Results

- **Commit:** `167a90f`
- **Dataset:** `testcases\applications.csv` (seed `42 (default testcases)`)
- **Model Dir:** `models` (LOFO retrain seed `3030`)
- **Full Pipeline Latency:** `425.5 ms`

## In-Sample Results

### Variant: `full`

Overall: matched `20/20` rings (pred `20`, FP rings `0`) | Ring-P `1.000` | Ring-R `1.000` | Ring-F1 `1.000` | Recall@2%FPR `1.0000`

| family | rings | rows | Recall@2%FPR | ring precision | ring recall | missed rings |
|---|---:|---:|---:|---:|---:|---|
| `burner_sim_farm` | 5 | 75 | 1.0000 | 1.000 | 1.000 | None |
| `mule_payout_funnel` | 5 | 76 | 1.0000 | 1.000 | 1.000 | None |
| `synthetic_identity_jitter` | 5 | 78 | 1.0000 | 1.000 | 1.000 | None |
| `coordinated_velocity_burst` | 5 | 71 | 1.0000 | 1.000 | 1.000 | None |

### Variant: `supervised_only`

Overall: matched `20/20` rings (pred `20`, FP rings `0`) | Ring-P `1.000` | Ring-R `1.000` | Ring-F1 `1.000` | Recall@2%FPR `1.0000`

| family | rings | rows | Recall@2%FPR | ring precision | ring recall | missed rings |
|---|---:|---:|---:|---:|---:|---|
| `burner_sim_farm` | 5 | 75 | 1.0000 | 1.000 | 1.000 | None |
| `mule_payout_funnel` | 5 | 76 | 1.0000 | 1.000 | 1.000 | None |
| `synthetic_identity_jitter` | 5 | 78 | 1.0000 | 1.000 | 1.000 | None |
| `coordinated_velocity_burst` | 5 | 71 | 1.0000 | 1.000 | 1.000 | None |

### Variant: `unsupervised_only`

Overall: matched `20/20` rings (pred `20`, FP rings `0`) | Ring-P `1.000` | Ring-R `1.000` | Ring-F1 `1.000` | Recall@2%FPR `1.0000`

| family | rings | rows | Recall@2%FPR | ring precision | ring recall | missed rings |
|---|---:|---:|---:|---:|---:|---|
| `burner_sim_farm` | 5 | 75 | 1.0000 | 1.000 | 1.000 | None |
| `mule_payout_funnel` | 5 | 76 | 1.0000 | 1.000 | 1.000 | None |
| `synthetic_identity_jitter` | 5 | 78 | 1.0000 | 1.000 | 1.000 | None |
| `coordinated_velocity_burst` | 5 | 71 | 1.0000 | 1.000 | 1.000 | None |

## Held-Out Leave-One-Family-Out (LOFO) Results

> **Honesty Note:** When holding out each target family, structural near-copies (`slow_drip_shared_device`, `two_phone_soft_bridged`) are also excluded from GBDT retraining (`src/train_model.py`). However, hand-written entity-resolution and clustering rules (`src/entity_resolution.py`, `src/clustering.py`) were designed with all 4 benchmark attack families known.

### Held-Out Variant: `full`

| family | rings | rows | Recall@2%FPR | ring precision | ring recall | missed rings | excluded from train |
|---|---:|---:|---:|---:|---:|---|---|
| `burner_sim_farm` | 5 | 75 | 1.0000 | 1.000 | 0.800 | R001 | `burner_sim_farm, slow_drip_shared_device, two_phone_soft_bridged` |
| `mule_payout_funnel` | 5 | 76 | 1.0000 | 1.000 | 1.000 | None | `mule_payout_funnel, slow_drip_shared_device` |
| `synthetic_identity_jitter` | 5 | 78 | 1.0000 | 1.000 | 1.000 | None | `synthetic_identity_jitter, two_phone_soft_bridged` |
| `coordinated_velocity_burst` | 5 | 71 | 1.0000 | 1.000 | 1.000 | None | `coordinated_velocity_burst` |

### Held-Out Variant: `supervised_only`

| family | rings | rows | Recall@2%FPR | ring precision | ring recall | missed rings | excluded from train |
|---|---:|---:|---:|---:|---:|---|---|
| `burner_sim_farm` | 5 | 75 | 1.0000 | 1.000 | 0.800 | R001 | `burner_sim_farm, slow_drip_shared_device, two_phone_soft_bridged` |
| `mule_payout_funnel` | 5 | 76 | 1.0000 | 1.000 | 1.000 | None | `mule_payout_funnel, slow_drip_shared_device` |
| `synthetic_identity_jitter` | 5 | 78 | 1.0000 | 1.000 | 1.000 | None | `synthetic_identity_jitter, two_phone_soft_bridged` |
| `coordinated_velocity_burst` | 5 | 71 | 1.0000 | 1.000 | 1.000 | None | `coordinated_velocity_burst` |

### Held-Out Variant: `unsupervised_only`

| family | rings | rows | Recall@2%FPR | ring precision | ring recall | missed rings | excluded from train |
|---|---:|---:|---:|---:|---:|---|---|
| `burner_sim_farm` | 5 | 75 | 1.0000 | 1.000 | 1.000 | None | `burner_sim_farm, slow_drip_shared_device, two_phone_soft_bridged` |
| `mule_payout_funnel` | 5 | 76 | 1.0000 | 1.000 | 1.000 | None | `mule_payout_funnel, slow_drip_shared_device` |
| `synthetic_identity_jitter` | 5 | 78 | 1.0000 | 1.000 | 1.000 | None | `synthetic_identity_jitter, two_phone_soft_bridged` |
| `coordinated_velocity_burst` | 5 | 71 | 1.0000 | 1.000 | 1.000 | None | `coordinated_velocity_burst` |
