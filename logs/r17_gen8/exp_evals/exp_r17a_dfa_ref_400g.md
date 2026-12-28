# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-27T17:07:13Z` | **Elapsed:** `12.8s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `exp_r17a_self` (`oracle_ptr`, upd=350, tag=`exp_r17a_self`, obs=1102, seat=`P0`)

| Opponent (neural seat=P0) | N (W-D-L) | WR% [95% Boot CI] | Avg R | R18+% | R20+% | MaxF | UpgFP1 | Max20+ | W(1/4/12)% | Res | Tgt | AceM | Dart/Ace | Sends | Boosts |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |
| DfaReferenceBot | 400 (376-0-24) | ** 94.0%** [91.5%, 96.2%] | 13.7 | 6.2% | 0.0% | 0.00 | 0.00 | 0.00 | 12/11/15 | 0.0 | 53.1 | 0.0 | 6.2/0.0 | 95.7 | 1.64 |
| **ALL (Macro 94.0%)** | 400 (376-0-24) | ** 94.0%** [91.2%, 95.9%] | 13.7 | 6.2% | 0.0% | 0.00 | 0.00 | 0.00 | 12/11/15 | 0.0 | 53.1 | 0.0 | 6.2/0.0 | 95.7 | 1.64 |

## Checkpoint: `exp_r17a_cross` (`oracle_ptr`, upd=350, tag=`exp_r17a_cross`, obs=1102, seat=`P0`)

| Opponent (neural seat=P0) | N (W-D-L) | WR% [95% Boot CI] | Avg R | R18+% | R20+% | MaxF | UpgFP1 | Max20+ | W(1/4/12)% | Res | Tgt | AceM | Dart/Ace | Sends | Boosts |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |
| DfaReferenceBot | 400 (307-1-92) | ** 76.9%** [72.9%, 81.0%] | 14.0 | 7.8% | 0.0% | 0.03 | 0.00 | 0.00 | 17/18/7 | 0.0 | 53.2 | 0.0 | 16.0/0.0 | 95.1 | 2.28 |
| **ALL (Macro 76.9%)** | 400 (307-1-92) | ** 76.9%** [72.5%, 80.7%] | 14.0 | 7.8% | 0.0% | 0.03 | 0.00 | 0.00 | 17/18/7 | 0.0 | 53.2 | 0.0 | 16.0/0.0 | 95.1 | 2.28 |

## Multi-Checkpoint Comparison (seat=P0, WR% [95% Wilson CI])

| Checkpoint (`arch`, upd) | Pooled WR% | DfaReferenceBot |
| :--- | :---: | :---: |
| `exp_r17a_self` (`oracle_ptr`, 350) | **94.0%** [91.2-95.9] | 94.0% [91.2-95.9] |
| `exp_r17a_cross` (`oracle_ptr`, 350) | **76.9%** [72.5-80.7] | 76.9% [72.5-80.7] |
