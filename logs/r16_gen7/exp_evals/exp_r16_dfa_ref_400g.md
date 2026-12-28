# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-27T11:32:51Z` | **Elapsed:** `10.0s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `exp_r16_self` (`oracle_ptr`, upd=650, tag=`exp_r16_self`, obs=1102, seat=`P0`)

| Opponent (neural seat=P0) | N (W-D-L) | WR% [95% Boot CI] | Avg R | R18+% | R20+% | MaxF | UpgFP1 | Max20+ | W(1/4/12)% | Res | Tgt | AceM | Dart/Ace | Sends | Boosts |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |
| DfaReferenceBot | 400 (351-0-49) | ** 87.8%** [84.5%, 91.0%] | 15.0 | 16.0% | 0.0% | 0.00 | 0.00 | 0.00 | 13/15/14 | 0.0 | 55.1 | 0.0 | 7.0/0.0 | 86.4 | 1.80 |
| **ALL (Macro 87.8%)** | 400 (351-0-49) | ** 87.8%** [84.2%, 90.6%] | 15.0 | 16.0% | 0.0% | 0.00 | 0.00 | 0.00 | 13/15/14 | 0.0 | 55.1 | 0.0 | 7.0/0.0 | 86.4 | 1.80 |

## Checkpoint: `exp_r16_cross` (`oracle_ptr`, upd=650, tag=`exp_r16_cross`, obs=1102, seat=`P0`)

| Opponent (neural seat=P0) | N (W-D-L) | WR% [95% Boot CI] | Avg R | R18+% | R20+% | MaxF | UpgFP1 | Max20+ | W(1/4/12)% | Res | Tgt | AceM | Dart/Ace | Sends | Boosts |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |
| DfaReferenceBot | 400 (321-0-79) | ** 80.2%** [76.2%, 84.0%] | 15.9 | 34.8% | 0.0% | 0.09 | 0.00 | 0.00 | 5/8/22 | 0.0 | 46.8 | 0.0 | 8.9/0.0 | 92.5 | 2.52 |
| **ALL (Macro 80.2%)** | 400 (321-0-79) | ** 80.2%** [76.1%, 83.9%] | 15.9 | 34.8% | 0.0% | 0.09 | 0.00 | 0.00 | 5/8/22 | 0.0 | 46.8 | 0.0 | 8.9/0.0 | 92.5 | 2.52 |

## Multi-Checkpoint Comparison (seat=P0, WR% [95% Wilson CI])

| Checkpoint (`arch`, upd) | Pooled WR% | DfaReferenceBot |
| :--- | :---: | :---: |
| `exp_r16_self` (`oracle_ptr`, 650) | **87.8%** [84.2-90.6] | 87.8% [84.2-90.6] |
| `exp_r16_cross` (`oracle_ptr`, 650) | **80.2%** [76.1-83.9] | 80.2% [76.1-83.9] |
