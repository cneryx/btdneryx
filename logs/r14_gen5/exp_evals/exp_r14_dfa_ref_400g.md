# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-26T23:44:44Z` | **Elapsed:** `10.4s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `exp_r14_self` (`oracle_ptr`, upd=650, tag=`exp_r14_self`, obs=1102, seat=`P0`)

| Opponent (neural seat=P0) | N (W-D-L) | WR% [95% Boot CI] | Avg R | R18+% | R20+% | MaxF | UpgFP1 | Max20+ | W(1/4/12)% | Res | Tgt | AceM | Dart/Ace | Sends | Boosts |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |
| DfaReferenceBot | 400 (345-0-55) | ** 86.2%** [82.8%, 89.5%] | 15.5 | 26.5% | 0.0% | 0.04 | 0.00 | 0.00 | 10/18/15 | 0.0 | 52.4 | 0.0 | 7.0/0.0 | 84.2 | 2.46 |
| **ALL (Macro 86.2%)** | 400 (345-0-55) | ** 86.2%** [82.5%, 89.3%] | 15.5 | 26.5% | 0.0% | 0.04 | 0.00 | 0.00 | 10/18/15 | 0.0 | 52.4 | 0.0 | 7.0/0.0 | 84.2 | 2.46 |

## Checkpoint: `exp_r14_cross` (`oracle_ptr`, upd=650, tag=`exp_r14_cross`, obs=1102, seat=`P0`)

| Opponent (neural seat=P0) | N (W-D-L) | WR% [95% Boot CI] | Avg R | R18+% | R20+% | MaxF | UpgFP1 | Max20+ | W(1/4/12)% | Res | Tgt | AceM | Dart/Ace | Sends | Boosts |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |
| DfaReferenceBot | 400 (381-0-19) | ** 95.2%** [93.0%, 97.2%] | 14.3 | 2.2% | 0.0% | 0.00 | 0.00 | 0.00 | 13/10/21 | 0.0 | 39.4 | 0.0 | 6.7/0.0 | 69.0 | 2.03 |
| **ALL (Macro 95.2%)** | 400 (381-0-19) | ** 95.2%** [92.7%, 96.9%] | 14.3 | 2.2% | 0.0% | 0.00 | 0.00 | 0.00 | 13/10/21 | 0.0 | 39.4 | 0.0 | 6.7/0.0 | 69.0 | 2.03 |

## Multi-Checkpoint Comparison (seat=P0, WR% [95% Wilson CI])

| Checkpoint (`arch`, upd) | Pooled WR% | DfaReferenceBot |
| :--- | :---: | :---: |
| `exp_r14_self` (`oracle_ptr`, 650) | **86.2%** [82.5-89.3] | 86.2% [82.5-89.3] |
| `exp_r14_cross` (`oracle_ptr`, 650) | **95.2%** [92.7-96.9] | 95.2% [92.7-96.9] |
