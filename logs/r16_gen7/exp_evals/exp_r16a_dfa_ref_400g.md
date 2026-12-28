# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-27T09:46:02Z` | **Elapsed:** `12.7s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `exp_r16a_self` (`oracle_ptr`, upd=350, tag=`exp_r16a_self`, obs=1102, seat=`P0`)

| Opponent (neural seat=P0) | N (W-D-L) | WR% [95% Boot CI] | Avg R | R18+% | R20+% | MaxF | UpgFP1 | Max20+ | W(1/4/12)% | Res | Tgt | AceM | Dart/Ace | Sends | Boosts |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |
| DfaReferenceBot | 400 (388-0-12) | ** 97.0%** [95.2%, 98.5%] | 14.8 | 16.0% | 4.2% | 0.01 | 0.00 | 0.00 | 8/10/18 | 0.0 | 48.9 | 1.7 | 4.7/0.6 | 107.5 | 1.85 |
| **ALL (Macro 97.0%)** | 400 (388-0-12) | ** 97.0%** [94.8%, 98.3%] | 14.8 | 16.0% | 4.2% | 0.01 | 0.00 | 0.00 | 8/10/18 | 0.0 | 48.9 | 1.7 | 4.7/0.6 | 107.5 | 1.85 |

## Checkpoint: `exp_r16a_cross` (`oracle_ptr`, upd=350, tag=`exp_r16a_cross`, obs=1102, seat=`P0`)

| Opponent (neural seat=P0) | N (W-D-L) | WR% [95% Boot CI] | Avg R | R18+% | R20+% | MaxF | UpgFP1 | Max20+ | W(1/4/12)% | Res | Tgt | AceM | Dart/Ace | Sends | Boosts |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |
| DfaReferenceBot | 400 (332-1-67) | ** 83.1%** [79.4%, 86.8%] | 16.8 | 48.0% | 23.0% | 0.03 | 0.00 | 0.00 | 9/14/16 | 0.0 | 54.5 | 8.0 | 9.2/0.9 | 105.2 | 3.16 |
| **ALL (Macro 83.1%)** | 400 (332-1-67) | ** 83.1%** [79.1%, 86.5%] | 16.8 | 48.0% | 23.0% | 0.03 | 0.00 | 0.00 | 9/14/16 | 0.0 | 54.5 | 8.0 | 9.2/0.9 | 105.2 | 3.16 |

## Multi-Checkpoint Comparison (seat=P0, WR% [95% Wilson CI])

| Checkpoint (`arch`, upd) | Pooled WR% | DfaReferenceBot |
| :--- | :---: | :---: |
| `exp_r16a_self` (`oracle_ptr`, 350) | **97.0%** [94.8-98.3] | 97.0% [94.8-98.3] |
| `exp_r16a_cross` (`oracle_ptr`, 350) | **83.1%** [79.1-86.5] | 83.1% [79.1-86.5] |
