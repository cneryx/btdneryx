# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-27T05:04:23Z` | **Elapsed:** `10.6s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `exp_r15_self` (`oracle_ptr`, upd=650, tag=`exp_r15_self`, obs=1102, seat=`P0`)

| Opponent (neural seat=P0) | N (W-D-L) | WR% [95% Boot CI] | Avg R | R18+% | R20+% | MaxF | UpgFP1 | Max20+ | W(1/4/12)% | Res | Tgt | AceM | Dart/Ace | Sends | Boosts |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |
| DfaReferenceBot | 400 (263-3-134) | ** 66.1%** [61.5%, 70.8%] | 14.6 | 6.5% | 0.0% | 0.07 | 0.00 | 0.00 | 8/11/22 | 0.0 | 37.5 | 0.0 | 10.9/0.0 | 60.8 | 2.33 |
| **ALL (Macro 66.1%)** | 400 (263-3-134) | ** 66.1%** [61.4%, 70.6%] | 14.6 | 6.5% | 0.0% | 0.07 | 0.00 | 0.00 | 8/11/22 | 0.0 | 37.5 | 0.0 | 10.9/0.0 | 60.8 | 2.33 |

## Checkpoint: `exp_r15_cross` (`oracle_ptr`, upd=650, tag=`exp_r15_cross`, obs=1102, seat=`P0`)

| Opponent (neural seat=P0) | N (W-D-L) | WR% [95% Boot CI] | Avg R | R18+% | R20+% | MaxF | UpgFP1 | Max20+ | W(1/4/12)% | Res | Tgt | AceM | Dart/Ace | Sends | Boosts |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |
| DfaReferenceBot | 400 (290-0-110) | ** 72.5%** [68.0%, 76.8%] | 16.1 | 42.8% | 5.2% | 0.06 | 0.00 | 0.00 | 9/13/18 | 0.0 | 48.3 | 1.1 | 7.3/0.5 | 96.8 | 2.93 |
| **ALL (Macro 72.5%)** | 400 (290-0-110) | ** 72.5%** [67.9%, 76.6%] | 16.1 | 42.8% | 5.2% | 0.06 | 0.00 | 0.00 | 9/13/18 | 0.0 | 48.3 | 1.1 | 7.3/0.5 | 96.8 | 2.93 |

## Multi-Checkpoint Comparison (seat=P0, WR% [95% Wilson CI])

| Checkpoint (`arch`, upd) | Pooled WR% | DfaReferenceBot |
| :--- | :---: | :---: |
| `exp_r15_self` (`oracle_ptr`, 650) | **66.1%** [61.4-70.6] | 66.1% [61.4-70.6] |
| `exp_r15_cross` (`oracle_ptr`, 650) | **72.5%** [67.9-76.6] | 72.5% [67.9-76.6] |
