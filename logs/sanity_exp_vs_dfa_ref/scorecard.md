# Sanity Check: Fresh 650-Update V4 PPO Exploiter vs. Native V5 `DFAReferenceController`

## Sanity-Check Verdict
- **Status:** `FAIL_TRIGGER_SIM_PARITY_AUDIT`
- **Decision:** TRIGGERED (>80% WR by rushing): native V5 DFAReferenceController is rush-exploitable; run sim-parity audit before chasing farm upgrades.

## Provenance & Training Budget
- **Timestamp (UTC):** `2026-12-24T05:39:45Z`
- **Git Rev:** `4eae332`
- **SIM_PHYSICS_VERSION:** `btdb-sim-v2026.3-gate0-frozen`
- **sim_hash:** `c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228`
- **Map & Rules:** `data/maps/offside.toml` (R1 start, `frame_skip=6`, `max_ticks=20000`, `sim2real=True`, `wait1_only=True`)
- **Opponent:** `native V5 DFAReferenceController(mode='outscale', close_round=20, oracle_ptr, wait1_only=True)`
- **Init Checkpoint:** `checkpoints_macro_v1/exploiter_vs_macro_v1/spatial_latest.pt` (`sha256=92d6d12b7da8f217f0eb25ffb8c730dc9c87d548df2931902debdeeff2d36225`)
- **Trained Exploiter Checkpoint:** `checkpoints_sanity/exp_vs_dfa_ref/spatial_latest.pt` (`sha256=5362d3aeda1e819c6627b4977c6c5877066ea2a900f1b2272bd5c77b95b48a88`)
- **Training Budget:** `num_envs=512`, `rollout_steps=128`, `updates=650`, **total learner transitions = `42,598,400`**, `seed=2201`
- **Training Wall Time & Episodes:** `714.6s` (`11.91 min`), `52,096` completed episodes (`49622-7-2467`)
- **Mirrored Evaluation Seeds:** `96001..96200` (200 fresh unused seeds x 2 seats = 400 games per decoding mode; stateless per-env RNG, `sim2real=True`, GRU reset per game)

## Mirrored Evaluation Scorecard (400 Games per Decoding Mode)

| Decoding Mode | W-D-L | Decisive WR `W/(W+L)` | Score `(W+0.5D)/N` | Paired-Seed Bootstrap 95% CI | P0 Seat | P1 Seat | Avg / Med Win R | R18+ Wins (% of wins / % of games) | BB / Win | TB / Win |
| :--- | :---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| `T=1.0/stoch` | `400-0-0` | **100.00%** | **100.00%** | [100.00%, 100.00%] | 100.0% (200-0-0) | 100.0% (200-0-0) | R13.04 / R13 | 0 (0.0% / 0.0%) | 0.96 | 0.00 |
| `T=0.5/greedy` | `400-0-0` | **100.00%** | **100.00%** | [100.00%, 100.00%] | 100.0% (200-0-0) | 100.0% (200-0-0) | R12.99 / R13 | 0 (0.0% / 0.0%) | 0.85 | 0.00 |

### Detailed Breakdown: `T=1.0/stoch`
- **Overall Terminal Round:** avg `R13.04` / med `R13` | **Loss Round:** no losses
- **Pre-R18 (Rush) Wins:** `400/400` (`100.00%` of all games)
- **Winning Round Histogram:** `{'9': 2, '13': 376, '14': 22}`
- **Losing Round Histogram:** `{}`
- **Top Sends per Exploiter Win:** `[('Send_SpcPink', 29.11), ('Send_SpcWhite', 20.23), ('Send_SpcBlack', 18.68), ('Send_GrpZebra', 15.55), ('Send_SpcBlue', 6.65), ('Send_SpcLead', 4.93), ('Send_GrpPink', 2.42), ('Send_GrpYellow', 1.44), ('Send_GrpRed', 1.17), ('Send_GrpWhite', 0.92)]`
- **Key Actions per Exploiter Win:** BloonBoost=0.96, TowerBoost=0.00, PlaceFarm=4.68, UpgFarmP1=0.00, SellFarm=4.68, PlaceDart=7.62, PlaceAce=0.02, ActSMFC=0.00, ActGZ=0.00

### Detailed Breakdown: `T=0.5/greedy`
- **Overall Terminal Round:** avg `R12.99` / med `R13` | **Loss Round:** no losses
- **Pre-R18 (Rush) Wins:** `400/400` (`100.00%` of all games)
- **Winning Round Histogram:** `{'9': 2, '10': 2, '13': 384, '14': 12}`
- **Losing Round Histogram:** `{}`
- **Top Sends per Exploiter Win:** `[('Send_SpcPink', 26.14), ('Send_SpcWhite', 23.39), ('Send_GrpZebra', 16.45), ('Send_SpcBlack', 15.73), ('Send_SpcBlue', 4.78), ('Send_SpcLead', 3.17), ('Send_GrpYellow', 0.67), ('Send_GrpPink', 0.52), ('Send_GrpWhite', 0.1), ('Send_GrpRed', 0.06)]`
- **Key Actions per Exploiter Win:** BloonBoost=0.85, TowerBoost=0.00, PlaceFarm=2.08, UpgFarmP1=0.00, SellFarm=2.08, PlaceDart=6.96, PlaceAce=0.00, ActSMFC=0.00, ActGZ=0.00
