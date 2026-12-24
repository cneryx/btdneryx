# Sanity Check: Fresh 650-Update V4 PPO Exploiter vs. Native V5 `DFAReferenceController`

## Sanity-Check Verdict
- **Status:** `FAIL_TRIGGER_SIM_PARITY_AUDIT`
- **Decision:** TRIGGERED (>80% WR by rushing): native V5 DFAReferenceController is rush-exploitable; run sim-parity audit before chasing farm upgrades.

## Provenance & Training Budget
- **Timestamp (UTC):** `2026-12-24T08:55:04Z`
- **Git Rev:** `4454785`
- **SIM_PHYSICS_VERSION:** `btdb-sim-v2026.3-gate0-frozen`
- **sim_hash:** `c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228`
- **Map & Rules:** `data/maps/offside.toml` (R1 start, `frame_skip=6`, `max_ticks=20000`, `sim2real=True`, `wait1_only=True`)
- **Opponent:** `native V5 DFAReferenceController(mode='outscale', close_round=20, oracle_ptr, wait1_only=True)`
- **Init Checkpoint:** `checkpoints_macro_v1/exploiter_vs_macro_v1/spatial_latest.pt` (`sha256=92d6d12b7da8f217f0eb25ffb8c730dc9c87d548df2931902debdeeff2d36225`)
- **Trained Exploiter Checkpoint:** `checkpoints_phase0/exp_vs_patched_dfa_ref/spatial_latest.pt` (`sha256=0ef7e78ff86f8533be136d3abf24fece007296d08bc121724f56b7ee3fc3b062`)
- **Training Budget:** `num_envs=512`, `rollout_steps=128`, `updates=650`, **total learner transitions = `42,598,400`**, `seed=4301`
- **Training Wall Time & Episodes:** `728.6s` (`12.14 min`), `44,222` completed episodes (`40521-11-3690`)
- **Mirrored Evaluation Seeds:** `98001..98200` (200 fresh unused seeds x 2 seats = 400 games per decoding mode; stateless per-env RNG, `sim2real=True`, GRU reset per game)

## Mirrored Evaluation Scorecard (400 Games per Decoding Mode)

| Decoding Mode | W-D-L | Decisive WR `W/(W+L)` | Score `(W+0.5D)/N` | Paired-Seed Bootstrap 95% CI | P0 Seat | P1 Seat | Avg / Med Win R | R18+ Wins (% of wins / % of games) | BB / Win | TB / Win |
| :--- | :---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| `T=1.0/stoch` | `400-0-0` | **100.00%** | **100.00%** | [100.00%, 100.00%] | 100.0% (200-0-0) | 100.0% (200-0-0) | R14.26 / R14 | 51 (12.8% / 12.8%) | 0.13 | 0.01 |
| `T=0.5/greedy` | `386-0-14` | **96.50%** | **96.50%** | [94.25%, 98.50%] | 97.0% (194-0-6) | 96.0% (192-0-8) | R14.55 / R14 | 77 (19.9% / 19.2%) | 0.20 | 0.12 |

### Detailed Breakdown: `T=1.0/stoch`
- **Overall Terminal Round:** avg `R14.26` / med `R14` | **Loss Round:** no losses
- **Pre-R18 (Rush) Wins:** `349/400` (`87.25%` of all games)
- **Winning Round Histogram:** `{'12': 2, '13': 170, '14': 141, '15': 1, '16': 35, '18': 50, '19': 1}`
- **Losing Round Histogram:** `{}`
- **Top Sends per Exploiter Win:** `[('Send_SpcLead', 29.35), ('Send_SpcBlack', 28.24), ('Send_SpcPink', 27.27), ('Send_SpcBlue', 14.61), ('Send_GrpZebra', 13.32), ('Send_RegRainbow', 3.79), ('Send_FCCeram', 1.09), ('Send_GrpWhite', 0.84), ('Send_SpcWhite', 0.57), ('Send_GrpYellow', 0.27)]`
- **Key Actions per Exploiter Win:** BloonBoost=0.13, TowerBoost=0.01, PlaceFarm=3.01, UpgFarmP1=0.01, SellFarm=0.36, PlaceDart=5.01, PlaceAce=0.01, ActSMFC=0.00, ActGZ=0.00

### Detailed Breakdown: `T=0.5/greedy`
- **Overall Terminal Round:** avg `R14.64` / med `R14` | **Loss Round:** avg `R17.29` / med `R17`
- **Pre-R18 (Rush) Wins:** `309/400` (`77.25%` of all games)
- **Winning Round Histogram:** `{'11': 2, '13': 161, '14': 109, '15': 3, '16': 34, '18': 77}`
- **Losing Round Histogram:** `{'17': 11, '18': 2, '19': 1}`
- **Top Sends per Exploiter Win:** `[('Send_SpcLead', 30.16), ('Send_SpcBlack', 29.72), ('Send_SpcPink', 25.75), ('Send_GrpZebra', 15.01), ('Send_SpcBlue', 10.11), ('Send_RegRainbow', 4.62), ('Send_FCCeram', 1.76), ('Send_GrpWhite', 0.06), ('Send_SpcWhite', 0.03), ('Send_GrpYellow', 0.01)]`
- **Key Actions per Exploiter Win:** BloonBoost=0.20, TowerBoost=0.12, PlaceFarm=3.00, UpgFarmP1=0.00, SellFarm=0.56, PlaceDart=5.02, PlaceAce=0.00, ActSMFC=0.00, ActGZ=0.00
