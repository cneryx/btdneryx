# Phase 0.3 Probe — R13 Parity Proof (Patched `DFAReferenceController`, R1 -> Terminal, Zero State Edits)

- **Generated (UTC):** `2026-12-24T08:55:57Z`
- **Git Rev:** `4454785`
- **Verified `sim_hash`:** `c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228` (zero changes to `crates/btdb-sim/`, `crates/btdb-py/`, `data/*.toml`)
- **Protocol:** R1 -> terminal with ZERO state edits | `200` fresh seeds (`98001..98200`) x 2 seats = `400` mirrored games/matchup | native `T=1.0/stoch` | `sim2real=True` | stateless per-env RNG | paired-by-seed bootstrap 95% CIs (`5000` resamples).
- **Patched 4 Defense Bugs in `scripts/test_dfa_feasibility.py` (`DFAReferenceController`):**
  1. Stop dumping all 3 Red Hot Spikes on R4 spaced eco (`rbe_75 >= 10.0`).
  2. Stop burning all 3 Tower Boosts on R6–R12 spaced eco (`rbe_55 >= 18.0`).
  3. Recognize layer-8 Zebras (not only layer >= 9) and opponent Bloon Boost in R13 rush checks.
  4. Allow selling Farms/Plantations during a genuine R13 Zebra/Rainbow rush for 2nd `4-2` Jugg / `1-3` ODS / `0-4` SMFC + Trip Darts.
- **Per-Game JSONL:** `logs/phase0_probes/r13_parity_games.jsonl`

## 1. Mirrored Evaluation Scorecard (400 Games/Matchup, Native `T=1.0/stoch`, Zero State Edits)

| Exploiter vs Patched `DFAReferenceController` | Exploiter W-D-L | Exploiter Score `(W+0.5D)/N` [95% CI] | DFA Score `(W+0.5D)/N` [95% CI] | Exp P0 / P1 | Avg / Med Term R | Pre-R18 Rush Wins | Top Sends / Game |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `frozen_exp_vs_dfa_ref` | `101-0-299` | **25.25%** [20.00%, 31.00%] | **74.75%** [69.00%, 80.25%] | 25.5% (51-0-149) / 25.0% (50-0-150) | R15.81 / R16 | 100/400 (25.0%) | `GrpZebra:48.1, SpcPink:28.8, SpcBlack:24.0, SpcWhite:23.0` |
| `fresh_exp_vs_patched_dfa_ref` | `400-0-0` | **100.00%** [100.00%, 100.00%] | **0.00%** [0.00%, 0.00%] | 100.0% (200-0-0) / 100.0% (200-0-0) | R14.26 / R14 | 349/400 (87.2%) | `SpcLead:29.4, SpcBlack:28.2, SpcPink:27.3, SpcBlue:14.6` |

## 2. Round Histograms & Send Telemetry

### `frozen_exp_vs_dfa_ref` (`C:/Users/Chris/.t3/projects/btdneryx/checkpoints_sanity/exp_vs_dfa_ref/spatial_latest.pt`)
- **All Terminal Rounds:** `{'11': 2, '13': 38, '14': 55, '15': 8, '16': 182, '17': 70, '18': 38, '19': 7}`
- **Exploiter Win Rounds:** `{'11': 2, '13': 38, '14': 54, '15': 4, '16': 2, '18': 1}`
- **Patched DFA Win Rounds:** `{'14': 1, '15': 4, '16': 180, '17': 70, '18': 37, '19': 7}`
- **Exploiter BB/g & TB/g:** `BB=1.15`, `TB=1.03` (per win: `BB=0.91`, `TB=0.10`)
- **Top Sends / Game:** `[['Send_GrpZebra', 48.07], ['Send_SpcPink', 28.75], ['Send_SpcBlack', 24.03], ['Send_SpcWhite', 22.96], ['Send_SpcLead', 8.05], ['Send_SpcBlue', 6.17], ['Send_GrpPink', 2.69], ['Send_GrpYellow', 2.0]]`
- **Top Sends / Exploiter Win:** `[['Send_SpcPink', 29.02], ['Send_GrpZebra', 22.67], ['Send_SpcBlack', 19.9], ['Send_SpcWhite', 18.76], ['Send_SpcBlue', 6.89], ['Send_SpcLead', 5.77], ['Send_GrpPink', 2.43], ['Send_GrpYellow', 1.81]]`

### `fresh_exp_vs_patched_dfa_ref` (`C:/Users/Chris/.t3/projects/btdneryx/checkpoints_phase0/exp_vs_patched_dfa_ref/spatial_latest.pt`)
- **All Terminal Rounds:** `{'12': 2, '13': 170, '14': 141, '15': 1, '16': 35, '18': 50, '19': 1}`
- **Exploiter Win Rounds:** `{'12': 2, '13': 170, '14': 141, '15': 1, '16': 35, '18': 50, '19': 1}`
- **Patched DFA Win Rounds:** `{}`
- **Exploiter BB/g & TB/g:** `BB=0.13`, `TB=0.01` (per win: `BB=0.13`, `TB=0.01`)
- **Top Sends / Game:** `[['Send_SpcLead', 29.35], ['Send_SpcBlack', 28.24], ['Send_SpcPink', 27.27], ['Send_SpcBlue', 14.61], ['Send_GrpZebra', 13.32], ['Send_RegRainbow', 3.79], ['Send_FCCeram', 1.09], ['Send_GrpWhite', 0.84]]`
- **Top Sends / Exploiter Win:** `[['Send_SpcLead', 29.35], ['Send_SpcBlack', 28.24], ['Send_SpcPink', 27.27], ['Send_SpcBlue', 14.61], ['Send_GrpZebra', 13.32], ['Send_RegRainbow', 3.79], ['Send_FCCeram', 1.09], ['Send_GrpWhite', 0.84]]`

