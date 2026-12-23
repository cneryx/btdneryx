# Experiment #1 — Upgraded-Farm Defensive DFA Feasibility Report

- **Timestamp (UTC):** `2026-12-23T22:26:06Z`
- **sim_hash:** `c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228`
- **Map:** `data/maps/offside.toml` (100% map-agnostic via `compute_placement_oracle`, `grid_step=8.0, top_k=64, min_dist_px=24.0`)
- **Frame skip:** `6` (3.33 Hz) | **Max ticks:** `20000` | **Neural sim2real:** `True`
- **Elapsed:** `202.9s`

## 1. Matchup Scoreboard

| Opponent | N | DFA WR% [95% Wilson CI] | W-D-L | P0 / P1 WR% | Avg R (Med / Max) | R18+% | R25+% | R30+% | R35+% |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `v4_macro_v1` | 200 | **79.0%** [72.8%, 84.1%] | 158-0-42 | 79.0% / 79.0% | 20.0 (20 / 25) | 99.5% | 0.5% | 0.0% | 0.0% |
| `exploiter_vs_macro_v1` | 200 | **73.2%** [66.7%, 78.9%] | 146-1-53 | 76.0% / 70.5% | 19.5 (20 / 20) | 94.0% | 0.0% | 0.0% | 0.0% |
| `v4_champ_v3` | 200 | **89.5%** [84.5%, 93.0%] | 178-2-20 | 89.5% / 89.5% | 19.6 (20 / 20) | 94.5% | 0.0% | 0.0% | 0.0% |
| `Grandmaster` | 200 | **76.5%** [70.2%, 81.8%] | 153-0-47 | P0 | 26.2 (25 / 28) | 100.0% | 100.0% | 0.0% | 0.0% |
| `Self-Mirror` | 100 | **0.0%** [0.0%, 3.7%] | 0-0-100 | P0 | 35.0 (35 / 35) | 100.0% | 100.0% | 100.0% | 100.0% |

## 2. Economy, Upgraded Farming & Ability Telemetry

| Opponent | UpgFarmP1 | Max 2-0+ | Max 3-0+ | Max 4-0+ | Max 4-2 BRF | GZ Acts | SMFC Acts | TowerBoost | Spikes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v4_macro_v1` | 6.21 | 2.98 | 0.00 | 0.00 | 0.00 | 0.00 | 3.99 | 3.00 | 3.00 |
| `exploiter_vs_macro_v1` | 5.49 | 2.42 | 0.00 | 0.00 | 0.00 | 0.00 | 3.42 | 3.00 | 3.00 |
| `v4_champ_v3` | 5.91 | 2.87 | 0.00 | 0.00 | 0.00 | 0.00 | 3.71 | 3.00 | 3.00 |
| `Grandmaster` | 26.25 | 4.00 | 1.48 | 0.00 | 0.00 | 4.25 | 3.98 | 2.50 | 3.00 |
| `Self-Mirror` | 27.00 | 4.00 | 4.00 | 0.00 | 0.00 | 21.00 | 6.00 | 3.00 | 3.00 |

## 3. Net Worth Comparison (Cash + 0.80×Board) at R12 / R15 / R18 / R22

| Opponent | R12 (DFA vs Opp, Δ) | R15 (DFA vs Opp, Δ) | R18 (DFA vs Opp, Δ) | R22 (DFA vs Opp, Δ) |
| :--- | :---: | :---: | :---: | :---: |
| `v4_macro_v1` | $10,938 vs $8,100 (+2,837, n=200) | $15,428 vs $10,207 (+5,220, n=200) | $21,218 vs $14,461 (+6,757, n=199) | $22,633 vs $15,589 (+7,044, n=1) |
| `exploiter_vs_macro_v1` | $10,878 vs $7,620 (+3,259, n=200) | $15,163 vs $9,848 (+5,315, n=197) | $20,036 vs $12,496 (+7,540, n=188) | — |
| `v4_champ_v3` | $11,198 vs $7,794 (+3,404, n=200) | $15,403 vs $9,581 (+5,822, n=190) | $21,151 vs $14,670 (+6,481, n=189) | — |
| `Grandmaster` | $12,313 vs $11,591 (+722, n=200) | $19,012 vs $16,129 (+2,883, n=200) | $26,063 vs $22,221 (+3,842, n=200) | $27,529 vs $15,969 (+11,560, n=200) |
| `Self-Mirror` | $12,313 vs $12,313 (+0, n=100) | $19,002 vs $19,002 (+0, n=100) | $26,356 vs $26,356 (+0, n=100) | $36,938 vs $37,176 (-238, n=100) |

## 4. Loss Forensics (Every DFA Ref Loss)

### `v4_macro_v1` (42 losses)
- **Death round histogram:** `{16: 1, 19: 4, 20: 37}`
- **Sent max layer at death:** `{'Lead': 33, 'Ceramic': 4, 'Zebra': 2, 'MOAB': 2, 'Pink': 1}` (Camo: `0.0%`, Regrow: `0.0%`)
- **AI max layer at death:** `{'Rainbow': 27, 'Zebra': 10, 'White': 2, 'Lead': 1, 'None': 1, 'Black': 1}`
- **Mean Cash / Net Worth at death:** `$2,842` / `$20,212`

### `exploiter_vs_macro_v1` (53 losses)
- **Death round histogram:** `{14: 3, 15: 3, 16: 4, 17: 2, 18: 9, 19: 20, 20: 12}`
- **Sent max layer at death:** `{'Lead': 23, 'Ceramic': 19, 'Zebra': 6, 'Rainbow': 5}` (Camo: `0.0%`, Regrow: `18.9%`)
- **AI max layer at death:** `{'Zebra': 15, 'White': 9, 'Pink': 6, 'Lead': 6, 'Green': 4, 'Black': 4, 'Rainbow': 4, 'Yellow': 3, 'Blue': 1, 'None': 1}`
- **Mean Cash / Net Worth at death:** `$1,647` / `$17,325`

### `v4_champ_v3` (20 losses)
- **Death round histogram:** `{13: 2, 14: 8, 16: 1, 19: 2, 20: 7}`
- **Sent max layer at death:** `{'Zebra': 8, 'Lead': 6, 'Ceramic': 3, 'Black': 1, 'White': 1, 'Rainbow': 1}` (Camo: `0.0%`, Regrow: `0.0%`)
- **AI max layer at death:** `{'Rainbow': 7, 'Green': 4, 'Yellow': 2, 'Blue': 2, 'Red': 2, 'None': 1, 'Zebra': 1, 'White': 1}`
- **Mean Cash / Net Worth at death:** `$1,247` / `$17,075`

### `Grandmaster` (47 losses)
- **Death round histogram:** `{25: 47}`
- **Sent max layer at death:** `{'None': 47}` (Camo: `0.0%`, Regrow: `0.0%`)
- **AI max layer at death:** `{'Ceramic': 47}`
- **Mean Cash / Net Worth at death:** `$17,153` / `$25,969`

### `Self-Mirror` (100 losses)
- **Death round histogram:** `{35: 100}`
- **Sent max layer at death:** `{'None': 100}` (Camo: `0.0%`, Regrow: `0.0%`)
- **AI max layer at death:** `{'Ceramic': 100}`
- **Mean Cash / Net Worth at death:** `$17,153` / `$27,677`

