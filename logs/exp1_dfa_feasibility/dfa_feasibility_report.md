# Experiment #1 — Upgraded-Farm Defensive DFA Feasibility Report

- **Timestamp (UTC):** `2026-12-23T20:31:32Z`
- **sim_hash:** `c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228`
- **Map:** `data/maps/offside.toml` (100% map-agnostic via `compute_placement_oracle`, `grid_step=8.0, top_k=64, min_dist_px=24.0`)
- **Frame skip:** `6` (3.33 Hz) | **Max ticks:** `20000` | **Neural sim2real:** `True`
- **Elapsed:** `129.5s`

## 1. Matchup Scoreboard

| Opponent | N | DFA WR% [95% Wilson CI] | W-D-L | P0 / P1 WR% | Avg R (Med / Max) | R18+% | R25+% | R30+% | R35+% |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `v4_macro_v1` | 200 | **0.0%** [0.0%, 1.9%] | 0-0-200 | 0.0% / 0.0% | 14.5 (14 / 18) | 20.0% | 0.0% | 0.0% | 0.0% |
| `exploiter_vs_macro_v1` | 200 | **0.0%** [0.0%, 1.9%] | 0-0-200 | 0.0% / 0.0% | 13.8 (14 / 16) | 0.0% | 0.0% | 0.0% | 0.0% |
| `v4_champ_v3` | 200 | **0.0%** [0.0%, 1.9%] | 0-0-200 | 0.0% / 0.0% | 13.8 (13 / 18) | 15.0% | 0.0% | 0.0% | 0.0% |
| `Grandmaster` | 200 | **76.5%** [70.2%, 81.8%] | 153-0-47 | P0 | 24.1 (25 / 28) | 100.0% | 76.5% | 0.0% | 0.0% |
| `Self-Mirror` | 100 | **0.0%** [0.0%, 3.7%] | 0-0-100 | P0 | 45.0 (45 / 45) | 100.0% | 100.0% | 100.0% | 100.0% |

## 2. Economy, Upgraded Farming & Ability Telemetry

| Opponent | UpgFarmP1 | Max 2-0+ | Max 3-0+ | Max 4-0+ | Max 4-2 BRF | GZ Acts | SMFC Acts | TowerBoost | Spikes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v4_macro_v1` | 5.50 | 2.46 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 2.90 | 3.00 |
| `exploiter_vs_macro_v1` | 5.05 | 2.27 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 2.91 | 3.00 |
| `v4_champ_v3` | 5.08 | 2.32 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 2.88 | 3.00 |
| `Grandmaster` | 16.57 | 4.00 | 3.53 | 0.00 | 0.00 | 4.22 | 1.00 | 1.37 | 2.52 |
| `Self-Mirror` | 27.00 | 4.00 | 4.00 | 4.00 | 4.00 | 59.00 | 12.00 | 1.00 | 3.00 |

## 3. Net Worth Comparison (Cash + 0.80×Board) at R12 / R15 / R18 / R22

| Opponent | R12 (DFA vs Opp, Δ) | R15 (DFA vs Opp, Δ) | R18 (DFA vs Opp, Δ) | R22 (DFA vs Opp, Δ) |
| :--- | :---: | :---: | :---: | :---: |
| `v4_macro_v1` | $11,016 vs $8,114 (+2,902, n=188) | $15,597 vs $10,478 (+5,119, n=54) | $21,420 vs $15,142 (+6,278, n=40) | — |
| `exploiter_vs_macro_v1` | $11,000 vs $7,755 (+3,246, n=187) | $15,421 vs $10,413 (+5,008, n=22) | — | — |
| `v4_champ_v3` | $11,511 vs $7,674 (+3,838, n=172) | $16,114 vs $10,418 (+5,696, n=31) | $22,035 vs $16,040 (+5,994, n=30) | — |
| `Grandmaster` | $13,201 vs $11,528 (+1,673, n=200) | $20,044 vs $16,237 (+3,807, n=200) | $28,317 vs $22,628 (+5,689, n=200) | $29,915 vs $16,865 (+13,050, n=153) |
| `Self-Mirror` | $13,482 vs $13,482 (+0, n=100) | $20,952 vs $20,952 (+0, n=100) | $28,827 vs $28,827 (+0, n=100) | $45,538 vs $48,841 (-3,303, n=100) |

## 4. Loss Forensics (Every DFA Ref Loss)

### `v4_macro_v1` (200 losses)
- **Death round histogram:** `{10: 1, 11: 11, 12: 7, 13: 25, 14: 102, 15: 8, 16: 4, 17: 2, 18: 40}`
- **Sent max layer at death:** `{'Lead': 141, 'MOAB': 32, 'Black': 14, 'Ceramic': 5, 'Pink': 2, 'White': 2, 'Yellow': 1, 'Rainbow': 1, 'Blue': 1, 'Zebra': 1}` (Camo: `0.5%`, Regrow: `0.0%`)
- **AI max layer at death:** `{'Yellow': 105, 'Pink': 27, 'Green': 27, 'White': 17, 'Blue': 11, 'None': 7, 'Red': 4, 'Zebra': 2}`
- **Mean Cash / Net Worth at death:** `$863` / `$16,178`

### `exploiter_vs_macro_v1` (200 losses)
- **Death round histogram:** `{10: 1, 11: 12, 12: 5, 13: 29, 14: 131, 15: 11, 16: 11}`
- **Sent max layer at death:** `{'Lead': 179, 'Black': 15, 'Zebra': 4, 'Yellow': 1, 'White': 1}` (Camo: `0.0%`, Regrow: `11.5%`)
- **AI max layer at death:** `{'Yellow': 132, 'Green': 28, 'Blue': 12, 'Pink': 12, 'Zebra': 9, 'Red': 5, 'None': 1, 'White': 1}`
- **Mean Cash / Net Worth at death:** `$718` / `$14,633`

### `v4_champ_v3` (200 losses)
- **Death round histogram:** `{10: 4, 11: 23, 12: 7, 13: 68, 14: 67, 16: 1, 18: 30}`
- **Sent max layer at death:** `{'Lead': 121, 'Zebra': 42, 'MOAB': 28, 'Black': 5, 'Ceramic': 2, 'White': 1, 'Pink': 1}` (Camo: `0.0%`, Regrow: `0.0%`)
- **AI max layer at death:** `{'Yellow': 84, 'Pink': 36, 'Green': 30, 'Blue': 22, 'Red': 12, 'White': 11, 'None': 4, 'Zebra': 1}`
- **Mean Cash / Net Worth at death:** `$748` / `$15,256`

### `Grandmaster` (47 losses)
- **Death round histogram:** `{18: 47}`
- **Sent max layer at death:** `{'Zebra': 47}` (Camo: `0.0%`, Regrow: `0.0%`)
- **AI max layer at death:** `{'White': 47}`
- **Mean Cash / Net Worth at death:** `$2,394` / `$29,962`

### `Self-Mirror` (100 losses)
- **Death round histogram:** `{45: 100}`
- **Sent max layer at death:** `{'None': 100}` (Camo: `0.0%`, Regrow: `0.0%`)
- **AI max layer at death:** `{'ZOMG': 100}`
- **Mean Cash / Net Worth at death:** `$50,418` / `$247,454`

