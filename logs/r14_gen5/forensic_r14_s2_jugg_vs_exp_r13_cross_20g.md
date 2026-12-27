# Matchup Forensics: `r14_s2_jugg` vs `exp_r13_cross`

- **Timestamp (UTC):** `2026-12-26T23:08:15Z` | **Elapsed:** `8.84s` | **Device:** `cuda`
- **Map:** `data/maps/offside.toml` | **Sim Hash:** `1978f5d76379096d...` | **Mirrored:** `True` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r14_gen5\post_main_league\r14_s2_jugg.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=1200`)
- **B:** `checkpoints_r14_gen5\post_main_league\exp_r13_cross.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=650`)

## Headline Result

- **Winner:** **r14_s2_jugg**
- **`r14_s2_jugg` W-D-L:** `20-0-0` (`N=20`) | **`(W+0.5D)/N`:** **`100.0%`** [95% Wilson CI: `83.9%`–`100.0%`]
- **Seat Split:** A=P0 `10-0-0` (`100.0%`) | A=P1 `10-0-0` (`100.0%`)
- **Death Round:** avg `R18.05` (med `R18.0`) | **Histogram:** `{'18': 19, '19': 1}` | **Tick (min/med/max):** `[6503, 6560, 6806]` (avg `328.9s`)

## When `r14_s2_jugg` Wins (`exp_r13_cross` Dies) (`n=20`)

- **Death Rounds:** avg `R18.05` (med `R18.0`) `{'18': 19, '19': 1}` | avg time `328.9s`
- **Killing Exit Threat:** Sources `{'Sent': 20}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `0.0%`, MOAB-class kills=18 (avg hp=77.1)
- **Top Killing Signatures:** `{'Sent:Boosted Moab': 16, 'Sent:Moab': 2, 'Sent:Ceramic': 1, 'Sent:Zebra': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '1.5/g (65.0%)', 'GroupedZebras': '0.3/g (25.0%)', 'SpacedLeads': '2.85/g (95.0%)', 'CamoLeads': '0.2/g (20.0%)', 'RegrowRainbows': '0.05/g (5.0%)', 'Moab': '0.95/g (95.0%)'}`
- **Winner Last-15s Actions:** `{'Sell': '7.85/g (100.0%)', 'BloonBoost': '0.5/g (50.0%)', 'TowerBoost': '0.95/g (95.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.8` (Spult `0.0`), `Trip=4.15`, `SMFC=0.05`, `Ace=0.15` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$1118`, `eco=448`, `TB_left=2.05` (unspent `100.0%`, active `85.0%`, cd `27.5s`), `spikes=0.0`, **`ZERO_LEAD_POP=4/20 (20.0%)`**, `ZERO_CAMO=10.0%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `r14_s2_jugg` | R18 | 6533 (`326.6s`) | Sent:Moab[BB] hp=121 | GroupedRainbows:1, SpacedLeads:3, Moab:1, Sell:10, BloonBoost:1, TowerBoost:1 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $2246 e431 TB=2(ON) sp=0 **ZERO_LEAD_POP** |
| 1 | P0 | `r14_s2_jugg` | R18 | 6503 (`325.1s`) | Sent:Moab[BB] hp=66 | GroupedRainbows:1, SpacedLeads:3, CamoLeads:1, Moab:1, Sell:8, TowerBoost:1 | J=1 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $1119 e460 TB=2(ON) sp=0 |
| 2 | P0 | `r14_s2_jugg` | R18 | 6551 (`327.5s`) | Sent:Moab[BB] hp=64 | GroupedRainbows:3, SpacedLeads:2, Moab:1, Sell:8, TowerBoost:1 | J=1 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $798 e472 TB=2(ON) sp=0 |
| 3 | P0 | `r14_s2_jugg` | R18 | 6557 (`327.8s`) | Sent:Moab[BB] hp=97 | SpacedLeads:4, Moab:1, Sell:6, TowerBoost:1 | J=1 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $72 e432 TB=2(ON) sp=0 |
| 4 | P0 | `r14_s2_jugg` | R18 | 6533 (`326.6s`) | Sent:Moab[BB] hp=74 | GroupedZebras:1, SpacedLeads:2, Moab:1, Sell:7, BloonBoost:1, TowerBoost:1 | J=1 T=3 SMFC=0 Ace=1(O0/G0) F=0(0/0/0/0) $1354 e443 TB=2(ON) sp=0 |
| 5 | P0 | `r14_s2_jugg` | R18 | 6539 (`326.9s`) | Sent:Moab[BB] hp=80 | GroupedRainbows:1, SpacedLeads:4, Moab:1, Sell:7, TowerBoost:1 | J=1 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $899 e430 TB=2(ON) sp=0 |
| 6 | P0 | `r14_s2_jugg` | R18 | 6578 (`328.9s`) | Sent:Ceramic | GroupedRainbows:1, SpacedLeads:5, Moab:1, Sell:9, BloonBoost:1, TowerBoost:1 | J=1 T=7 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $76 e429 TB=2(ON) sp=0 |
| 7 | P0 | `r14_s2_jugg` | R18 | 6521 (`326.0s`) | Sent:Moab hp=64 | SpacedLeads:5, Moab:1, Sell:9, TowerBoost:1 | J=1 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $420 e454 TB=3 sp=0 |
| 8 | P0 | `r14_s2_jugg` | R18 | 6641 (`332.0s`) | Sent:Moab[BB] hp=20 | GroupedRainbows:3, GroupedZebras:1, SpacedLeads:1, Moab:1, Sell:8, BloonBoost:1 | J=1 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $2002 e506 TB=2(ON) sp=0 |
| 9 | P0 | `r14_s2_jugg` | R19 | 6806 (`340.3s`) | Sent:Zebra | GroupedRainbows:6, GroupedZebras:1, SpacedLeads:1, Sell:3 | J=0 T=1 SMFC=1 Ace=0(O0/G0) F=0(0/0/0/0) $68 e417 TB=2(cd 18s) sp=0 **ZERO_LEAD_POP** |
| 10 | P1 | `r14_s2_jugg` | R18 | 6611 (`330.5s`) | Sent:Moab[BB] hp=105 | GroupedRainbows:2, GroupedZebras:1, SpacedLeads:1, RegrowRainbows:1, Moab:1, Sell:7 | J=1 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $3021 e453 TB=2(ON) sp=0 |
| 11 | P1 | `r14_s2_jugg` | R18 | 6587 (`329.3s`) | Sent:Moab[BB] hp=79 | SpacedLeads:4, Moab:1, Sell:8, BloonBoost:1, TowerBoost:1 | J=1 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $380 e469 TB=2(ON) sp=0 |
| 12 | P1 | `r14_s2_jugg` | R18 | 6575 (`328.7s`) | Sent:Moab[BB] hp=92 | GroupedRainbows:2, SpacedLeads:2, Moab:1, Sell:5, TowerBoost:1 | J=1 T=3 SMFC=0 Ace=1(O0/G0) F=0(0/0/0/0) $955 e444 TB=2(ON) sp=0 |
| 13 | P1 | `r14_s2_jugg` | R18 | 6551 (`327.5s`) | Sent:Moab[BB] hp=75 | SpacedLeads:3, CamoLeads:1, Moab:1, Sell:9, BloonBoost:1, TowerBoost:1 | J=1 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $742 e445 TB=2(ON) sp=0 |
| 14 | P1 | `r14_s2_jugg` | R18 | 6635 (`331.7s`) | Sent:Moab hp=113 | GroupedZebras:2, SpacedLeads:4, Moab:1, Sell:9, TowerBoost:1 | J=0 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $2472 e427 TB=2(cd 26s) sp=0 **ZERO_LEAD_POP** |
| 15 | P1 | `r14_s2_jugg` | R18 | 6533 (`326.6s`) | Sent:Moab[BB] hp=65 | GroupedRainbows:1, SpacedLeads:3, CamoLeads:1, Moab:1, Sell:9, TowerBoost:1 | J=1 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $130 e441 TB=2(ON) sp=0 |
| 16 | P1 | `r14_s2_jugg` | R18 | 6617 (`330.8s`) | Sent:Moab[BB] hp=84 | SpacedLeads:4, CamoLeads:1, Moab:1, Sell:11, BloonBoost:1, TowerBoost:1 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $2758 e455 TB=2(ON) sp=0 **ZERO_LEAD_POP** |
| 17 | P1 | `r14_s2_jugg` | R18 | 6593 (`329.6s`) | Sent:Moab[BB] hp=66 | GroupedRainbows:5, Moab:1, Sell:8, BloonBoost:1, TowerBoost:1 | J=1 T=4 SMFC=0 Ace=1(O0/G0) F=0(0/0/0/0) $629 e462 TB=2(ON) sp=0 |
| 18 | P1 | `r14_s2_jugg` | R18 | 6563 (`328.1s`) | Sent:Moab[BB] hp=85 | GroupedRainbows:1, SpacedLeads:4, Moab:1, Sell:8, BloonBoost:1, TowerBoost:1 | J=1 T=6 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $686 e431 TB=2(ON) sp=0 |
| 19 | P1 | `r14_s2_jugg` | R18 | 6521 (`326.0s`) | Sent:Moab[BB] hp=37 | GroupedRainbows:3, SpacedLeads:2, Moab:1, Sell:8, BloonBoost:1, TowerBoost:1 | J=1 T=6 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $1538 e470 TB=2(ON) sp=0 |
