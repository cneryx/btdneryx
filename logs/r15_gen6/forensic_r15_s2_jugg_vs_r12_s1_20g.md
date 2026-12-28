# Matchup Forensics: `r15_s2_jugg` vs `r12_s1`

- **Timestamp (UTC):** `2026-12-27T04:25:22Z` | **Elapsed:** `9.53s` | **Device:** `cuda`
- **Map:** `data/maps/offside.toml` | **Sim Hash:** `1978f5d76379096d...` | **Mirrored:** `True` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r15_gen6\post_main_league\r15_s2_jugg.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=150`)
- **B:** `checkpoints_r15_gen6\post_main_league\r12_s1.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=1000`)

## Headline Result

- **Winner:** **r12_s1**
- **`r15_s2_jugg` W-D-L:** `3-0-17` (`N=20`) | **`(W+0.5D)/N`:** **`15.0%`** [95% Wilson CI: `5.2%`–`36.0%`]
- **Seat Split:** A=P0 `0-0-10` (`0.0%`) | A=P1 `3-0-7` (`30.0%`)
- **Death Round:** avg `R18.00` (med `R19.0`) | **Histogram:** `{'11': 1, '12': 1, '17': 1, '18': 3, '19': 14}` | **Tick (min/med/max):** `[3692, 6888, 7141]` (avg `327.1s`)

## When `r15_s2_jugg` Wins (`r12_s1` Dies) (`n=3`)

- **Death Rounds:** avg `R18.33` (med `R19.0`) `{'17': 1, '19': 2}` | avg time `334.3s`
- **Killing Exit Threat:** Sources `{'Sent': 3}` | Flags: Camo `0.0%`, Lead `33.3%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'Sent:Boosted Green': 1, 'Sent:Lead': 1, 'Sent:Black': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '9.33/g (100.0%)', 'GroupedZebras': '0.33/g (33.3%)', 'SpacedLeads': '1.67/g (66.7%)'}`
- **Winner Last-15s Actions:** `{'Sell': '8.33/g (100.0%)', 'BloonBoost': '0.33/g (33.3%)', 'TowerBoost': '0.33/g (33.3%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.0` (Spult `0.0`), `Trip=9.67`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$1727`, `eco=435`, `TB_left=2.0` (unspent `100.0%`, active `66.7%`, cd `28.5s`), `spikes=1.0`, **`ZERO_LEAD_POP=3/3 (100.0%)`**, `ZERO_CAMO=33.3%`

## When `r12_s1` Wins (`r15_s2_jugg` Dies) (`n=17`)

- **Death Rounds:** avg `R17.94` (med `R19.0`) `{'11': 1, '12': 1, '18': 3, '19': 12}` | avg time `325.9s`
- **Killing Exit Threat:** Sources `{'Sent': 12, 'AI': 5}` | Flags: Camo `0.0%`, Lead `29.4%`, Regrow `0.0%`, MOAB-class kills=1 (avg hp=85.0)
- **Top Killing Signatures:** `{'Sent:Lead': 5, 'AI:Red': 2, 'Sent:Yellow': 2, 'AI:Yellow': 2, 'Sent:Boosted Zebra': 1, 'Sent:Green': 1, 'Sent:Black': 1, 'Sent:Boosted White': 1, 'AI:Pink': 1, 'Sent:Boosted Moab': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '1.71/g (41.2%)', 'GroupedZebras': '2.47/g (64.7%)', 'SpacedLeads': '2.59/g (76.5%)', 'CamoLeads': '0.35/g (35.3%)', 'Moab': '0.18/g (17.6%)'}`
- **Winner Last-15s Actions:** `{'Sell': '2.94/g (88.2%)', 'BloonBoost': '0.06/g (5.9%)', 'TowerBoost': '0.71/g (70.6%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.0` (Spult `0.18`), `Trip=3.65`, `SMFC=0.06`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$1207`, `eco=406`, `TB_left=2.06` (unspent `100.0%`, active `23.5%`, cd `15.9s`), `spikes=0.24`, **`ZERO_LEAD_POP=17/17 (100.0%)`**, `ZERO_CAMO=58.8%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `r12_s1` | R11 | 3692 (`184.6s`) | Sent:Lead[L] | SpacedLeads:3 | J=0 T=6 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $223 e304 TB=2(ON) sp=0 **ZERO_LEAD_POP** |
| 1 | P0 | `r12_s1` | R12 | 4331 (`216.6s`) | Sent:Lead[L] | SpacedLeads:3 | J=0 T=6 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $1052 e369 TB=3(cd 2s) sp=0 **ZERO_LEAD_POP** |
| 2 | P0 | `r12_s1` | R18 | 6590 (`329.5s`) | Sent:Zebra[BB] | SpacedLeads:3, CamoLeads:1, Moab:1, Sell:5 | J=0 T=0 SMFC=1 Ace=0(O0/G0) F=0(0/0/0/0) $1194 e348 TB=2(ON) sp=2 **ZERO_LEAD_POP** |
| 3 | P0 | `r12_s1` | R19 | 6907 (`345.3s`) | Sent:Green | GroupedZebras:7, SpacedLeads:4, Sell:4, TowerBoost:1 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $599 e385 TB=2(cd 12s) sp=0 **ZERO_LEAD_POP** |
| 4 | P0 | `r12_s1` | R19 | 6950 (`347.5s`) | Sent:Black | GroupedRainbows:5, GroupedZebras:6, Sell:4, TowerBoost:1 | J=0 T=6 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $333 e442 TB=2(cd 10s) sp=0 **ZERO_LEAD_POP** |
| 5 | P0 | `r12_s1` | R19 | 6773 (`338.6s`) | AI:Red | GroupedRainbows:2, GroupedZebras:7, Sell:3, TowerBoost:1 | J=0 T=6 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $30 e380 TB=2(cd 11s) sp=0 **ZERO_LEAD_POP** |
| 6 | P0 | `r12_s1` | R19 | 6912 (`345.6s`) | Sent:Yellow | GroupedRainbows:3, GroupedZebras:2, SpacedLeads:3, CamoLeads:1, Sell:3, TowerBoost:1 | J=0 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $1016 e430 TB=2(cd 11s) sp=0 **ZERO_LEAD_POP** |
| 7 | P0 | `r12_s1` | R19 | 7141 (`357.0s`) | Sent:Lead[L] | GroupedZebras:4, SpacedLeads:5, Sell:3, TowerBoost:1 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $116 e466 TB=2(cd 11s) sp=0 **ZERO_LEAD_POP** |
| 8 | P0 | `r12_s1` | R19 | 6967 (`348.3s`) | Sent:Lead[L] | GroupedRainbows:3, GroupedZebras:2, CamoLeads:1, Sell:3, TowerBoost:1 | J=0 T=1 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $1120 e447 TB=2(cd 11s) sp=0 **ZERO_LEAD_POP** |
| 9 | P0 | `r12_s1` | R19 | 6908 (`345.4s`) | Sent:Yellow | GroupedZebras:2, SpacedLeads:5, FastCooldownCeramic:1, Sell:2, TowerBoost:1 | J=0 T=2 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $514 e488 TB=2(cd 13s) sp=0 **ZERO_LEAD_POP** |
| 10 | P1 | `r12_s1` | R18 | 6480 (`324.0s`) | Sent:White[BB] | SpacedLeads:4, Moab:1, Sell:4 | J=0 T=0 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $7869 e358 TB=2(ON) sp=1 **ZERO_LEAD_POP** |
| 11 | P1 | `r15_s2_jugg` | R17 | 6293 (`314.6s`) | Sent:Green[BB] | GroupedRainbows:12, Sell:10, BloonBoost:1, TowerBoost:1 | J=0 T=8 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $1165 e440 TB=2(cd 21s) sp=3 **ZERO_LEAD_POP** |
| 12 | P1 | `r15_s2_jugg` | R19 | 6901 (`345.0s`) | Sent:Lead[L] | GroupedRainbows:7, GroupedZebras:1, SpacedLeads:2, Sell:9 | J=0 T=11 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $1638 e405 TB=2(ON) sp=0 **ZERO_LEAD_POP** |
| 13 | P1 | `r12_s1` | R19 | 6874 (`343.7s`) | AI:Yellow | GroupedRainbows:6, GroupedZebras:1, SpacedLeads:1, FastCooldownCeramic:1, Sell:5, TowerBoost:1 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $462 e425 TB=2(cd 12s) sp=0 **ZERO_LEAD_POP** |
| 14 | P1 | `r12_s1` | R19 | 6963 (`348.1s`) | AI:Pink | GroupedRainbows:5, GroupedZebras:5, CamoLeads:1, Sell:3, TowerBoost:1 | J=0 T=2 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $289 e402 TB=2(cd 11s) sp=0 **ZERO_LEAD_POP** |
| 15 | P1 | `r12_s1` | R19 | 6906 (`345.3s`) | AI:Red | GroupedZebras:3, SpacedLeads:5, CamoLeads:1, Sell:2, TowerBoost:1 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $51 e398 TB=2(cd 13s) sp=0 **ZERO_LEAD_POP** |
| 16 | P1 | `r12_s1` | R19 | 6865 (`343.2s`) | AI:Yellow | GroupedRainbows:5, GroupedZebras:3, SpacedLeads:1, Sell:2, TowerBoost:1 | J=0 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $191 e386 TB=2(cd 13s) sp=0 **ZERO_LEAD_POP** |
| 17 | P1 | `r12_s1` | R18 | 6551 (`327.5s`) | Sent:Moab[BB] hp=85 | SpacedLeads:4, Moab:1, Sell:4, BloonBoost:1 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $5196 e438 TB=2(ON) sp=1 **ZERO_LEAD_POP** |
| 18 | P1 | `r12_s1` | R19 | 6998 (`349.9s`) | Sent:Lead[L] | SpacedLeads:3, CamoLeads:1, Sell:3, TowerBoost:1 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $266 e426 TB=2(cd 10s) sp=0 **ZERO_LEAD_POP** |
| 19 | P1 | `r15_s2_jugg` | R19 | 6863 (`343.1s`) | Sent:Black | GroupedRainbows:9, SpacedLeads:3, Sell:6 | J=0 T=10 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $2377 e460 TB=2(ON) sp=0 **ZERO_LEAD_POP** |
