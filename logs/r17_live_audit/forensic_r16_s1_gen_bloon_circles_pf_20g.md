# Matchup Forensics: `r16_s1_gen` vs `ProFarm`

- **Timestamp (UTC):** `2026-12-27T13:14:13Z` | **Elapsed:** `5.77s` | **Device:** `cpu`
- **Map:** `data/maps/bloon_circles.toml` | **Sim Hash:** `94f09faeff29dd7b...` | **Mirrored:** `False` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r16_gen7\end_league\r16_s1_gen.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=1200`)
- **B:** Rust Bot `ProFarm` (`mode=5`)

## Headline Result

- **Winner:** **r16_s1_gen**
- **`r16_s1_gen` W-D-L:** `18-0-2` (`N=20`) | **`(W+0.5D)/N`:** **`90.0%`** [95% Wilson CI: `69.9%`–`97.2%`]
- **Death Round:** avg `R31.00` (med `R32.0`) | **Histogram:** `{'13': 1, '24': 1, '28': 1, '29': 1, '32': 13, '33': 1, '35': 1, '42': 1}` | **Tick (min/med/max):** `[4852, 13505, 18229]` (avg `651.2s`)

## When `r16_s1_gen` Wins (`ProFarm` Dies) (`n=18`)

- **Death Rounds:** avg `R30.78` (med `R32.0`) `{'13': 1, '28': 1, '29': 1, '32': 13, '33': 1, '35': 1}` | avg time `645.5s`
- **Killing Exit Threat:** Sources `{'AI': 16, 'Sent': 2}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'AI:Yellow': 6, 'AI:Pink': 5, 'AI:Green': 3, 'AI:Blue': 2, 'Sent:Boosted Green': 1, 'Sent:Green': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '0.28/g (5.6%)', 'GroupedZebras': '0.33/g (16.7%)', 'SpacedLeads': '4.5/g (100.0%)', 'CamoLeads': '0.33/g (33.3%)', 'Bfb': '0.78/g (55.6%)'}`
- **Winner Last-15s Actions:** `{'Sell': '1.5/g (83.3%)', 'TowerBoost': '0.11/g (11.1%)'}`
- **Loser Defense at Death (avg):** `Jugg=2.94` (Spult `0.94`), `Trip=3.06`, `SMFC=0.78`, `Ace=0.94` (`ODS=0.89`, `GZ=0.06`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$3564`, `eco=15`, `TB_left=0.17` (unspent `11.1%`, active `5.6%`, cd `4.4s`), `spikes=0.56`, **`ZERO_LEAD_POP=0/18 (0.0%)`**, `ZERO_CAMO=0.0%`

## When `ProFarm` Wins (`r16_s1_gen` Dies) (`n=2`)

- **Death Rounds:** avg `R33.00` (med `R33.0`) `{'24': 1, '42': 1}` | avg time `702.5s`
- **Killing Exit Threat:** Sources `{'Sent': 1, 'AI': 1}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'Sent:Boosted Yellow': 1, 'AI:Blue': 1}`
- **Winner Last-15s Sends:** `{}`
- **Winner Last-15s Actions:** `{'Sell': '1.5/g (50.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=1.0` (Spult `0.0`), `Trip=12.5`, `SMFC=3.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$2286`, `eco=348`, `TB_left=0.0` (unspent `0.0%`, active `0.0%`, cd `12.9s`), `spikes=0.5`, **`ZERO_LEAD_POP=0/2 (0.0%)`**, `ZERO_CAMO=0.0%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `r16_s1_gen` | R13 | 4852 (`242.6s`) | Sent:Green[BB] | GroupedRainbows:5, GroupedZebras:4, SpacedLeads:1, Sell:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $449 e273 TB=2(cd 3s) sp=0 |
| 1 | P0 | `ProFarm` | R24 | 9874 (`493.7s`) | Sent:Yellow[BB] | - | J=1 T=16 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $610 e659 TB=0(cd 26s) sp=0 |
| 2 | P0 | `r16_s1_gen` | R29 | 11543 (`577.1s`) | AI:Blue | SpacedLeads:4 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $6348 e0 TB=1 sp=0 |
| 3 | P0 | `r16_s1_gen` | R28 | 11593 (`579.6s`) | AI:Pink | SpacedLeads:5, CamoLeads:1, Sell:1 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $5101 e0 TB=0 sp=0 |
| 4 | P0 | `r16_s1_gen` | R32 | 13429 (`671.4s`) | AI:Yellow | SpacedLeads:5, CamoLeads:1, FastCooldownBfb:1, Sell:3 | J=3 T=4 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $1453 e0 TB=0(cd 2s) sp=0 |
| 5 | P0 | `r16_s1_gen` | R32 | 13593 (`679.6s`) | Sent:Green | SpacedLeads:6, CamoLeads:1, Sell:2, TowerBoost:1 | J=3 T=2 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $10191 e0 TB=0(cd 2s) sp=1 |
| 6 | P0 | `r16_s1_gen` | R32 | 13515 (`675.7s`) | AI:Pink | SpacedLeads:4, CamoLeads:1, Bfb:1, Sell:1 | J=3 T=3 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $1142 e0 TB=0(cd 0s) sp=1 |
| 7 | P0 | `r16_s1_gen` | R32 | 13438 (`671.8s`) | AI:Yellow | SpacedLeads:5, FastCooldownBfb:1, Sell:3 | J=3 T=3 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $1118 e0 TB=0 sp=0 |
| 8 | P0 | `r16_s1_gen` | R32 | 13435 (`671.7s`) | AI:Green | SpacedLeads:3, CamoLeads:1, FastCooldownBfb:1 | J=3 T=2 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $1577 e0 TB=0(cd 0s) sp=2 |
| 9 | P0 | `r16_s1_gen` | R32 | 13594 (`679.6s`) | AI:Blue | SpacedLeads:5, FastCooldownBfb:2, Sell:2 | J=3 T=3 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $4208 e0 TB=0(cd 0s) sp=1 |
| 10 | P0 | `r16_s1_gen` | R32 | 13506 (`675.2s`) | AI:Pink | SpacedLeads:5, Sell:1 | J=3 T=2 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $8505 e0 TB=0(cd 2s) sp=1 |
| 11 | P0 | `r16_s1_gen` | R32 | 13600 (`679.9s`) | AI:Yellow | SpacedLeads:4, FastCooldownBfb:3, Sell:2 | J=3 T=2 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $5244 e0 TB=0(cd 12s) sp=1 |
| 12 | P0 | `r16_s1_gen` | R32 | 13531 (`676.5s`) | AI:Yellow | GroupedZebras:1, SpacedLeads:5, CamoLeads:1, Sell:2 | J=3 T=4 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $1086 e0 TB=0 sp=0 |
| 13 | P0 | `r16_s1_gen` | R32 | 13349 (`667.4s`) | AI:Green | SpacedLeads:7 | J=3 T=2 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $9679 e0 TB=0 sp=0 |
| 14 | P0 | `r16_s1_gen` | R32 | 13504 (`675.1s`) | AI:Yellow | SpacedLeads:1, FastCooldownBfb:1, Sell:1 | J=3 T=2 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $1694 e0 TB=0(cd 3s) sp=1 |
| 15 | P0 | `r16_s1_gen` | R33 | 13690 (`684.4s`) | AI:Green | GroupedZebras:1, SpacedLeads:6, FastCooldownBfb:1, Sell:1 | J=3 T=3 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $1190 e0 TB=0(cd 23s) sp=0 |
| 16 | P0 | `r16_s1_gen` | R32 | 13646 (`682.2s`) | AI:Pink | SpacedLeads:5, FastCooldownBfb:1, Sell:4 | J=3 T=3 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $1561 e0 TB=0(cd 3s) sp=1 |
| 17 | P0 | `r16_s1_gen` | R32 | 13468 (`673.3s`) | AI:Yellow | SpacedLeads:6, FastCooldownBfb:2, Sell:2 | J=3 T=3 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $1026 e0 TB=0(ON) sp=1 |
| 18 | P0 | `r16_s1_gen` | R35 | 15128 (`756.3s`) | AI:Pink | SpacedLeads:4, Sell:1 | J=3 T=3 SMFC=0 Ace=1(O0/G1) F=0(0/0/0/0) $2581 e0 TB=0 sp=0 |
| 19 | P0 | `ProFarm` | R42 | 18229 (`911.3s`) | AI:Blue | Sell:3 | J=1 T=9 SMFC=6 Ace=0(O0/G0) F=0(0/0/0/0) $3962 e38 TB=0(cd 0s) sp=1 |
