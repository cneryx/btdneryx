# Matchup Forensics: `r16_s1_gen` vs `ProFarm`

- **Timestamp (UTC):** `2026-12-27T13:14:48Z` | **Elapsed:** `1.84s` | **Device:** `cpu`
- **Map:** `data/maps/mayan_temple.toml` | **Sim Hash:** `c09ff42b6b8f6f22...` | **Mirrored:** `False` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r16_gen7\end_league\r16_s1_gen.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=1200`)
- **B:** Rust Bot `ProFarm` (`mode=5`)

## Headline Result

- **Winner:** **r16_s1_gen**
- **`r16_s1_gen` W-D-L:** `19-0-1` (`N=20`) | **`(W+0.5D)/N`:** **`95.0%`** [95% Wilson CI: `76.4%`–`99.1%`]
- **Death Round:** avg `R16.30` (med `R13.0`) | **Histogram:** `{'13': 11, '19': 5, '20': 2, '23': 1, '25': 1}` | **Tick (min/med/max):** `[4571, 4848, 9916]` (avg `303.7s`)

## When `r16_s1_gen` Wins (`ProFarm` Dies) (`n=19`)

- **Death Rounds:** avg `R16.11` (med `R13.0`) `{'13': 11, '19': 5, '20': 1, '23': 1, '25': 1}` | avg time `299.5s`
- **Killing Exit Threat:** Sources `{'Sent': 17, 'AI': 2}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'Sent:Yellow': 3, 'Sent:Boosted Red': 2, 'Sent:Green': 2, 'Sent:Ceramic': 2, 'Sent:Boosted Pink': 1, 'Sent:Boosted Green': 1, 'Sent:Blue': 1, 'Sent:Boosted Yellow': 1, 'Sent:Boosted Zebra': 1, 'Sent:White': 1, 'Sent:Black': 1, 'Sent:Pink': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '6.53/g (57.9%)', 'GroupedZebras': '1.79/g (52.6%)', 'SpacedLeads': '1.21/g (73.7%)', 'CamoLeads': '0.21/g (21.1%)', 'Moab': '0.16/g (15.8%)'}`
- **Winner Last-15s Actions:** `{'Sell': '2.63/g (63.2%)', 'BloonBoost': '0.58/g (57.9%)', 'TowerBoost': '0.68/g (68.4%)'}`
- **Loser Defense at Death (avg):** `Jugg=2.26` (Spult `0.32`), `Trip=4.0`, `SMFC=0.26`, `Ace=0.37` (`ODS=0.11`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$964`, `eco=256`, `TB_left=1.32` (unspent `73.7%`, active `0.0%`, cd `5.0s`), `spikes=0.26`, **`ZERO_LEAD_POP=0/19 (0.0%)`**, `ZERO_CAMO=0.0%`

## When `ProFarm` Wins (`r16_s1_gen` Dies) (`n=1`)

- **Death Rounds:** avg `R20.00` (med `R20.0`) `{'20': 1}` | avg time `383.5s`
- **Killing Exit Threat:** Sources `{'AI': 1}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'AI:Green': 1}`
- **Winner Last-15s Sends:** `{}`
- **Winner Last-15s Actions:** `{}`
- **Loser Defense at Death (avg):** `Jugg=1.0` (Spult `0.0`), `Trip=13.0`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$14`, `eco=500`, `TB_left=2.0` (unspent `100.0%`, active `0.0%`, cd `11.7s`), `spikes=0.0`, **`ZERO_LEAD_POP=0/1 (0.0%)`**, `ZERO_CAMO=0.0%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `r16_s1_gen` | R13 | 4711 (`235.6s`) | Sent:Pink[BB] | GroupedRainbows:11, GroupedZebras:3, SpacedLeads:1, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $93 e278 TB=2(cd 2s) sp=0 |
| 1 | P0 | `r16_s1_gen` | R13 | 4822 (`241.1s`) | Sent:Green[BB] | GroupedRainbows:10, GroupedZebras:6, SpacedLeads:1, CamoLeads:1, Sell:3, BloonBoost:1 | J=2 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $476 e275 TB=2 sp=0 |
| 2 | P0 | `r16_s1_gen` | R13 | 4708 (`235.4s`) | Sent:Blue | GroupedRainbows:9, GroupedZebras:4, SpacedLeads:2, Sell:4, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $379 e278 TB=2(cd 5s) sp=0 |
| 3 | P0 | `r16_s1_gen` | R13 | 4835 (`241.8s`) | Sent:Yellow | GroupedRainbows:10, GroupedZebras:3, SpacedLeads:1, CamoLeads:1, Sell:5, BloonBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $555 e279 TB=2(cd 2s) sp=1 |
| 4 | P0 | `r16_s1_gen` | R13 | 4571 (`228.6s`) | Sent:Red[BB] | GroupedRainbows:14, SpacedLeads:1, Sell:5, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $389 e264 TB=2(cd 4s) sp=1 |
| 5 | P0 | `r16_s1_gen` | R13 | 4696 (`234.8s`) | Sent:Yellow[BB] | GroupedRainbows:11, GroupedZebras:2, SpacedLeads:1, CamoLeads:1, Sell:5, BloonBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $391 e278 TB=2(cd 4s) sp=1 |
| 6 | P0 | `r16_s1_gen` | R13 | 4586 (`229.3s`) | Sent:Zebra[BB] | GroupedRainbows:12, GroupedZebras:3, SpacedLeads:1, Sell:4, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $439 e271 TB=2(cd 7s) sp=0 |
| 7 | P0 | `r16_s1_gen` | R13 | 4658 (`232.9s`) | Sent:Green | GroupedRainbows:13, GroupedZebras:6, Sell:6, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $207 e282 TB=2(cd 2s) sp=1 |
| 8 | P0 | `r16_s1_gen` | R13 | 4862 (`243.1s`) | Sent:Green | GroupedRainbows:10, GroupedZebras:1, SpacedLeads:2, Sell:6, BloonBoost:1, TowerBoost:1 | J=2 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $160 e272 TB=2(cd 2s) sp=0 |
| 9 | P0 | `r16_s1_gen` | R13 | 4674 (`233.7s`) | Sent:Yellow | GroupedRainbows:11, GroupedZebras:1, SpacedLeads:2, Sell:5, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $84 e282 TB=2(cd 3s) sp=1 |
| 10 | P0 | `r16_s1_gen` | R13 | 4749 (`237.5s`) | Sent:Red[BB] | GroupedRainbows:13, GroupedZebras:5, Sell:4, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $148 e275 TB=2(cd 3s) sp=0 |
| 11 | P0 | `r16_s1_gen` | R19 | 6994 (`349.7s`) | Sent:White | Moab:1 | J=2 T=3 SMFC=1 Ace=1(O0/G0) F=0(0/0/0/0) $95 e250 TB=1(cd 13s) sp=0 |
| 12 | P0 | `r16_s1_gen` | R19 | 7086 (`354.3s`) | Sent:Ceramic | Moab:1 | J=2 T=3 SMFC=1 Ace=0(O0/G0) F=0(0/0/0/0) $308 e250 TB=0(cd 12s) sp=0 |
| 13 | P0 | `r16_s1_gen` | R19 | 7100 (`355.0s`) | Sent:Black | SpacedLeads:1 | J=3 T=5 SMFC=0 Ace=1(O0/G0) F=0(0/0/0/0) $4624 e250 TB=1(cd 13s) sp=0 |
| 14 | P0 | `r16_s1_gen` | R19 | 7181 (`359.0s`) | Sent:Ceramic | Moab:1 | J=3 T=4 SMFC=0 Ace=1(O0/G0) F=0(0/0/0/0) $5506 e250 TB=0(cd 13s) sp=0 |
| 15 | P0 | `r16_s1_gen` | R19 | 7173 (`358.6s`) | Sent:Pink | SpacedLeads:2 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $302 e250 TB=1(cd 7s) sp=0 |
| 16 | P0 | `r16_s1_gen` | R20 | 7605 (`380.2s`) | Sent:Yellow | SpacedLeads:3, TowerBoost:1 | J=2 T=2 SMFC=1 Ace=1(O0/G0) F=0(0/0/0/0) $1033 e250 TB=0 sp=0 |
| 17 | P0 | `ProFarm` | R20 | 7671 (`383.5s`) | AI:Green | - | J=1 T=13 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $14 e500 TB=2(cd 12s) sp=0 |
| 18 | P0 | `r16_s1_gen` | R23 | 8900 (`445.0s`) | AI:Yellow | SpacedLeads:3 | J=3 T=4 SMFC=1 Ace=1(O0/G0) F=0(0/0/0/0) $1561 e194 TB=0 sp=0 |
| 19 | P0 | `r16_s1_gen` | R25 | 9916 (`495.8s`) | AI:Blue | SpacedLeads:2, CamoLeads:1, Sell:1, TowerBoost:1 | J=3 T=4 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $1571 e138 TB=0(cd 3s) sp=0 |
