# Matchup Forensics: `r16_s1_gen` vs `ProFarm`

- **Timestamp (UTC):** `2026-12-27T13:14:34Z` | **Elapsed:** `3.55s` | **Device:** `cpu`
- **Map:** `data/maps/battle_park.toml` | **Sim Hash:** `14ae78d71c113613...` | **Mirrored:** `False` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r16_gen7\end_league\r16_s1_gen.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=1200`)
- **B:** Rust Bot `ProFarm` (`mode=5`)

## Headline Result

- **Winner:** **r16_s1_gen**
- **`r16_s1_gen` W-D-L:** `15-0-5` (`N=20`) | **`(W+0.5D)/N`:** **`75.0%`** [95% Wilson CI: `53.1%`–`88.8%`]
- **Death Round:** avg `R21.55` (med `R22.0`) | **Histogram:** `{'13': 3, '14': 3, '19': 1, '20': 1, '21': 2, '23': 1, '25': 2, '26': 2, '28': 4, '32': 1}` | **Tick (min/med/max):** `[4642, 8640, 13171]` (avg `426.8s`)

## When `r16_s1_gen` Wins (`ProFarm` Dies) (`n=15`)

- **Death Rounds:** avg `R23.13` (med `R25.0`) `{'13': 3, '19': 1, '20': 1, '23': 1, '25': 2, '26': 2, '28': 4, '32': 1}` | avg time `463.4s`
- **Killing Exit Threat:** Sources `{'AI': 8, 'Sent': 7}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'AI:Pink': 3, 'Sent:Pink': 2, 'AI:Yellow': 2, 'AI:Blue': 2, 'Sent:Boosted Green': 1, 'Sent:Boosted Red': 1, 'Sent:Boosted Yellow': 1, 'Sent:Blue': 1, 'Sent:Yellow': 1, 'AI:Green': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '2.0/g (20.0%)', 'GroupedZebras': '0.73/g (33.3%)', 'SpacedLeads': '3.47/g (93.3%)', 'CamoLeads': '0.27/g (13.3%)', 'Moab': '0.13/g (13.3%)'}`
- **Winner Last-15s Actions:** `{'Sell': '2.53/g (73.3%)', 'BloonBoost': '0.13/g (13.3%)', 'TowerBoost': '0.2/g (20.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=2.8` (Spult `0.2`), `Trip=4.47`, `SMFC=0.33`, `Ace=0.8` (`ODS=0.47`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$1958`, `eco=82`, `TB_left=0.53` (unspent `26.7%`, active `0.0%`, cd `2.4s`), `spikes=0.2`, **`ZERO_LEAD_POP=0/15 (0.0%)`**, `ZERO_CAMO=0.0%`

## When `ProFarm` Wins (`r16_s1_gen` Dies) (`n=5`)

- **Death Rounds:** avg `R16.80` (med `R14.0`) `{'14': 3, '21': 2}` | avg time `316.9s`
- **Killing Exit Threat:** Sources `{'Sent': 5}` | Flags: Camo `20.0%`, Lead `60.0%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'Sent:Boosted Lead': 2, 'Sent:Camo Boosted Lead': 1, 'Sent:Boosted Rainbow': 1, 'Sent:Boosted Pink': 1}`
- **Winner Last-15s Sends:** `{}`
- **Winner Last-15s Actions:** `{'TowerBoost': '0.6/g (60.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.4` (Spult `0.0`), `Trip=6.6`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$102`, `eco=500`, `TB_left=2.0` (unspent `100.0%`, active `0.0%`, cd `10.3s`), `spikes=0.0`, **`ZERO_LEAD_POP=3/5 (60.0%)`**, `ZERO_CAMO=40.0%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `r16_s1_gen` | R13 | 4642 (`232.1s`) | Sent:Green[BB] | GroupedRainbows:10, GroupedZebras:3, SpacedLeads:2, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $127 e267 TB=2(cd 1s) sp=1 |
| 1 | P0 | `r16_s1_gen` | R13 | 4749 (`237.5s`) | Sent:Red[BB] | GroupedRainbows:9, GroupedZebras:3, SpacedLeads:2, Sell:6, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $497 e288 TB=2(cd 4s) sp=0 |
| 2 | P0 | `r16_s1_gen` | R13 | 4723 (`236.2s`) | Sent:Yellow[BB] | GroupedRainbows:11, GroupedZebras:3, CamoLeads:1, Sell:6, BloonBoost:1, TowerBoost:1 | J=2 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $202 e275 TB=2(cd 1s) sp=1 |
| 3 | P0 | `ProFarm` | R14 | 5574 (`278.7s`) | Sent:Lead[C,L,BB] | TowerBoost:1 | J=0 T=2 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $47 e494 TB=2(cd 14s) sp=0 **ZERO_LEAD_POP** |
| 4 | P0 | `ProFarm` | R14 | 4998 (`249.9s`) | Sent:Lead[L,BB] | TowerBoost:1 | J=0 T=0 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $18 e473 TB=2(cd 20s) sp=0 **ZERO_LEAD_POP** |
| 5 | P0 | `ProFarm` | R14 | 5191 (`259.6s`) | Sent:Lead[L,BB] | - | J=0 T=1 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $13 e475 TB=2(cd 13s) sp=0 **ZERO_LEAD_POP** |
| 6 | P0 | `r16_s1_gen` | R19 | 7537 (`376.8s`) | Sent:Blue | SpacedLeads:1, Moab:1 | J=3 T=5 SMFC=0 Ace=1(O0/G0) F=0(0/0/0/0) $5845 e250 TB=2(cd 15s) sp=1 |
| 7 | P0 | `r16_s1_gen` | R20 | 7842 (`392.1s`) | Sent:Pink | SpacedLeads:2 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $1268 e142 TB=0(cd 12s) sp=0 |
| 8 | P0 | `ProFarm` | R21 | 8053 (`402.6s`) | Sent:Rainbow[BB] | - | J=1 T=16 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $383 e521 TB=2(cd 2s) sp=0 |
| 9 | P0 | `ProFarm` | R21 | 7876 (`393.8s`) | Sent:Pink[BB] | TowerBoost:1 | J=1 T=14 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $50 e537 TB=2(cd 3s) sp=0 |
| 10 | P0 | `r16_s1_gen` | R23 | 9228 (`461.4s`) | Sent:Pink | SpacedLeads:5, Sell:1 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $1471 e0 TB=0(cd 1s) sp=0 |
| 11 | P0 | `r16_s1_gen` | R26 | 10114 (`505.6s`) | AI:Pink | SpacedLeads:5 | J=3 T=4 SMFC=1 Ace=1(O0/G0) F=0(0/0/0/0) $1998 e0 TB=0 sp=0 |
| 12 | P0 | `r16_s1_gen` | R25 | 10392 (`519.5s`) | AI:Yellow | SpacedLeads:6, Sell:6 | J=3 T=4 SMFC=1 Ace=1(O0/G0) F=0(0/0/0/0) $1222 e0 TB=0(cd 2s) sp=0 |
| 13 | P0 | `r16_s1_gen` | R25 | 10327 (`516.3s`) | Sent:Yellow | SpacedLeads:4, Moab:1, Sell:2 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $4059 e0 TB=0 sp=0 |
| 14 | P0 | `r16_s1_gen` | R26 | 10711 (`535.5s`) | AI:Green | SpacedLeads:7 | J=3 T=4 SMFC=1 Ace=1(O0/G0) F=0(0/0/0/0) $1001 e0 TB=0 sp=0 |
| 15 | P0 | `r16_s1_gen` | R28 | 11872 (`593.5s`) | AI:Blue | SpacedLeads:6, Sell:1 | J=3 T=3 SMFC=1 Ace=1(O0/G0) F=0(0/0/0/0) $733 e0 TB=0 sp=0 |
| 16 | P0 | `r16_s1_gen` | R28 | 11158 (`557.8s`) | AI:Yellow | SpacedLeads:3, Sell:1 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $1670 e0 TB=0 sp=0 |
| 17 | P0 | `r16_s1_gen` | R28 | 11374 (`568.6s`) | AI:Pink | GroupedZebras:1, SpacedLeads:6, Sell:1 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $4935 e0 TB=0 sp=0 |
| 18 | P0 | `r16_s1_gen` | R28 | 11181 (`559.0s`) | AI:Pink | SpacedLeads:2, Sell:7 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $2729 e0 TB=0 sp=0 |
| 19 | P0 | `r16_s1_gen` | R32 | 13171 (`658.5s`) | AI:Blue | GroupedZebras:1, SpacedLeads:1, CamoLeads:3, Sell:4 | J=3 T=3 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $1610 e0 TB=0 sp=0 |
