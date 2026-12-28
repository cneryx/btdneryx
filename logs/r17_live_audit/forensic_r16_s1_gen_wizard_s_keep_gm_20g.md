# Matchup Forensics: `r16_s1_gen` vs `Grandmaster`

- **Timestamp (UTC):** `2026-12-27T13:14:51Z` | **Elapsed:** `1.41s` | **Device:** `cpu`
- **Map:** `data/maps/wizard_s_keep.toml` | **Sim Hash:** `9b458d2fe2c2594c...` | **Mirrored:** `False` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r16_gen7\end_league\r16_s1_gen.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=1200`)
- **B:** Rust Bot `Grandmaster` (`mode=21`)

## Headline Result

- **Winner:** **r16_s1_gen**
- **`r16_s1_gen` W-D-L:** `19-0-1` (`N=20`) | **`(W+0.5D)/N`:** **`95.0%`** [95% Wilson CI: `76.4%`–`99.1%`]
- **Death Round:** avg `R13.75` (med `R13.0`) | **Histogram:** `{'13': 18, '19': 1, '22': 1}` | **Tick (min/med/max):** `[4323, 4418, 8003]` (avg `236.0s`)

## When `r16_s1_gen` Wins (`Grandmaster` Dies) (`n=19`)

- **Death Rounds:** avg `R13.79` (med `R13.0`) `{'13': 17, '19': 1, '22': 1}` | avg time `237.0s`
- **Killing Exit Threat:** Sources `{'Sent': 19}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'Sent:Boosted Yellow': 7, 'Sent:Boosted Pink': 6, 'Sent:Boosted Red': 2, 'Sent:Boosted Blue': 2, 'Sent:Boosted Green': 1, 'Sent:Pink': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '7.63/g (89.5%)', 'GroupedZebras': '0.89/g (52.6%)', 'SpacedLeads': '1.63/g (84.2%)', 'Moab': '0.11/g (10.5%)'}`
- **Winner Last-15s Actions:** `{'Sell': '1.79/g (89.5%)', 'BloonBoost': '0.95/g (94.7%)', 'TowerBoost': '0.89/g (89.5%)'}`
- **Loser Defense at Death (avg):** `Jugg=2.11` (Spult `0.0`), `Trip=3.74`, `SMFC=0.0`, `Ace=0.11` (`ODS=0.11`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$326`, `eco=268`, `TB_left=1.32` (unspent `89.5%`, active `0.0%`, cd `2.9s`), `spikes=1.74`, **`ZERO_LEAD_POP=0/19 (0.0%)`**, `ZERO_CAMO=0.0%`

## When `Grandmaster` Wins (`r16_s1_gen` Dies) (`n=1`)

- **Death Rounds:** avg `R13.00` (med `R13.0`) `{'13': 1}` | avg time `217.1s`
- **Killing Exit Threat:** Sources `{'Sent': 1}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'Sent:Boosted Green': 1}`
- **Winner Last-15s Sends:** `{}`
- **Winner Last-15s Actions:** `{'Sell': '3.0/g (100.0%)', 'BloonBoost': '1.0/g (100.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.0` (Spult `0.0`), `Trip=3.0`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$26`, `eco=397`, `TB_left=2.0` (unspent `100.0%`, active `100.0%`, cd `35.7s`), `spikes=0.0`, **`ZERO_LEAD_POP=1/1 (100.0%)`**, `ZERO_CAMO=0.0%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `r16_s1_gen` | R13 | 4378 (`218.9s`) | Sent:Yellow[BB] | GroupedRainbows:9, GroupedZebras:2, SpacedLeads:1, Sell:1, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $153 e269 TB=1(cd 2s) sp=2 |
| 1 | P0 | `r16_s1_gen` | R13 | 4366 (`218.3s`) | Sent:Green[BB] | GroupedRainbows:8, GroupedZebras:1, SpacedLeads:1, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $236 e272 TB=1(cd 2s) sp=2 |
| 2 | P0 | `r16_s1_gen` | R13 | 4390 (`219.5s`) | Sent:Yellow[BB] | GroupedRainbows:9, SpacedLeads:4, Sell:1, BloonBoost:1, TowerBoost:1 | J=2 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $49 e266 TB=1(cd 1s) sp=2 |
| 3 | P0 | `r16_s1_gen` | R13 | 4438 (`221.9s`) | Sent:Yellow[BB] | GroupedRainbows:9, SpacedLeads:2, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $164 e274 TB=2(cd 2s) sp=2 |
| 4 | P0 | `r16_s1_gen` | R13 | 4564 (`228.2s`) | Sent:Red[BB] | GroupedRainbows:9, GroupedZebras:1, SpacedLeads:1, Sell:1, BloonBoost:1, TowerBoost:1 | J=2 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $202 e271 TB=2(cd 2s) sp=2 |
| 5 | P0 | `Grandmaster` | R13 | 4341 (`217.1s`) | Sent:Green[BB] | Sell:3, BloonBoost:1 | J=0 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $26 e397 TB=2(ON) sp=0 **ZERO_LEAD_POP** |
| 6 | P0 | `r16_s1_gen` | R13 | 4323 (`216.2s`) | Sent:Blue[BB] | GroupedRainbows:7, GroupedZebras:4, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $797 e256 TB=2(cd 3s) sp=2 |
| 7 | P0 | `r16_s1_gen` | R13 | 4407 (`220.4s`) | Sent:Pink[BB] | GroupedRainbows:10, GroupedZebras:2, SpacedLeads:1, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $154 e263 TB=1(cd 3s) sp=1 |
| 8 | P0 | `r16_s1_gen` | R13 | 4373 (`218.7s`) | Sent:Red[BB] | GroupedRainbows:8, GroupedZebras:1, SpacedLeads:2, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $155 e269 TB=2(cd 2s) sp=2 |
| 9 | P0 | `r16_s1_gen` | R13 | 4393 (`219.7s`) | Sent:Yellow[BB] | GroupedRainbows:9, SpacedLeads:2, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $52 e263 TB=2(cd 2s) sp=2 |
| 10 | P0 | `r16_s1_gen` | R13 | 4441 (`222.1s`) | Sent:Pink[BB] | GroupedRainbows:9, GroupedZebras:1, SpacedLeads:4, Sell:4, BloonBoost:1, TowerBoost:1 | J=2 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $414 e275 TB=1(cd 2s) sp=2 |
| 11 | P0 | `r16_s1_gen` | R13 | 4381 (`219.1s`) | Sent:Yellow[BB] | GroupedRainbows:9, SpacedLeads:2, Sell:1, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $88 e263 TB=2(cd 2s) sp=2 |
| 12 | P0 | `r16_s1_gen` | R13 | 4516 (`225.8s`) | Sent:Yellow[BB] | GroupedRainbows:8, GroupedZebras:1, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $137 e282 TB=2(cd 2s) sp=2 |
| 13 | P0 | `r16_s1_gen` | R13 | 4455 (`222.8s`) | Sent:Yellow[BB] | GroupedRainbows:9, GroupedZebras:1, SpacedLeads:3, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $147 e269 TB=1(cd 2s) sp=2 |
| 14 | P0 | `r16_s1_gen` | R13 | 4384 (`219.2s`) | Sent:Pink[BB] | GroupedRainbows:8, SpacedLeads:2, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $73 e275 TB=1(cd 6s) sp=2 |
| 15 | P0 | `r16_s1_gen` | R13 | 4509 (`225.5s`) | Sent:Pink[BB] | GroupedRainbows:9, SpacedLeads:1, Sell:1, BloonBoost:1, TowerBoost:1 | J=2 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $155 e269 TB=2(cd 1s) sp=2 |
| 16 | P0 | `r16_s1_gen` | R13 | 4464 (`223.2s`) | Sent:Pink[BB] | GroupedRainbows:8, SpacedLeads:3, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $385 e280 TB=1(cd 6s) sp=2 |
| 17 | P0 | `r16_s1_gen` | R13 | 4428 (`221.4s`) | Sent:Blue[BB] | GroupedRainbows:7, GroupedZebras:3, SpacedLeads:1, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $89 e266 TB=1(cd 2s) sp=2 |
| 18 | P0 | `r16_s1_gen` | R19 | 6848 (`342.4s`) | Sent:Pink[BB] | SpacedLeads:1, Moab:1, BloonBoost:1 | J=3 T=6 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $592 e250 TB=0(cd 13s) sp=0 |
| 19 | P0 | `r16_s1_gen` | R22 | 8003 (`400.1s`) | Sent:Pink | Moab:1 | J=3 T=6 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $2153 e272 TB=0 sp=0 |
