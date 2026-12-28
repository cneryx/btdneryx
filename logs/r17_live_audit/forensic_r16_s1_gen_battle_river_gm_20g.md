# Matchup Forensics: `r16_s1_gen` vs `Grandmaster`

- **Timestamp (UTC):** `2026-12-27T13:14:22Z` | **Elapsed:** `1.00s` | **Device:** `cpu`
- **Map:** `data/maps/battle_river.toml` | **Sim Hash:** `7bd074b73ac3c76b...` | **Mirrored:** `False` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r16_gen7\end_league\r16_s1_gen.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=1200`)
- **B:** Rust Bot `Grandmaster` (`mode=21`)

## Headline Result

- **Winner:** **r16_s1_gen**
- **`r16_s1_gen` W-D-L:** `19-1-0` (`N=20`) | **`(W+0.5D)/N`:** **`97.5%`** [95% Wilson CI: `80.0%`–`99.7%`]
- **Death Round:** avg `R13.00` (med `R13.0`) | **Histogram:** `{'13': 20}` | **Tick (min/med/max):** `[4446, 4545, 4717]` (avg `227.8s`)

## When `r16_s1_gen` Wins (`Grandmaster` Dies) (`n=19`)

- **Death Rounds:** avg `R13.00` (med `R13.0`) `{'13': 19}` | avg time `227.8s`
- **Killing Exit Threat:** Sources `{'Sent': 19}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'Sent:Boosted Yellow': 9, 'Sent:Boosted Pink': 7, 'Sent:Boosted Green': 3}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '9.84/g (100.0%)', 'GroupedZebras': '2.05/g (78.9%)', 'SpacedLeads': '1.63/g (89.5%)', 'CamoLeads': '0.05/g (5.3%)'}`
- **Winner Last-15s Actions:** `{'Sell': '2.74/g (100.0%)', 'BloonBoost': '1.0/g (100.0%)', 'TowerBoost': '0.84/g (84.2%)'}`
- **Loser Defense at Death (avg):** `Jugg=2.0` (Spult `0.0`), `Trip=3.89`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$678`, `eco=267`, `TB_left=1.32` (unspent `94.7%`, active `5.3%`, cd `4.4s`), `spikes=1.63`, **`ZERO_LEAD_POP=0/19 (0.0%)`**, `ZERO_CAMO=0.0%`

## Draws (`n=1`)

- **Death Rounds:** avg `R13.00` (med `R13.0`) `{'13': 1}` | avg time `226.5s`
- **Killing Exit Threat:** Sources `{'Sent': 1}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `100.0%`
- **Top Killing Signatures:** `{'Sent:Regrow Boosted Zebra': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '11.0/g (100.0%)', 'GroupedZebras': '2.0/g (100.0%)'}`
- **Winner Last-15s Actions:** `{'Sell': '8.0/g (100.0%)', 'BloonBoost': '2.0/g (100.0%)', 'TowerBoost': '1.0/g (100.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.0` (Spult `0.0`), `Trip=2.0`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$19`, `eco=402`, `TB_left=2.0` (unspent `100.0%`, active `100.0%`, cd `35.3s`), `spikes=0.0`, **`ZERO_LEAD_POP=1/1 (100.0%)`**, `ZERO_CAMO=0.0%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `r16_s1_gen` | R13 | 4485 (`224.3s`) | Sent:Yellow[BB] | GroupedRainbows:7, SpacedLeads:5, Sell:1, BloonBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $3366 e250 TB=1(cd 3s) sp=1 |
| 1 | P0 | `r16_s1_gen` | R13 | 4509 (`225.5s`) | Sent:Pink[BB] | GroupedRainbows:10, GroupedZebras:3, SpacedLeads:2, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $68 e269 TB=1(cd 2s) sp=2 |
| 2 | P0 | `r16_s1_gen` | R13 | 4548 (`227.4s`) | Sent:Yellow[BB] | GroupedRainbows:11, SpacedLeads:1, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $97 e274 TB=2(cd 0s) sp=2 |
| 3 | P0 | `r16_s1_gen` | R13 | 4579 (`229.0s`) | Sent:Yellow[BB] | GroupedRainbows:11, GroupedZebras:5, SpacedLeads:1, Sell:4, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $178 e262 TB=2(cd 3s) sp=1 |
| 4 | P0 | `r16_s1_gen` | R13 | 4480 (`224.0s`) | Sent:Yellow[BB] | GroupedRainbows:8, GroupedZebras:4, SpacedLeads:2, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $180 e273 TB=0(ON) sp=3 |
| 5 | P0 | `r16_s1_gen` | R13 | 4533 (`226.7s`) | Sent:Pink[BB] | GroupedRainbows:6, GroupedZebras:3, SpacedLeads:4, Sell:1, BloonBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $3384 e250 TB=2(cd 1s) sp=1 |
| 6 | P0 | `r16_s1_gen` | R13 | 4717 (`235.9s`) | Sent:Green[BB] | GroupedRainbows:10, GroupedZebras:3, SpacedLeads:2, Sell:4, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $194 e276 TB=2(cd 3s) sp=2 |
| 7 | P0 | `DRAW` | R13 | 4529 (`226.5s`) | Sent:Zebra[R,BB] | GroupedRainbows:11, GroupedZebras:2, Sell:8, BloonBoost:2, TowerBoost:1 | J=0 T=2 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $19 e402 TB=2(ON) sp=0 **ZERO_LEAD_POP** |
| 8 | P0 | `r16_s1_gen` | R13 | 4510 (`225.5s`) | Sent:Pink[BB] | GroupedRainbows:10, SpacedLeads:1, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $74 e269 TB=1(cd 2s) sp=2 |
| 9 | P0 | `r16_s1_gen` | R13 | 4542 (`227.1s`) | Sent:Yellow[BB] | GroupedRainbows:11, GroupedZebras:1, SpacedLeads:2, Sell:4, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $105 e272 TB=1(cd 2s) sp=2 |
| 10 | P0 | `r16_s1_gen` | R13 | 4468 (`223.4s`) | Sent:Pink[BB] | GroupedRainbows:10, GroupedZebras:3, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $164 e266 TB=1(cd 1s) sp=2 |
| 11 | P0 | `r16_s1_gen` | R13 | 4607 (`230.4s`) | Sent:Yellow[BB] | GroupedRainbows:13, GroupedZebras:2, SpacedLeads:1, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $146 e272 TB=1(cd 3s) sp=2 |
| 12 | P0 | `r16_s1_gen` | R13 | 4603 (`230.2s`) | Sent:Yellow[BB] | GroupedRainbows:9, GroupedZebras:1, SpacedLeads:1, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $86 e269 TB=1 sp=2 |
| 13 | P0 | `r16_s1_gen` | R13 | 4587 (`229.4s`) | Sent:Pink[BB] | GroupedRainbows:12, GroupedZebras:3, SpacedLeads:2, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $166 e266 TB=2(cd 3s) sp=1 |
| 14 | P0 | `r16_s1_gen` | R13 | 4517 (`225.9s`) | Sent:Green[BB] | GroupedRainbows:9, SpacedLeads:1, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $135 e278 TB=1(cd 4s) sp=1 |
| 15 | P0 | `r16_s1_gen` | R13 | 4446 (`222.3s`) | Sent:Pink[BB] | GroupedRainbows:10, GroupedZebras:1, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $212 e272 TB=1(cd 3s) sp=2 |
| 16 | P0 | `r16_s1_gen` | R13 | 4569 (`228.5s`) | Sent:Green[BB] | GroupedRainbows:10, GroupedZebras:1, SpacedLeads:1, CamoLeads:1, Sell:4, BloonBoost:1 | J=2 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $241 e272 TB=1(cd 4s) sp=1 |
| 17 | P0 | `r16_s1_gen` | R13 | 4571 (`228.6s`) | Sent:Yellow[BB] | GroupedRainbows:6, GroupedZebras:3, SpacedLeads:2, Sell:1, BloonBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $3621 e250 TB=2(cd 3s) sp=1 |
| 18 | P0 | `r16_s1_gen` | R13 | 4593 (`229.7s`) | Sent:Yellow[BB] | GroupedRainbows:13, GroupedZebras:2, SpacedLeads:2, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $90 e266 TB=1(cd 5s) sp=1 |
| 19 | P0 | `r16_s1_gen` | R13 | 4714 (`235.7s`) | Sent:Pink[BB] | GroupedRainbows:11, GroupedZebras:4, SpacedLeads:1, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $381 e269 TB=2(cd 3s) sp=2 |
