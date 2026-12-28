# Matchup Forensics: `r16_s1_gen` vs `Grandmaster`

- **Timestamp (UTC):** `2026-12-27T13:14:29Z` | **Elapsed:** `0.97s` | **Device:** `cpu`
- **Map:** `data/maps/battle_park.toml` | **Sim Hash:** `14ae78d71c113613...` | **Mirrored:** `False` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r16_gen7\end_league\r16_s1_gen.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=1200`)
- **B:** Rust Bot `Grandmaster` (`mode=21`)

## Headline Result

- **Winner:** **r16_s1_gen**
- **`r16_s1_gen` W-D-L:** `20-0-0` (`N=20`) | **`(W+0.5D)/N`:** **`100.0%`** [95% Wilson CI: `83.9%`–`100.0%`]
- **Death Round:** avg `R13.00` (med `R13.0`) | **Histogram:** `{'13': 20}` | **Tick (min/med/max):** `[4514, 4628, 4974]` (avg `232.7s`)

## When `r16_s1_gen` Wins (`Grandmaster` Dies) (`n=20`)

- **Death Rounds:** avg `R13.00` (med `R13.0`) `{'13': 20}` | avg time `232.7s`
- **Killing Exit Threat:** Sources `{'Sent': 20}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'Sent:Boosted Pink': 9, 'Sent:Boosted Green': 3, 'Sent:Boosted Yellow': 3, 'Sent:Green': 2, 'Sent:Boosted Blue': 1, 'Sent:Boosted White': 1, 'Sent:Yellow': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '8.6/g (100.0%)', 'GroupedZebras': '2.45/g (90.0%)', 'SpacedLeads': '3.15/g (100.0%)', 'CamoLeads': '0.1/g (5.0%)'}`
- **Winner Last-15s Actions:** `{'Sell': '2.15/g (100.0%)', 'BloonBoost': '1.0/g (100.0%)', 'TowerBoost': '0.55/g (55.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=2.0` (Spult `0.0`), `Trip=4.0`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$1766`, `eco=260`, `TB_left=0.6` (unspent `50.0%`, active `45.0%`, cd `18.5s`), `spikes=1.7`, **`ZERO_LEAD_POP=0/20 (0.0%)`**, `ZERO_CAMO=0.0%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `r16_s1_gen` | R13 | 4559 (`228.0s`) | Sent:Green | GroupedRainbows:7, GroupedZebras:1, SpacedLeads:5, Sell:1, BloonBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $3392 e250 TB=0(ON) sp=2 |
| 1 | P0 | `r16_s1_gen` | R13 | 4645 (`232.3s`) | Sent:Pink[BB] | GroupedRainbows:7, GroupedZebras:2, SpacedLeads:5, Sell:1, BloonBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $3774 e250 TB=0(ON) sp=2 |
| 2 | P0 | `r16_s1_gen` | R13 | 4538 (`226.9s`) | Sent:Blue[BB] | GroupedRainbows:6, GroupedZebras:3, SpacedLeads:2, Sell:1, BloonBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $3388 e250 TB=0(cd 2s) sp=1 |
| 3 | P0 | `r16_s1_gen` | R13 | 4584 (`229.2s`) | Sent:Green | GroupedRainbows:7, GroupedZebras:3, SpacedLeads:4, Sell:1, BloonBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $3643 e250 TB=0(ON) sp=2 |
| 4 | P0 | `r16_s1_gen` | R13 | 4679 (`234.0s`) | Sent:Pink[BB] | GroupedRainbows:10, GroupedZebras:2, SpacedLeads:4, Sell:4, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $151 e271 TB=0(ON) sp=2 |
| 5 | P0 | `r16_s1_gen` | R13 | 4560 (`228.0s`) | Sent:Pink[BB] | GroupedRainbows:7, GroupedZebras:1, SpacedLeads:3, Sell:1, BloonBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $3383 e250 TB=1(ON) sp=2 |
| 6 | P0 | `r16_s1_gen` | R13 | 4580 (`229.0s`) | Sent:Pink[BB] | GroupedRainbows:8, SpacedLeads:3, Sell:1, BloonBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $3635 e250 TB=0(ON) sp=2 |
| 7 | P0 | `r16_s1_gen` | R13 | 4670 (`233.5s`) | Sent:Green[BB] | GroupedRainbows:7, GroupedZebras:3, SpacedLeads:4, CamoLeads:2, Sell:2, BloonBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $94 e259 TB=2(cd 2s) sp=1 |
| 8 | P0 | `r16_s1_gen` | R13 | 4847 (`242.4s`) | Sent:Yellow[BB] | GroupedRainbows:13, GroupedZebras:4, SpacedLeads:1, Sell:4, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $112 e276 TB=0(cd 3s) sp=1 |
| 9 | P0 | `r16_s1_gen` | R13 | 4654 (`232.7s`) | Sent:White[BB] | GroupedRainbows:7, GroupedZebras:3, SpacedLeads:5, Sell:1, BloonBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $3713 e250 TB=0(ON) sp=2 |
| 10 | P0 | `r16_s1_gen` | R13 | 4849 (`242.5s`) | Sent:Yellow[BB] | GroupedRainbows:13, GroupedZebras:1, SpacedLeads:2, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $144 e269 TB=1(cd 3s) sp=2 |
| 11 | P0 | `r16_s1_gen` | R13 | 4529 (`226.5s`) | Sent:Yellow | GroupedRainbows:6, GroupedZebras:5, SpacedLeads:3, Sell:1, BloonBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $3436 e250 TB=0(cd 2s) sp=1 |
| 12 | P0 | `r16_s1_gen` | R13 | 4582 (`229.1s`) | Sent:Green[BB] | GroupedRainbows:8, GroupedZebras:3, SpacedLeads:5, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $416 e259 TB=1(ON) sp=2 |
| 13 | P0 | `r16_s1_gen` | R13 | 4657 (`232.9s`) | Sent:Green[BB] | GroupedRainbows:10, GroupedZebras:1, SpacedLeads:2, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $119 e278 TB=2(cd 0s) sp=2 |
| 14 | P0 | `r16_s1_gen` | R13 | 4514 (`225.7s`) | Sent:Pink[BB] | GroupedRainbows:7, GroupedZebras:5, SpacedLeads:4, Sell:4, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $69 e263 TB=1(cd 0s) sp=2 |
| 15 | P0 | `r16_s1_gen` | R13 | 4974 (`248.7s`) | Sent:Pink[BB] | GroupedRainbows:8, GroupedZebras:4, SpacedLeads:4, Sell:1, BloonBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $5129 e250 TB=0(cd 3s) sp=1 |
| 16 | P0 | `r16_s1_gen` | R13 | 4620 (`231.0s`) | Sent:Pink[BB] | GroupedRainbows:12, SpacedLeads:2, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $99 e275 TB=1(cd 2s) sp=2 |
| 17 | P0 | `r16_s1_gen` | R13 | 4812 (`240.6s`) | Sent:Pink[BB] | GroupedRainbows:8, GroupedZebras:5, SpacedLeads:3, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $121 e266 TB=1(cd 3s) sp=1 |
| 18 | P0 | `r16_s1_gen` | R13 | 4636 (`231.8s`) | Sent:Yellow[BB] | GroupedRainbows:11, GroupedZebras:2, SpacedLeads:1, Sell:4, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $77 e272 TB=1(cd 4s) sp=2 |
| 19 | P0 | `r16_s1_gen` | R13 | 4580 (`229.0s`) | Sent:Pink[BB] | GroupedRainbows:10, GroupedZebras:1, SpacedLeads:1, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $426 e269 TB=1(ON) sp=2 |
