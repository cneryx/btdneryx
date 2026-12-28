# Matchup Forensics: `r16_s1_gen` vs `ProFarm`

- **Timestamp (UTC):** `2026-12-27T13:14:54Z` | **Elapsed:** `1.06s` | **Device:** `cpu`
- **Map:** `data/maps/wizard_s_keep.toml` | **Sim Hash:** `9b458d2fe2c2594c...` | **Mirrored:** `False` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r16_gen7\end_league\r16_s1_gen.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=1200`)
- **B:** Rust Bot `ProFarm` (`mode=5`)

## Headline Result

- **Winner:** **r16_s1_gen**
- **`r16_s1_gen` W-D-L:** `20-0-0` (`N=20`) | **`(W+0.5D)/N`:** **`100.0%`** [95% Wilson CI: `83.9%`–`100.0%`]
- **Death Round:** avg `R13.00` (med `R13.0`) | **Histogram:** `{'13': 20}` | **Tick (min/med/max):** `[4309, 4390, 4492]` (avg `219.6s`)

## When `r16_s1_gen` Wins (`ProFarm` Dies) (`n=20`)

- **Death Rounds:** avg `R13.00` (med `R13.0`) `{'13': 20}` | avg time `219.6s`
- **Killing Exit Threat:** Sources `{'Sent': 20}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'Sent:Boosted Yellow': 7, 'Sent:Boosted Pink': 7, 'Sent:Boosted Green': 2, 'Sent:Boosted White': 1, 'Sent:Boosted Black': 1, 'Sent:Blue': 1, 'Sent:Pink': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '9.1/g (100.0%)', 'GroupedZebras': '0.85/g (60.0%)', 'SpacedLeads': '1.55/g (75.0%)', 'CamoLeads': '0.05/g (5.0%)'}`
- **Winner Last-15s Actions:** `{'Sell': '2.9/g (100.0%)', 'BloonBoost': '0.95/g (95.0%)', 'TowerBoost': '1.0/g (100.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=1.3` (Spult `0.85`), `Trip=3.65`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$250`, `eco=274`, `TB_left=1.95` (unspent `100.0%`, active `0.0%`, cd `6.9s`), `spikes=1.7`, **`ZERO_LEAD_POP=0/20 (0.0%)`**, `ZERO_CAMO=0.0%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `r16_s1_gen` | R13 | 4393 (`219.7s`) | Sent:Yellow[BB] | GroupedRainbows:10, GroupedZebras:2, SpacedLeads:1, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $232 e271 TB=2(cd 8s) sp=1 |
| 1 | P0 | `r16_s1_gen` | R13 | 4360 (`218.0s`) | Sent:Pink[BB] | GroupedRainbows:8, GroupedZebras:2, SpacedLeads:1, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $133 e266 TB=2(cd 7s) sp=2 |
| 2 | P0 | `r16_s1_gen` | R13 | 4438 (`221.9s`) | Sent:Green[BB] | GroupedRainbows:8, SpacedLeads:3, Sell:3, BloonBoost:1, TowerBoost:1 | J=1 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $84 e272 TB=2(cd 6s) sp=2 |
| 3 | P0 | `r16_s1_gen` | R13 | 4426 (`221.3s`) | Sent:White[BB] | GroupedRainbows:10, GroupedZebras:1, SpacedLeads:1, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $136 e273 TB=2(cd 14s) sp=2 |
| 4 | P0 | `r16_s1_gen` | R13 | 4341 (`217.1s`) | Sent:Pink[BB] | GroupedRainbows:8, GroupedZebras:2, SpacedLeads:3, Sell:2, BloonBoost:1, TowerBoost:1 | J=1 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $764 e283 TB=2(cd 7s) sp=2 |
| 5 | P0 | `r16_s1_gen` | R13 | 4386 (`219.3s`) | Sent:Yellow[BB] | GroupedRainbows:11, Sell:3, BloonBoost:1, TowerBoost:1 | J=1 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $95 e272 TB=2(cd 6s) sp=2 |
| 6 | P0 | `r16_s1_gen` | R13 | 4492 (`224.6s`) | Sent:Yellow[BB] | GroupedRainbows:8, GroupedZebras:1, SpacedLeads:3, Sell:3, BloonBoost:1, TowerBoost:1 | J=1 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $148 e275 TB=2(cd 6s) sp=2 |
| 7 | P0 | `r16_s1_gen` | R13 | 4406 (`220.3s`) | Sent:Pink[BB] | GroupedRainbows:8, GroupedZebras:1, SpacedLeads:3, Sell:3, BloonBoost:1, TowerBoost:1 | J=1 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $90 e272 TB=2(cd 6s) sp=2 |
| 8 | P0 | `r16_s1_gen` | R13 | 4407 (`220.4s`) | Sent:Pink[BB] | GroupedRainbows:10, GroupedZebras:1, SpacedLeads:1, CamoLeads:1, Sell:3, BloonBoost:1 | J=1 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $55 e268 TB=1(cd 6s) sp=2 |
| 9 | P0 | `r16_s1_gen` | R13 | 4309 (`215.5s`) | Sent:Yellow[BB] | GroupedRainbows:8, SpacedLeads:2, Sell:2, BloonBoost:1, TowerBoost:1 | J=1 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $89 e275 TB=2(cd 5s) sp=2 |
| 10 | P0 | `r16_s1_gen` | R13 | 4386 (`219.3s`) | Sent:Yellow[BB] | GroupedRainbows:8, SpacedLeads:1, Sell:3, BloonBoost:1, TowerBoost:1 | J=1 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $42 e275 TB=2(cd 8s) sp=1 |
| 11 | P0 | `r16_s1_gen` | R13 | 4375 (`218.8s`) | Sent:Pink[BB] | GroupedRainbows:8, SpacedLeads:1, Sell:3, BloonBoost:1, TowerBoost:1 | J=1 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $784 e283 TB=2(cd 6s) sp=2 |
| 12 | P0 | `r16_s1_gen` | R13 | 4400 (`220.0s`) | Sent:Pink[BB] | GroupedRainbows:8, GroupedZebras:2, Sell:2, BloonBoost:1, TowerBoost:1 | J=1 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $149 e279 TB=2(cd 7s) sp=1 |
| 13 | P0 | `r16_s1_gen` | R13 | 4425 (`221.3s`) | Sent:Pink[BB] | GroupedRainbows:8, Sell:2, BloonBoost:1, TowerBoost:1 | J=1 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $69 e268 TB=2(cd 5s) sp=2 |
| 14 | P0 | `r16_s1_gen` | R13 | 4356 (`217.8s`) | Sent:Black[BB] | GroupedRainbows:14, GroupedZebras:1, Sell:4, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $151 e264 TB=2(cd 8s) sp=2 |
| 15 | P0 | `r16_s1_gen` | R13 | 4355 (`217.8s`) | Sent:Yellow[BB] | GroupedRainbows:13, GroupedZebras:2, Sell:5, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $254 e260 TB=2(cd 6s) sp=1 |
| 16 | P0 | `r16_s1_gen` | R13 | 4405 (`220.3s`) | Sent:Blue | GroupedRainbows:8, GroupedZebras:1, SpacedLeads:3, Sell:4, BloonBoost:1, TowerBoost:1 | J=1 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $473 e287 TB=2(cd 6s) sp=1 |
| 17 | P0 | `r16_s1_gen` | R13 | 4345 (`217.3s`) | Sent:Yellow[BB] | GroupedRainbows:8, SpacedLeads:3, Sell:2, BloonBoost:1, TowerBoost:1 | J=1 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $211 e272 TB=2(cd 8s) sp=1 |
| 18 | P0 | `r16_s1_gen` | R13 | 4370 (`218.5s`) | Sent:Green[BB] | GroupedRainbows:8, SpacedLeads:3, Sell:2, BloonBoost:1, TowerBoost:1 | J=1 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $791 e283 TB=2(cd 7s) sp=2 |
| 19 | P0 | `r16_s1_gen` | R13 | 4473 (`223.7s`) | Sent:Pink | GroupedRainbows:10, GroupedZebras:1, SpacedLeads:2, Sell:4, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $245 e289 TB=2(cd 6s) sp=2 |
