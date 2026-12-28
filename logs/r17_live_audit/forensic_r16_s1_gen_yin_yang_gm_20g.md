# Matchup Forensics: `r16_s1_gen` vs `Grandmaster`

- **Timestamp (UTC):** `2026-12-27T13:14:37Z` | **Elapsed:** `1.22s` | **Device:** `cpu`
- **Map:** `data/maps/yin_yang.toml` | **Sim Hash:** `acc70f33ed000e56...` | **Mirrored:** `False` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r16_gen7\end_league\r16_s1_gen.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=1200`)
- **B:** Rust Bot `Grandmaster` (`mode=21`)

## Headline Result

- **Winner:** **r16_s1_gen**
- **`r16_s1_gen` W-D-L:** `17-0-3` (`N=20`) | **`(W+0.5D)/N`:** **`85.0%`** [95% Wilson CI: `64.0%`–`94.8%`]
- **Death Round:** avg `R13.00` (med `R13.0`) | **Histogram:** `{'13': 20}` | **Tick (min/med/max):** `[4374, 4546, 4707]` (avg `226.6s`)

## When `r16_s1_gen` Wins (`Grandmaster` Dies) (`n=17`)

- **Death Rounds:** avg `R13.00` (med `R13.0`) `{'13': 17}` | avg time `225.9s`
- **Killing Exit Threat:** Sources `{'Sent': 17}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'Sent:Boosted Pink': 7, 'Sent:Boosted Yellow': 5, 'Sent:Boosted Green': 2, 'Sent:Blue': 1, 'Sent:Yellow': 1, 'Sent:Boosted Blue': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '8.88/g (100.0%)', 'GroupedZebras': '0.94/g (47.1%)', 'SpacedLeads': '1.35/g (76.5%)', 'CamoLeads': '0.06/g (5.9%)'}`
- **Winner Last-15s Actions:** `{'Sell': '2.65/g (100.0%)', 'BloonBoost': '1.0/g (100.0%)', 'TowerBoost': '0.94/g (94.1%)'}`
- **Loser Defense at Death (avg):** `Jugg=2.0` (Spult `0.0`), `Trip=3.71`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$346`, `eco=267`, `TB_left=0.82` (unspent `64.7%`, active `5.9%`, cd `4.3s`), `spikes=0.41`, **`ZERO_LEAD_POP=0/17 (0.0%)`**, `ZERO_CAMO=0.0%`

## When `Grandmaster` Wins (`r16_s1_gen` Dies) (`n=3`)

- **Death Rounds:** avg `R13.00` (med `R13.0`) `{'13': 3}` | avg time `230.2s`
- **Killing Exit Threat:** Sources `{'Sent': 3}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `100.0%`
- **Top Killing Signatures:** `{'Sent:Regrow Boosted Blue': 1, 'Sent:Regrow Boosted Red': 1, 'Sent:Regrow Boosted Green': 1}`
- **Winner Last-15s Sends:** `{}`
- **Winner Last-15s Actions:** `{'Sell': '3.0/g (100.0%)', 'BloonBoost': '1.0/g (100.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.0` (Spult `0.0`), `Trip=4.0`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$42`, `eco=412`, `TB_left=2.0` (unspent `100.0%`, active `100.0%`, cd `34.1s`), `spikes=0.0`, **`ZERO_LEAD_POP=3/3 (100.0%)`**, `ZERO_CAMO=0.0%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `r16_s1_gen` | R13 | 4374 (`218.7s`) | Sent:Pink[BB] | GroupedRainbows:10, SpacedLeads:1, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $66 e266 TB=0(cd 2s) sp=2 |
| 1 | P0 | `r16_s1_gen` | R13 | 4503 (`225.2s`) | Sent:Yellow[BB] | GroupedRainbows:10, GroupedZebras:1, SpacedLeads:1, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $58 e263 TB=1(cd 2s) sp=1 |
| 2 | P0 | `r16_s1_gen` | R13 | 4565 (`228.3s`) | Sent:Green[BB] | GroupedRainbows:11, GroupedZebras:2, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $288 e266 TB=0(cd 2s) sp=0 |
| 3 | P0 | `r16_s1_gen` | R13 | 4399 (`220.0s`) | Sent:Yellow[BB] | GroupedRainbows:9, GroupedZebras:1, SpacedLeads:1, Sell:4, BloonBoost:1, TowerBoost:1 | J=2 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $44 e274 TB=1(cd 3s) sp=0 |
| 4 | P0 | `r16_s1_gen` | R13 | 4380 (`219.0s`) | Sent:Green[BB] | GroupedRainbows:8, GroupedZebras:2, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $163 e266 TB=0(cd 2s) sp=0 |
| 5 | P0 | `r16_s1_gen` | R13 | 4451 (`222.6s`) | Sent:Yellow[BB] | GroupedRainbows:9, GroupedZebras:2, SpacedLeads:2, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $357 e266 TB=1(cd 2s) sp=0 |
| 6 | P0 | `r16_s1_gen` | R13 | 4416 (`220.8s`) | Sent:Blue | GroupedRainbows:10, SpacedLeads:1, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $41 e262 TB=0(cd 3s) sp=0 |
| 7 | P0 | `r16_s1_gen` | R13 | 4550 (`227.5s`) | Sent:Pink[BB] | GroupedRainbows:8, SpacedLeads:1, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $26 e266 TB=0(cd 1s) sp=0 |
| 8 | P0 | `r16_s1_gen` | R13 | 4633 (`231.7s`) | Sent:Yellow | GroupedRainbows:10, SpacedLeads:1, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $132 e266 TB=1 sp=0 |
| 9 | P0 | `r16_s1_gen` | R13 | 4665 (`233.3s`) | Sent:Yellow[BB] | GroupedRainbows:9, GroupedZebras:3, SpacedLeads:2, Sell:4, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $164 e262 TB=1(cd 3s) sp=0 |
| 10 | P0 | `r16_s1_gen` | R13 | 4404 (`220.2s`) | Sent:Pink[BB] | GroupedRainbows:9, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $101 e282 TB=1(cd 1s) sp=0 |
| 11 | P0 | `Grandmaster` | R13 | 4569 (`228.5s`) | Sent:Blue[R,BB] | Sell:3, BloonBoost:1 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $91 e413 TB=2(ON) sp=0 **ZERO_LEAD_POP** |
| 12 | P0 | `Grandmaster` | R13 | 4707 (`235.4s`) | Sent:Red[R,BB] | Sell:3, BloonBoost:1 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $14 e416 TB=2(ON) sp=0 **ZERO_LEAD_POP** |
| 13 | P0 | `r16_s1_gen` | R13 | 4647 (`232.4s`) | Sent:Pink[BB] | GroupedRainbows:8, GroupedZebras:3, SpacedLeads:1, Sell:4, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $88 e275 TB=1(cd 1s) sp=0 |
| 14 | P0 | `r16_s1_gen` | R13 | 4610 (`230.5s`) | Sent:Blue[BB] | GroupedRainbows:5, SpacedLeads:7, CamoLeads:1, Sell:1, BloonBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $4033 e250 TB=1(ON) sp=0 |
| 15 | P0 | `Grandmaster` | R13 | 4535 (`226.8s`) | Sent:Green[R,BB] | Sell:3, BloonBoost:1 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $22 e406 TB=2(ON) sp=0 **ZERO_LEAD_POP** |
| 16 | P0 | `r16_s1_gen` | R13 | 4634 (`231.7s`) | Sent:Pink[BB] | GroupedRainbows:10, GroupedZebras:2, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $117 e273 TB=2(cd 1s) sp=1 |
| 17 | P0 | `r16_s1_gen` | R13 | 4542 (`227.1s`) | Sent:Pink[BB] | GroupedRainbows:9, SpacedLeads:1, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $32 e265 TB=2(cd 4s) sp=1 |
| 18 | P0 | `r16_s1_gen` | R13 | 4552 (`227.6s`) | Sent:Yellow[BB] | GroupedRainbows:9, SpacedLeads:1, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $75 e266 TB=2(cd 2s) sp=1 |
| 19 | P0 | `r16_s1_gen` | R13 | 4484 (`224.2s`) | Sent:Pink[BB] | GroupedRainbows:7, SpacedLeads:3, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $103 e274 TB=0(cd 4s) sp=1 |
