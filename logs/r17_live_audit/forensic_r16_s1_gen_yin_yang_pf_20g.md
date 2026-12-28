# Matchup Forensics: `r16_s1_gen` vs `ProFarm`

- **Timestamp (UTC):** `2026-12-27T13:14:40Z` | **Elapsed:** `1.28s` | **Device:** `cpu`
- **Map:** `data/maps/yin_yang.toml` | **Sim Hash:** `acc70f33ed000e56...` | **Mirrored:** `False` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r16_gen7\end_league\r16_s1_gen.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=1200`)
- **B:** Rust Bot `ProFarm` (`mode=5`)

## Headline Result

- **Winner:** **r16_s1_gen**
- **`r16_s1_gen` W-D-L:** `19-0-1` (`N=20`) | **`(W+0.5D)/N`:** **`95.0%`** [95% Wilson CI: `76.4%`–`99.1%`]
- **Death Round:** avg `R13.50` (med `R13.0`) | **Histogram:** `{'13': 18, '18': 2}` | **Tick (min/med/max):** `[4426, 4556, 6721]` (avg `239.2s`)

## When `r16_s1_gen` Wins (`ProFarm` Dies) (`n=19`)

- **Death Rounds:** avg `R13.53` (med `R13.0`) `{'13': 17, '18': 2}` | avg time `240.0s`
- **Killing Exit Threat:** Sources `{'Sent': 19}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `0.0%`, MOAB-class kills=1 (avg hp=11.0)
- **Top Killing Signatures:** `{'Sent:Boosted Yellow': 4, 'Sent:Blue': 3, 'Sent:Green': 2, 'Sent:Boosted Red': 2, 'Sent:Pink': 2, 'Sent:Boosted Pink': 2, 'Sent:Boosted Green': 1, 'Sent:Boosted Blue': 1, 'Sent:Yellow': 1, 'Sent:Boosted Moab': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '9.37/g (89.5%)', 'GroupedZebras': '1.84/g (78.9%)', 'SpacedLeads': '1.26/g (57.9%)', 'CamoLeads': '0.16/g (15.8%)', 'Moab': '0.11/g (10.5%)'}`
- **Winner Last-15s Actions:** `{'Sell': '4.79/g (89.5%)', 'BloonBoost': '0.53/g (52.6%)', 'TowerBoost': '0.89/g (89.5%)'}`
- **Loser Defense at Death (avg):** `Jugg=1.95` (Spult `0.74`), `Trip=4.16`, `SMFC=0.0`, `Ace=0.05` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$814`, `eco=267`, `TB_left=1.79` (unspent `89.5%`, active `5.3%`, cd `9.3s`), `spikes=0.11`, **`ZERO_LEAD_POP=0/19 (0.0%)`**, `ZERO_CAMO=0.0%`

## When `ProFarm` Wins (`r16_s1_gen` Dies) (`n=1`)

- **Death Rounds:** avg `R13.00` (med `R13.0`) `{'13': 1}` | avg time `222.3s`
- **Killing Exit Threat:** Sources `{'Sent': 1}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `100.0%`
- **Top Killing Signatures:** `{'Sent:Regrow Boosted Pink': 1}`
- **Winner Last-15s Sends:** `{}`
- **Winner Last-15s Actions:** `{'Sell': '2.0/g (100.0%)', 'BloonBoost': '1.0/g (100.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.0` (Spult `0.0`), `Trip=2.0`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$262`, `eco=417`, `TB_left=2.0` (unspent `100.0%`, active `100.0%`, cd `35.0s`), `spikes=0.0`, **`ZERO_LEAD_POP=1/1 (100.0%)`**, `ZERO_CAMO=0.0%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `r16_s1_gen` | R13 | 4426 (`221.3s`) | Sent:Green | GroupedRainbows:12, GroupedZebras:1, Sell:5, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $467 e272 TB=2(cd 15s) sp=0 |
| 1 | P0 | `r16_s1_gen` | R13 | 4626 (`231.3s`) | Sent:Green[BB] | GroupedRainbows:10, GroupedZebras:4, SpacedLeads:1, Sell:7, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $143 e268 TB=2(cd 5s) sp=0 |
| 2 | P0 | `ProFarm` | R13 | 4446 (`222.3s`) | Sent:Pink[R,BB] | Sell:2, BloonBoost:1 | J=0 T=2 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $262 e417 TB=2(ON) sp=0 **ZERO_LEAD_POP** |
| 3 | P0 | `r16_s1_gen` | R13 | 4653 (`232.7s`) | Sent:Blue[BB] | GroupedRainbows:10, GroupedZebras:1, SpacedLeads:1, CamoLeads:1, Sell:4, BloonBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $174 e275 TB=2(cd 3s) sp=0 |
| 4 | P0 | `r16_s1_gen` | R13 | 4456 (`222.8s`) | Sent:Yellow[BB] | GroupedRainbows:9, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $226 e257 TB=2(cd 5s) sp=0 |
| 5 | P0 | `r16_s1_gen` | R13 | 4493 (`224.7s`) | Sent:Red[BB] | GroupedRainbows:9, GroupedZebras:5, SpacedLeads:2, Sell:4, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $289 e267 TB=2(cd 4s) sp=0 |
| 6 | P0 | `r16_s1_gen` | R13 | 4548 (`227.4s`) | Sent:Green | GroupedRainbows:12, GroupedZebras:1, SpacedLeads:2, Sell:6, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $350 e279 TB=2(cd 12s) sp=0 |
| 7 | P0 | `r16_s1_gen` | R13 | 4511 (`225.6s`) | Sent:Yellow[BB] | GroupedRainbows:9, Sell:3, BloonBoost:1, TowerBoost:1 | J=1 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $112 e280 TB=2(cd 3s) sp=0 |
| 8 | P0 | `r16_s1_gen` | R13 | 4565 (`228.3s`) | Sent:Blue | GroupedRainbows:10, GroupedZebras:1, SpacedLeads:4, Sell:5, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $396 e264 TB=2(cd 6s) sp=0 |
| 9 | P0 | `r16_s1_gen` | R13 | 4537 (`226.9s`) | Sent:Yellow | GroupedRainbows:9, GroupedZebras:2, SpacedLeads:2, Sell:6, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $112 e267 TB=2(cd 10s) sp=0 |
| 10 | P0 | `r16_s1_gen` | R13 | 4532 (`226.6s`) | Sent:Blue | GroupedRainbows:12, GroupedZebras:2, SpacedLeads:2, Sell:7, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $63 e279 TB=2(cd 12s) sp=0 |
| 11 | P0 | `r16_s1_gen` | R13 | 4617 (`230.9s`) | Sent:Blue | GroupedRainbows:13, GroupedZebras:1, CamoLeads:1, Sell:6, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $358 e282 TB=2(cd 9s) sp=0 |
| 12 | P0 | `r16_s1_gen` | R13 | 4743 (`237.2s`) | Sent:Pink | GroupedRainbows:12, GroupedZebras:2, SpacedLeads:1, CamoLeads:1, Sell:7, TowerBoost:1 | J=2 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $515 e264 TB=2(cd 11s) sp=0 |
| 13 | P0 | `r16_s1_gen` | R13 | 4838 (`241.9s`) | Sent:Pink[BB] | GroupedRainbows:14, GroupedZebras:3, Sell:6, BloonBoost:1, TowerBoost:1 | J=2 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $272 e268 TB=2(cd 2s) sp=0 |
| 14 | P0 | `r16_s1_gen` | R13 | 4611 (`230.6s`) | Sent:Yellow[BB] | GroupedRainbows:13, GroupedZebras:1, SpacedLeads:1, Sell:6, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $426 e268 TB=2(cd 4s) sp=1 |
| 15 | P0 | `r16_s1_gen` | R13 | 4434 (`221.7s`) | Sent:Yellow[BB] | GroupedRainbows:11, GroupedZebras:4, Sell:9, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $32 e272 TB=2(cd 9s) sp=0 |
| 16 | P0 | `r16_s1_gen` | R13 | 4528 (`226.4s`) | Sent:Pink[BB] | GroupedRainbows:8, GroupedZebras:4, SpacedLeads:3, Sell:5, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $142 e260 TB=2(cd 3s) sp=1 |
| 17 | P0 | `r16_s1_gen` | R13 | 4712 (`235.6s`) | Sent:Red[BB] | GroupedRainbows:5, GroupedZebras:3, SpacedLeads:5, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $45 e253 TB=2(cd 7s) sp=0 |
| 18 | P0 | `r16_s1_gen` | R18 | 6721 (`336.0s`) | Sent:Moab[BB] hp=11 | Moab:1 | J=2 T=4 SMFC=0 Ace=1(O0/G0) F=0(0/0/0/0) $5777 e250 TB=0(ON) sp=0 |
| 19 | P0 | `r16_s1_gen` | R18 | 6659 (`332.9s`) | Sent:Pink | Moab:1 | J=2 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $5562 e250 TB=0(cd 28s) sp=0 |
