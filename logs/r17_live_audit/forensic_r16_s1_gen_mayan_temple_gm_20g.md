# Matchup Forensics: `r16_s1_gen` vs `Grandmaster`

- **Timestamp (UTC):** `2026-12-27T13:14:44Z` | **Elapsed:** `1.46s` | **Device:** `cpu`
- **Map:** `data/maps/mayan_temple.toml` | **Sim Hash:** `c09ff42b6b8f6f22...` | **Mirrored:** `False` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r16_gen7\end_league\r16_s1_gen.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=1200`)
- **B:** Rust Bot `Grandmaster` (`mode=21`)

## Headline Result

- **Winner:** **r16_s1_gen**
- **`r16_s1_gen` W-D-L:** `19-0-1` (`N=20`) | **`(W+0.5D)/N`:** **`95.0%`** [95% Wilson CI: `76.4%`–`99.1%`]
- **Death Round:** avg `R13.35` (med `R13.0`) | **Histogram:** `{'13': 19, '20': 1}` | **Tick (min/med/max):** `[4575, 4740, 7730]` (avg `244.9s`)

## When `r16_s1_gen` Wins (`Grandmaster` Dies) (`n=19`)

- **Death Rounds:** avg `R13.00` (med `R13.0`) `{'13': 19}` | avg time `237.4s`
- **Killing Exit Threat:** Sources `{'Sent': 19}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'Sent:Boosted Yellow': 7, 'Sent:Boosted Green': 3, 'Sent:Boosted Pink': 2, 'Sent:Boosted Red': 2, 'Sent:Green': 2, 'Sent:Blue': 1, 'Sent:Pink': 1, 'Sent:Boosted Blue': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '10.68/g (100.0%)', 'GroupedZebras': '1.74/g (78.9%)', 'SpacedLeads': '2.0/g (89.5%)', 'CamoLeads': '0.05/g (5.3%)'}`
- **Winner Last-15s Actions:** `{'Sell': '3.16/g (100.0%)', 'BloonBoost': '1.0/g (100.0%)', 'TowerBoost': '1.0/g (100.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=2.0` (Spult `0.0`), `Trip=4.0`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$128`, `eco=270`, `TB_left=0.95` (unspent `73.7%`, active `15.8%`, cd `7.7s`), `spikes=1.84`, **`ZERO_LEAD_POP=0/19 (0.0%)`**, `ZERO_CAMO=0.0%`

## When `Grandmaster` Wins (`r16_s1_gen` Dies) (`n=1`)

- **Death Rounds:** avg `R20.00` (med `R20.0`) `{'20': 1}` | avg time `386.5s`
- **Killing Exit Threat:** Sources `{'AI': 1}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'AI:Black': 1}`
- **Winner Last-15s Sends:** `{}`
- **Winner Last-15s Actions:** `{'Sell': '2.0/g (100.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=1.0` (Spult `0.0`), `Trip=11.0`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$838`, `eco=538`, `TB_left=2.0` (unspent `100.0%`, active `0.0%`, cd `9.9s`), `spikes=0.0`, **`ZERO_LEAD_POP=0/1 (0.0%)`**, `ZERO_CAMO=0.0%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `r16_s1_gen` | R13 | 4736 (`236.8s`) | Sent:Pink[BB] | GroupedRainbows:10, GroupedZebras:3, SpacedLeads:2, Sell:4, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $6 e272 TB=2(cd 2s) sp=2 |
| 1 | P0 | `r16_s1_gen` | R13 | 4709 (`235.5s`) | Sent:Yellow[BB] | GroupedRainbows:10, GroupedZebras:3, SpacedLeads:1, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $124 e262 TB=0(ON) sp=3 |
| 2 | P0 | `r16_s1_gen` | R13 | 4827 (`241.4s`) | Sent:Yellow[BB] | GroupedRainbows:12, SpacedLeads:2, Sell:5, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $57 e272 TB=1(cd 2s) sp=2 |
| 3 | P0 | `r16_s1_gen` | R13 | 4575 (`228.8s`) | Sent:Blue | GroupedRainbows:11, CamoLeads:1, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $255 e268 TB=0(ON) sp=2 |
| 4 | P0 | `r16_s1_gen` | R13 | 4811 (`240.6s`) | Sent:Pink[BB] | GroupedRainbows:12, GroupedZebras:2, SpacedLeads:1, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $726 e266 TB=0(ON) sp=2 |
| 5 | P0 | `r16_s1_gen` | R13 | 4694 (`234.7s`) | Sent:Red[BB] | GroupedRainbows:12, GroupedZebras:2, SpacedLeads:1, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $187 e262 TB=1(cd 1s) sp=2 |
| 6 | P0 | `r16_s1_gen` | R13 | 4837 (`241.9s`) | Sent:Yellow[BB] | GroupedRainbows:11, GroupedZebras:2, SpacedLeads:1, Sell:4, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $47 e275 TB=1(cd 1s) sp=2 |
| 7 | P0 | `r16_s1_gen` | R13 | 4965 (`248.3s`) | Sent:Yellow[BB] | GroupedRainbows:10, GroupedZebras:2, SpacedLeads:1, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $245 e282 TB=1(cd 2s) sp=2 |
| 8 | P0 | `r16_s1_gen` | R13 | 4724 (`236.2s`) | Sent:Green | GroupedRainbows:12, SpacedLeads:4, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $61 e272 TB=2(cd 1s) sp=2 |
| 9 | P0 | `r16_s1_gen` | R13 | 4618 (`230.9s`) | Sent:Green[BB] | GroupedRainbows:10, GroupedZebras:5, Sell:4, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $89 e269 TB=1(cd 1s) sp=2 |
| 10 | P0 | `r16_s1_gen` | R13 | 4745 (`237.3s`) | Sent:Yellow[BB] | GroupedRainbows:13, GroupedZebras:1, SpacedLeads:3, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $110 e269 TB=1(cd 2s) sp=2 |
| 11 | P0 | `r16_s1_gen` | R13 | 4667 (`233.4s`) | Sent:Pink | GroupedRainbows:10, GroupedZebras:1, SpacedLeads:3, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $95 e272 TB=1(cd 1s) sp=2 |
| 12 | P0 | `r16_s1_gen` | R13 | 4773 (`238.7s`) | Sent:Green[BB] | GroupedRainbows:9, GroupedZebras:4, SpacedLeads:3, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $26 e272 TB=1(cd 1s) sp=2 |
| 13 | P0 | `r16_s1_gen` | R13 | 4715 (`235.8s`) | Sent:Green[BB] | GroupedRainbows:10, SpacedLeads:5, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $101 e265 TB=0(cd 4s) sp=1 |
| 14 | P0 | `r16_s1_gen` | R13 | 4654 (`232.7s`) | Sent:Yellow[BB] | GroupedRainbows:11, GroupedZebras:1, SpacedLeads:3, Sell:4, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $84 e275 TB=2(cd 0s) sp=1 |
| 15 | P0 | `r16_s1_gen` | R13 | 4856 (`242.8s`) | Sent:Red[BB] | GroupedRainbows:11, GroupedZebras:2, SpacedLeads:1, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $98 e269 TB=1(cd 0s) sp=2 |
| 16 | P0 | `r16_s1_gen` | R13 | 4713 (`235.7s`) | Sent:Green | GroupedRainbows:8, GroupedZebras:2, SpacedLeads:4, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $63 e272 TB=0(cd 9s) sp=0 |
| 17 | P0 | `r16_s1_gen` | R13 | 4769 (`238.5s`) | Sent:Blue[BB] | GroupedRainbows:10, GroupedZebras:1, SpacedLeads:1, Sell:2, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $30 e274 TB=1(cd 1s) sp=2 |
| 18 | P0 | `r16_s1_gen` | R13 | 4841 (`242.1s`) | Sent:Yellow[BB] | GroupedRainbows:11, GroupedZebras:2, SpacedLeads:2, Sell:3, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $37 e269 TB=2(cd 1s) sp=2 |
| 19 | P0 | `Grandmaster` | R20 | 7730 (`386.5s`) | AI:Black | Sell:2 | J=1 T=11 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $838 e538 TB=2(cd 10s) sp=0 |
