# Matchup Forensics: `exp_r16_self` vs `r16_s6_counter_b`

- **Timestamp (UTC):** `2026-12-27T12:26:40Z` | **Elapsed:** `6.57s` | **Device:** `cuda`
- **Map:** `data/maps/offside.toml` | **Sim Hash:** `1978f5d76379096d...` | **Mirrored:** `True` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r16_gen7\end_league\exp_r16_self.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=650`)
- **B:** `checkpoints_r16_gen7\end_league\r16_s6_counter_b.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=700`)

## Headline Result

- **Winner:** **exp_r16_self**
- **`exp_r16_self` W-D-L:** `19-0-1` (`N=20`) | **`(W+0.5D)/N`:** **`95.0%`** [95% Wilson CI: `76.4%`–`99.1%`]
- **Seat Split:** A=P0 `9-0-1` (`90.0%`) | A=P1 `10-0-0` (`100.0%`)
- **Death Round:** avg `R13.05` (med `R13.0`) | **Histogram:** `{'13': 19, '14': 1}` | **Tick (min/med/max):** `[4303, 4428, 4633]` (avg `222.2s`)

## When `exp_r16_self` Wins (`r16_s6_counter_b` Dies) (`n=19`)

- **Death Rounds:** avg `R13.00` (med `R13.0`) `{'13': 19}` | avg time `221.8s`
- **Killing Exit Threat:** Sources `{'Sent': 19}` | Flags: Camo `5.3%`, Lead `5.3%`, Regrow `5.3%`
- **Top Killing Signatures:** `{'Sent:Boosted Pink': 7, 'Sent:Boosted Yellow': 3, 'Sent:Boosted Blue': 2, 'Sent:Boosted Green': 2, 'Sent:Pink': 1, 'Sent:Boosted White': 1, 'Sent:Boosted Red': 1, 'Sent:Camo Regrow Boosted Blue': 1, 'Sent:Boosted Lead': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '9.53/g (94.7%)', 'SpacedLeads': '1.79/g (94.7%)', 'CamoLeads': '0.05/g (5.3%)', 'RegrowRainbows': '0.32/g (26.3%)'}`
- **Winner Last-15s Actions:** `{'Sell': '5.89/g (100.0%)', 'BloonBoost': '0.95/g (94.7%)', 'TowerBoost': '1.0/g (100.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.21` (Spult `0.05`), `Trip=4.21`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$167`, `eco=379`, `TB_left=1.89` (unspent `100.0%`, active `94.7%`, cd `32.2s`), `spikes=1.68`, **`ZERO_LEAD_POP=15/19 (78.9%)`**, `ZERO_CAMO=10.5%`

## When `r16_s6_counter_b` Wins (`exp_r16_self` Dies) (`n=1`)

- **Death Rounds:** avg `R14.00` (med `R14.0`) `{'14': 1}` | avg time `230.9s`
- **Killing Exit Threat:** Sources `{'Sent': 1}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'Sent:Green': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '3.0/g (100.0%)', 'SpacedLeads': '4.0/g (100.0%)', 'RegrowRainbows': '1.0/g (100.0%)'}`
- **Winner Last-15s Actions:** `{'Sell': '4.0/g (100.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.0` (Spult `0.0`), `Trip=3.0`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$789`, `eco=355`, `TB_left=2.0` (unspent `100.0%`, active `0.0%`, cd `23.4s`), `spikes=0.0`, **`ZERO_LEAD_POP=1/1 (100.0%)`**, `ZERO_CAMO=0.0%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `exp_r16_self` | R13 | 4376 (`218.8s`) | Sent:Pink | GroupedRainbows:8, SpacedLeads:1, Sell:5, BloonBoost:1, TowerBoost:1 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $64 e378 TB=2(ON) sp=2 **ZERO_LEAD_POP** |
| 1 | P0 | `exp_r16_self` | R13 | 4498 (`224.9s`) | Sent:White[BB] | GroupedRainbows:16, SpacedLeads:1, Sell:8, BloonBoost:1, TowerBoost:1 | J=0 T=7 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $10 e349 TB=1(ON) sp=2 **ZERO_LEAD_POP** |
| 2 | P0 | `exp_r16_self` | R13 | 4442 (`222.1s`) | Sent:Pink[BB] | GroupedRainbows:11, SpacedLeads:3, Sell:7, BloonBoost:1, TowerBoost:1 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $191 e370 TB=2(ON) sp=2 **ZERO_LEAD_POP** |
| 3 | P0 | `exp_r16_self` | R13 | 4390 (`219.5s`) | Sent:Pink[BB] | GroupedRainbows:13, SpacedLeads:1, Sell:8, BloonBoost:1, TowerBoost:1 | J=0 T=6 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $34 e336 TB=2(ON) sp=1 **ZERO_LEAD_POP** |
| 4 | P0 | `exp_r16_self` | R13 | 4440 (`222.0s`) | Sent:Pink[BB] | GroupedRainbows:15, SpacedLeads:1, Sell:10, BloonBoost:1, TowerBoost:1 | J=0 T=6 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $22 e345 TB=2(ON) sp=1 **ZERO_LEAD_POP** |
| 5 | P0 | `exp_r16_self` | R13 | 4400 (`220.0s`) | Sent:Red[BB] | GroupedRainbows:7, SpacedLeads:1, CamoRegrowRainbows:1, Sell:4, BloonBoost:1, TowerBoost:1 | J=1 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $70 e401 TB=2(ON) sp=3 |
| 6 | P0 | `exp_r16_self` | R13 | 4539 (`227.0s`) | Sent:Blue[BB] | GroupedRainbows:8, SpacedLeads:3, Sell:3, BloonBoost:1, TowerBoost:1 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $23 e405 TB=2(ON) sp=1 **ZERO_LEAD_POP** |
| 7 | P0 | `exp_r16_self` | R13 | 4633 (`231.7s`) | Sent:Blue[C,R,BB] | GroupedRainbows:9, SpacedLeads:2, CamoRegrowRainbows:2, Sell:7, BloonBoost:1, TowerBoost:1 | J=1 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $64 e376 TB=2(ON) sp=1 |
| 8 | P0 | `exp_r16_self` | R13 | 4485 (`224.3s`) | Sent:Lead[L,BB] | SpacedLeads:2, Sell:1, TowerBoost:1 | J=0 T=0 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $51 e416 TB=2(cd 28s) sp=1 **ZERO_LEAD_POP** |
| 9 | P0 | `r16_s6_counter_b` | R14 | 4618 (`230.9s`) | Sent:Green | GroupedRainbows:3, SpacedLeads:4, CamoRegrowRainbows:1, Sell:4 | J=0 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $789 e355 TB=2(cd 23s) sp=0 **ZERO_LEAD_POP** |
| 10 | P1 | `exp_r16_self` | R13 | 4303 (`215.2s`) | Sent:Green[BB] | GroupedRainbows:5, SpacedLeads:2, Sell:3, BloonBoost:1, TowerBoost:1 | J=1 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $90 e386 TB=2(ON) sp=3 |
| 11 | P1 | `exp_r16_self` | R13 | 4512 (`225.6s`) | Sent:Pink[BB] | GroupedRainbows:9, SpacedLeads:2, CamoRegrowRainbows:1, Sell:6, BloonBoost:1, TowerBoost:1 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $800 e364 TB=2(ON) sp=2 **ZERO_LEAD_POP** |
| 12 | P1 | `exp_r16_self` | R13 | 4417 (`220.9s`) | Sent:Green[BB] | GroupedRainbows:11, SpacedLeads:1, CamoLeads:1, CamoRegrowRainbows:1, Sell:9, BloonBoost:1 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $21 e385 TB=2(ON) sp=1 **ZERO_LEAD_POP** |
| 13 | P1 | `exp_r16_self` | R13 | 4375 (`218.8s`) | Sent:Pink[BB] | GroupedRainbows:11, SpacedLeads:1, CamoRegrowRainbows:1, Sell:8, BloonBoost:1, TowerBoost:1 | J=1 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $16 e363 TB=2(ON) sp=2 |
| 14 | P1 | `exp_r16_self` | R13 | 4470 (`223.5s`) | Sent:Pink[BB] | GroupedRainbows:12, SpacedLeads:2, Sell:8, BloonBoost:1, TowerBoost:1 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $429 e357 TB=1(ON) sp=2 **ZERO_LEAD_POP** |
| 15 | P1 | `exp_r16_self` | R13 | 4359 (`218.0s`) | Sent:Blue[BB] | GroupedRainbows:11, SpacedLeads:2, Sell:6, BloonBoost:1, TowerBoost:1 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $1 e383 TB=2(ON) sp=2 **ZERO_LEAD_POP** |
| 16 | P1 | `exp_r16_self` | R13 | 4446 (`222.3s`) | Sent:Yellow[BB] | GroupedRainbows:10, SpacedLeads:3, Sell:5, BloonBoost:1, TowerBoost:1 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $206 e383 TB=2(ON) sp=2 **ZERO_LEAD_POP** |
| 17 | P1 | `exp_r16_self` | R13 | 4416 (`220.8s`) | Sent:Yellow[BB] | GroupedRainbows:12, Sell:5, BloonBoost:1, TowerBoost:1 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $1062 e364 TB=2(ON) sp=2 **ZERO_LEAD_POP** |
| 18 | P1 | `exp_r16_self` | R13 | 4367 (`218.4s`) | Sent:Pink[BB] | GroupedRainbows:10, SpacedLeads:2, Sell:7, BloonBoost:1, TowerBoost:1 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $6 e406 TB=2(ON) sp=1 **ZERO_LEAD_POP** |
| 19 | P1 | `exp_r16_self` | R13 | 4407 (`220.4s`) | Sent:Yellow[BB] | GroupedRainbows:3, SpacedLeads:4, Sell:2, BloonBoost:1, TowerBoost:1 | J=0 T=1 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $20 e427 TB=2(ON) sp=1 **ZERO_LEAD_POP** |
