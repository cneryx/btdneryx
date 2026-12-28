# Matchup Forensics: `r16_s2_moab` vs `r12_s1`

- **Timestamp (UTC):** `2026-12-27T12:26:32Z` | **Elapsed:** `9.30s` | **Device:** `cuda`
- **Map:** `data/maps/offside.toml` | **Sim Hash:** `1978f5d76379096d...` | **Mirrored:** `True` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r16_gen7\end_league\r16_s2_moab.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=1000`)
- **B:** `checkpoints_r16_gen7\end_league\r12_s1.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=1000`)

## Headline Result

- **Winner:** **r16_s2_moab**
- **`r16_s2_moab` W-D-L:** `16-0-4` (`N=20`) | **`(W+0.5D)/N`:** **`80.0%`** [95% Wilson CI: `58.4%`–`91.9%`]
- **Seat Split:** A=P0 `9-0-1` (`90.0%`) | A=P1 `7-0-3` (`70.0%`)
- **Death Round:** avg `R18.55` (med `R19.0`) | **Histogram:** `{'13': 1, '18': 5, '19': 12, '20': 2}` | **Tick (min/med/max):** `[4747, 7072, 7321]` (avg `344.1s`)

## When `r16_s2_moab` Wins (`r12_s1` Dies) (`n=16`)

- **Death Rounds:** avg `R18.81` (med `R19.0`) `{'18': 5, '19': 9, '20': 2}` | avg time `349.5s`
- **Killing Exit Threat:** Sources `{'AI': 9, 'Sent': 7}` | Flags: Camo `0.0%`, Lead `12.5%`, Regrow `0.0%`, MOAB-class kills=5 (avg hp=78.4)
- **Top Killing Signatures:** `{'Sent:Moab': 5, 'AI:White': 3, 'AI:Lead': 2, 'Sent:Black': 1, 'AI:Zebra': 1, 'AI:Pink': 1, 'AI:Black': 1, 'Sent:Ceramic': 1, 'AI:Green': 1}`
- **Winner Last-15s Sends:** `{'GroupedZebras': '0.19/g (18.8%)', 'SpacedLeads': '4.94/g (100.0%)', 'Moab': '0.5/g (50.0%)'}`
- **Winner Last-15s Actions:** `{'Sell': '0.25/g (18.8%)', 'TowerBoost': '0.44/g (43.8%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.38` (Spult `0.0`), `Trip=7.62`, `SMFC=0.12`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$2384`, `eco=422`, `TB_left=2.25` (unspent `100.0%`, active `25.0%`, cd `18.1s`), `spikes=0.62`, **`ZERO_LEAD_POP=11/16 (68.8%)`**, `ZERO_CAMO=56.2%`

## When `r12_s1` Wins (`r16_s2_moab` Dies) (`n=4`)

- **Death Rounds:** avg `R17.50` (med `R19.0`) `{'13': 1, '19': 3}` | avg time `322.6s`
- **Killing Exit Threat:** Sources `{'Sent': 3, 'AI': 1}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'AI:Black': 1, 'Sent:Blue': 1, 'Sent:Boosted Pink': 1, 'Sent:Green': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '0.5/g (25.0%)', 'GroupedZebras': '0.5/g (25.0%)', 'SpacedLeads': '2.25/g (75.0%)', 'CamoLeads': '0.5/g (25.0%)', 'Moab': '0.25/g (25.0%)'}`
- **Winner Last-15s Actions:** `{'Sell': '2.25/g (75.0%)', 'BloonBoost': '0.25/g (25.0%)', 'TowerBoost': '0.5/g (50.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=1.0` (Spult `0.0`), `Trip=9.0`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$219`, `eco=325`, `TB_left=2.0` (unspent `100.0%`, active `0.0%`, cd `6.9s`), `spikes=0.25`, **`ZERO_LEAD_POP=0/4 (0.0%)`**, `ZERO_CAMO=0.0%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `r16_s2_moab` | R18 | 6549 (`327.4s`) | Sent:Black | GroupedZebras:1, SpacedLeads:3, Moab:1, TowerBoost:1 | J=1 T=0 SMFC=1 Ace=0(O0/G0) F=0(0/0/0/0) $37 e434 TB=3(cd 2s) sp=1 |
| 1 | P0 | `r16_s2_moab` | R18 | 6509 (`325.4s`) | Sent:Moab hp=76 | SpacedLeads:2, Moab:1, TowerBoost:1 | J=1 T=8 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $2866 e445 TB=3(cd 2s) sp=2 |
| 2 | P0 | `r16_s2_moab` | R18 | 6629 (`331.4s`) | Sent:Moab hp=84 | SpacedLeads:3, Moab:1, TowerBoost:1 | J=2 T=8 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $253 e389 TB=2(ON) sp=3 |
| 3 | P0 | `r16_s2_moab` | R18 | 6575 (`328.7s`) | Sent:Moab hp=110 | SpacedLeads:4, Moab:1, TowerBoost:1 | J=1 T=8 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $3015 e415 TB=3(cd 2s) sp=1 |
| 4 | P0 | `r12_s1` | R19 | 7172 (`358.6s`) | AI:Black | GroupedRainbows:2, GroupedZebras:2, SpacedLeads:3, CamoLeads:2, Sell:3, BloonBoost:1 | J=1 T=10 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $82 e293 TB=2(cd 1s) sp=0 |
| 5 | P0 | `r16_s2_moab` | R19 | 7203 (`360.1s`) | AI:Zebra | GroupedZebras:1, SpacedLeads:5, Sell:1 | J=0 T=7 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $3328 e451 TB=2(cd 23s) sp=0 **ZERO_LEAD_POP** |
| 6 | P0 | `r16_s2_moab` | R19 | 7247 (`362.3s`) | AI:White | SpacedLeads:8 | J=0 T=10 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $3353 e442 TB=2(cd 2s) sp=0 **ZERO_LEAD_POP** |
| 7 | P0 | `r16_s2_moab` | R19 | 7195 (`359.7s`) | AI:Pink | SpacedLeads:11 | J=0 T=9 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $1006 e456 TB=2(cd 23s) sp=0 **ZERO_LEAD_POP** |
| 8 | P0 | `r16_s2_moab` | R19 | 7137 (`356.8s`) | AI:Black | GroupedZebras:1, SpacedLeads:3, Moab:1 | J=0 T=9 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $3794 e488 TB=2(cd 21s) sp=0 **ZERO_LEAD_POP** |
| 9 | P0 | `r16_s2_moab` | R20 | 7321 (`366.0s`) | AI:Lead[L] | SpacedLeads:10, TowerBoost:1 | J=0 T=7 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $2025 e411 TB=2(cd 16s) sp=0 **ZERO_LEAD_POP** |
| 10 | P1 | `r12_s1` | R13 | 4747 (`237.4s`) | Sent:Blue | SpacedLeads:5 | J=1 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $398 e324 TB=2 sp=0 |
| 11 | P1 | `r16_s2_moab` | R18 | 6707 (`335.3s`) | Sent:Moab hp=89 | SpacedLeads:4, Moab:1, TowerBoost:1 | J=1 T=8 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $3482 e363 TB=3 sp=3 |
| 12 | P1 | `r16_s2_moab` | R19 | 6984 (`349.2s`) | Sent:Moab hp=33 | SpacedLeads:2, Sell:1 | J=0 T=12 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $1724 e410 TB=2(ON) sp=0 **ZERO_LEAD_POP** |
| 13 | P1 | `r16_s2_moab` | R19 | 7133 (`356.6s`) | AI:White | SpacedLeads:6, TowerBoost:1 | J=0 T=8 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $4811 e400 TB=2(cd 21s) sp=0 **ZERO_LEAD_POP** |
| 14 | P1 | `r12_s1` | R19 | 6901 (`345.0s`) | Sent:Pink[BB] | SpacedLeads:1, Moab:1, Sell:1 | J=1 T=11 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $110 e352 TB=2(cd 16s) sp=1 |
| 15 | P1 | `r16_s2_moab` | R19 | 7205 (`360.2s`) | AI:White | SpacedLeads:4 | J=0 T=8 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $1512 e459 TB=2(cd 25s) sp=0 **ZERO_LEAD_POP** |
| 16 | P1 | `r16_s2_moab` | R19 | 7012 (`350.6s`) | Sent:Ceramic | SpacedLeads:5, Moab:1, Sell:2 | J=0 T=9 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $4589 e467 TB=2(ON) sp=0 **ZERO_LEAD_POP** |
| 17 | P1 | `r12_s1` | R19 | 6992 (`349.6s`) | Sent:Green | Sell:5, TowerBoost:1 | J=1 T=10 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $288 e332 TB=2(cd 10s) sp=0 |
| 18 | P1 | `r16_s2_moab` | R20 | 7238 (`361.9s`) | AI:Lead[L] | SpacedLeads:2, Moab:1 | J=0 T=8 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $2297 e300 TB=2(ON) sp=0 **ZERO_LEAD_POP** |
| 19 | P1 | `r16_s2_moab` | R19 | 7194 (`359.7s`) | AI:Green | SpacedLeads:7 | J=0 T=3 SMFC=1 Ace=0(O0/G0) F=0(0/0/0/0) $49 e428 TB=2(cd 24s) sp=0 **ZERO_LEAD_POP** |
