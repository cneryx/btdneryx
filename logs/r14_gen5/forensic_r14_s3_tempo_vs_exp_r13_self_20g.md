# Matchup Forensics: `r14_s3_tempo` vs `exp_r13_self`

- **Timestamp (UTC):** `2026-12-26T23:08:23Z` | **Elapsed:** `6.67s` | **Device:** `cuda`
- **Map:** `data/maps/offside.toml` | **Sim Hash:** `1978f5d76379096d...` | **Mirrored:** `True` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r14_gen5\post_main_league\r14_s3_tempo.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=1200`)
- **B:** `checkpoints_r14_gen5\post_main_league\exp_r13_self.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=650`)

## Headline Result

- **Winner:** **r14_s3_tempo**
- **`r14_s3_tempo` W-D-L:** `19-0-1` (`N=20`) | **`(W+0.5D)/N`:** **`95.0%`** [95% Wilson CI: `76.4%`–`99.1%`]
- **Seat Split:** A=P0 `10-0-0` (`100.0%`) | A=P1 `9-0-1` (`90.0%`)
- **Death Round:** avg `R13.95` (med `R14.0`) | **Histogram:** `{'13': 1, '14': 19}` | **Tick (min/med/max):** `[4470, 4812, 4960]` (avg `240.3s`)

## When `r14_s3_tempo` Wins (`exp_r13_self` Dies) (`n=19`)

- **Death Rounds:** avg `R13.95` (med `R14.0`) `{'13': 1, '14': 18}` | avg time `240.2s`
- **Killing Exit Threat:** Sources `{'Sent': 19}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'Sent:Pink': 6, 'Sent:Green': 3, 'Sent:Rainbow': 2, 'Sent:Yellow': 2, 'Sent:Red': 1, 'Sent:White': 1, 'Sent:Zebra': 1, 'Sent:Black': 1, 'Sent:Boosted Blue': 1, 'Sent:Blue': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '5.74/g (100.0%)', 'SpacedLeads': '1.32/g (89.5%)'}`
- **Winner Last-15s Actions:** `{'Sell': '4.37/g (94.7%)', 'BloonBoost': '0.05/g (5.3%)', 'TowerBoost': '0.05/g (5.3%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.05` (Spult `0.0`), `Trip=4.95`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$153`, `eco=318`, `TB_left=1.95` (unspent `100.0%`, active `5.3%`, cd `22.1s`), `spikes=0.21`, **`ZERO_LEAD_POP=18/19 (94.7%)`**, `ZERO_CAMO=10.5%`

## When `exp_r13_self` Wins (`r14_s3_tempo` Dies) (`n=1`)

- **Death Rounds:** avg `R14.00` (med `R14.0`) `{'14': 1}` | avg time `241.1s`
- **Killing Exit Threat:** Sources `{'Sent': 1}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'Sent:Black': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '4.0/g (100.0%)', 'SpacedLeads': '2.0/g (100.0%)'}`
- **Winner Last-15s Actions:** `{'Sell': '5.0/g (100.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.0` (Spult `0.0`), `Trip=4.0`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$62`, `eco=332`, `TB_left=2.0` (unspent `100.0%`, active `0.0%`, cd `21.2s`), `spikes=0.0`, **`ZERO_LEAD_POP=1/1 (100.0%)`**, `ZERO_CAMO=0.0%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `r14_s3_tempo` | R14 | 4831 (`241.6s`) | Sent:Red | GroupedRainbows:7, SpacedLeads:1, Sell:4 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $389 e313 TB=2(cd 21s) sp=0 **ZERO_LEAD_POP** |
| 1 | P0 | `r14_s3_tempo` | R14 | 4820 (`241.0s`) | Sent:White | GroupedRainbows:8, SpacedLeads:1, Sell:5 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $174 e316 TB=2(cd 22s) sp=0 **ZERO_LEAD_POP** |
| 2 | P0 | `r14_s3_tempo` | R14 | 4781 (`239.1s`) | Sent:Green | GroupedRainbows:5, SpacedLeads:1, Sell:5 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $42 e319 TB=2(cd 22s) sp=1 **ZERO_LEAD_POP** |
| 3 | P0 | `r14_s3_tempo` | R14 | 4809 (`240.5s`) | Sent:Rainbow | GroupedRainbows:7, SpacedLeads:1, Sell:5 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $82 e318 TB=2(cd 22s) sp=0 **ZERO_LEAD_POP** |
| 4 | P0 | `r14_s3_tempo` | R14 | 4796 (`239.8s`) | Sent:Zebra | GroupedRainbows:6, SpacedLeads:1, Sell:5 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $21 e311 TB=2(cd 22s) sp=0 **ZERO_LEAD_POP** |
| 5 | P0 | `r14_s3_tempo` | R14 | 4877 (`243.9s`) | Sent:Green | GroupedRainbows:5, SpacedLeads:2, Sell:4 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $88 e320 TB=2(cd 22s) sp=0 **ZERO_LEAD_POP** |
| 6 | P0 | `r14_s3_tempo` | R14 | 4814 (`240.7s`) | Sent:Green | GroupedRainbows:7, SpacedLeads:2, Sell:5 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $73 e321 TB=2(cd 22s) sp=0 **ZERO_LEAD_POP** |
| 7 | P0 | `r14_s3_tempo` | R14 | 4799 (`240.0s`) | Sent:Pink | GroupedRainbows:5, SpacedLeads:2, Sell:4 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $61 e308 TB=2(cd 22s) sp=0 **ZERO_LEAD_POP** |
| 8 | P0 | `r14_s3_tempo` | R14 | 4828 (`241.4s`) | Sent:Black | GroupedRainbows:5, SpacedLeads:2, Sell:4 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $111 e312 TB=2(cd 22s) sp=0 **ZERO_LEAD_POP** |
| 9 | P0 | `r14_s3_tempo` | R14 | 4960 (`248.0s`) | Sent:Pink | GroupedRainbows:3, Sell:7 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $210 e334 TB=2(cd 14s) sp=0 **ZERO_LEAD_POP** |
| 10 | P1 | `r14_s3_tempo` | R13 | 4470 (`223.5s`) | Sent:Blue[BB] | GroupedRainbows:4, BloonBoost:1, TowerBoost:1 | J=1 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $115 e300 TB=2(ON) sp=3 |
| 11 | P1 | `r14_s3_tempo` | R14 | 4800 (`240.0s`) | Sent:Rainbow | GroupedRainbows:7, SpacedLeads:1, Sell:6 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $135 e306 TB=2(cd 21s) sp=0 **ZERO_LEAD_POP** |
| 12 | P1 | `r14_s3_tempo` | R14 | 4805 (`240.3s`) | Sent:Pink | GroupedRainbows:6, SpacedLeads:1, Sell:4 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $224 e330 TB=2(cd 22s) sp=0 **ZERO_LEAD_POP** |
| 13 | P1 | `r14_s3_tempo` | R14 | 4842 (`242.1s`) | Sent:Pink | GroupedRainbows:5, SpacedLeads:2, Sell:3 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $98 e321 TB=2(cd 22s) sp=0 **ZERO_LEAD_POP** |
| 14 | P1 | `r14_s3_tempo` | R14 | 4772 (`238.6s`) | Sent:Yellow | GroupedRainbows:5, SpacedLeads:2, Sell:4 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $44 e319 TB=2(cd 22s) sp=0 **ZERO_LEAD_POP** |
| 15 | P1 | `exp_r13_self` | R14 | 4822 (`241.1s`) | Sent:Black | GroupedRainbows:4, SpacedLeads:2, Sell:5 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $62 e332 TB=2(cd 21s) sp=0 **ZERO_LEAD_POP** |
| 16 | P1 | `r14_s3_tempo` | R14 | 4807 (`240.4s`) | Sent:Blue | GroupedRainbows:7, SpacedLeads:1, Sell:5 | J=0 T=6 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $313 e316 TB=2(cd 21s) sp=0 **ZERO_LEAD_POP** |
| 17 | P1 | `r14_s3_tempo` | R14 | 4828 (`241.4s`) | Sent:Pink | GroupedRainbows:5, SpacedLeads:2, Sell:4 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $123 e320 TB=2(cd 21s) sp=0 **ZERO_LEAD_POP** |
| 18 | P1 | `r14_s3_tempo` | R14 | 4840 (`242.0s`) | Sent:Yellow | GroupedRainbows:5, SpacedLeads:2, Sell:5 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $389 e325 TB=2(cd 22s) sp=0 **ZERO_LEAD_POP** |
| 19 | P1 | `r14_s3_tempo` | R14 | 4811 (`240.6s`) | Sent:Pink | GroupedRainbows:7, SpacedLeads:1, Sell:4 | J=0 T=6 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $218 e342 TB=1(cd 22s) sp=0 **ZERO_LEAD_POP** |
