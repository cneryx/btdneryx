# Matchup Forensics: `r15_s1_gen` vs `exp_r14_cross`

- **Timestamp (UTC):** `2026-12-27T04:25:02Z` | **Elapsed:** `6.42s` | **Device:** `cuda`
- **Map:** `data/maps/offside.toml` | **Sim Hash:** `1978f5d76379096d...` | **Mirrored:** `True` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r15_gen6\post_main_league\r15_s1_gen.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=1200`)
- **B:** `checkpoints_r15_gen6\post_main_league\exp_r14_cross.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=650`)

## Headline Result

- **Winner:** **r15_s1_gen**
- **`r15_s1_gen` W-D-L:** `19-0-1` (`N=20`) | **`(W+0.5D)/N`:** **`95.0%`** [95% Wilson CI: `76.4%`–`99.1%`]
- **Seat Split:** A=P0 `9-0-1` (`90.0%`) | A=P1 `10-0-0` (`100.0%`)
- **Death Round:** avg `R11.75` (med `R11.5`) | **Histogram:** `{'11': 10, '12': 5, '13': 5}` | **Tick (min/med/max):** `[3833, 3957, 4644]` (avg `204.3s`)

## When `r15_s1_gen` Wins (`exp_r14_cross` Dies) (`n=19`)

- **Death Rounds:** avg `R11.68` (med `R11.0`) `{'11': 10, '12': 5, '13': 4}` | avg time `203.3s`
- **Killing Exit Threat:** Sources `{'Sent': 17, 'AI': 2}` | Flags: Camo `0.0%`, Lead `78.9%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'Sent:Lead': 14, 'Sent:White': 1, 'Sent:Boosted Lead': 1, 'AI:Blue': 1, 'AI:Pink': 1, 'Sent:Pink': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '1.05/g (21.1%)', 'GroupedZebras': '1.05/g (57.9%)', 'SpacedLeads': '2.95/g (84.2%)'}`
- **Winner Last-15s Actions:** `{'Sell': '2.47/g (68.4%)', 'BloonBoost': '0.26/g (26.3%)', 'TowerBoost': '0.32/g (31.6%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.0` (Spult `0.0`), `Trip=4.11`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$1589`, `eco=348`, `TB_left=1.84` (unspent `100.0%`, active `15.8%`, cd `22.7s`), `spikes=0.05`, **`ZERO_LEAD_POP=19/19 (100.0%)`**, `ZERO_CAMO=21.1%`

## When `exp_r14_cross` Wins (`r15_s1_gen` Dies) (`n=1`)

- **Death Rounds:** avg `R13.00` (med `R13.0`) `{'13': 1}` | avg time `221.8s`
- **Killing Exit Threat:** Sources `{'Sent': 1}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'Sent:Boosted Green': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '13.0/g (100.0%)'}`
- **Winner Last-15s Actions:** `{'Sell': '6.0/g (100.0%)', 'BloonBoost': '1.0/g (100.0%)', 'TowerBoost': '1.0/g (100.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.0` (Spult `0.0`), `Trip=7.0`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$806`, `eco=347`, `TB_left=2.0` (unspent `100.0%`, active `100.0%`, cd `34.2s`), `spikes=2.0`, **`ZERO_LEAD_POP=1/1 (100.0%)`**, `ZERO_CAMO=100.0%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `r15_s1_gen` | R11 | 3869 (`193.5s`) | Sent:Lead[L] | SpacedLeads:5, Sell:1, TowerBoost:1 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $1167 e356 TB=2(cd 21s) sp=0 **ZERO_LEAD_POP** |
| 1 | P0 | `r15_s1_gen` | R12 | 3983 (`199.2s`) | Sent:Lead[L] | GroupedZebras:1, SpacedLeads:5, Sell:6, BloonBoost:1 | J=0 T=6 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $172 e374 TB=2(cd 17s) sp=0 **ZERO_LEAD_POP** |
| 2 | P0 | `r15_s1_gen` | R12 | 3966 (`198.3s`) | Sent:Lead[L] | GroupedZebras:1, SpacedLeads:2, Sell:1 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $2246 e336 TB=2(cd 18s) sp=0 **ZERO_LEAD_POP** |
| 3 | P0 | `r15_s1_gen` | R11 | 3955 (`197.8s`) | Sent:Lead[L] | GroupedZebras:2, SpacedLeads:2 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $3385 e306 TB=2(cd 24s) sp=0 **ZERO_LEAD_POP** |
| 4 | P0 | `r15_s1_gen` | R12 | 3928 (`196.4s`) | Sent:Lead[L] | GroupedZebras:1, SpacedLeads:3, Sell:3 | J=0 T=6 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $132 e375 TB=2(cd 21s) sp=0 **ZERO_LEAD_POP** |
| 5 | P0 | `r15_s1_gen` | R12 | 4127 (`206.4s`) | Sent:Lead[L] | GroupedZebras:5, SpacedLeads:5, Sell:1, BloonBoost:1 | J=0 T=6 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $1034 e374 TB=2(cd 11s) sp=0 **ZERO_LEAD_POP** |
| 6 | P0 | `r15_s1_gen` | R13 | 4644 (`232.2s`) | Sent:White | GroupedRainbows:4, GroupedZebras:1, Sell:8, BloonBoost:1 | J=0 T=0 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $18 e345 TB=2(cd 27s) sp=0 **ZERO_LEAD_POP** |
| 7 | P0 | `r15_s1_gen` | R13 | 4546 (`227.3s`) | Sent:Lead[L] | GroupedRainbows:2, GroupedZebras:1, SpacedLeads:2, Sell:6, TowerBoost:1 | J=0 T=0 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $14 e390 TB=1(ON) sp=0 **ZERO_LEAD_POP** |
| 8 | P0 | `exp_r14_cross` | R13 | 4436 (`221.8s`) | Sent:Green[BB] | GroupedRainbows:13, Sell:6, BloonBoost:1, TowerBoost:1 | J=0 T=7 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $806 e347 TB=2(ON) sp=2 **ZERO_LEAD_POP** |
| 9 | P0 | `r15_s1_gen` | R13 | 4536 (`226.8s`) | Sent:Lead[L,BB] | GroupedRainbows:2, Sell:6, TowerBoost:1 | J=0 T=0 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $28 e376 TB=1(ON) sp=0 **ZERO_LEAD_POP** |
| 10 | P1 | `r15_s1_gen` | R11 | 3833 (`191.7s`) | Sent:Lead[L] | GroupedZebras:1, SpacedLeads:3, Sell:2, BloonBoost:1, TowerBoost:1 | J=0 T=6 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $123 e342 TB=2(cd 24s) sp=0 **ZERO_LEAD_POP** |
| 11 | P1 | `r15_s1_gen` | R11 | 3841 (`192.1s`) | Sent:Lead[L] | SpacedLeads:6, Sell:1, TowerBoost:1 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $2132 e329 TB=2(cd 27s) sp=1 **ZERO_LEAD_POP** |
| 12 | P1 | `r15_s1_gen` | R11 | 3841 (`192.1s`) | Sent:Lead[L] | GroupedZebras:4, SpacedLeads:2 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $4087 e299 TB=2(cd 25s) sp=0 **ZERO_LEAD_POP** |
| 13 | P1 | `r15_s1_gen` | R11 | 3959 (`198.0s`) | Sent:Lead[L] | GroupedZebras:1, SpacedLeads:4, Sell:1 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $1982 e337 TB=2(cd 21s) sp=0 **ZERO_LEAD_POP** |
| 14 | P1 | `r15_s1_gen` | R11 | 3865 (`193.3s`) | Sent:Lead[L] | SpacedLeads:4 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $4359 e296 TB=2(cd 23s) sp=0 **ZERO_LEAD_POP** |
| 15 | P1 | `r15_s1_gen` | R11 | 3943 (`197.2s`) | Sent:Lead[L] | SpacedLeads:3, Sell:1 | J=0 T=6 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $95 e372 TB=2(cd 20s) sp=0 **ZERO_LEAD_POP** |
| 16 | P1 | `r15_s1_gen` | R11 | 3845 (`192.3s`) | AI:Blue | SpacedLeads:3 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $3234 e328 TB=2(cd 23s) sp=0 **ZERO_LEAD_POP** |
| 17 | P1 | `r15_s1_gen` | R11 | 3877 (`193.9s`) | AI:Pink | GroupedZebras:2, SpacedLeads:2 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $2962 e320 TB=2(cd 24s) sp=0 **ZERO_LEAD_POP** |
| 18 | P1 | `r15_s1_gen` | R12 | 4129 (`206.5s`) | Sent:Lead[L] | SpacedLeads:5, BloonBoost:1 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $3022 e359 TB=2(cd 13s) sp=0 **ZERO_LEAD_POP** |
| 19 | P1 | `r15_s1_gen` | R13 | 4577 (`228.9s`) | Sent:Pink | GroupedRainbows:12, Sell:10, TowerBoost:1 | J=0 T=2 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $10 e390 TB=1(ON) sp=0 **ZERO_LEAD_POP** |
