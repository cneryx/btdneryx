# Matchup Forensics: `exp_r16_cross` vs `r16_s6_counter_b`

- **Timestamp (UTC):** `2026-12-27T12:26:49Z` | **Elapsed:** `7.23s` | **Device:** `cuda`
- **Map:** `data/maps/offside.toml` | **Sim Hash:** `1978f5d76379096d...` | **Mirrored:** `True` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r16_gen7\end_league\exp_r16_cross.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=650`)
- **B:** `checkpoints_r16_gen7\end_league\r16_s6_counter_b.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=700`)

## Headline Result

- **Winner:** **exp_r16_cross**
- **`exp_r16_cross` W-D-L:** `19-0-1` (`N=20`) | **`(W+0.5D)/N`:** **`95.0%`** [95% Wilson CI: `76.4%`–`99.1%`]
- **Seat Split:** A=P0 `9-0-1` (`90.0%`) | A=P1 `10-0-0` (`100.0%`)
- **Death Round:** avg `R13.80` (med `R14.0`) | **Histogram:** `{'13': 4, '14': 16}` | **Tick (min/med/max):** `[4526, 4622, 4754]` (avg `231.3s`)

## When `exp_r16_cross` Wins (`r16_s6_counter_b` Dies) (`n=19`)

- **Death Rounds:** avg `R13.79` (med `R14.0`) `{'13': 4, '14': 15}` | avg time `231.5s`
- **Killing Exit Threat:** Sources `{'Sent': 17, 'AI': 2}` | Flags: Camo `0.0%`, Lead `5.3%`, Regrow `10.5%`
- **Top Killing Signatures:** `{'Sent:Green': 3, 'Sent:Yellow': 3, 'Sent:Rainbow': 2, 'Sent:White': 2, 'Sent:Pink': 2, 'Sent:Black': 2, 'Sent:Boosted Pink': 2, 'AI:Regrow Yellow': 1, 'Sent:Boosted Lead': 1, 'AI:Regrow Green': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '4.68/g (78.9%)', 'GroupedZebras': '1.53/g (84.2%)', 'SpacedLeads': '1.32/g (89.5%)', 'RegrowRainbows': '0.11/g (10.5%)'}`
- **Winner Last-15s Actions:** `{'Sell': '3.79/g (100.0%)', 'TowerBoost': '0.21/g (21.1%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.0` (Spult `0.0`), `Trip=2.32`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$169`, `eco=356`, `TB_left=1.89` (unspent `100.0%`, active `0.0%`, cd `23.9s`), `spikes=0.11`, **`ZERO_LEAD_POP=19/19 (100.0%)`**, `ZERO_CAMO=73.7%`

## When `r16_s6_counter_b` Wins (`exp_r16_cross` Dies) (`n=1`)

- **Death Rounds:** avg `R14.00` (med `R14.0`) `{'14': 1}` | avg time `228.2s`
- **Killing Exit Threat:** Sources `{'Sent': 1}` | Flags: Camo `100.0%`, Lead `0.0%`, Regrow `100.0%`
- **Top Killing Signatures:** `{'Sent:Camo Regrow Black': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '1.0/g (100.0%)', 'SpacedLeads': '4.0/g (100.0%)', 'RegrowRainbows': '2.0/g (100.0%)'}`
- **Winner Last-15s Actions:** `{'Sell': '5.0/g (100.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.0` (Spult `0.0`), `Trip=3.0`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$1435`, `eco=343`, `TB_left=2.0` (unspent `100.0%`, active `0.0%`, cd `24.6s`), `spikes=0.0`, **`ZERO_LEAD_POP=1/1 (100.0%)`**, `ZERO_CAMO=100.0%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `r16_s6_counter_b` | R14 | 4563 (`228.2s`) | Sent:Black[C,R] | GroupedRainbows:1, SpacedLeads:4, CamoRegrowRainbows:2, Sell:5 | J=0 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $1435 e343 TB=2(cd 25s) sp=0 **ZERO_LEAD_POP** |
| 1 | P0 | `exp_r16_cross` | R14 | 4653 (`232.7s`) | Sent:Rainbow | GroupedRainbows:5, GroupedZebras:1, SpacedLeads:1, Sell:4 | J=0 T=2 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $40 e331 TB=1(cd 24s) sp=0 **ZERO_LEAD_POP** |
| 2 | P0 | `exp_r16_cross` | R13 | 4604 (`230.2s`) | AI:Yellow[R] | GroupedZebras:4, RegrowRainbows:1, Sell:3, TowerBoost:1 | J=0 T=0 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $4 e345 TB=2(cd 26s) sp=0 **ZERO_LEAD_POP** |
| 3 | P0 | `exp_r16_cross` | R14 | 4608 (`230.4s`) | Sent:White | GroupedRainbows:6, SpacedLeads:2, Sell:4 | J=0 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $149 e336 TB=2(cd 24s) sp=0 **ZERO_LEAD_POP** |
| 4 | P0 | `exp_r16_cross` | R14 | 4682 (`234.1s`) | Sent:Green | GroupedRainbows:5, GroupedZebras:1, SpacedLeads:1, Sell:4 | J=0 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $180 e368 TB=2(cd 23s) sp=0 **ZERO_LEAD_POP** |
| 5 | P0 | `exp_r16_cross` | R14 | 4636 (`231.8s`) | Sent:Yellow | GroupedRainbows:2, GroupedZebras:2, SpacedLeads:3, Sell:3 | J=0 T=0 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $86 e357 TB=2(cd 23s) sp=0 **ZERO_LEAD_POP** |
| 6 | P0 | `exp_r16_cross` | R14 | 4579 (`229.0s`) | Sent:Pink | GroupedRainbows:7, SpacedLeads:1, Sell:6 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $17 e362 TB=2(cd 24s) sp=0 **ZERO_LEAD_POP** |
| 7 | P0 | `exp_r16_cross` | R14 | 4612 (`230.6s`) | Sent:Black | GroupedRainbows:9, GroupedZebras:2, SpacedLeads:1, Sell:5 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $114 e343 TB=2(cd 24s) sp=0 **ZERO_LEAD_POP** |
| 8 | P0 | `exp_r16_cross` | R14 | 4596 (`229.8s`) | Sent:Black | GroupedRainbows:8, SpacedLeads:1, Sell:5 | J=0 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $40 e356 TB=2(cd 24s) sp=0 **ZERO_LEAD_POP** |
| 9 | P0 | `exp_r16_cross` | R14 | 4610 (`230.5s`) | Sent:White | GroupedRainbows:6, GroupedZebras:1, SpacedLeads:1, Sell:4 | J=0 T=2 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $817 e373 TB=2(cd 24s) sp=0 **ZERO_LEAD_POP** |
| 10 | P1 | `exp_r16_cross` | R14 | 4538 (`226.9s`) | Sent:Yellow | GroupedRainbows:10, GroupedZebras:1, SpacedLeads:1, Sell:5 | J=0 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $548 e300 TB=1(cd 24s) sp=1 **ZERO_LEAD_POP** |
| 11 | P1 | `exp_r16_cross` | R14 | 4665 (`233.3s`) | Sent:Lead[L,BB] | GroupedRainbows:6, GroupedZebras:1, SpacedLeads:2, Sell:4 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $49 e328 TB=2(cd 24s) sp=0 **ZERO_LEAD_POP** |
| 12 | P1 | `exp_r16_cross` | R13 | 4526 (`226.3s`) | Sent:Pink[BB] | GroupedRainbows:4, GroupedZebras:1, SpacedLeads:2, Sell:4, TowerBoost:1 | J=0 T=2 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $125 e349 TB=2(cd 27s) sp=1 **ZERO_LEAD_POP** |
| 13 | P1 | `exp_r16_cross` | R14 | 4667 (`233.4s`) | Sent:Green | GroupedRainbows:6, GroupedZebras:1, SpacedLeads:1, Sell:5 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $48 e361 TB=2(cd 24s) sp=0 **ZERO_LEAD_POP** |
| 14 | P1 | `exp_r16_cross` | R13 | 4631 (`231.6s`) | AI:Green[R] | GroupedZebras:1, SpacedLeads:1, Sell:1, TowerBoost:1 | J=0 T=0 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $24 e359 TB=2(cd 27s) sp=0 **ZERO_LEAD_POP** |
| 15 | P1 | `exp_r16_cross` | R14 | 4754 (`237.7s`) | Sent:Green | GroupedRainbows:6, GroupedZebras:4, Sell:6 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $44 e379 TB=2(cd 17s) sp=0 **ZERO_LEAD_POP** |
| 16 | P1 | `exp_r16_cross` | R13 | 4661 (`233.1s`) | Sent:Pink[BB] | GroupedZebras:2, SpacedLeads:1, RegrowRainbows:1, Sell:1, TowerBoost:1 | J=0 T=0 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $32 e380 TB=2(cd 27s) sp=0 **ZERO_LEAD_POP** |
| 17 | P1 | `exp_r16_cross` | R14 | 4591 (`229.6s`) | Sent:Pink | GroupedRainbows:1, GroupedZebras:3, SpacedLeads:3, Sell:1 | J=0 T=0 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $2 e361 TB=2(cd 24s) sp=0 **ZERO_LEAD_POP** |
| 18 | P1 | `exp_r16_cross` | R14 | 4704 (`235.2s`) | Sent:Yellow | GroupedZebras:3, SpacedLeads:2, Sell:2 | J=0 T=0 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $33 e371 TB=2(cd 21s) sp=0 **ZERO_LEAD_POP** |
| 19 | P1 | `exp_r16_cross` | R14 | 4634 (`231.7s`) | Sent:Rainbow | GroupedRainbows:8, GroupedZebras:1, SpacedLeads:1, Sell:5 | J=0 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $853 e396 TB=2(cd 23s) sp=0 **ZERO_LEAD_POP** |
