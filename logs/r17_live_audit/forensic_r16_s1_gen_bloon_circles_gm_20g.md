# Matchup Forensics: `r16_s1_gen` vs `Grandmaster`

- **Timestamp (UTC):** `2026-12-27T13:14:05Z` | **Elapsed:** `3.62s` | **Device:** `cpu`
- **Map:** `data/maps/bloon_circles.toml` | **Sim Hash:** `94f09faeff29dd7b...` | **Mirrored:** `False` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r16_gen7\end_league\r16_s1_gen.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=1200`)
- **B:** Rust Bot `Grandmaster` (`mode=21`)

## Headline Result

- **Winner:** **r16_s1_gen**
- **`r16_s1_gen` W-D-L:** `15-0-5` (`N=20`) | **`(W+0.5D)/N`:** **`75.0%`** [95% Wilson CI: `53.1%`–`88.8%`]
- **Death Round:** avg `R26.75` (med `R28.5`) | **Histogram:** `{'13': 2, '22': 3, '28': 5, '29': 4, '30': 2, '31': 1, '32': 3}` | **Tick (min/med/max):** `[4729, 11786, 13858]` (avg `551.7s`)

## When `r16_s1_gen` Wins (`Grandmaster` Dies) (`n=15`)

- **Death Rounds:** avg `R29.53` (med `R29.0`) `{'28': 5, '29': 4, '30': 2, '31': 1, '32': 3}` | avg time `615.3s`
- **Killing Exit Threat:** Sources `{'AI': 14, 'Sent': 1}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `6.7%`
- **Top Killing Signatures:** `{'AI:Yellow': 5, 'AI:Green': 3, 'AI:Ceramic': 3, 'AI:Pink': 2, 'Sent:Rainbow': 1, 'AI:Regrow Pink': 1}`
- **Winner Last-15s Sends:** `{'GroupedZebras': '0.2/g (20.0%)', 'SpacedLeads': '6.07/g (100.0%)', 'Bfb': '0.07/g (6.7%)'}`
- **Winner Last-15s Actions:** `{'Sell': '0.33/g (20.0%)', 'TowerBoost': '0.13/g (13.3%)'}`
- **Loser Defense at Death (avg):** `Jugg=2.87` (Spult `0.33`), `Trip=4.33`, `SMFC=0.27`, `Ace=1.0` (`ODS=0.93`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$3971`, `eco=56`, `TB_left=0.0` (unspent `0.0%`, active `0.0%`, cd `0.1s`), `spikes=0.0`, **`ZERO_LEAD_POP=0/15 (0.0%)`**, `ZERO_CAMO=0.0%`

## When `Grandmaster` Wins (`r16_s1_gen` Dies) (`n=5`)

- **Death Rounds:** avg `R18.40` (med `R22.0`) `{'13': 2, '22': 3}` | avg time `361.0s`
- **Killing Exit Threat:** Sources `{'Sent': 5}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `20.0%`
- **Top Killing Signatures:** `{'Sent:Boosted Yellow': 1, 'Sent:Regrow Boosted Yellow': 1, 'Sent:Boosted Pink': 1, 'Sent:Boosted Red': 1, 'Sent:Boosted Green': 1}`
- **Winner Last-15s Sends:** `{}`
- **Winner Last-15s Actions:** `{'Sell': '3.2/g (60.0%)', 'BloonBoost': '0.4/g (40.0%)', 'TowerBoost': '0.2/g (20.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.6` (Spult `0.0`), `Trip=10.0`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$160`, `eco=482`, `TB_left=1.4` (unspent `100.0%`, active `80.0%`, cd `32.5s`), `spikes=0.0`, **`ZERO_LEAD_POP=2/5 (40.0%)`**, `ZERO_CAMO=0.0%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `Grandmaster` | R13 | 5079 (`254.0s`) | Sent:Yellow[BB] | BloonBoost:1, TowerBoost:1 | J=0 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $29 e441 TB=2(cd 26s) sp=0 **ZERO_LEAD_POP** |
| 1 | P0 | `Grandmaster` | R13 | 4729 (`236.5s`) | Sent:Yellow[R,BB] | BloonBoost:1 | J=0 T=1 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $44 e417 TB=2(ON) sp=0 **ZERO_LEAD_POP** |
| 2 | P0 | `Grandmaster` | R22 | 8762 (`438.1s`) | Sent:Pink[BB] | Sell:4 | J=1 T=16 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $482 e529 TB=1(ON) sp=0 |
| 3 | P0 | `Grandmaster` | R22 | 8803 (`440.1s`) | Sent:Red[BB] | Sell:6 | J=1 T=15 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $240 e485 TB=1(ON) sp=0 |
| 4 | P0 | `Grandmaster` | R22 | 8732 (`436.6s`) | Sent:Green[BB] | Sell:6 | J=1 T=15 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $4 e537 TB=1(ON) sp=0 |
| 5 | P0 | `r16_s1_gen` | R29 | 11789 (`589.4s`) | AI:Yellow | SpacedLeads:8 | J=3 T=2 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $131 e138 TB=0 sp=0 |
| 6 | P0 | `r16_s1_gen` | R28 | 11598 (`579.8s`) | Sent:Rainbow | GroupedZebras:1, SpacedLeads:1, TowerBoost:1 | J=3 T=6 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $7109 e138 TB=0(cd 1s) sp=0 |
| 7 | P0 | `r16_s1_gen` | R29 | 11869 (`593.4s`) | AI:Yellow | SpacedLeads:4, Sell:1, TowerBoost:1 | J=3 T=3 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $7682 e85 TB=0 sp=0 |
| 8 | P0 | `r16_s1_gen` | R28 | 11827 (`591.3s`) | AI:Yellow | SpacedLeads:6 | J=3 T=6 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $3689 e85 TB=0 sp=0 |
| 9 | P0 | `r16_s1_gen` | R28 | 11638 (`581.8s`) | AI:Green | SpacedLeads:8 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $4676 e54 TB=0 sp=0 |
| 10 | P0 | `r16_s1_gen` | R29 | 11782 (`589.0s`) | AI:Ceramic | SpacedLeads:5 | J=3 T=6 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $5834 e54 TB=0 sp=0 |
| 11 | P0 | `r16_s1_gen` | R29 | 11873 (`593.6s`) | AI:Ceramic | SpacedLeads:7 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $6694 e200 TB=0 sp=0 |
| 12 | P0 | `r16_s1_gen` | R28 | 11574 (`578.6s`) | AI:Pink | SpacedLeads:8 | J=2 T=6 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $3650 e57 TB=0 sp=0 |
| 13 | P0 | `r16_s1_gen` | R28 | 11727 (`586.3s`) | AI:Green | SpacedLeads:7 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $4163 e0 TB=0 sp=0 |
| 14 | P0 | `r16_s1_gen` | R30 | 12757 (`637.8s`) | AI:Green | SpacedLeads:8 | J=3 T=4 SMFC=1 Ace=1(O0/G0) F=0(0/0/0/0) $2306 e29 TB=0 sp=0 |
| 15 | P0 | `r16_s1_gen` | R30 | 12383 (`619.1s`) | AI:Yellow | SpacedLeads:6, FastCooldownBfb:1 | J=2 T=3 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $3142 e0 TB=0 sp=0 |
| 16 | P0 | `r16_s1_gen` | R32 | 13303 (`665.1s`) | AI:Pink | SpacedLeads:4, Sell:2 | J=3 T=4 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $4906 e0 TB=0 sp=0 |
| 17 | P0 | `r16_s1_gen` | R32 | 13513 (`675.6s`) | AI:Ceramic | GroupedZebras:1, SpacedLeads:6, Sell:2 | J=3 T=3 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $3735 e0 TB=0 sp=0 |
| 18 | P0 | `r16_s1_gen` | R31 | 13122 (`656.0s`) | AI:Pink[R] | SpacedLeads:7 | J=3 T=3 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $270 e0 TB=0 sp=0 |
| 19 | P0 | `r16_s1_gen` | R32 | 13858 (`692.8s`) | AI:Yellow | GroupedZebras:1, SpacedLeads:6 | J=3 T=4 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $1580 e0 TB=0 sp=0 |
