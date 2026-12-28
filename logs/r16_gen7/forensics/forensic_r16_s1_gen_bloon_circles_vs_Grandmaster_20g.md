# Matchup Forensics: `r16_s1_gen` vs `Grandmaster`

- **Timestamp (UTC):** `2026-12-27T12:26:21Z` | **Elapsed:** `7.52s` | **Device:** `cuda`
- **Map:** `data/maps/bloon_circles.toml` | **Sim Hash:** `94f09faeff29dd7b...` | **Mirrored:** `False` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r16_gen7\end_league\r16_s1_gen.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=1200`)
- **B:** Rust Bot `Grandmaster` (`mode=21`)

## Headline Result

- **Winner:** **Grandmaster**
- **`r16_s1_gen` W-D-L:** `9-0-11` (`N=20`) | **`(W+0.5D)/N`:** **`45.0%`** [95% Wilson CI: `25.8%`–`65.8%`]
- **Death Round:** avg `R23.10` (med `R22.0`) | **Histogram:** `{'13': 2, '14': 2, '21': 5, '22': 2, '23': 1, '26': 1, '28': 4, '31': 1, '32': 1, '35': 1}` | **Tick (min/med/max):** `[5026, 8913, 14946]` (avg `473.7s`)

## When `r16_s1_gen` Wins (`Grandmaster` Dies) (`n=9`)

- **Death Rounds:** avg `R28.78` (med `R28.0`) `{'23': 1, '26': 1, '28': 4, '31': 1, '32': 1, '35': 1}` | avg time `601.7s`
- **Killing Exit Threat:** Sources `{'AI': 8, 'Sent': 1}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `22.2%`
- **Top Killing Signatures:** `{'AI:Pink': 3, 'Sent:Yellow': 1, 'AI:Yellow': 1, 'AI:Green': 1, 'AI:Regrow Pink': 1, 'AI:White': 1, 'AI:Regrow Zebra': 1}`
- **Winner Last-15s Sends:** `{'SpacedLeads': '6.44/g (100.0%)', 'Bfb': '0.22/g (11.1%)'}`
- **Winner Last-15s Actions:** `{'Sell': '0.44/g (33.3%)', 'TowerBoost': '0.11/g (11.1%)'}`
- **Loser Defense at Death (avg):** `Jugg=3.0` (Spult `0.0`), `Trip=4.78`, `SMFC=0.11`, `Ace=1.0` (`ODS=0.78`, `GZ=0.11`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$3199`, `eco=41`, `TB_left=0.0` (unspent `0.0%`, active `0.0%`, cd `0.0s`), `spikes=0.0`, **`ZERO_LEAD_POP=0/9 (0.0%)`**, `ZERO_CAMO=0.0%`

## When `Grandmaster` Wins (`r16_s1_gen` Dies) (`n=11`)

- **Death Rounds:** avg `R18.45` (med `R21.0`) `{'13': 2, '14': 2, '21': 5, '22': 2}` | avg time `369.1s`
- **Killing Exit Threat:** Sources `{'Sent': 11}` | Flags: Camo `0.0%`, Lead `9.1%`, Regrow `18.2%`
- **Top Killing Signatures:** `{'Sent:Boosted Yellow': 3, 'Sent:Boosted Pink': 3, 'Sent:Regrow Boosted Zebra': 1, 'Sent:Regrow Boosted Pink': 1, 'Sent:Lead': 1, 'Sent:Black': 1, 'Sent:Boosted Blue': 1}`
- **Winner Last-15s Sends:** `{}`
- **Winner Last-15s Actions:** `{'Sell': '3.18/g (63.6%)', 'TowerBoost': '0.18/g (18.2%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.64` (Spult `0.0`), `Trip=9.36`, `SMFC=0.0`, `Ace=0.09` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$765`, `eco=504`, `TB_left=1.64` (unspent `90.9%`, active `27.3%`, cd `17.6s`), `spikes=0.45`, **`ZERO_LEAD_POP=4/11 (36.4%)`**, `ZERO_CAMO=18.2%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `Grandmaster` | R13 | 5026 (`251.3s`) | Sent:Zebra[R,BB] | TowerBoost:1 | J=0 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $46 e432 TB=2(cd 26s) sp=0 **ZERO_LEAD_POP** |
| 1 | P0 | `Grandmaster` | R13 | 5080 (`254.0s`) | Sent:Pink[R,BB] | TowerBoost:1 | J=0 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $19 e416 TB=2(cd 25s) sp=0 **ZERO_LEAD_POP** |
| 2 | P0 | `Grandmaster` | R14 | 5515 (`275.8s`) | Sent:Lead[L] | - | J=0 T=0 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $12 e466 TB=2(cd 1s) sp=0 **ZERO_LEAD_POP** |
| 3 | P0 | `Grandmaster` | R14 | 5580 (`279.0s`) | Sent:Black | - | J=0 T=0 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $14 e462 TB=2(cd 1s) sp=0 **ZERO_LEAD_POP** |
| 4 | P0 | `Grandmaster` | R21 | 8307 (`415.3s`) | Sent:Yellow[BB] | Sell:4 | J=1 T=12 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $1342 e491 TB=2(cd 11s) sp=0 |
| 5 | P0 | `Grandmaster` | R21 | 8441 (`422.0s`) | Sent:Yellow[BB] | Sell:7 | J=1 T=11 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $5011 e437 TB=1(ON) sp=2 |
| 6 | P0 | `Grandmaster` | R21 | 8288 (`414.4s`) | Sent:Yellow[BB] | Sell:7 | J=1 T=14 SMFC=0 Ace=1(O0/G0) F=0(0/0/0/0) $429 e536 TB=2(cd 17s) sp=1 |
| 7 | P0 | `r16_s1_gen` | R23 | 9455 (`472.7s`) | Sent:Yellow | SpacedLeads:6 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $108 e144 TB=0 sp=0 |
| 8 | P0 | `Grandmaster` | R21 | 8461 (`423.0s`) | Sent:Pink[BB] | Sell:6 | J=1 T=15 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $1307 e554 TB=2(cd 3s) sp=0 |
| 9 | P0 | `Grandmaster` | R22 | 8859 (`442.9s`) | Sent:Blue[BB] | Sell:4 | J=1 T=15 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $61 e569 TB=1(ON) sp=2 |
| 10 | P0 | `Grandmaster` | R21 | 8670 (`433.5s`) | Sent:Pink[BB] | Sell:2 | J=1 T=15 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $110 e642 TB=2(cd 1s) sp=0 |
| 11 | P0 | `r16_s1_gen` | R26 | 10669 (`533.4s`) | AI:Pink | SpacedLeads:7 | J=3 T=4 SMFC=1 Ace=1(O0/G0) F=0(0/0/0/0) $1443 e170 TB=0(cd 0s) sp=0 |
| 12 | P0 | `Grandmaster` | R22 | 8967 (`448.3s`) | Sent:Pink[BB] | Sell:5 | J=1 T=15 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $63 e541 TB=0(ON) sp=0 |
| 13 | P0 | `r16_s1_gen` | R28 | 11628 (`581.3s`) | AI:Yellow | SpacedLeads:7 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $3591 e53 TB=0 sp=0 |
| 14 | P0 | `r16_s1_gen` | R28 | 11781 (`589.0s`) | AI:Pink | SpacedLeads:5, Sell:1 | J=3 T=6 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $5283 e0 TB=0 sp=0 |
| 15 | P0 | `r16_s1_gen` | R28 | 11673 (`583.6s`) | AI:Pink | SpacedLeads:7 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $3004 e0 TB=0 sp=0 |
| 16 | P0 | `r16_s1_gen` | R28 | 11729 (`586.4s`) | AI:Green | SpacedLeads:6 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $2771 e0 TB=0 sp=0 |
| 17 | P0 | `r16_s1_gen` | R31 | 12852 (`642.5s`) | AI:Pink[R] | SpacedLeads:8, Sell:1 | J=3 T=4 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $7358 e0 TB=0 sp=0 |
| 18 | P0 | `r16_s1_gen` | R32 | 13586 (`679.2s`) | AI:White | SpacedLeads:7, Sell:2 | J=3 T=4 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $3607 e0 TB=0 sp=0 |
| 19 | P0 | `r16_s1_gen` | R35 | 14946 (`747.2s`) | AI:Zebra[R] | SpacedLeads:5, FastCooldownBfb:2, TowerBoost:1 | J=3 T=5 SMFC=0 Ace=1(O0/G1) F=0(0/0/0/0) $1630 e0 TB=0 sp=0 |
