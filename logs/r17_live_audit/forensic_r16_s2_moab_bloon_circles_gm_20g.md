# Matchup Forensics: `r16_s2_moab` vs `Grandmaster`

- **Timestamp (UTC):** `2026-12-27T13:13:44Z` | **Elapsed:** `4.10s` | **Device:** `cpu`
- **Map:** `data/maps/bloon_circles.toml` | **Sim Hash:** `94f09faeff29dd7b...` | **Mirrored:** `False` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r16_gen7\end_league\r16_s2_moab.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=1000`)
- **B:** Rust Bot `Grandmaster` (`mode=21`)

## Headline Result

- **Winner:** **r16_s2_moab**
- **`r16_s2_moab` W-D-L:** `12-0-8` (`N=20`) | **`(W+0.5D)/N`:** **`60.0%`** [95% Wilson CI: `38.7%`–`78.1%`]
- **Death Round:** avg `R24.50` (med `R28.0`) | **Histogram:** `{'13': 4, '14': 1, '21': 1, '22': 2, '28': 4, '29': 1, '30': 3, '32': 4}` | **Tick (min/med/max):** `[4740, 11674, 13524]` (avg `497.3s`)

## When `r16_s2_moab` Wins (`Grandmaster` Dies) (`n=12`)

- **Death Rounds:** avg `R29.92` (med `R30.0`) `{'28': 4, '29': 1, '30': 3, '32': 4}` | avg time `622.0s`
- **Killing Exit Threat:** Sources `{'AI': 12}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'AI:Green': 3, 'AI:Yellow': 2, 'AI:Blue': 2, 'AI:White': 1, 'AI:Zebra': 1, 'AI:Pink': 1, 'AI:Black': 1, 'AI:Red': 1}`
- **Winner Last-15s Sends:** `{'GroupedZebras': '1.08/g (66.7%)', 'SpacedLeads': '6.08/g (100.0%)', 'Bfb': '0.08/g (8.3%)'}`
- **Winner Last-15s Actions:** `{'Sell': '0.92/g (50.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=3.0` (Spult `0.83`), `Trip=4.58`, `SMFC=0.33`, `Ace=1.0` (`ODS=0.92`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$3519`, `eco=34`, `TB_left=0.0` (unspent `0.0%`, active `0.0%`, cd `0.4s`), `spikes=0.08`, **`ZERO_LEAD_POP=0/12 (0.0%)`**, `ZERO_CAMO=0.0%`

## When `Grandmaster` Wins (`r16_s2_moab` Dies) (`n=8`)

- **Death Rounds:** avg `R16.38` (med `R13.5`) `{'13': 4, '14': 1, '21': 1, '22': 2}` | avg time `310.3s`
- **Killing Exit Threat:** Sources `{'Sent': 8}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `62.5%`
- **Top Killing Signatures:** `{'Sent:Regrow Boosted Zebra': 2, 'Sent:Boosted Pink': 2, 'Sent:Regrow Boosted Pink': 1, 'Sent:Regrow Boosted Yellow': 1, 'Sent:Regrow Black': 1, 'Sent:Boosted Zebra': 1}`
- **Winner Last-15s Sends:** `{}`
- **Winner Last-15s Actions:** `{'Sell': '3.5/g (62.5%)', 'BloonBoost': '0.5/g (50.0%)', 'TowerBoost': '0.25/g (25.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.62` (Spult `0.0`), `Trip=6.12`, `SMFC=0.0`, `Ace=0.12` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$71`, `eco=448`, `TB_left=1.75` (unspent `100.0%`, active `37.5%`, cd `21.1s`), `spikes=0.12`, **`ZERO_LEAD_POP=3/8 (37.5%)`**, `ZERO_CAMO=12.5%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `Grandmaster` | R13 | 4918 (`245.9s`) | Sent:Pink[R,BB] | BloonBoost:1 | J=1 T=1 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $24 e407 TB=2(cd 28s) sp=0 |
| 1 | P0 | `Grandmaster` | R13 | 4762 (`238.1s`) | Sent:Zebra[R,BB] | Sell:1, BloonBoost:1 | J=0 T=1 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $31 e403 TB=2(ON) sp=0 **ZERO_LEAD_POP** |
| 2 | P0 | `Grandmaster` | R13 | 4740 (`237.0s`) | Sent:Yellow[R,BB] | Sell:2, BloonBoost:1 | J=0 T=2 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $194 e398 TB=2(ON) sp=0 **ZERO_LEAD_POP** |
| 3 | P0 | `Grandmaster` | R14 | 4917 (`245.9s`) | Sent:Black[R] | TowerBoost:1 | J=1 T=1 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $49 e402 TB=2(cd 21s) sp=0 |
| 4 | P0 | `Grandmaster` | R13 | 4885 (`244.3s`) | Sent:Zebra[R,BB] | BloonBoost:1, TowerBoost:1 | J=0 T=1 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $49 e407 TB=2(ON) sp=0 **ZERO_LEAD_POP** |
| 5 | P0 | `Grandmaster` | R22 | 8650 (`432.5s`) | Sent:Pink[BB] | Sell:6 | J=1 T=13 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $140 e468 TB=1(cd 16s) sp=0 |
| 6 | P0 | `Grandmaster` | R21 | 8234 (`411.7s`) | Sent:Pink[BB] | Sell:10 | J=1 T=15 SMFC=0 Ace=1(O0/G0) F=0(0/0/0/0) $32 e573 TB=2(cd 3s) sp=1 |
| 7 | P0 | `Grandmaster` | R22 | 8543 (`427.1s`) | Sent:Zebra[BB] | Sell:9 | J=1 T=15 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $48 e524 TB=1(cd 13s) sp=0 |
| 8 | P0 | `r16_s2_moab` | R28 | 11762 (`588.0s`) | AI:White | SpacedLeads:7, Sell:2 | J=3 T=6 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $6219 e85 TB=0 sp=0 |
| 9 | P0 | `r16_s2_moab` | R28 | 11675 (`583.7s`) | AI:Zebra | SpacedLeads:6, Bfb:1 | J=3 T=6 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $6146 e197 TB=0 sp=0 |
| 10 | P0 | `r16_s2_moab` | R29 | 11715 (`585.7s`) | AI:Yellow | GroupedZebras:1, SpacedLeads:7 | J=3 T=4 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $7836 e94 TB=0 sp=0 |
| 11 | P0 | `r16_s2_moab` | R28 | 11513 (`575.6s`) | AI:Pink | GroupedZebras:1, SpacedLeads:7, Sell:2 | J=3 T=6 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $3363 e0 TB=0 sp=0 |
| 12 | P0 | `r16_s2_moab` | R30 | 12169 (`608.4s`) | AI:Black | GroupedZebras:2, SpacedLeads:4 | J=3 T=2 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $2096 e0 TB=0(cd 2s) sp=1 |
| 13 | P0 | `r16_s2_moab` | R28 | 11674 (`583.6s`) | AI:Green | GroupedZebras:1, SpacedLeads:7 | J=3 T=6 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $1970 e0 TB=0(cd 1s) sp=0 |
| 14 | P0 | `r16_s2_moab` | R32 | 13201 (`660.0s`) | AI:Green | SpacedLeads:7, Sell:3 | J=3 T=4 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $1842 e0 TB=0 sp=0 |
| 15 | P0 | `r16_s2_moab` | R30 | 12600 (`629.9s`) | AI:Yellow | GroupedZebras:2, SpacedLeads:3 | J=3 T=6 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $5603 e0 TB=0 sp=0 |
| 16 | P0 | `r16_s2_moab` | R30 | 12557 (`627.8s`) | AI:Red | SpacedLeads:8, Sell:2 | J=3 T=3 SMFC=1 Ace=1(O0/G0) F=0(0/0/0/0) $2170 e26 TB=0 sp=0 |
| 17 | P0 | `r16_s2_moab` | R32 | 13409 (`670.4s`) | AI:Green | GroupedZebras:2, SpacedLeads:5, Sell:1 | J=3 T=4 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $1884 e0 TB=0 sp=0 |
| 18 | P0 | `r16_s2_moab` | R32 | 13524 (`676.1s`) | AI:Blue | GroupedZebras:2, SpacedLeads:6, Sell:1 | J=3 T=4 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $902 e0 TB=0 sp=0 |
| 19 | P0 | `r16_s2_moab` | R32 | 13494 (`674.6s`) | AI:Blue | GroupedZebras:2, SpacedLeads:6 | J=3 T=4 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $2201 e0 TB=0(cd 1s) sp=0 |
