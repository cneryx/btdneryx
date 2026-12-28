# Matchup Forensics: `r16_s2_moab` vs `ProFarm`

- **Timestamp (UTC):** `2026-12-27T13:14:19Z` | **Elapsed:** `4.33s` | **Device:** `cpu`
- **Map:** `data/maps/bloon_circles.toml` | **Sim Hash:** `94f09faeff29dd7b...` | **Mirrored:** `False` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r16_gen7\end_league\r16_s2_moab.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=1000`)
- **B:** Rust Bot `ProFarm` (`mode=5`)

## Headline Result

- **Winner:** **r16_s2_moab**
- **`r16_s2_moab` W-D-L:** `16-0-4` (`N=20`) | **`(W+0.5D)/N`:** **`80.0%`** [95% Wilson CI: `58.4%`–`91.9%`]
- **Death Round:** avg `R27.15` (med `R30.5`) | **Histogram:** `{'13': 2, '14': 2, '28': 5, '30': 1, '31': 1, '32': 9}` | **Tick (min/med/max):** `[4797, 12404, 13988]` (avg `559.1s`)

## When `r16_s2_moab` Wins (`ProFarm` Dies) (`n=16`)

- **Death Rounds:** avg `R30.56` (med `R32.0`) `{'28': 5, '30': 1, '31': 1, '32': 9}` | avg time `637.3s`
- **Killing Exit Threat:** Sources `{'AI': 16}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'AI:Yellow': 7, 'AI:Pink': 4, 'AI:Blue': 2, 'AI:Ceramic': 1, 'AI:Zebra': 1, 'AI:Green': 1}`
- **Winner Last-15s Sends:** `{'GroupedZebras': '0.62/g (56.2%)', 'SpacedLeads': '6.44/g (100.0%)', 'Bfb': '0.06/g (6.2%)'}`
- **Winner Last-15s Actions:** `{'Sell': '1.0/g (75.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=3.0` (Spult `0.69`), `Trip=4.31`, `SMFC=0.62`, `Ace=1.0` (`ODS=0.88`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$2793`, `eco=0`, `TB_left=0.0` (unspent `0.0%`, active `0.0%`, cd `1.1s`), `spikes=0.19`, **`ZERO_LEAD_POP=0/16 (0.0%)`**, `ZERO_CAMO=0.0%`

## When `ProFarm` Wins (`r16_s2_moab` Dies) (`n=4`)

- **Death Rounds:** avg `R13.50` (med `R13.5`) `{'13': 2, '14': 2}` | avg time `246.2s`
- **Killing Exit Threat:** Sources `{'Sent': 4}` | Flags: Camo `0.0%`, Lead `25.0%`, Regrow `75.0%`
- **Top Killing Signatures:** `{'Sent:Regrow Boosted Blue': 2, 'Sent:Regrow Boosted Green': 1, 'Sent:Boosted Lead': 1}`
- **Winner Last-15s Sends:** `{}`
- **Winner Last-15s Actions:** `{'Sell': '1.25/g (75.0%)', 'BloonBoost': '0.75/g (75.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.25` (Spult `0.0`), `Trip=1.5`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$25`, `eco=453`, `TB_left=2.0` (unspent `100.0%`, active `50.0%`, cd `22.3s`), `spikes=0.0`, **`ZERO_LEAD_POP=3/4 (75.0%)`**, `ZERO_CAMO=25.0%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `ProFarm` | R14 | 4908 (`245.4s`) | Sent:Blue[R,BB] | Sell:1, BloonBoost:1 | J=1 T=1 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $22 e448 TB=2(cd 22s) sp=0 |
| 1 | P0 | `ProFarm` | R13 | 4797 (`239.9s`) | Sent:Blue[R,BB] | Sell:2, BloonBoost:1 | J=0 T=2 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $34 e445 TB=2(ON) sp=0 **ZERO_LEAD_POP** |
| 2 | P0 | `ProFarm` | R13 | 4849 (`242.5s`) | Sent:Green[R,BB] | Sell:2, BloonBoost:1 | J=0 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $40 e448 TB=2(ON) sp=0 **ZERO_LEAD_POP** |
| 3 | P0 | `ProFarm` | R14 | 5139 (`257.0s`) | Sent:Lead[L,BB] | - | J=0 T=0 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $4 e470 TB=2(cd 8s) sp=0 **ZERO_LEAD_POP** |
| 4 | P0 | `r16_s2_moab` | R28 | 11472 (`573.5s`) | AI:Yellow | GroupedZebras:2, SpacedLeads:4, Sell:1 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $4900 e0 TB=0(cd 3s) sp=1 |
| 5 | P0 | `r16_s2_moab` | R28 | 11722 (`586.0s`) | AI:Blue | GroupedZebras:1, SpacedLeads:6 | J=3 T=5 SMFC=0 Ace=1(O0/G0) F=0(0/0/0/0) $4400 e0 TB=0 sp=0 |
| 6 | P0 | `r16_s2_moab` | R28 | 11543 (`577.1s`) | AI:Ceramic | SpacedLeads:7, Bfb:1, Sell:1 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $5359 e0 TB=0(cd 0s) sp=0 |
| 7 | P0 | `r16_s2_moab` | R28 | 11471 (`573.5s`) | AI:Pink | SpacedLeads:6 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $5527 e0 TB=0(cd 1s) sp=0 |
| 8 | P0 | `r16_s2_moab` | R28 | 11584 (`579.1s`) | AI:Zebra | SpacedLeads:7 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $1904 e0 TB=0 sp=0 |
| 9 | P0 | `r16_s2_moab` | R30 | 12229 (`611.4s`) | AI:Yellow | GroupedZebras:1, SpacedLeads:6, Sell:1 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $6129 e0 TB=0 sp=0 |
| 10 | P0 | `r16_s2_moab` | R31 | 12580 (`628.9s`) | AI:Yellow | SpacedLeads:7, Sell:1 | J=3 T=4 SMFC=1 Ace=1(O0/G0) F=0(0/0/0/0) $945 e0 TB=0 sp=0 |
| 11 | P0 | `r16_s2_moab` | R32 | 13724 (`686.1s`) | AI:Yellow | GroupedZebras:1, SpacedLeads:6, Sell:2 | J=3 T=4 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $1433 e0 TB=0 sp=0 |
| 12 | P0 | `r16_s2_moab` | R32 | 13341 (`667.0s`) | AI:Pink | GroupedZebras:1, SpacedLeads:6 | J=3 T=4 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $1813 e0 TB=0 sp=0 |
| 13 | P0 | `r16_s2_moab` | R32 | 13298 (`664.8s`) | AI:Pink | GroupedZebras:1, SpacedLeads:6, Sell:1 | J=3 T=4 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $1134 e0 TB=0(cd 3s) sp=0 |
| 14 | P0 | `r16_s2_moab` | R32 | 13454 (`672.6s`) | AI:Yellow | GroupedZebras:1, SpacedLeads:8, Sell:1 | J=3 T=3 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $1309 e0 TB=0(cd 3s) sp=1 |
| 15 | P0 | `r16_s2_moab` | R32 | 13454 (`672.6s`) | AI:Pink | SpacedLeads:9, Sell:3 | J=3 T=4 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $2080 e0 TB=0 sp=0 |
| 16 | P0 | `r16_s2_moab` | R32 | 13645 (`682.2s`) | AI:Yellow | GroupedZebras:1, SpacedLeads:6, Sell:1 | J=3 T=4 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $2081 e0 TB=0 sp=0 |
| 17 | P0 | `r16_s2_moab` | R32 | 13291 (`664.5s`) | AI:Yellow | GroupedZebras:1, SpacedLeads:6, Sell:2 | J=3 T=4 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $973 e0 TB=0(cd 2s) sp=0 |
| 18 | P0 | `r16_s2_moab` | R32 | 13173 (`658.6s`) | AI:Green | SpacedLeads:7, Sell:1 | J=3 T=4 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $2376 e0 TB=0(cd 4s) sp=0 |
| 19 | P0 | `r16_s2_moab` | R32 | 13988 (`699.3s`) | AI:Blue | SpacedLeads:6, Sell:1 | J=3 T=4 SMFC=1 Ace=1(O1/G0) F=0(0/0/0/0) $2320 e0 TB=0(cd 1s) sp=1 |
