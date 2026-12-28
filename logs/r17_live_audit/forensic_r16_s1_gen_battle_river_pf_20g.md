# Matchup Forensics: `r16_s1_gen` vs `ProFarm`

- **Timestamp (UTC):** `2026-12-27T13:14:26Z` | **Elapsed:** `2.60s` | **Device:** `cpu`
- **Map:** `data/maps/battle_river.toml` | **Sim Hash:** `7bd074b73ac3c76b...` | **Mirrored:** `False` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r16_gen7\end_league\r16_s1_gen.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=1200`)
- **B:** Rust Bot `ProFarm` (`mode=5`)

## Headline Result

- **Winner:** **r16_s1_gen**
- **`r16_s1_gen` W-D-L:** `19-0-1` (`N=20`) | **`(W+0.5D)/N`:** **`95.0%`** [95% Wilson CI: `76.4%`–`99.1%`]
- **Death Round:** avg `R20.20` (med `R24.5`) | **Histogram:** `{'13': 8, '14': 1, '24': 1, '25': 4, '26': 2, '27': 2, '28': 2}` | **Tick (min/med/max):** `[4478, 9801, 11095]` (avg `391.0s`)

## When `r16_s1_gen` Wins (`ProFarm` Dies) (`n=19`)

- **Death Rounds:** avg `R20.53` (med `R25.0`) `{'13': 8, '24': 1, '25': 4, '26': 2, '27': 2, '28': 2}` | avg time `398.4s`
- **Killing Exit Threat:** Sources `{'AI': 10, 'Sent': 9}` | Flags: Camo `0.0%`, Lead `0.0%`, Regrow `5.3%`
- **Top Killing Signatures:** `{'Sent:Boosted Pink': 4, 'Sent:Boosted Yellow': 2, 'AI:Pink': 2, 'AI:Blue': 2, 'AI:White': 2, 'AI:Green': 2, 'Sent:Boosted Red': 1, 'Sent:Pink': 1, 'AI:Regrow Blue': 1, 'AI:Yellow': 1, 'Sent:Blue': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '4.58/g (42.1%)', 'GroupedZebras': '0.74/g (31.6%)', 'SpacedLeads': '4.11/g (89.5%)', 'Moab': '0.05/g (5.3%)', 'Bfb': '0.05/g (5.3%)'}`
- **Winner Last-15s Actions:** `{'Sell': '2.79/g (73.7%)', 'BloonBoost': '0.37/g (36.8%)', 'TowerBoost': '0.47/g (47.4%)'}`
- **Loser Defense at Death (avg):** `Jugg=2.42` (Spult `0.53`), `Trip=4.32`, `SMFC=0.37`, `Ace=0.58` (`ODS=0.21`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$1256`, `eco=120`, `TB_left=0.84` (unspent `42.1%`, active `0.0%`, cd `3.2s`), `spikes=0.26`, **`ZERO_LEAD_POP=0/19 (0.0%)`**, `ZERO_CAMO=0.0%`

## When `ProFarm` Wins (`r16_s1_gen` Dies) (`n=1`)

- **Death Rounds:** avg `R14.00` (med `R14.0`) `{'14': 1}` | avg time `250.6s`
- **Killing Exit Threat:** Sources `{'Sent': 1}` | Flags: Camo `100.0%`, Lead `100.0%`, Regrow `0.0%`
- **Top Killing Signatures:** `{'Sent:Camo Boosted Lead': 1}`
- **Winner Last-15s Sends:** `{}`
- **Winner Last-15s Actions:** `{'TowerBoost': '1.0/g (100.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.0` (Spult `0.0`), `Trip=0.0`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$25`, `eco=487`, `TB_left=2.0` (unspent `100.0%`, active `0.0%`, cd `18.1s`), `spikes=0.0`, **`ZERO_LEAD_POP=1/1 (100.0%)`**, `ZERO_CAMO=0.0%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `r16_s1_gen` | R13 | 4665 (`233.3s`) | Sent:Pink[BB] | GroupedRainbows:10, GroupedZebras:3, SpacedLeads:2, Sell:2, BloonBoost:1, TowerBoost:1 | J=1 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $181 e279 TB=2(cd 3s) sp=1 |
| 1 | P0 | `r16_s1_gen` | R13 | 4720 (`236.0s`) | Sent:Yellow[BB] | GroupedRainbows:7, GroupedZebras:1, SpacedLeads:3, Sell:1, BloonBoost:1 | J=2 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $1743 e250 TB=2(cd 3s) sp=1 |
| 2 | P0 | `r16_s1_gen` | R13 | 4638 (`231.9s`) | Sent:Red[BB] | GroupedRainbows:9, GroupedZebras:2, SpacedLeads:2, Sell:3, BloonBoost:1, TowerBoost:1 | J=1 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $158 e275 TB=2(cd 9s) sp=1 |
| 3 | P0 | `r16_s1_gen` | R13 | 4708 (`235.4s`) | Sent:Yellow[BB] | GroupedRainbows:14, SpacedLeads:1, Sell:5, BloonBoost:1, TowerBoost:1 | J=2 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $195 e275 TB=2(cd 5s) sp=0 |
| 4 | P0 | `r16_s1_gen` | R13 | 4478 (`223.9s`) | Sent:Pink[BB] | GroupedRainbows:10, SpacedLeads:2, Sell:3, BloonBoost:1, TowerBoost:1 | J=1 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $695 e287 TB=2(cd 7s) sp=1 |
| 5 | P0 | `r16_s1_gen` | R13 | 4645 (`232.3s`) | Sent:Pink[BB] | GroupedRainbows:13, GroupedZebras:2, Sell:8, BloonBoost:1, TowerBoost:1 | J=2 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $138 e264 TB=2(cd 9s) sp=0 |
| 6 | P0 | `r16_s1_gen` | R13 | 4718 (`235.9s`) | Sent:Pink[BB] | GroupedRainbows:13, GroupedZebras:4, Sell:6, BloonBoost:1, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $448 e282 TB=2(cd 5s) sp=0 |
| 7 | P0 | `r16_s1_gen` | R13 | 4789 (`239.5s`) | Sent:Pink | GroupedRainbows:11, GroupedZebras:2, SpacedLeads:2, Sell:6, TowerBoost:1 | J=2 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $426 e278 TB=2(cd 9s) sp=0 |
| 8 | P0 | `ProFarm` | R14 | 5011 (`250.6s`) | Sent:Lead[C,L,BB] | TowerBoost:1 | J=0 T=0 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $25 e487 TB=2(cd 18s) sp=0 **ZERO_LEAD_POP** |
| 9 | P0 | `r16_s1_gen` | R25 | 10003 (`500.1s`) | AI:Blue[R] | SpacedLeads:6, Sell:3, TowerBoost:1 | J=3 T=4 SMFC=1 Ace=1(O0/G0) F=0(0/0/0/0) $2004 e82 TB=0 sp=0 |
| 10 | P0 | `r16_s1_gen` | R25 | 10239 (`511.9s`) | AI:Pink | SpacedLeads:5, Sell:3 | J=3 T=4 SMFC=1 Ace=1(O0/G0) F=0(0/0/0/0) $1835 e0 TB=0(cd 3s) sp=1 |
| 11 | P0 | `r16_s1_gen` | R25 | 10064 (`503.2s`) | AI:Yellow | SpacedLeads:9, Sell:3, TowerBoost:1 | J=3 T=4 SMFC=1 Ace=1(O0/G0) F=0(0/0/0/0) $1536 e0 TB=0 sp=0 |
| 12 | P0 | `r16_s1_gen` | R24 | 9599 (`479.9s`) | Sent:Blue | SpacedLeads:3, Moab:1 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $1832 e0 TB=0 sp=0 |
| 13 | P0 | `r16_s1_gen` | R25 | 10230 (`511.4s`) | AI:Blue | SpacedLeads:7, Sell:8 | J=3 T=4 SMFC=1 Ace=1(O0/G0) F=0(0/0/0/0) $1812 e0 TB=0 sp=0 |
| 14 | P0 | `r16_s1_gen` | R26 | 10504 (`525.1s`) | AI:Blue | SpacedLeads:7, Sell:1 | J=3 T=4 SMFC=1 Ace=1(O0/G0) F=0(0/0/0/0) $970 e0 TB=0(cd 2s) sp=0 |
| 15 | P0 | `r16_s1_gen` | R27 | 10421 (`521.0s`) | AI:White | SpacedLeads:6 | J=3 T=4 SMFC=1 Ace=1(O0/G0) F=0(0/0/0/0) $2370 e0 TB=0(cd 3s) sp=0 |
| 16 | P0 | `r16_s1_gen` | R26 | 10233 (`511.6s`) | AI:Green | SpacedLeads:7, Sell:1 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $1050 e0 TB=0 sp=0 |
| 17 | P0 | `r16_s1_gen` | R27 | 10545 (`527.2s`) | AI:Green | SpacedLeads:6, FastCooldownBfb:1 | J=3 T=4 SMFC=1 Ace=1(O0/G0) F=0(0/0/0/0) $1697 e0 TB=0 sp=0 |
| 18 | P0 | `r16_s1_gen` | R28 | 11089 (`554.4s`) | AI:Pink | SpacedLeads:5 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $2337 e0 TB=0 sp=0 |
| 19 | P0 | `r16_s1_gen` | R28 | 11095 (`554.7s`) | AI:White | SpacedLeads:5 | J=3 T=5 SMFC=0 Ace=1(O1/G0) F=0(0/0/0/0) $2437 e0 TB=0(cd 3s) sp=0 |
