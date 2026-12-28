# Matchup Forensics: `r15_s1_gen` vs `r14_s4_early`

- **Timestamp (UTC):** `2026-12-27T04:25:11Z` | **Elapsed:** `6.84s` | **Device:** `cuda`
- **Map:** `data/maps/offside.toml` | **Sim Hash:** `1978f5d76379096d...` | **Mirrored:** `True` | **Greedy:** `False` | **Sim2Real:** `True`
- **A:** `checkpoints_r15_gen6\post_main_league\r15_s1_gen.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=1200`)
- **B:** `checkpoints_r15_gen6\post_main_league\r14_s4_early.pt` (`oracle_ptr`, `obs=1102`, `ep_locked=False`, `upd=150`)

## Headline Result

- **Winner:** **r15_s1_gen**
- **`r15_s1_gen` W-D-L:** `20-0-0` (`N=20`) | **`(W+0.5D)/N`:** **`100.0%`** [95% Wilson CI: `83.9%`–`100.0%`]
- **Seat Split:** A=P0 `10-0-0` (`100.0%`) | A=P1 `10-0-0` (`100.0%`)
- **Death Round:** avg `R12.55` (med `R13.0`) | **Histogram:** `{'12': 9, '13': 11}` | **Tick (min/med/max):** `[4122, 4350, 4508]` (avg `217.7s`)

## When `r15_s1_gen` Wins (`r14_s4_early` Dies) (`n=20`)

- **Death Rounds:** avg `R12.55` (med `R13.0`) `{'12': 9, '13': 11}` | avg time `217.7s`
- **Killing Exit Threat:** Sources `{'Sent': 19, 'AI': 1}` | Flags: Camo `0.0%`, Lead `65.0%`, Regrow `5.0%`
- **Top Killing Signatures:** `{'Sent:Lead': 10, 'Sent:Boosted Pink': 4, 'Sent:Boosted Lead': 3, 'Sent:Boosted White': 1, 'AI:Regrow Yellow': 1, 'Sent:Boosted Red': 1}`
- **Winner Last-15s Sends:** `{'GroupedRainbows': '0.15/g (10.0%)', 'GroupedZebras': '3.75/g (80.0%)', 'SpacedLeads': '6.05/g (100.0%)'}`
- **Winner Last-15s Actions:** `{'Sell': '2.55/g (85.0%)', 'BloonBoost': '0.95/g (95.0%)', 'TowerBoost': '0.55/g (55.0%)'}`
- **Loser Defense at Death (avg):** `Jugg=0.0` (Spult `0.1`), `Trip=4.25`, `SMFC=0.0`, `Ace=0.0` (`ODS=0.0`, `GZ=0.0`), `Farms=0.0` (`0-0=0.0`, `1-0=0.0`, `2-0+=0.0`, `3-0+=0.0`)
- **Loser Resources & Flags at Death:** `cash=$256`, `eco=401`, `TB_left=2.0` (unspent `100.0%`, active `0.0%`, cd `8.5s`), `spikes=0.25`, **`ZERO_LEAD_POP=20/20 (100.0%)`**, `ZERO_CAMO=0.0%`

## Per-Game Forensic Dump

| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 0 | P0 | `r15_s1_gen` | R12 | 4201 (`210.1s`) | Sent:Lead[L] | GroupedZebras:5, SpacedLeads:6, Sell:3, BloonBoost:1, TowerBoost:1 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $435 e381 TB=2(cd 16s) sp=0 **ZERO_LEAD_POP** |
| 1 | P0 | `r15_s1_gen` | R12 | 4190 (`209.5s`) | Sent:Lead[L,BB] | GroupedZebras:10, SpacedLeads:2, Sell:5, BloonBoost:1, TowerBoost:1 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $12 e376 TB=2(cd 16s) sp=0 **ZERO_LEAD_POP** |
| 2 | P0 | `r15_s1_gen` | R13 | 4284 (`214.2s`) | Sent:Lead[L] | GroupedZebras:7, SpacedLeads:5, Sell:3, BloonBoost:1, TowerBoost:1 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $241 e408 TB=2(cd 13s) sp=1 **ZERO_LEAD_POP** |
| 3 | P0 | `r15_s1_gen` | R12 | 4122 (`206.1s`) | Sent:Lead[L] | GroupedZebras:7, SpacedLeads:5, Sell:3, BloonBoost:1 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $307 e383 TB=2(cd 12s) sp=0 **ZERO_LEAD_POP** |
| 4 | P0 | `r15_s1_gen` | R13 | 4498 (`224.9s`) | Sent:White[BB] | GroupedRainbows:2, GroupedZebras:7, SpacedLeads:4, Sell:3, BloonBoost:1, TowerBoost:1 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $5 e446 TB=2(cd 2s) sp=0 **ZERO_LEAD_POP** |
| 5 | P0 | `r15_s1_gen` | R12 | 4306 (`215.3s`) | Sent:Lead[L,BB] | GroupedZebras:2, SpacedLeads:5, Sell:2, BloonBoost:1, TowerBoost:1 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $53 e397 TB=2(cd 6s) sp=1 **ZERO_LEAD_POP** |
| 6 | P0 | `r15_s1_gen` | R13 | 4508 (`225.4s`) | Sent:Lead[L] | GroupedRainbows:1, SpacedLeads:6, Sell:3, BloonBoost:1, TowerBoost:1 | J=0 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $50 e421 TB=2(cd 3s) sp=0 **ZERO_LEAD_POP** |
| 7 | P0 | `r15_s1_gen` | R13 | 4484 (`224.2s`) | AI:Yellow[R] | SpacedLeads:9, BloonBoost:1 | J=0 T=2 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $61 e431 TB=2(cd 5s) sp=0 **ZERO_LEAD_POP** |
| 8 | P0 | `r15_s1_gen` | R13 | 4485 (`224.3s`) | Sent:Lead[L,BB] | SpacedLeads:11, Sell:1, BloonBoost:1 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $55 e424 TB=2(cd 8s) sp=0 **ZERO_LEAD_POP** |
| 9 | P0 | `r15_s1_gen` | R13 | 4464 (`223.2s`) | Sent:Lead[L] | GroupedZebras:1, SpacedLeads:5, BloonBoost:1, TowerBoost:1 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $1644 e340 TB=2(cd 2s) sp=0 **ZERO_LEAD_POP** |
| 10 | P1 | `r15_s1_gen` | R12 | 4339 (`217.0s`) | Sent:Lead[L] | GroupedZebras:8, SpacedLeads:4, Sell:4, BloonBoost:1, TowerBoost:1 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $274 e397 TB=2(cd 9s) sp=0 **ZERO_LEAD_POP** |
| 11 | P1 | `r15_s1_gen` | R12 | 4274 (`213.7s`) | Sent:Lead[L] | GroupedZebras:1, SpacedLeads:7, Sell:2, BloonBoost:1, TowerBoost:1 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $12 e404 TB=2(cd 15s) sp=0 **ZERO_LEAD_POP** |
| 12 | P1 | `r15_s1_gen` | R12 | 4242 (`212.1s`) | Sent:Lead[L] | GroupedZebras:5, SpacedLeads:8, Sell:4, BloonBoost:1 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $452 e373 TB=2(cd 18s) sp=1 **ZERO_LEAD_POP** |
| 13 | P1 | `r15_s1_gen` | R13 | 4373 (`218.7s`) | Sent:Pink[BB] | GroupedZebras:6, SpacedLeads:4, Sell:5, BloonBoost:1 | J=0 T=6 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $76 e379 TB=2(cd 6s) sp=1 **ZERO_LEAD_POP** |
| 14 | P1 | `r15_s1_gen` | R12 | 4361 (`218.1s`) | Sent:Pink[BB] | GroupedZebras:3, SpacedLeads:7, Sell:2, BloonBoost:1 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $65 e424 TB=2(cd 10s) sp=0 **ZERO_LEAD_POP** |
| 15 | P1 | `r15_s1_gen` | R12 | 4324 (`216.2s`) | Sent:Red[BB] | GroupedZebras:6, SpacedLeads:6, Sell:6, BloonBoost:1 | J=0 T=5 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $9 e382 TB=2(cd 14s) sp=0 **ZERO_LEAD_POP** |
| 16 | P1 | `r15_s1_gen` | R13 | 4385 (`219.3s`) | Sent:Pink[BB] | GroupedZebras:1, SpacedLeads:7, TowerBoost:1 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $318 e395 TB=2(cd 2s) sp=0 **ZERO_LEAD_POP** |
| 17 | P1 | `r15_s1_gen` | R13 | 4485 (`224.3s`) | Sent:Pink[BB] | GroupedZebras:5, SpacedLeads:7, Sell:3, BloonBoost:1 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $54 e414 TB=2(cd 10s) sp=1 **ZERO_LEAD_POP** |
| 18 | P1 | `r15_s1_gen` | R13 | 4322 (`216.1s`) | Sent:Lead[L] | GroupedZebras:1, SpacedLeads:4, Sell:1, BloonBoost:1, TowerBoost:1 | J=0 T=4 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $137 e412 TB=2(cd 2s) sp=0 **ZERO_LEAD_POP** |
| 19 | P1 | `r15_s1_gen` | R13 | 4424 (`221.2s`) | Sent:Lead[L] | SpacedLeads:9, Sell:1, BloonBoost:1 | J=0 T=3 SMFC=0 Ace=0(O0/G0) F=0(0/0/0/0) $861 e428 TB=2(cd 2s) sp=0 **ZERO_LEAD_POP** |
