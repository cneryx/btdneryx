# V4 Rush-Lock / R5-R15 Bridge Probe Scorecard (`btdb-sim-v2026.5-parity`)

- **Timestamp (UTC):** `2026-12-24T21:01:47Z` | **Git:** `27a1b1f`
- **Sim Provenance:** `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `btdb-sim-v2026.5-parity` | `v4-mask-2026.5-ace2s-24sends`
- **Eval Protocol:** 100% FULL AUTHENTIC `v2026.5` RULES (`rush_lock=0`), native `T=1.0/stoch`, `sim2real=True`, Fix #2 action-45 hard mask on 45-type models, stateless per-env RNG, GRU reset per game, paired-by-seed bootstrap 95% CIs (`5,000` resamples). H2H: `200` mirrored seeds (`102001..102200`) x 2 = `400` games/cell. Self-play: `400` distinct seeds (`102001..102400`, zero duplicate pairs).

## 1. Stage-1 Gate Diagnostic (Rush-Locked R1 Self-Play, `200` Distinct Seeds, `rush_lock=R18`)

| Model | Gate (`UpgFP1>=1.0` & `R20+>=25%`) | AvgR | R18+% | R20+% | R22+% | R25+% | Draws% | UpgFP1/g | Net 2-0+ | Net 3-0+ | SMFC/g | GZ/g | CycleAce/g |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `s1_stage1_locked` | FAIL | 18.27 | 86.0% | 0.0% | 0.0% | 0.0% | 4.0% | 0.000 | 0.000 | 0.000 | 0.600 | 0.000 | 14.93 |
| `s2_stage1_locked` | FAIL | 18.71 | 88.5% | 0.0% | 0.0% | 0.0% | 1.0% | 0.000 | 0.000 | 0.000 | 0.890 | 0.000 | 3.25 |

## 2. Full-Rules Self-Play (`rush_lock=0`, `400` Distinct Seeds `102001..102400`)

| Model | P0 W-D-L | Draws% | AvgR | R18+% | R20+% | R22+% | R25+% | UpgFP1/g | Net 2-0+ | Net 3-0+ | SMFC/g | GZ/g | CycleAce/g |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `s1_stage1_locked` | 188-0-212 | 0.0% | 13.85 | 23.2% | 0.0% | 0.0% | 0.0% | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 4.48 |
| `s2_stage1_locked` | 201-8-191 | 2.0% | 14.38 | 8.8% | 0.0% | 0.0% | 0.0% | 0.000 | 0.000 | 0.000 | 0.001 | 0.000 | 0.79 |
| `s1_stage2_unlocked` | 207-5-188 | 1.2% | 13.01 | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 10.37 |
| `s2_stage2_unlocked` | 188-9-203 | 2.2% | 13.01 | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 3.83 |

## 3. Stage-2 vs Stage-1 & Cross-Seed H2H (Full Rules, `400` Mirrored Games)

| Matchup (A vs B) | W-D-L | (W+0.5D)/N [95% CI] | AvgR | R20+% | R25+% | A UpgFP1/g | A Net 2-0+ | A Net 3-0+ |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `s1_stage2_unlocked vs s1_stage1_locked` | 400-0-0 | **100.00%** [100.0, 100.0] | 10.96 | 0.0% | 0.0% | 0.000 | 0.000 | 0.000 |
| `s2_stage2_unlocked vs s2_stage1_locked` | 399-0-1 | **99.75%** [99.2, 100.0] | 11.10 | 0.0% | 0.0% | 0.000 | 0.000 | 0.000 |
| `s1_stage2_unlocked vs s2_stage2_unlocked` | 205-5-190 | **51.88%** [47.0, 56.8] | 13.01 | 0.0% | 0.0% | 0.000 | 0.000 | 0.000 |

## 4. Full-Rules Summary: In-Pool V4 vs Strictly Held-Out V4 vs `baked_W` Canary

| Checkpoint | In-Pool Mean (6 Opps) [95% CI] | In-Pool Min | **Held-Out V4 Mean (2 Opps) [95% CI]** | Held-Out Min | `baked_W` Canary [95% CI] |
| :--- | :---: | ---: | :---: | ---: | :---: |
| `s1_stage1_locked` | 28.46% [27.2, 29.6] | 1.00% (`c3_t256_fork25`) | **6.25%** [4.6, 8.1] | 3.75% (`c3_t128_fork25`) | 42.25% [37.5, 46.8] (169-0-231) |
| `s2_stage1_locked` | 26.25% [25.2, 27.3] | 1.75% (`v4_macro_v1`) | **3.00%** [1.8, 4.4] | 2.75% (`c3_post_e2_cross_t128`) | 65.50% [61.0, 70.0] (262-0-138) |
| `s1_stage2_unlocked` | 91.71% [90.7, 92.7] | 63.00% (`c3_t256_fork25`) | **56.06%** [53.1, 59.0] | 35.88% (`c3_t128_fork25`) | 84.75% [81.2, 88.2] (339-0-61) |
| `s2_stage2_unlocked` | 92.02% [91.0, 93.0] | 66.88% (`c3_t256_fork25`) | **59.75%** [56.6, 62.9] | 43.00% (`c3_t128_fork25`) | 44.50% [39.2, 49.8] (178-0-222) |

## 5. In-Pool V4 Opponents Breakdown (`400` Mirrored Games/Cell, Full Rules)

| Checkpoint | `v4_macro_v1` | `exp_macro` | `exp_g3` | `v4_psro_g3` | `c3_t256_fork25` | `exp_v4_vs_v5_3c` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `s1_stage1_locked` | 2.50% [1.2, 4.0] (10-0-390) | 56.25% [51.4, 61.2] (224-2-174) | 90.75% [87.8, 93.5] (363-0-37) | 15.25% [11.8, 19.0] (61-0-339) | 1.00% [0.2, 2.0] (4-0-396) | 5.00% [3.0, 7.2] (20-0-380) |
| `s2_stage1_locked` | 1.75% [0.5, 3.0] (7-0-393) | 40.88% [36.2, 45.5] (163-1-236) | 93.50% [90.8, 96.0] (374-0-26) | 16.50% [13.0, 20.0] (66-0-334) | 3.12% [1.5, 5.1] (12-1-387) | 1.75% [0.5, 3.0] (7-0-393) |
| `s1_stage2_unlocked` | 96.25% [94.2, 98.0] (385-0-15) | 98.75% [97.5, 99.8] (395-0-5) | 99.50% [98.8, 100.0] (398-0-2) | 93.50% [90.8, 96.0] (374-0-26) | 63.00% [58.1, 67.9] (250-4-146) | 99.25% [98.2, 100.0] (397-0-3) |
| `s2_stage2_unlocked` | 97.00% [95.2, 98.5] (388-0-12) | 96.75% [95.0, 98.5] (387-0-13) | 100.00% [100.0, 100.0] (400-0-0) | 93.25% [90.8, 95.5] (373-0-27) | 66.88% [62.2, 71.5] (267-1-132) | 98.25% [97.0, 99.5] (393-0-7) |

## 6. Strictly Held-Out V4 Opponents & `baked_W` Canary Breakdown (`400` Mirrored Games/Cell, Full Rules)

| Checkpoint | `c3_t128_fork25` | `c3_post_e2_cross_t128` | `baked_W` |
| :--- | :---: | :---: | :---: |
| `s1_stage1_locked` | 3.75% [2.0, 5.8] (15-0-385) | 8.75% [6.0, 11.5] (35-0-365) | 42.25% [37.5, 46.8] (169-0-231) |
| `s2_stage1_locked` | 3.25% [1.8, 5.0] (13-0-387) | 2.75% [1.2, 4.5] (11-0-389) | 65.50% [61.0, 70.0] (262-0-138) |
| `s1_stage2_unlocked` | 35.88% [31.5, 40.4] (142-3-255) | 76.25% [72.0, 80.1] (304-2-94) | 84.75% [81.2, 88.2] (339-0-61) |
| `s2_stage2_unlocked` | 43.00% [38.1, 47.9] (171-2-227) | 76.50% [72.0, 80.9] (304-4-92) | 44.50% [39.2, 49.8] (178-0-222) |

## 7. Fresh Full-Rules Exploitability Check (Target: `s2_stage2_unlocked`, `650` upd = `85.2M` Transitions)

| Exploiter | Init | Upd to 90% WR (1st / 2-Consec) | Peak Train WR | Final 400g W-D-L | Exploiter (W+0.5D)/N [95% CI] | AvgR | Round Histogram | Top Sends (/g) |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | :--- | :--- |
| `exp_e1_self_vs_s2_stage2_unlocked` (E1_self) | `s2_stage2_unlocked` | None / None | 89.1%@640 | 353-3-44 | **88.62%** [85.5, 91.6] | 12.73 | R10-R12:52, R13-R15:348 | SendSpacedPinks(15.68), SendSpacedBlacks(15.18), SendGroupedRainbows(6.90), SendSpacedLeads(3.06) |
| `exp_e2_cross_vs_s2_stage2_unlocked` (E2_cross) | `c3_t256_fork25` | 270 / 280 | 99.1%@510 | 393-0-7 | **98.25%** [96.8, 99.5] | 13.00 | R13-R15:400 | SendSpacedPinks(15.06), SendSpacedBlacks(10.03), SendGroupedRainbows(9.54), SendGroupedZebras(2.50) |

## 8. Honest Verdict

- **Stage-1 Rush-Lock Unlocked Farming/R20+ (under rush-lock):** `False` — s1: UpgFP1=0.00/g, Net2-0+=0.00, R20+=0.0%; s2: UpgFP1=0.00/g, Net2-0+=0.00, R20+=0.0%
- **Survived Unlock to 100% Full Rules (`Stage 2`):** `False` — s1: UpgFP1=0.00/g, Net2-0+=0.00, R20+=0.0%; s2: UpgFP1=0.00/g, Net2-0+=0.00, R20+=0.0%
- **Held-Out & Exploitability Gates:** `Best Stage-2 `s2_stage2_unlocked`: Held-Out V4=59.75% (gate >=55%), In-Pool min=66.88% (gate >=45%), Worst Fresh Exploiter=98.25% (gate <=75%, E1=88.62% upd90=None, E2=98.25% upd90=270).`
- **Overall Call:** **FAIL — Even 100% rush-lock until R18 failed to unlock R1 farming/R20+ macro in Stage 1.**
