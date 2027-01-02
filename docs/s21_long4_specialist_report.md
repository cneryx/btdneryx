# S21 Long-4 Endurance Specialist Report (`main_s21_long4.pt`)

- **Timestamp (UTC):** `2027-01-02T04:34:15Z`
- **Init Checkpoint:** `C:\Users\Chris\.t3\projects\btdneryx\checkpoints_phase2_v7\main_s19_search_v7.pt`
- **Release Checkpoint:** `C:\Users\Chris\.t3\projects\btdneryx\checkpoints_s21_long4\main_s21_long4.pt`
- **Training Horizon:** `600` updates (`mode=35`, `N=256`, `T=256`, `max_ticks=48000`, `H=240`, seed `224001`)
- **Zero-Leakage Map Pool:** `16` slots (`12/16` Long-4 `vortex/mondrian/race_track/marsh` + `4/16` `TRAIN_R14` Long-RBS proxies; OOD25 leakage = `0`)
- **Dedicated Zero-Rusher `pool_long4`:** `16` members (`include_s20=True`, L4 prior `56.0%` endurance breakers / `44.0%` macro+audits, `0.0%` Offside rushers)
- **Overall Verdict:** `IN_PROGRESS / CHECK GATES`

## 1. Step 2 — Direct Mirrored H2H (`main_s21_long4` vs Champions)

| Matchup | Long-4 R1 @ 42k (`200g`) | Long-4 R1 @ 48k (`200g`) | Long-4 Forks @ 48k (`160g`) |
|---|---:|---:|---:|
| vs `main_s20_search_v8` | 49.75% (`97-5-98`) | 54.25% (`108-1-91`) | 69.38% (`109-4-47`) |
| vs `main_s19_search_v7` | 57.75% (`112-7-81`) | 60.75% (`119-5-76`) | 57.19% (`90-3-67`) |
| vs `main_s18_search_v6` | 74.50% (`147-4-49`) | 82.25% (`163-3-34`) | 62.50% (`99-2-59`) |
| vs `main_s16_search_v4` | 80.00% (`159-2-39`) | 77.25% (`153-3-44`) | 72.50% (`116-0-44`) |

## 2. Step 3 — Frozen Endurance Gauntlet & Long-Map Bot Check

| Frozen Endurance Breaker (Attacker WR vs `s21`) | @ 42k (`200g`) | @ 48k (`200g`) |
|---|---:|---:|
| `long4_endurance` | 45.00% (`89-2-109`) | 42.75% (`82-7-111`) |
| `redteam_long4_endurance_s17` | 27.00% (`48-12-140`) | 25.00% (`45-10-145`) |
| `redteam_long4_endurance_s18` | 20.75% (`41-1-158`) | 21.00% (`38-8-154`) |
| `redteam_long4_endurance_s19` | 63.25% (`124-5-71`) | 58.25% (`112-9-79`) |
| `redteam_long4_endurance_s20` | 60.00% (`118-4-78`) | 62.25% (`120-9-71`) |

- **Frozen Worst Attacker:** @ 42k = `63.25%` (`redteam_long4_endurance_s19`), @ 48k = `62.25%` (`redteam_long4_endurance_s20`)
- **Bot Check @ 48k:** `TRAIN_R14` Long-4 mean = `88.00%` (worst `mondrian` `81.33%`) | OOD Long-3 (`bloon_circles`, `battle_river`, `battle_park`) mean = `86.44%` (worst `battle_river` `82.00%`)

## 3. Step 4 — `192g` Pure-R1 R35-R48 Mirror, Mondrian 500-Snap & `SellDart_SMFC` Churn

| Metric | `main_s19_search_v7` (Baseline) | `main_s21_long4` |
|---|---:|---:|
| Mirror Avg / Max Round (`192g` @ 48k) | 39.57 / R46 | 38.66 / R46 |
| Mirror `% R35+ / R40+ / R45+` | 87.0% / 82.3% / 33.3% | 89.1% / 77.6% / 5.7% |
| Peak `4-0` BRF / `4-2` BRF / Bank / BIA | 0.01 / 0.00 / 0.12 / 0.09 | 0.14 / 0.10 / 0.99 / 0.75 |
| GZ Built / Game & Ace % | 0.000 / 2.1% | 0.000 / 1.0% |
| `SellDart` / Game (All) | 121.477 | 124.531 |
| `SellDart_SMFC` (while SMFC owned) | 58.302 | 58.576 |
| `SellDart_SMFC` (direct SMFC slot sold) | 0.076 | 0.214 |
| Mondrian 500 `P(3-0->4-0)` / `P(4-x->4-2)` | 0.4769% / 83.3792% | 1.0126% / 36.4162% |
| Mondrian 500 `P(0-3->0-4 GZ)` & `ace_03` argmax % | 20.4014% / 21.21% | 0.5445% / 0.0% |

## 4. Step 5 — Fresh `500u` Hard `mode=0` Red-Team Long-4 Endurance @ `48k` (Target `< 55.0%`)

- **Init:** `C:\Users\Chris\.t3\projects\btdneryx\checkpoints_phase2_v3\main_s15_search_v3.pt` | **Best Iterate:** `u500`
- **Best @ `48k` (`200g` mirrored):** `62.25%` (`122-5-73`, paired CI `[56.0, 68.5]`)
- **Best @ `42k` (`200g` mirrored):** `61.25%` (`121-3-76`, paired CI `[54.5, 67.75]`)
- **Best on Long-4 Forks @ `48k` (`160g`):** `45.94%` (`73-1-86`)
- **Iterate Trajectory (@ 48k):** `u100`=34.50% (`69-0-131`) | `u200`=31.50% (`61-4-135`) | `u300`=34.00% (`65-6-129`) | `u400`=56.25% (`110-5-85`) | `u500`=62.25% (`122-5-73`)
