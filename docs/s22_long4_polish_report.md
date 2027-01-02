# S22 Long-4 Endurance Polish Report (`main_s22_long4.pt`)

- **Timestamp (UTC):** `2027-01-02T15:09:29Z`
- **Warm-Start Checkpoint:** `C:\Users\Chris\.t3\projects\btdneryx\checkpoints_s21_long4\main_s21_long4.pt`
- **Promoted Release Checkpoint:** `C:\Users\Chris\.t3\projects\btdneryx\checkpoints_s22_long4\main_s22_long4.pt` (selected iterate: `u300`)
- **Training Config:** `350u @ 48k`, `mode=35` (`81.25%` ext neural / `18.75%` native bot anchor), `N=256`, `T=256`, `H=240`, seed `225001`
- **Zero-Leakage Map Pool:** `100%` Long-4 (`['marsh', 'mondrian', 'race_track', 'vortex']`, OOD25 leakage = `0`)
- **Persistent Fork Schedule:** `25.0% -> 15.0%` (persistent `10%` `brf_gz_ready` + `15% -> 5%` `r12_24_bridge` -> `75% -> 85%` pure R1)
- **Sparring Pool (`pool_s22_long4`):** `10` members (`76.0%` 6 breakers / `24.0%` 4 champions, `0.0%` rushers)
- **Overall Verdict:** `CHECK GATES`

## 1. Step 2 — Iterate Selection (`{u250, u300, u350}`)

| Iterate | Gate-4 Pass | Bots Pass | Worst 6-Brk @48k | Mean 6-Brk @48k | L4 Bots (Vortex/Mond) | `BRF dV` | `BRF_42` | `GZ 03->04` | Mirror AvgR |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| `u300` **<-- SELECTED** | NO | NO | 56.25% (`redteam_long4_endurance_s19`) | 36.25% | 95.09% (97.7/90.7%) | +0.0437 | 53.68% | 2.69% | R40.03 |
| `u350` | NO | NO | 59.58% (`redteam_long4_endurance_s19`) | 41.39% | 94.83% (96.0/89.3%) | +0.0398 | 61.49% | 2.82% | R41.21 |
| `u250` | NO | NO | 61.67% (`rt_v2_long4_endurance`) | 39.45% | 90.91% (90.3/82.0%) | +0.0310 | 60.88% | 3.28% | R41.58 |

## 2. Step 3A — Full 200g Frozen Long-4 Endurance Breaker Gauntlet (`@ 48k`)

| Frozen Breaker (Attacker WR vs `main_s22_long4`) | `@ 48k` (`200g` mirrored) | Paired 95% CI |
|---|---:|---:|
| `redteam_long4_endurance_s17` | 25.25% (`47-7-146`) | `[19.5, 31.25]` |
| `redteam_long4_endurance_s18` | 15.75% (`29-5-166`) | `[11.25, 20.5]` |
| `redteam_long4_endurance_s19` | 53.25% (`102-9-89`) | `[45.5, 60.76]` |
| `redteam_long4_endurance_s20` | 51.50% (`99-8-93`) | `[44.25, 59.0]` |
| `redteam_long4_endurance_s21` | 25.75% (`46-11-143`) | `[20.0, 31.5]` |
| `rt_v2_long4_endurance` | 53.50% (`104-6-90`) | `[46.25, 60.75]` |
| `long4_endurance` | 39.00% (`77-2-121`) | `[32.25, 45.75]` |

- **Worst Frozen Breaker @ 48k:** `53.50%` (`rt_v2_long4_endurance`) | **Mean:** `37.71%`

## 3. Step 3B — Direct Mirrored H2H (`main_s22_long4` vs Champions @ `48k`)

| Opponent | Long-4 R1 @ 48k (`200g`) | Long-4 Forks @ 48k (`160g`) |
|---|---:|---:|
| `main_s21_long4` | 54.75% (`102-15-83`) | 56.25% (`85-10-65`) |
| `main_s20_search_v8` | 54.25% (`108-1-91`) | 83.75% (`133-2-25`) |
| `main_s19_search_v7` | 68.00% (`134-4-62`) | 67.81% (`106-5-49`) |

## 4. Step 3C — `TRAIN_R14` / `OOD25` Bot Check on All 12 `long_endurance` Maps (`@ 48k`)

- **`TRAIN_R14` Long-4 (3-bot GM/PF/DfaRef):** `95.25%` (worst `mondrian` `90.00%`)
- **`TRAIN_R14` Long-7 (GM+PF / 3-bot):** `98.86%` / `95.67%`
- **`OOD25` Long-4 (`battle_park, battle_river, bloon_circles, treasure_hunt`, GM+PF / 3-bot):** `98.88%` / `90.67%` (worst `battle_river` `86.00%`)

| Map | Split | GM+PF (`100g`) | 3-Bot (`150g`) | GM | PF | DfaRef |
|---|---|---:|---:|---:|---:|---:|
| `battle_park` | `ood25_long_endurance` | 98.00% | 92.67% | 98.0% | 98.0% | 82.0% |
| `battle_river` | `ood25_long_endurance` | 99.00% | 86.00% | 100.0% | 98.0% | 60.0% |
| `bloon_circles` | `ood25_long_endurance` | 99.50% | 95.33% | 100.0% | 99.0% | 87.0% |
| `bloonarius` | `pool_reserve_long_endurance` | 98.00% | 90.67% | 98.0% | 98.0% | 76.0% |
| `concrete_alley` | `train_r14_long_proxy` | 99.00% | 93.33% | 98.0% | 100.0% | 82.0% |
| `in_ruins` | `train_r14_long_proxy` | 96.00% | 96.67% | 94.0% | 98.0% | 98.0% |
| `marsh` | `train_r14_long4` | 100.00% | 97.33% | 100.0% | 100.0% | 92.0% |
| `mondrian` | `train_r14_long4` | 99.00% | 90.00% | 98.0% | 100.0% | 72.0% |
| `race_track` | `train_r14_long4` | 100.00% | 96.67% | 100.0% | 100.0% | 90.0% |
| `roadblock` | `train_r14_long_proxy` | 100.00% | 98.67% | 100.0% | 100.0% | 96.0% |
| `treasure_hunt` | `ood25_long_endurance` | 99.00% | 88.67% | 98.0% | 100.0% | 68.0% |
| `vortex` | `train_r14_long4` | 98.00% | 97.00% | 98.0% | 98.0% | 95.0% |

## 5. Gate-4 Endurance & GZ Floor Telemetry (`main_s22_long4`)

- **`BRF 3-0 -> 4-0` Critic `dV_net`:** `+0.04369` (Gate-4 `>= +0.005`)
- **`BRF 4-x -> 4-2` Joint Prob:** `53.68%` (Gate-4 `>= 50%`, target `>= 60%`)
- **`GZ 0-3 -> 0-4` Joint Prob:** `2.69%` (Gate-4 `>= 15%`, target `>= 20%`)
- **Mirror Avg Round (`192g` @ 48k):** `R40.03` (`R35+=92.7%`, `R40+=91.7%`, `R45+=13.0%`)
- **Peak Economy (`192g` @ 48k):** `4-0 BRF=0.56`, `4-2 BRF=0.56`, `BIA=0.31`, `GZ built/g=0.000`

## 6. Standalone Red-Team

- Skipped by default (`--run-redteam=False`); Portfolio v3 runs the full `500u` `mode=0` Long-Endurance red-team directly after.
