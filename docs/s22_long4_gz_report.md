# S22 Long-4 Endurance Polish Report (`main_s22_long4.pt`)

- **Timestamp (UTC):** `2027-01-02T17:47:03Z`
- **Warm-Start Checkpoint:** `C:\Users\Chris\.t3\projects\btdneryx\checkpoints_phase2_v8\main_s20_search_v8.pt`
- **Promoted Release Checkpoint:** `C:\Users\Chris\.t3\projects\btdneryx\checkpoints_s22_long4_gz\main_s22_long4.pt` (selected iterate: `u250`)
- **Training Config:** `300u @ 48k`, `mode=35` (`81.25%` ext neural / `18.75%` native bot anchor), `N=256`, `T=256`, `H=240`, seed `226001`
- **Zero-Leakage Map Pool:** `100%` Long-4 (`['marsh', 'mondrian', 'race_track', 'vortex']`, OOD25 leakage = `0`)
- **Persistent Fork Schedule:** `25.0% -> 15.0%` (persistent `10%` `brf_gz_ready` + `15% -> 5%` `r12_24_bridge` -> `75% -> 85%` pure R1)
- **Sparring Pool (`pool_s22_long4`):** `10` members (`76.0%` 6 breakers / `24.0%` 4 champions, `0.0%` rushers)
- **Overall Verdict:** `CHECK GATES`

## 1. Step 2 — Iterate Selection (`{u250, u300, u350}`)

| Iterate | Gate-4 Pass | Bots Pass | Worst 6-Brk @48k | Mean 6-Brk @48k | L4 Bots (Vortex/Mond) | `BRF dV` | `BRF_42` | `GZ 03->04` | Mirror AvgR |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| `u250` **<-- SELECTED** | YES | NO | 57.08% (`redteam_long4_endurance_s19`) | 40.49% | 96.16% (96.0/92.0%) | +0.0389 | 63.80% | 29.64% | R40.80 |
| `u200` | YES | NO | 70.83% (`redteam_long4_endurance_s20`) | 45.27% | 95.50% (90.0/95.3%) | +0.0403 | 62.28% | 33.56% | R40.04 |
| `u150` | YES | NO | 73.33% (`redteam_long4_endurance_s20`) | 47.57% | 92.00% (79.3/96.7%) | +0.0353 | 62.97% | 28.89% | R39.30 |
| `u300` | YES | NO | 61.67% (`redteam_long4_endurance_s20`) | 40.76% | 97.25% (95.3/96.0%) | +0.0432 | 57.33% | 28.65% | R41.91 |

## 2. Step 3A — Full 200g Frozen Long-4 Endurance Breaker Gauntlet (`@ 48k`)

| Frozen Breaker (Attacker WR vs `main_s22_long4`) | `@ 48k` (`200g` mirrored) | Paired 95% CI |
|---|---:|---:|
| `redteam_long4_endurance_s17` | 26.00% (`51-2-147`) | `[20.25, 32.0]` |
| `redteam_long4_endurance_s18` | 19.75% (`38-3-159`) | `[14.75, 25.0]` |
| `redteam_long4_endurance_s19` | 50.75% (`94-15-91`) | `[44.0, 57.0]` |
| `redteam_long4_endurance_s20` | 51.75% (`103-1-96`) | `[45.0, 58.25]` |
| `redteam_long4_endurance_s21` | 27.00% (`52-4-144`) | `[21.5, 32.75]` |
| `rt_v2_long4_endurance` | 42.50% (`83-4-113`) | `[36.0, 49.0]` |
| `long4_endurance` | 41.50% (`80-6-114`) | `[35.25, 48.0]` |

- **Worst Frozen Breaker @ 48k:** `51.75%` (`redteam_long4_endurance_s20`) | **Mean:** `37.04%`

## 3. Step 3B — Direct Mirrored H2H (`main_s22_long4` vs Champions @ `48k`)

| Opponent | Long-4 R1 @ 48k (`200g`) | Long-4 Forks @ 48k (`160g`) |
|---|---:|---:|
| `main_s21_long4` | 53.00% (`102-8-90`) | 50.31% (`79-3-78`) |
| `main_s20_search_v8` | 48.50% (`96-2-102`) | 74.06% (`118-1-41`) |
| `main_s19_search_v7` | 49.50% (`94-10-96`) | 45.94% (`73-1-86`) |

## 4. Step 3C — `TRAIN_R14` / `OOD25` Bot Check on All 12 `long_endurance` Maps (`@ 48k`)

- **`TRAIN_R14` Long-4 (3-bot GM/PF/DfaRef):** `96.00%` (worst `vortex` `91.33%`)
- **`TRAIN_R14` Long-7 (GM+PF / 3-bot):** `99.00%` / `97.24%`
- **`OOD25` Long-4 (`battle_park, battle_river, bloon_circles, treasure_hunt`, GM+PF / 3-bot):** `98.00%` / `91.58%` (worst `battle_river` `84.00%`)

| Map | Split | GM+PF (`100g`) | 3-Bot (`150g`) | GM | PF | DfaRef |
|---|---|---:|---:|---:|---:|---:|
| `battle_park` | `ood25_long_endurance` | 95.00% | 93.00% | 96.0% | 94.0% | 89.0% |
| `battle_river` | `ood25_long_endurance` | 97.00% | 84.00% | 96.0% | 98.0% | 58.0% |
| `bloon_circles` | `ood25_long_endurance` | 100.00% | 94.00% | 100.0% | 100.0% | 82.0% |
| `bloonarius` | `pool_reserve_long_endurance` | 99.00% | 94.67% | 98.0% | 100.0% | 86.0% |
| `concrete_alley` | `train_r14_long_proxy` | 99.00% | 99.33% | 98.0% | 100.0% | 100.0% |
| `in_ruins` | `train_r14_long_proxy` | 100.00% | 100.00% | 100.0% | 100.0% | 100.0% |
| `marsh` | `train_r14_long4` | 100.00% | 97.33% | 100.0% | 100.0% | 92.0% |
| `mondrian` | `train_r14_long4` | 100.00% | 98.67% | 100.0% | 100.0% | 96.0% |
| `race_track` | `train_r14_long4` | 100.00% | 96.67% | 100.0% | 100.0% | 90.0% |
| `roadblock` | `train_r14_long_proxy` | 99.00% | 97.33% | 98.0% | 100.0% | 94.0% |
| `treasure_hunt` | `ood25_long_endurance` | 100.00% | 95.33% | 100.0% | 100.0% | 86.0% |
| `vortex` | `train_r14_long4` | 95.00% | 91.33% | 96.0% | 94.0% | 84.0% |

## 5. Gate-4 Endurance & GZ Floor Telemetry (`main_s22_long4`)

- **`BRF 3-0 -> 4-0` Critic `dV_net`:** `+0.03893` (Gate-4 `>= +0.005`)
- **`BRF 4-x -> 4-2` Joint Prob:** `63.80%` (Gate-4 `>= 50%`, target `>= 60%`)
- **`GZ 0-3 -> 0-4` Joint Prob:** `29.64%` (Gate-4 `>= 15%`, target `>= 20%`)
- **Mirror Avg Round (`192g` @ 48k):** `R40.80` (`R35+=91.2%`, `R40+=91.2%`, `R45+=23.4%`)
- **Peak Economy (`192g` @ 48k):** `4-0 BRF=0.00`, `4-2 BRF=0.00`, `BIA=0.06`, `GZ built/g=0.000`

## 6. Standalone Red-Team

- Skipped by default (`--run-redteam=False`); Portfolio v3 runs the full `500u` `mode=0` Long-Endurance red-team directly after.
