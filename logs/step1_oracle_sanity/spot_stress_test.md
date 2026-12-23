# Offside Placement Oracle — Infinite-Stream Stress-Test Sanity Check

## 1. Canonical Map & Physics Verification

- **Map**: `Offside` (`offside`) — `480 x 640 px`, legal bounds `x in [12.0, 468.0]`, `y in [26.0, 628.0]`
- **Empirical Terrain LUT**: `true` (`calibration/maps/offside_terrain.png`), `same_paths = false`
- **RBS Calibration**: `target_rbs = 14.32 s`, `effective_red_speed = 85.99 px/s`, `ai_rbs = 14.32 s`, `sent_rbs = 14.32 s`
- **Oracle Config**: `grid_step = 8.0 px`, `top_k = 64`, `min_dist_px = 24.0 px` (oracle elapsed `1.02 s`, stress-test elapsed `0.27 s`)
- **Stress-Test Physics**: `30.0 s` continuous bloon streams (`lives = 999,999`, `TICK_HZ = 20`), Dart `target_cd_s = 4.0 s`, Ace `path_switch_cooldown_s = 0.20 s`, Ace max step/tick `= 6.75 px`

## 2. Executive Summary Across Roles

| Role | Legal Spots (Non-Zero) | Oracle #1 `(x, y)` | #1 Best Static Avg | #1 Micro Avg | #1 Micro Gain | Old Passive #1 Anchor Avg | Spearman ρ (All 30) | Spearman ρ (In-Range) | Invariants |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `dart_trip` | 2883 (2513) | `(200, 230)` | 451 (`Close`) | 451 | +0.0% | 448 @ `(224,254)` | 0.871 | 0.815 | PASS |
| `dart_jugg` | 2883 (2852) | `(336, 454)` | 1076 (`Last`) | 1076 | +0.0% | 1110 @ `(432,558)` | 0.160 | -0.070 | PASS |
| `dart_smfc` | 2883 (2883) | `(232, 142)` | 1369 (`Close`) | 1359 | -0.7% | 1345 @ `(224,254)` | 0.300 | 0.300 | PASS |
| `ace_ods` | 2382 (2382) | `(240, 206)` | 4358 (`Circle`) | 5961 | +36.8% | 6242 @ `(288,334)` | 0.894 | 0.894 | PASS |

---

## 3. Role Detail: `dart_trip (0-3 Triple Darts)`

- **Infinite Stream**: 30s continuous [Yellow, Pink, Rainbow] every 0.12s (250 bloons, R13 speed)
- **Spearman Rank Correlation (Oracle vs 30s Infinite Stream)**: All 30 spots (0–100th pct): `ρ_best = 0.8714`, `ρ_micro = 0.7884`, `ρ_static = 0.8505` | In-range (30 spots): `ρ_best = 0.8154`, `ρ_micro = 0.6824`
- **Sanity Invariants**: `can_place_static=true`, `in_bounds=true`, `terrain_png_land=true`, `cooldowns_enforced=true`, `no_oob_bloons=true`, `ace_no_teleport=true`, `jugg_no_bounce=true`
- Oracle #1 (200,230) achieves 451 avg pops (+0.7% vs old_passive_#1_(224,254) at 448); best of Top-5 is oracle_#2 (248,334) at 465 avg pops (+3.8% vs anchor).
- Boundary proximity check: Zero Top-5 spots sit within 16px of map borders.

| Spot | `(x, y)` | Oracle (Pct) | Dist | First Avg | Last Avg | Strong Avg | Close Avg | Best Static | Micro AI | Micro Sent | Micro Avg | Micro Gain | Switches (Min Gap) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `oracle_#1` | `(200,230)` | 168 (100.0%) | 114.6 | 376 | 388 | 438 | 451 | 451 (`Close`) | 444 | 458 | 451 | +0.0% | 0/0 (n/a) |
| `oracle_#2` | `(248,334)` | 166 (100.0%) | 53.4 | 401 | 426 | 417 | 465 | 465 (`Close`) | 448 | 474 | 461 | -0.9% | 2/0 (4.05s) |
| `oracle_#3` | `(224,254)` | 163 (99.8%) | 103.5 | 380 | 432 | 427 | 448 | 448 (`Close`) | 439 | 439 | 439 | -2.0% | 2/3 (4.10s) |
| `oracle_#4` | `(192,278)` | 162 (99.8%) | 109.0 | 332 | 377 | 433 | 422 | 433 (`Strong`) | 420 | 400 | 410 | -5.3% | 2/1 (6.60s) |
| `oracle_#5` | `(232,278)` | 160 (99.7%) | 106.7 | 352 | 399 | 437 | 458 | 458 (`Close`) | 362 | 408 | 385 | -15.8% | 2/1 (4.95s) |
| `old_passive_#1_(224,254)` | `(224,254)` | 163 (99.8%) | 103.5 | 380 | 432 | 427 | 448 | 448 (`Close`) | 439 | 439 | 439 | -2.0% | 2/3 (4.10s) |
| `median_p50_legal` | `(120,558)` | 96 (50.0%) | 72.5 | 430 | 443 | 436 | 446 | 446 (`Close`) | 422 | 472 | 447 | +0.3% | 0/2 (5.75s) |
| `poor_p10_legal` | `(40,606)` | 0 (10.0%) | 164.1 | 0 | 0 | 0 | 0 | 0 (`First`) | 0 | 0 | 0 | +0.0% | 0/0 (n/a) |
| `poor_p10_in_range` | `(88,182)` | 74 (21.5%) | 135.7 | 362 | 378 | 390 | 392 | 392 (`Close`) | 384 | 417 | 400 | +2.2% | 0/0 (n/a) |

---

## 3. Role Detail: `dart_jugg (4-2 Juggernaut)`

- **Infinite Stream**: 30s continuous [Ceramic, Lead] every 0.15s (200 bloons, R13 speed)
- **Spearman Rank Correlation (Oracle vs 30s Infinite Stream)**: All 30 spots (0–100th pct): `ρ_best = 0.1595`, `ρ_micro = 0.1519`, `ρ_static = 0.1551` | In-range (30 spots): `ρ_best = -0.0696`, `ρ_micro = -0.0834`
- **Sanity Invariants**: `can_place_static=true`, `in_bounds=true`, `terrain_png_land=true`, `cooldowns_enforced=true`, `no_oob_bloons=true`, `ace_no_teleport=true`, `jugg_no_bounce=true`
- Oracle #1 (336,454) achieves 1076 avg pops (-3.0% vs old_passive_#1_(432,558) at 1110); best of Top-5 is oracle_#1 (336,454) at 1076 avg pops (-3.0% vs anchor).
- Juggernaut pierce utilization (Top-5 avg): Best Static = 18.2/103 (17.6%), Micro = 16.3/103 (15.9%), peak single ball = 49 pierce; bounces_left=0 confirmed.
- Boundary proximity check: Top-5 spots within 16px of [min_x..max_x, min_y..max_y]: oracle_#2(456,486), oracle_#4(456,510) (all verified can_place_static=true & terrain_png=LAND).

| Spot | `(x, y)` | Oracle (Pct) | Dist | First Avg | Last Avg | Strong Avg | Close Avg | Best Static | Micro AI | Micro Sent | Micro Avg | Micro Gain | Pierce/Ball Static / Micro (Peak) | Switches (Min Gap) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `oracle_#1` | `(336,454)` | 493 (100.0%) | 31.9 | 651 | 1076 | 622 | 431 | 1076 (`Last`) | 793 | 1360 | 1076 | +0.0% | 22.2 / 22.2 (max 37) | 0/0 (n/a) |
| `oracle_#2` | `(456,486)` | 469 (100.0%) | 85.7 | 454 | 674 | 524 | 578 | 674 (`Last`) | 623 | 1159 | 891 | +32.2% | 15.3 / 19.2 (max 33) | 2/0 (4.05s) |
| `oracle_#3` | `(328,430)` | 468 (99.9%) | 36.3 | 558 | 834 | 548 | 506 | 834 (`Last`) | 561 | 1153 | 857 | +2.7% | 16.1 / 17.2 (max 27) | 2/0 (5.05s) |
| `oracle_#4` | `(456,510)` | 460 (99.9%) | 97.8 | 560 | 794 | 560 | 696 | 794 (`Last`) | 189 | 920 | 554 | -30.2% | 19.7 / 12.0 (max 49) | 1/5 (4.05s) |
| `oracle_#5` | `(400,478)` | 452 (99.8%) | 33.3 | 541 | 790 | 552 | 858 | 858 (`Close`) | 565 | 534 | 550 | -36.0% | 17.5 / 11.0 (max 36) | 1/2 (4.65s) |
| `old_passive_#1_(432,558)` | `(432,558)` | 436 (99.3%) | 105.3 | 593 | 1110 | 593 | 573 | 1110 (`Last`) | 1164 | 685 | 924 | -16.7% | 24.1 / 19.2 (max 32) | 0/7 (4.05s) |
| `median_p50_legal` | `(200,206)` | 301 (50.0%) | 106.6 | 324 | 486 | 304 | 532 | 532 (`Close`) | 555 | 466 | 510 | -4.0% | 9.2 / 9.5 (max 14) | 1/4 (4.05s) |
| `poor_p10_legal` | `(16,438)` | 198 (10.0%) | 106.2 | 468 | 467 | 484 | 240 | 484 (`Strong`) | 746 | 674 | 710 | +46.7% | 9.9 / 14.8 (max 22) | 0/2 (4.05s) |

---

## 3. Role Detail: `dart_smfc (2-4 SMFC)`

- **Infinite Stream**: 30s continuous [MOAB + 5x Ceramic] every 0.20s (25 MOABs + 125 Ceramics, R18, authentic SMFC ability)
- **Spearman Rank Correlation (Oracle vs 30s Infinite Stream)**: All 30 spots (0–100th pct): `ρ_best = 0.3000`, `ρ_micro = 0.3876`, `ρ_static = 0.2724` | In-range (30 spots): `ρ_best = 0.3000`, `ρ_micro = 0.3876`
- **Sanity Invariants**: `can_place_static=true`, `in_bounds=true`, `terrain_png_land=true`, `cooldowns_enforced=true`, `no_oob_bloons=true`, `ace_no_teleport=true`, `jugg_no_bounce=true`
- Oracle #1 (232,142) achieves 1369 avg pops (+1.8% vs old_passive_anchor_(224,254) at 1345); best of Top-5 is oracle_#1 (232,142) at 1369 avg pops (+1.8% vs anchor).
- Boundary proximity check: Zero Top-5 spots sit within 16px of map borders.

| Spot | `(x, y)` | Oracle (Pct) | Dist | First Avg | Last Avg | Strong Avg | Close Avg | Best Static | Micro AI | Micro Sent | Micro Avg | Micro Gain | Switches (Min Gap) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `oracle_#1` | `(232,142)` | 903 (100.0%) | 77.0 | 1208 | 1240 | 1284 | 1369 | 1369 (`Close`) | 1387 | 1331 | 1359 | -0.7% | 3/3 (4.05s) |
| `oracle_#2` | `(72,262)` | 897 (100.0%) | 55.1 | 1138 | 1137 | 1297 | 1204 | 1297 (`Strong`) | 1342 | 1338 | 1340 | +3.3% | 0/0 (n/a) |
| `oracle_#3` | `(96,230)` | 892 (99.9%) | 89.5 | 1065 | 1025 | 1277 | 1177 | 1277 (`Strong`) | 1321 | 1324 | 1322 | +3.6% | 0/0 (n/a) |
| `oracle_#4` | `(440,478)` | 885 (99.7%) | 67.9 | 1291 | 1126 | 1328 | 1258 | 1328 (`Strong`) | 1367 | 1331 | 1349 | +1.6% | 1/0 (n/a) |
| `oracle_#5` | `(416,470)` | 884 (99.7%) | 43.1 | 1302 | 1192 | 1330 | 1230 | 1330 (`Strong`) | 1322 | 1348 | 1335 | +0.4% | 2/2 (4.70s) |
| `old_passive_anchor_(224,254)` | `(224,254)` | 840 (77.8%) | 103.5 | 1162 | 1260 | 1290 | 1342 | 1342 (`Close`) | 1349 | 1341 | 1345 | +0.3% | 2/1 (4.05s) |
| `median_p50_legal` | `(368,198)` | 761 (50.0%) | 50.5 | 1243 | 1310 | 1316 | 1218 | 1316 (`Strong`) | 1377 | 1347 | 1362 | +3.5% | 0/0 (n/a) |
| `poor_p10_legal` | `(120,62)` | 554 (10.0%) | 212.8 | 1193 | 1198 | 1254 | 1262 | 1262 (`Close`) | 1300 | 1099 | 1200 | -4.9% | 1/1 (n/a) |

---

## 3. Role Detail: `ace_ods (1-3 ODS Ace)`

- **Infinite Stream**: 30s continuous [MOAB + 8x Rainbow] every 0.15s (23 MOABs + 177 Rainbows, R18)
- **Spearman Rank Correlation (Oracle vs 30s Infinite Stream)**: All 30 spots (0–100th pct): `ρ_best = 0.8941`, `ρ_micro = 0.8941`, `ρ_static = 0.9377` | In-range (30 spots): `ρ_best = 0.8941`, `ρ_micro = 0.8941`
- **Sanity Invariants**: `can_place_static=true`, `in_bounds=true`, `terrain_png_land=true`, `cooldowns_enforced=true`, `no_oob_bloons=true`, `ace_no_teleport=true`, `jugg_no_bounce=true`
- Oracle #1 (240,206) achieves 5961 avg pops (-4.5% vs old_passive_#1_W-center_(288,334) at 6242); best of Top-5 is oracle_#3 (376,238) at 6135 avg pops (-1.7% vs anchor).
- Ace kinematics: max plane step <= 6.75 px/tick (theoretical v*dt = 6.75 px); Top-5 avg offscreen time = 0.0% (max 0.0%).
- Boundary proximity check: Zero Top-5 spots sit within 16px of map borders.

| Spot | `(x, y)` | Oracle (Pct) | Dist | Circle Avg | Fig8 Avg | FigInf Avg | Best Static | Micro AI | Micro Sent | Micro Avg | Micro Gain | Switches (Min Gap) | Off-Screen % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `oracle_#1` | `(240,206)` | 1459 (100.0%) | 68.3 | 4358 | 4118 | 4264 | 4358 (`Circle`) | 6296 | 5626 | 5961 | +36.8% | 33/38 (0.25s) | 0.0% |
| `oracle_#2` | `(224,238)` | 1458 (100.0%) | 96.5 | 4358 | 4301 | 4552 | 4552 (`FigureInfinite`) | 6141 | 5437 | 5789 | +27.2% | 37/37 (0.25s) | 0.0% |
| `oracle_#3` | `(376,238)` | 1436 (99.9%) | 40.3 | 5776 | 5371 | 5204 | 5776 (`Circle`) | 6246 | 6024 | 6135 | +6.2% | 38/35 (0.25s) | 0.0% |
| `oracle_#4` | `(304,278)` | 1338 (99.6%) | 41.9 | 5458 | 5726 | 5464 | 5726 (`FigureEight`) | 6079 | 5937 | 6008 | +4.9% | 29/39 (0.25s) | 0.0% |
| `oracle_#5` | `(240,262)` | 1326 (99.6%) | 92.6 | 4812 | 4724 | 4884 | 4884 (`FigureInfinite`) | 6165 | 5856 | 6010 | +23.1% | 36/35 (0.25s) | 0.0% |
| `old_passive_#1_W-center_(288,334)` | `(288,334)` | 1098 (93.1%) | 64.7 | 5590 | 5628 | 5677 | 5677 (`FigureInfinite`) | 6240 | 6245 | 6242 | +10.0% | 35/33 (0.25s) | 0.0% |
| `median_p50_legal` | `(56,454)` | 741 (50.0%) | 81.5 | 3432 | 3148 | 3576 | 3576 (`FigureInfinite`) | 4491 | 5283 | 4887 | +36.7% | 29/27 (0.30s) | 2.8% |
| `poor_p10_legal` | `(280,622)` | 450 (10.0%) | 129.6 | 2131 | 2386 | 1902 | 2386 (`FigureEight`) | 3028 | 3177 | 3102 | +30.1% | 20/23 (0.25s) | 1.1% |

