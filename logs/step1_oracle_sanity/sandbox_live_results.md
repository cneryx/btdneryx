# Live BTDB1 v6.24 Sandbox Mode — Offside Oracle Spot Verification Report

## 1. Execution & Audit Certification
- **Environment**: Live `Bloons TD Battles` v6.24 Steam client (`2498x1405` 16:9 viewport), **Offside Sandbox Mode** (mirrored right pitch `RIGHT_PITCH_UV`, canonical `480×640` transform `x_pitch = 480 - cx`).
- **Safety**: Pure OS screen capture (`WindowCapture`) + Win32 `SendInput`; strictly inside Sandbox Mode (verified `_is_sandbox_ingame()` before every click; zero Arena/Battle/Quit clicks; global `F9` / top-left corner kill switch active).
- **100% Visual & OCR Audit**: All **33 / 33** trials verified with:
  - **33/33 exact Sell prices** (`$788` for `0-3` Triple Darts, `$2528` for `4-2` Juggernaut, `$4160` for `1-3` ODS Ace).
  - **33/33 exact target / Ace flight-path icons** (`First`/`Close`/`Last`, `O Path` [ar=0.96], `∞ Path` [ar=1.67], `8 Path` [ar=0.60]).
  - **33/33 high-confidence pop readings** (`conf = 0.94–0.99`), spot-checked visually against saved crops in `logs/step1_oracle_sanity/live_crops/`.
- **Note on Live vs Sim Streams**: Real Sandbox Mode sends bloons strictly along Offside's **AI path** (`(480,272) → W → (0,334)`), using finite dense bursts (`36` Rainbow+Yellow for `dart_trip`, `30` Ceramic+Lead for `dart_jugg`, `28` MOAB+Rainbow for `ace_ods`), whereas `spot_stress_test.md` simulated `30s` infinite streams averaged over **AI + Sent** paths (where Sent runs in the exact reverse direction). Relative spot rankings and targeting/path patterns are directly comparable.

---

## 2. Role-by-Role Live BTDB1 v6.24 vs `btdb-sim` Comparison

### A. `dart_trip` (`0-3` Triple Darts) — Dense Rainbow + Yellow Stream (`36` bloons)

| Spot | Canonical `(x,y)` | Track Dist | Live `First` | Live `Close` | Live `Micro` | **Live Best (Rank)** | Sim Best Static (`spot_stress_test.md`) | Sim Micro Avg |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `trip_oracle_3` (Old Passive #1) | `(224,254)` | 103.5 px | 99 | 98 | **100** | **100 (#1)** | 448 (`Close`, #3) | 439 |
| `trip_oracle_2` | `(248,334)` | 53.4 px | **98** | 97 | 94 | **98 (#2)** | **465** (`Close`, #1) | **461** |
| `trip_median` (p50 anchor) | `(120,558)` | 72.5 px | 85 | 83 | **86** | **86 (#3)** | 446 (`Close`, #4) | 447 |
| `trip_oracle_1` | `(200,230)` | 114.6 px | 58 | **59** | **59** | **59 (#4)** | 451 (`Close`, #2) | 451 |

- **Validated**: Oracle `#2 (248,334)` (`98` pops) and `#3 (224,254)` (`100` pops) cleanly outperform the median anchor `(120,558)` (`86` pops) by **`+14%` to `+16%`**.
- **Sim-vs-Real Discrepancy #1 (Edge-of-Range Falloff)**: `trip_oracle_1 (200,230)` sits at `114.6 px` from track center (near the outer edge of `0-3` Dart's `129 px` range) and dropped from Sim `#2` (`451`) to **Live `#4` (`59` pops, `-41%` vs `#1`)**. Real BTDB1 `0-3` Triple Darts appears to lose substantial chord coverage and/or spread-dart hit efficiency near max range (`dist > 110 px`) compared to `btdb-sim`.

---

### B. `dart_jugg` (`4-2` Juggernaut) — Dense Ceramic + Lead Stream (`30` bloons)

| Spot | Canonical `(x,y)` | Track Dist | Live `Last` | Live `First` | Live `Micro` | **Live Best (Rank)** | Sim Best Static (AI+Sent) | Sim Micro Avg |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `jugg_oracle_1` | `(336,454)` | 31.9 px | 299 | **358** | 253 | **358 (#1)** | 1076 (`Last`, #2) | **1076 (#1)** |
| `jugg_old_passive` | `(432,558)` | 105.3 px | **277** | 149 | 254 | **277 (#2)** | **1110** (`Last`, #1) | 924 (#2) |
| `jugg_oracle_2` | `(456,486)` | 85.7 px | 179 | **275** | 204 | **275 (#3)** | 674 (`Last`, #3) | 891 (#3) |

- **Validated (Exact 3/3 Ranking Match!)**: `jugg_oracle_1 (336,454)` is the **decisive #1 Juggernaut spot in real BTDB1 v6.24**, beating `jugg_old_passive (432,558)` by **`+29.2%` overall (`358` vs `277`)** and **`+7.9%` even on `Last` alone (`299` vs `277`)**.
- **Directional Targeting Insight**: On real Sandbox's AI-only path, `First` outperformed `Last` at `(336,454)` (`358` vs `299`) and `(456,486)` (`275` vs `179`), whereas `Last` crushed `First` at `(432,558)` (`277` vs `149`). This aligns with `spot_stress_test.md`'s asymmetric AI vs Sent scores (Sent traverses the same straightaways in reverse, swapping `First` ↔ `Last`). Blind 3s target cycling (`micro_target`) underperformed the best static alignment on all three spots.

---

### C. `ace_ods` (`1-3` Operation: Dart Storm) — Dense MOAB + Rainbow Stream (`28` bloons)

| Spot | Canonical `(x,y)` | Track Dist | Live `Circle (O)` | Live `FigInf (∞)` | Live `Fig8 (8)` | Live `Micro` | **Live Best (Rank)** | Sim Best Static | Sim Micro Avg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ace_old_passive` (W-Center) | `(288,334)` | 64.7 px | 913 | 797 | **1013** | 769 | **1013 (#1)** | **5677** (`FigInf`, #1) | **6242 (#1)** |
| `ace_oracle_2` | `(224,238)` | 96.5 px | 924 | 757 | 882 | **1008** | **1008 (#2)** | 4552 (`FigInf`, #2) | 5789 (#3) |
| `ace_oracle_1` | `(240,206)` | 68.3 px | 783 | 702 | **791** | 731 | **791 (#3)** | 4358 (`Circle`, #3) | 5961 (#2) |

- **Validated (Exact 3/3 Static Ranking Match!)**: Both real BTDB1 v6.24 and `btdb-sim`'s 30s static stress-test rank the three Ace spots identically: **`(288,334)` > `(224,238)` > `(240,206)`**.
- **Sim-vs-Real Discrepancy #2 (Ace Oracle #1 & Path Orientation)**:
  1. `ace_oracle_1 (240,206)` trailed both W-Center `(288,334)` (`-21.9%`) and `(224,238)` (`-21.5%`) in real BTDB1, matching the stress-test warning that the micro-aware oracle over-scored `(240,206)` relative to W-Center `(288,334)`.
  2. **Vertical `8 Path` vs Horizontal `∞ Path`**: In real BTDB1 v6.24, **`Figure Eight (8 Path)` and `Circle (O Path)` beat `Figure Infinite (∞ Path)` on all 3 spots** (`791/882/1013` and `783/924/913` vs `702/757/797`), whereas `btdb-sim` preferred `Figure Infinite` at `(288,334)` and `(224,238)`. Because Offside is vertically elongated (`480×640`), real BTDB1's vertical `8 Path` stays over both the upper diagonal and lower W while horizontal `∞ Path` wastes time near the empty side walls — worth auditing `FigureEight` vs `FigureInfinite` axes/radii in `btdb-sim`.
  3. **Ace Micro**: Rapid path oscillation boosted `(224,238)` by **`+9.1%` (`1008` vs `924` best static)**, virtually tying W-Center's static peak (`1013`), while blind 0.45s oscillation hurt `(288,334)` (`769` vs `1013`) and `(240,206)` (`731` vs `791`) — confirming real Ace micro must be bloon-position-aware rather than metronomic.

---

## 3. Full 33-Trial Raw Live Sandbox Log

| Role | Spot | Canonical `(x,y)` | Upg | Sell Audit | Mode | Pops | OCR Conf | Switches | Inspector Crop |
|---|---|---|---:|---:|---|---:|---:|---:|---|
| `dart_trip` | `trip_oracle_1` | `(200,230)` | `0-3` | `$788` | `static_first` | **58** | 0.94 | 0 | `dart_trip__trip_oracle_1__static_first__r0.png` |
| `dart_trip` | `trip_oracle_1` | `(200,230)` | `0-3` | `$788` | `static_close` | **59** | 0.98 | 0 | `dart_trip__trip_oracle_1__static_close__r0.png` |
| `dart_trip` | `trip_oracle_1` | `(200,230)` | `0-3` | `$788` | `micro_target` | **59** | 0.98 | 3 | `dart_trip__trip_oracle_1__micro_target__r0.png` |
| `dart_trip` | `trip_oracle_2` | `(248,334)` | `0-3` | `$788` | `static_first` | **98** | 0.98 | 0 | `dart_trip__trip_oracle_2__static_first__r0.png` |
| `dart_trip` | `trip_oracle_2` | `(248,334)` | `0-3` | `$788` | `static_close` | **97** | 0.98 | 0 | `dart_trip__trip_oracle_2__static_close__r0.png` |
| `dart_trip` | `trip_oracle_2` | `(248,334)` | `0-3` | `$788` | `micro_target` | **94** | 0.99 | 4 | `dart_trip__trip_oracle_2__micro_target__r0.png` |
| `dart_trip` | `trip_oracle_3` | `(224,254)` | `0-3` | `$788` | `static_first` | **99** | 0.97 | 0 | `dart_trip__trip_oracle_3__static_first__r0.png` |
| `dart_trip` | `trip_oracle_3` | `(224,254)` | `0-3` | `$788` | `static_close` | **98** | 0.98 | 0 | `dart_trip__trip_oracle_3__static_close__r0.png` |
| `dart_trip` | `trip_oracle_3` | `(224,254)` | `0-3` | `$788` | `micro_target` | **100** | 0.97 | 4 | `dart_trip__trip_oracle_3__micro_target__r0.png` |
| `dart_trip` | `trip_median` | `(120,558)` | `0-3` | `$788` | `static_first` | **85** | 0.97 | 0 | `dart_trip__trip_median__static_first__r0.png` |
| `dart_trip` | `trip_median` | `(120,558)` | `0-3` | `$788` | `static_close` | **83** | 0.94 | 0 | `dart_trip__trip_median__static_close__r0.png` |
| `dart_trip` | `trip_median` | `(120,558)` | `0-3` | `$788` | `micro_target` | **86** | 0.99 | 4 | `dart_trip__trip_median__micro_target__r0.png` |
| `dart_jugg` | `jugg_oracle_1` | `(336,454)` | `4-2` | `$2528` | `static_last` | **299** | 0.98 | 0 | `dart_jugg__jugg_oracle_1__static_last__r0.png` |
| `dart_jugg` | `jugg_oracle_1` | `(336,454)` | `4-2` | `$2528` | `static_first` | **358** | 0.95 | 0 | `dart_jugg__jugg_oracle_1__static_first__r0.png` |
| `dart_jugg` | `jugg_oracle_1` | `(336,454)` | `4-2` | `$2528` | `micro_target` | **253** | 0.95 | 5 | `dart_jugg__jugg_oracle_1__micro_target__r0.png` |
| `dart_jugg` | `jugg_oracle_2` | `(456,486)` | `4-2` | `$2528` | `static_last` | **179** | 0.97 | 0 | `dart_jugg__jugg_oracle_2__static_last__r0.png` |
| `dart_jugg` | `jugg_oracle_2` | `(456,486)` | `4-2` | `$2528` | `static_first` | **275** | 0.96 | 0 | `dart_jugg__jugg_oracle_2__static_first__r0.png` |
| `dart_jugg` | `jugg_oracle_2` | `(456,486)` | `4-2` | `$2528` | `micro_target` | **204** | 0.99 | 4 | `dart_jugg__jugg_oracle_2__micro_target__r0.png` |
| `dart_jugg` | `jugg_old_passive` | `(432,558)` | `4-2` | `$2528` | `static_last` | **277** | 0.95 | 0 | `dart_jugg__jugg_old_passive__static_last__r0.png` |
| `dart_jugg` | `jugg_old_passive` | `(432,558)` | `4-2` | `$2528` | `static_first` | **149** | 0.95 | 0 | `dart_jugg__jugg_old_passive__static_first__r0.png` |
| `dart_jugg` | `jugg_old_passive` | `(432,558)` | `4-2` | `$2528` | `micro_target` | **254** | 0.98 | 4 | `dart_jugg__jugg_old_passive__micro_target__r0.png` |
| `ace_ods` | `ace_oracle_1` | `(240,206)` | `1-3` | `$4160` | `static_circle` | **783** | 0.97 | 0 | `ace_ods__ace_oracle_1__static_circle__r0.png` |
| `ace_ods` | `ace_oracle_1` | `(240,206)` | `1-3` | `$4160` | `static_figinf` | **702** | 0.97 | 0 | `ace_ods__ace_oracle_1__static_figinf__r0.png` |
| `ace_ods` | `ace_oracle_1` | `(240,206)` | `1-3` | `$4160` | `static_fig8` | **791** | 0.95 | 0 | `ace_ods__ace_oracle_1__static_fig8__r0.png` |
| `ace_ods` | `ace_oracle_1` | `(240,206)` | `1-3` | `$4160` | `micro_path` | **731** | 0.95 | 37 | `ace_ods__ace_oracle_1__micro_path__r0.png` |
| `ace_ods` | `ace_oracle_2` | `(224,238)` | `1-3` | `$4160` | `static_circle` | **924** | 0.97 | 0 | `ace_ods__ace_oracle_2__static_circle__r0.png` |
| `ace_ods` | `ace_oracle_2` | `(224,238)` | `1-3` | `$4160` | `static_figinf` | **757** | 0.96 | 0 | `ace_ods__ace_oracle_2__static_figinf__r0.png` |
| `ace_ods` | `ace_oracle_2` | `(224,238)` | `1-3` | `$4160` | `static_fig8` | **882** | 0.98 | 0 | `ace_ods__ace_oracle_2__static_fig8__r0.png` |
| `ace_ods` | `ace_oracle_2` | `(224,238)` | `1-3` | `$4160` | `micro_path` | **1008** | 0.99 | 34 | `ace_ods__ace_oracle_2__micro_path__r0.png` |
| `ace_ods` | `ace_old_passive` | `(288,334)` | `1-3` | `$4160` | `static_circle` | **913** | 0.98 | 0 | `ace_ods__ace_old_passive__static_circle__r0.png` |
| `ace_ods` | `ace_old_passive` | `(288,334)` | `1-3` | `$4160` | `static_figinf` | **797** | 0.97 | 0 | `ace_ods__ace_old_passive__static_figinf__r0.png` |
| `ace_ods` | `ace_old_passive` | `(288,334)` | `1-3` | `$4160` | `static_fig8` | **1013** | 0.99 | 0 | `ace_ods__ace_old_passive__static_fig8__r0.png` |
| `ace_ods` | `ace_old_passive` | `(288,334)` | `1-3` | `$4160` | `micro_path` | **769** | 0.95 | 35 | `ace_ods__ace_old_passive__micro_path__r0.png` |
