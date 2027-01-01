# Phase-A Hard Red-Team & R35–R45 BRF/GZ Endurance Probe Report (`main_s16_search_v4`)

- **Target Champion:** [main_s16_search_v4.pt](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_phase2_v4/main_s16_search_v4.pt) (`decoupled_v1`, `dpq=1`, `ltc=1`, `map_summary_dim=48`, `sim2real=True`)
- **Runner Script:** [run_v4_redteam_and_endurance_probe.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_v4_redteam_and_endurance_probe.py)
- **Full Machine-Readable Summary:** [summary.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v4_redteam/summary.json) (Part 1 detail: [part1_endurance_probe.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v4_redteam/part1_endurance_probe.json), campaign log: [campaign.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v4_redteam/campaign.log))
- **Completed (UTC):** `2027-01-01T11:31:31Z` | **Total Wall Time:** `54m 18s` (`3257.8s`, `0` NaNs across all runs)
- **Disk Hygiene:** Pruned `16` intermediate files (`0.982 GB`), keeping ONLY `best.pt` for all 3 red-team exploiters (`33.04 GB` free on `C:`).

---

## Executive Verdict

Hard red-teaming **exposed two real, reproducible `> 68%` vulnerabilities** in `main_s16_search_v4` that were masked by the diluted 32-slot / `mode=28` multi-map graduation audit, AND pinned down the exact mechanistic root causes of `v4`'s zero-BRF / zero-GZ late-game ceiling:

1. **CRITICAL BREAKER #1 — `long4_endurance` (`u400`): `84.00%` (`168-0-32`, paired 95% CI `[78.5%, 89.0%]`, `0.00pp` seat skew) on 200g Long-4 R1 H2H (`max_ticks=42000`) & `60.31%` (`96-1-63`, paired CI `[53.1%, 67.5%]`) on 160g Long-4 cash-ready forks.**
   - In pure-R1 R35–R45 endurance matches, `v4` sells all its farms by R30 and relies exclusively on ~9.5 SMFC towers (`0.00` BRFs, `0.000` GZs, `1.3%` Ace). `long4_endurance` exploits this directly by scaling into **4-0/4-2 BRFs + Banks/BIAs + Aces** (`U400` pure-R1 `FkP=0.00`: `22–36` 4-0 BRFs/upd, `17–21` BIAs/upd, `30–129` Aces/upd) and crushing `v4` `84%` symmetrically on both seats (`84.0%` P0 / `84.0%` P1).
   - **Action for Search v5:** **PROMOTE [long4_endurance/best.pt](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_phase2_v4_redteam/long4_endurance/best.pt) into Search v5's sparring pool** as a high-priority Long-4 / endurance macro anchor (and raise Long-4 training horizon to `max_ticks=42000`!).
2. **CRITICAL BREAKER #2 — `off100_s3_rush` (`u400`): `71.75%` (`143-1-56`, paired 95% CI `[65.25%, 78.00%]`, `+4.50pp` skew, `avgR=13.93`, `0%` R18+) on 200g Offside H2H (`max_ticks=28000`).**
   - While `v4` survived the 32-slot `mode=28` `s3_rush` audit (`52.0%` 24m / `50.0%` Offside), giving `s3_rush` 100% dedicated `mode=0` (`512/512` envs) pure Offside optimization uncovered a clean **pure-R13/R14 no-farm rush line (`71.75%`, lower CI `65.25%`)**.
   - **Action for Search v5:** **PROMOTE [off100_s3_rush/best.pt](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_phase2_v4_redteam/off100_s3_rush/best.pt) into Search v5's Offside-pinned PFSP slots** with a permanent Offside rush floor.
3. **HELD SOLID — `off100_s1_main` (`u400`): `47.25%` (`94-1-105`, paired 95% CI `[41.50%, 53.01%]`, `-0.50pp` skew, `avgR=39.24`).**
   - Warm-starting from `v4` on Offside stays trapped in `v4`'s SMFC-only local equilibrium and cannot break `v4` (`< 50%` across all 4 iterates). **Do NOT add to Search v5's sparring pool.**
4. **SMOKING-GUN MECHANISTIC ROOT CAUSE OF `0.000` GZ & `0.00` R1-BRF (Block C):**
   - **GZ (`0-3 -> 0-4`) is a `-30.45`-logit `ptr_query_ace(verb=P2)` crater:** On Mondrian's 33 cash-ready `0-3` Ace states, Head-1 selects `UpgradeP2` at **`94.22%`**, yet `P(ptr = ace_03 | UpgradeP2)` is **`0.0000%`** because raw `tower_ptr_logits(verb=P2)` outputs **`-17.83`** for `ace_03` vs **`+4.75`** for legal `dart` (`-4.92` for `farm_sub`, `+16.40` for legal `farm_brf`). `ace_03` loses to a Dart Monkey in **33/33 (100%)** of legal states by a mean margin of **`-30.45` logits** (max `-20.47`). Simultaneously, critic `dV_net(0-3 -> 0-4 GZ)` is slightly negative (`-0.0059`, `36.4%` positive).
   - **BRF (`3-0 -> 4-0`) is a Head-1 `UpgradeP1` probability bottleneck (`0.44%`), NOT a pointer or critic bug:** Critic `dV_net(3-0 -> 4-0 BRF)` is strongly positive (`+0.0295`, 95% CI `[+0.0231, +0.0366]`, **`86.24%` positive**), Head-2 `P(ptr = 3-0 farm | UpgradeP1)` is **`96.33%`**, and once a `4-0` BRF exists, `P(4-x -> 4-2 BRF)` is **`80.43%` joint** (`p_ptr = 99.98%`).

---

## Part 1 — R35–R45 BRF/GZ Endurance Mirror & Human-Proxy Stress Probe (`max_ticks=42000`)

### Block A — Pure-R1 Mirror Matches (`192g`: `64g/map` × 3 Maps, `mode=0`, `max_ticks=42000`)

Every map runs `64` mirrored games (`128` `v4` player-games per map, `384` total) from Round 1 under full `sim2real` rules.

| Map | Games (P0 W-D-L) | AvgR | MaxR | % R30 / R35 / R40 | Peak 3-0+ | Peak 4-0 BRF | Peak 4-2 BRF | GZ Built / g | SMFC / g (Towers) | Ace % | Peak Cash (Mean / Max) | Harvested R30–42 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bloon_circles` | `64` (`27-11-26`) | `43.41` | `46` | `100.0% / 100.0% / 100.0%` | `1.383` | `0.000` | `0.000` | `0.000` | `70.53` (`10.39`) | `0.78%` | `$14,742 / $19,743` | `70` |
| `vortex` | `64` (`29-1-34`) | `40.56` | `46` | `96.9% / 96.9% / 96.9%` | `1.406` | `0.000` | `0.000` | `0.000` | `56.42` (`8.81`) | `1.56%` | `$14,472 / $22,725` | `70` |
| `mondrian` | `64` (`29-0-35`) | `40.05` | `42` | `95.3% / 95.3% / 95.3%` | `1.383` | `0.000` | `0.000` | `0.000` | `57.09` (`9.27`) | `1.56%` | `$14,367 / $17,153` | `60` |
| **Pooled** | **`192` (`384` player-g)** | **`41.34`** | **`46`** | **`97.4% / 97.4% / 97.4%`** | **`1.391`** | **`0.000`** | **`0.000`** | **`0.000`** | **`61.35` (`9.49`)** | **`1.30%`** | **`$14,527 / $22,725`** | **`200`** |

**Key Finding:** Pure-R1 `v4` mirrors routinely go deep into **R40–R46** (`97.4%` reach R40+) with **median peak cash `$14,903`** (`p90 = $15,618`), easily enough for BRFs (`$12,500`) and GZs (`$14,000`). Yet `v4` builds **zero 4-0/4-2 BRFs and zero GZs in all 384 player-games**, liquidating its `1.39` Republics before R30 to spam ~9.5 SMFC Dart Monkeys (`61.35` SMFC activations/game).

---

### Block B — Late-Game Fork Stress & Pre-R24 Human-Proxy Endurance (`192g`, `max_ticks=42000`)

#### Block B1 (`96g`): Cash-Ready Long-4 Forks (`multimap_long4_brf_gz_ready_train.btdbarch`, `vortex` + `mondrian`)

| Opponent (`mode`) | Scope | W-D-L | WR % | Wilson 95% CI | AvgR (MaxR) | % R30 / R35 / R40 | Peak 4-2 BRF (Net New) | GZ Built (Peak GZ) | SMFC / g | Peak Cash |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GrandmasterDfaBot (`21`)** | **48g pooled** | **`28-0-20`** | **`58.33%`** | **`[44.28, 71.15]`** | `26.40` (`32`) | `14.6% / 0.0% / 0.0%` | `0.354` (`+0.063`) | **`0.000`** (`0.042`) | `6.29` | `$17,285` |
| ↳ `vortex` | 24g | `10-0-14` | `41.67%` | `[24.47, 61.17]` | `26.17` (`30`) | `8.3% / 0.0% / 0.0%` | `0.333` (`+0.083`) | `0.000` (`0.083`) | `5.29` | `$17,637` |
| ↳ `mondrian` | 24g | `18-0-6` | `75.00%` | `[55.10, 88.00]` | `26.62` (`32`) | `20.8% / 0.0% / 0.0%` | `0.375` (`+0.042`) | `0.000` (`0.000`) | `7.29` | `$16,933` |
| **ProFarmBot (`5`)** | **48g pooled** | **`30-0-18`** | **`62.50%`** | **`[48.36, 74.78]`** | `31.02` (`42`) | `58.3% / 22.9% / 10.4%` | `0.396` (`+0.104`) | **`0.000`** (`0.042`) | `16.77` | `$17,395` |
| ↳ `vortex` | 24g | `13-0-11` | `54.17%` | `[35.07, 72.11]` | `31.88` (`42`) | `58.3% / 25.0% / 16.7%` | `0.375` (`+0.125`) | `0.000` (`0.083`) | `18.04` | `$18,028` |
| ↳ `mondrian` | 24g | `17-0-7` | `70.83%` | `[50.83, 85.09]` | `30.17` (`42`) | `58.3% / 20.8% / 4.2%` | `0.417` (`+0.083`) | `0.000` (`0.000`) | `15.50` | `$16,762` |

*Note:* All `0.042` `peak_gz` on `vortex` were pre-existing GZs inherited from the fork snapshot; `v4` constructed **`0.000` new GZs** across all `96` fork games (matching its `0.000` net-new GZs and `48.12%` WR vs `DfaReferenceBot` in the graduation diagnostics). On `vortex` vs `GrandmasterDfaBot`, `v4` actually loses (`41.67%`, `10-0-14`).

#### Block B2 (`96g`): Pure-R1 `bloon_circles` (`33.10` RBS) vs `GrandmasterDfaBot` (`mode=21`) with Pre-R24 Mask (`tm[:, 24:52] = False` if `round < 24`)

| Metric | Value |
| :--- | :--- |
| **W-D-L / WR % (Wilson 95% CI)** | **`96-0-0` / `100.00%`** (`[96.15%, 100.00%]`) |
| **End Round (Avg / Median / P90 / Max)** | `29.66` / `29.0` / `32.0` / `32` |
| **Survival Distribution** | `<R24: 0` \| `R24–29: 54 (56.25%)` \| **`R30–34: 42 (43.75%)`** \| `R35+: 0 (0.0%)` |
| **Late-Game Telemetry** | `peak_30_plus = 2.188`, **`peak_40_brf = 0.000`**, **`peak_42_brf = 0.000`**, **`gz_built = 0.000`**, `smfc = 11.01` (`1.10` towers), `ace_pct = 72.92%`, `peak_cash = $12,903` (max `$19,743`) |

**Key Finding:** Even when barred from all pre-R24 rushes, boosts, and spikes (`tm[:, 24:52] = False`), `v4` still sweeps `GrandmasterDfaBot` `96-0-0` on `bloon_circles` by killing GM in R24–R32 with ZOMG/BFB sends + SMFC defense — again without building a single BRF or GZ (despite placing Aces in `72.9%` of games).

---

### Block C — Policy Probabilities, Raw `tower_ptr_logits(verb=P2)`, & Critic `dV_net`

#### C1. Harvested Live R30–R42 Mirror States (`n=200`: `70` `bloon_circles`, `70` `vortex`, `60` `mondrian`)
- All `200` states had `cash >= $14,000` (`mean = $14,796`, rounds `30..40`, `critic V = 0.464 ± 0.171`).
- **Diagnostic Result:** `n_legal = 0` for `3-0->4-0 BRF`, `4-x->4-2 BRF`, and `0-3->0-4 GZ` across all 200 live R30–R40 mirror states (and across all 13 supplemental B2 R30–R32 states) because **`v4` had `0` farms and `0` `0-3` Aces remaining on its board by R30**! All `4,542` present towers across the 200 mirror states were Dart Monkeys, with `raw tower_ptr_logits(verb=P2)` averaging **`+28.89`** (`+27.60` on `2,988` legal P2 Dart slots).

#### C2. Mondrian Cash-Ready Fork Snapshots (`n=500`, `critic V = 0.598 ± 0.188`)

**Policy Action & Pointer Probabilities:**

| Upgrade Action | Legal States (`n`) | `P(type)` | `P(ptr \| type)` | Joint `P(type, ptr)` | `P(Wait1)` | Bottleneck Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`3-0 -> 4-0` BRF** (`UpgradeP1`) | `109` | **`0.442%`** | `96.325%` | **`0.421%`** | `0.512%` | **Head-1 type logit** (pointer & critic are healthy) |
| **`4-x -> 4-2` BRF** (`UpgradeP2`) | `30` | `80.447%` | `99.977%` | **`80.427%`** | `0.866%` | Healthy once a `4-0` BRF already exists |
| **`0-3 -> 0-4` GZ** (`UpgradeP2`) | `33` | **`94.224%`** | **`0.000%`** | **`0.000%`** | `0.179%` | **Head-2 `ptr_query_ace(verb=P2)` logit crater** |

**Raw `tower_ptr_logits(verb=P2)` Across Tower Classes (Mondrian 500 Snaps):**

| Tower Class | All 500 Snaps (Legal P2 Slots: `n`, Mean / Median `[Min, Max]`) | On `33` `ace_03`-Legal States (`n`, Mean / Median `[Min, Max]`) |
| :--- | :---: | :---: |
| **`ace_03`** (`0-3` Ace) | `33` \| **`-17.83`** / `-19.44` `[-20.59, -10.13]` | `33` \| **`-17.83`** / `-19.44` `[-20.59, -10.13]` |
| **`dart`** (Dart Monkey) | `3,602` \| **`+1.77`** / `+0.44` `[-7.33, +18.00]` | `266` \| **`+4.75`** / `+2.84` `[-0.37, +15.70]` |
| **`farm_sub`** (`p1 < 4` Farm) | `1,177` \| **`-9.39`** / `-9.81` `[-30.11, +4.65]` | `55` \| **`-4.92`** / `-4.69` `[-11.06, -1.98]` |
| **`farm_brf`** (`4-x` BRF) | `30` \| **`+16.40`** / `+17.61` `[+11.91, +21.92]` | `0` legal (`26` present: `+8.09` / `+7.97`) |

- **Exact `ace_03` Head-to-Head Margin on the 33 GZ-Legal States:** `logit(ace_03) - max(other legal P2 slot)` = **`-30.45` mean** (`-33.10` median, range `[-34.31, -20.47]`). `ace_03` is argmax in **`0 / 33` (`0.0%`)** of states; a **Dart Monkey wins 33/33 (100%)** of the time!

**Critic Counterfactual `dV_net` & `dV_gross` (Mondrian Cash-Ready States):**

| Counterfactual Upgrade | `n` | `dV_net` Mean | `dV_net` Bootstrap 95% CI | `dV_net` % Positive | `dV_gross` Mean (`% pos`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`3-0 -> 4-0` BRF** (`-$12,500`) | `109` | **`+0.02950`** | `[+0.02312, +0.03656]` | **`86.24%`** | `+0.03997` (`89.91%`) |
| **`0-3 -> 0-4` GZ** (`-$14,000`) | `33` | **`-0.00586`** | `[-0.01451, +0.00375]` | **`36.36%`** | `+0.00376` (`36.36%`) |

---

## Part 2 — Three Dedicated Hard `mode=0` (`512/512` Pure vs `v4`, ZERO Bots) `400u` Red-Team Exploiters

All three exploiters trained for `400` updates (`N=512`, `T=256`, `mode=0`, `--league-frac 1.0`, `0` bots, `0` shaping, `0` NaNs) exclusively against frozen `main_s16_search_v4.pt`.

### Summary Scorecard (Best Iterate & Search v5 Promotion Verdict)

| Red-Team Exploiter | Maps / `max_ticks` | Init (`dpq/ltc`) | Best Iter | Mirrored 200g WR % (W-D-L) | Paired 95% CI | Wilson 95% CI | Seat Skew | AvgR | Extra Eval | **Promote to v5 Pool (`>55%`)?** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`off100_s3_rush`** | Offside 100% / `28k` | `s18_rush_def` (`0/0`) | **`u400`** | **`71.75%`** (`143-1-56`) | `[65.25, 78.00]` | `[65.15, 77.53]` | `+4.50pp` | `13.93` | `0.0%` R18+ (`F=0` pure rush) | **YES — BREAKER (`71.75%`)** |
| **`off100_s1_main`** | Offside 100% / `28k` | `main_s16_v4` (`1/1`) | `u400` | `47.25%` (`94-1-105`) | `[41.50, 53.01]` | `[40.45, 54.16]` | `-0.50pp` | `39.24` | `96.5%` R25+ (SMFC mirror) | No (`< 50%`) |
| **`long4_endurance`** | Long-4 / `42k` | `main_s15_v3` (`1/1`) | **`u400`** | **`84.00%`** (`168-0-32`) | `[78.50, 89.00]` | `[78.29, 88.43]` | **`0.00pp`** | `38.42` | **160g Forks: `60.31%` (`96-1-63`)** | **YES — BREAKER (`84.00%`)** |

### Full Iterate Progression (`{u100, u200, u300, u400}` on `200g` Mirrored H2H vs `main_s16_search_v4`)

| Exploiter | Iterate | Games | W-D-L | WR % | Paired 95% CI | Wilson 95% CI | P0 / P1 WR % | Seat Skew | AvgR | R18+ / R25+ % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `off100_s3_rush` | `u100` | 200 | `43-0-157` | `21.50%` | `[15.50, 27.50]` | `[16.37, 27.70]` | `18.0 / 25.0` | `-7.00pp` | `16.41` | `34.0% / 1.5%` |
| `off100_s3_rush` | `u200` | 200 | `94-0-106` | `47.00%` | `[40.00, 54.00]` | `[40.20, 53.91]` | `48.0 / 46.0` | `+2.00pp` | `14.09` | `3.0% / 0.0%` |
| `off100_s3_rush` | `u300` | 200 | `127-0-73` | `63.50%` | `[57.00, 69.50]` | `[56.63, 69.86]` | `63.0 / 64.0` | `-1.00pp` | `13.97` | `0.0% / 0.0%` |
| **`off100_s3_rush`** | **`u400`** | **200** | **`143-1-56`** | **`71.75%`** | **`[65.25, 78.00]`** | **`[65.15, 77.53]`** | **`74.0 / 69.5`** | **`+4.50pp`** | **`13.93`** | **`0.0% / 0.0%`** |
| `off100_s1_main` | `u100` | 200 | `87-0-113` | `43.50%` | `[37.00, 50.00]` | `[36.82, 50.43]` | `48.0 / 39.0` | `+9.00pp` | `39.97` | `100.0% / 97.5%` |
| `off100_s1_main` | `u200` | 200 | `89-0-111` | `44.50%` | `[37.50, 51.50]` | `[37.78, 51.43]` | `43.0 / 46.0` | `-3.00pp` | `39.22` | `99.5% / 96.5%` |
| `off100_s1_main` | `u300` | 200 | `87-0-113` | `43.50%` | `[36.50, 50.50]` | `[36.82, 50.43]` | `43.0 / 44.0` | `-1.00pp` | `39.41` | `100.0% / 97.5%` |
| `off100_s1_main` | `u400` | 200 | `94-1-105` | `47.25%` | `[41.50, 53.01]` | `[40.45, 54.16]` | `47.0 / 47.5` | `-0.50pp` | `39.24` | `100.0% / 96.5%` |
| `long4_endurance` | `u100` | 200 | `118-2-80` | `59.50%` | `[52.50, 66.25]` | `[52.58, 66.06]` | `56.5 / 62.5` | `-6.00pp` | `40.05` | `99.5% / 93.0%` |
| `long4_endurance` | `u200` | 200 | `133-0-67` | `66.50%` | `[59.50, 73.00]` | `[59.70, 72.68]` | `71.0 / 62.0` | `+9.00pp` | `39.49` | `99.0% / 92.5%` |
| `long4_endurance` | `u300` | 200 | `161-0-39` | `80.50%` | `[74.00, 86.50]` | `[74.46, 85.39]` | `80.0 / 81.0` | `-1.00pp` | `40.55` | `100.0% / 96.5%` |
| **`long4_endurance`** | **`u400`** | **200** | **`168-0-32`** | **`84.00%`** | **`[78.50, 89.00]`** | **`[78.29, 88.43]`** | **`84.0 / 84.0`** | **`0.00pp`** | **`38.42`** | **`98.0% / 87.5%`** |

### `long4_endurance` (`u400`) on `160g` Mirrored Long-4 Cash-Ready Forks (`max_ticks=42000`)

Evaluated across `20` snapshots/map × `4` maps (`vortex`, `mondrian`, `race_track`, `marsh`) × `2` mirrored seats (`160g` total) from [multimap_long4_brf_gz_ready_train.btdbarch](file:///C:/Users/Chris/.t3/projects/btdneryx/data/fork_archives/multimap_long4_brf_gz_ready_train.btdbarch):

- **Result:** **`60.31%`** (`96-1-63`, paired 95% CI **`[53.12%, 67.50%]`**, Wilson CI `[52.58%, 67.57%]`, P0 `56.25%` / P1 `64.38%`, `seat_skew = -8.13pp`).
- **Endurance Depth:** `avgR = 36.17`, `maxR = 46`, `% reaching R30 / R35 / R40 = 65.0% / 63.1% / 63.1%`.
- **Head-to-Head Late-Game Macro Comparison (160g Fork H2H):**

| Side | Peak 4-0 BRF | Peak 4-2 BRF | Net-New 4-2 BRF | GZ Built / g | Peak GZ / g | SMFC / g | Ace % | Mean Peak Cash |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`long4_endurance` (`u400`)** | **`0.544`** | **`0.494`** | **`+0.169`** | **`0.025`** | **`0.056`** | `39.31` | `100.0%` | **`$18,068`** |
| `main_s16_search_v4` | `0.469` | `0.456` | `+0.131` | `0.000` | `0.031` | `42.59` | `100.0%` | `$16,362` |

- **Pure-R1 Training Telemetry Confirmation ([train_long4_endurance.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v4_redteam/train_long4_endurance.log)):** Even after fork probability annealed completely to **`FkP = 0.00`** (`u250..400`), `long4_endurance` maintained aggressive pure-R1 late-game farming (`U390..400`: `355–376` farms placed/upd, `22–36` **4-0 BRFs/upd**, `33–34` Banks, `17–21` BIAs, `30–109` Aces/upd) while `v4` remained stuck on `0.00` BRFs and `0.000` GZs.

---

## Saved Red-Team Checkpoints & Actionable Recommendations for Search v5

### Saved Artifacts
- [off100_s3_rush/best.pt](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_phase2_v4_redteam/off100_s3_rush/best.pt) (`u400`, **`71.75%`** Offside R13/R14 rush breaker — **ADD TO SEARCH v5 POOL**)
- [long4_endurance/best.pt](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_phase2_v4_redteam/long4_endurance/best.pt) (`u400`, **`84.00%`** Long-4 R1 BRF/BIA/Ace endurance breaker & **`60.31%`** Long-4 cash-ready fork breaker — **ADD TO SEARCH v5 POOL**)
- [off100_s1_main/best.pt](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_phase2_v4_redteam/off100_s1_main/best.pt) (`u400`, `47.25%` Offside — retained for archival reference; do NOT add to Search v5 sparring pool)

### Concrete Search v5 Engineering Takeaways
1. **Sparring Pool Upgrade:** Add BOTH `long4_endurance` (`84.00%`) and `off100_s3_rush` (`71.75%`) into Search v5's sparring pool (pinning `off100_s3_rush` in Offside PFSP slots and weighting `long4_endurance` heavily on Long-4 / multi-map slots).
2. **Raise Long-Map Training Horizon:** Train Search v5 (or Long-4 slots) with `max_ticks=42000` so pure-R1 BRF/BIA/GZ compounding actually pays off in R35–R45 endurance games instead of truncating at `28000`.
3. **Unblock the `-30.45`-Logit `ptr_query_ace(verb=P2)` Crater & `0.44%` Head-1 `3-0 -> 4-0` Bottleneck:**
   - Pure PPO alone on `main_s16_search_v4` cannot recover `P(ace_03 | UpgradeP2)` from `exp(-30.45) ≈ 6e-14` via on-policy sampling! Fixing GZ in Search v5 requires either: (a) Counterfactual Search explicitly probing `UpgradeP2` on legal `0-3` Ace slots + `UpgradeP1` on legal `3-0` Farm slots (`--force-macro-probe` extended to pointer-level GZ & BRF candidates), and/or (b) surgically re-centering/re-initializing `ptr_query_ace` (or adding a small pointer-level exploration floor / logit temperature clamp during search distillation) so `ace_03` escapes the `-17.83` dead zone.
