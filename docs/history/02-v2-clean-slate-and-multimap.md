# Chapter 2 — v2 Clean-Slate & v3 Multi-Map Foundations (Dec 14–17, 2026)

*Covers main thread positions `3,001–6,000` (`2026-12-14T23:25Z` → `2026-12-17T00:11Z`).*

---

## 1. Matches 9–10 & Projectile Child Re-Hit Fix (`pos 3004–3250`)

- **Match 9 (`DVOXCCR`, `C36B` Old School):** Reached **R11 (`3m 47s`)** with 0 placement rollbacks, Page 2 `SpacedLeads` worked, pushed opponent to `68` lives before `lives_p1` OCR clipped `68→8`. Fixed with 4-frame debounce + 3-frame auto-heal.
- **Match 10 (`DVOXDMU`):** Lost R7 (`0v27`) holding solo `Z2` `4-0` Juggernaut + `$1,237`.
- **Major Physics Fix — Projectile Child Re-Hit Bug (`bloon.rs`, `state.rs`):** Multi-pierce projectiles (Juggernaut/Spike-o-pult) re-hit popped child bloons every tick (**`5×–47×` damage/shot**) because popped children received a new ID absent from `hit_ids`. Fixed child-ID inheritance + sibling `hit_ids` marking (`34/34` Rust tests pass).
  - Solo `Z2` `4-0` Juggernaut vs AgroBot: R5 `150→84` (vs real `89–101`); R6–R7 `150→dies` (matching real Matches 5 & 10). Prompted clean-slate v2 retraining.
- **+91.3% Training Speedup:** 20 Hz physics (`frame_skip=5`, `DT=0.05s`, 4 Hz decisions), single-launch fused shifted GRU, removed WDDM async contention → **`1.203M SPS` bench / `1.278M` peak (`1.407M` peak in pure SP)**.

---

## 2. Clean-Slate v2: Old School (`C1–C5`) & Boosts-Only (`C1–C25`) (`pos 3250–4394`)

### v2 Old School (`512/384`, `data_oldschool/`, `6.4B` steps)
- `bc_profarm_v2.pt` (`25.6s`, `99.9%` acc / `99.1%` non-Noop) → **C1** (`1.023M SPS`, `100.0%` mean WR) → **Exp #1** (BC warm-start stalled `0%`; self-init hit `99.2%` peak) → **C2** (`87.9%`) → **Exp #2** (`100%` peak) → **C3** (`1.407M SPS`, `96.2%` 7-bench mean, `4× 0-3` + `2× 0-2` Aces) → hardened `ProFarmBot v7/v7.1` → **C4** (`83.3%`) → **Exp #4** (`63.2%`) → **C5** (`81.5%`, **`100%` `ProFv7.1`**).
- **Pivot:** Zero-boost Old School strongly rewarded 0-Farm R10–R11 eco/Lead races; pivoted to **Boosts-Only**.

### v2 Boosts-Only (`768/512`, `3.21M` params, `data/`, `±15%` s2r)
- Sizing bench (RTX 5070): chose **`768/512`** (`~0.93M SPS`) over `512/384` (`1.13M`), `1024/512` (`0.83M`), `1024/768` (`0.70M`); stayed at **4 Hz**.
- **C1–C8 (`11.73B` steps):**
  - `C1`: `99.2%` (`96.9%` vs legacy 28B C34). `Exp #1`: `--fresh-schedule --lr 1.8e-4` collapsed (`0%`, `ent=0.02`); relaunched `--lr 6e-5 --clip-coef 0.15` → **`100.0%`**.
  - `C2`: `99.5%` (`382–2`). `C3`: `91.5%`. `C4`: `76.0%`. `Exp #4` (`v2_boosts_768_e4.pt`): `98.5%` peak vs B4. `C5`: `65.7%`.
  - `Exp #5` (single-basin `Self`-only): peaked `45.0%` → **discarded**.
  - **C6** (from `B_Exp4`): `81.3%` Mean11, zero losing matchups.
  - **Multi-Basin Exploiter Breakthrough (user idea) — C7:** Admitted `3/3` exploiters (`Exp6_Self 98.4%`, `Exp6_E2 98.4%`, `Exp6_B2 87.5%`). Largest jump of project: **`+31.0%` Mean11 (`54.2% → 85.2%`)**, `92.2%` vs E2!
  - **`ProFarmBot v8/v8.1`** crushed B6 `93.8%` / B7 `71.9%`. **C8** (`Exp7_Farm` drifted to base-Dart swarm cheese; `Exp7_E6Self` `94%` `ProF8.1`): `72.4%` Mean11, `97%` `ProF8.1`, unlearned wasted `$310` `3-0→3-2` Spike-o-pult upgrade!
- **Autonomous Overnight Marathon `C9–C25` (`scripts/overnight_boosts_768.py`, `7h 53m` for `C11–C25`):**
  - User added **`--exploiter-stop-wr 90.0 --exploiter-stop-streak 2`** (`~31.5 min/cycle` avg).
  - Key breakthroughs: **`C13`** (`Exp13_W1__b6_e2_768`, **`4.09 Farms/g`**, `80.3%` vs `44.6%`), **`C17`** (`86.8%` vs `42.8%`, all `≥78.1%`), **`C21`** (rediscovered **`4.36 Farms/g`** from 0-Farm seed!), and **`C25`** (**4th straight undefeated champion, `84.8%` vs `48.4%`, all matchups `≥68.8%`**, `100%` `ProF8`/Agro).
- **Dashboard (`tools/training_dashboard.py`, `dashboard.bat`):** Multi-run HTTP dashboard (`127.0.0.1:8765`, `2.0s` JSON flush, `ThreadingHTTPServer` ignoring Windows `WinError 10053`).
- **Git commits:** `2462da8`, `97dda3b`, `51f52e2`.

---

## 3. v3 Multi-Map Architecture, 17 Towers & 12 Calibrated Maps (`pos 4524–5521`)

- **Phase 1 Multi-Map Engine:** `OffsideMap → BattleMap` (multi-lane `ai_paths`/`sent_paths`, `2px` empirical terrain PNG + Felzenszwalb Euclidean clearance LUT, `16` Dart / `4` Ace / `16` Farm geometric slots, `V3_OBS_DIM=1002`), **`UniversalDFAGruPolicy`** (`768→512` GRU + `128`-dim dot-product Zone Pointer Head, `3.45M` params). Fixed initial Pointer-Head NaN. `36/36` Rust tests pass.
- **Phase 2 — 17/22 Meta Opponent Towers (`data/towers_extra.toml`, ~95% of meta):**
  - Wave 1 (9 towers): Ninja, Wizard, Tack, Buccaneer, Sub, Bomb, Mortar, Ice, Village + `NFI`, `TFW`, `BFW`, `NFM` (`mode=6..=10`).
  - Wave 2 (5 towers): COBRA, Heli Pilot, Boomerang, Super Monkey, Spike Factory + `CBM`, `HFI`, `BFS`, `NIV`, `HIV` (`mode=11..=15`). Fixed COBRA `Offensive Push` (R17 MOAB / R19 BFB). `51/51` Rust tests pass.
- **WDDM VRAM Spill Fix (`~30k → 266.4k SPS`, ~8.9× speedup):**
  - Fixed Pointer-Head activation explosion (`3.50 GB → 0.24 GB`, `_ChunkedPointerLogits`), CUDA Graph warmup leak (`5.40 GB → 0.00 GB`, `empty_cache()`), zero-copy buffer aliasing (`-1.44 GB`), and bounded 24-slot BF16 LRU `league_cache` (`6.55 GB → 0.16 GB`). Peak VRAM `3.90 GB` PyTorch / `6.02 GB` driver.
- **Parallel Optimization Thread (`Optimize v3 Training Pipeline (+80% Efficiency)`):**
  - Map-Table Pointer Head + compact P1 obs (`V3Compact`, `<= 6.56e-07` diff): 44-map Sync **`404k–406k SPS`**, Async **`445k–463k SPS`**.
- **12 Real BTDB1 Maps Calibrated (`scripts/calibrate_map.py`, `auto_calibrate_maps.py`):**
  - Replaced `dxcam` lag (`92–108ms`) with Win32 **`BitBlt` + `150ms` settle** (`24/24 = 100%` 4px stress test); switched dock clicks to layout-independent `1/2/3` hotkeys & `Esc` cancel; Wizard cash-OCR + sell-value verify; checkpoint/resume (`calibration/cache/`); `--edges-only`; offline `sent_lanes` for split-path maps (`indoor_pools`, `ink_blot`, `a_game`, `zen_garden`).
  - **Refused `BTDToolbox` `data.jet` decryption** to keep calibration 100% legitimate via screen capture; user also rejected hand-fed tactical zones so geometry stays discovered.

---

## 4. v3 Multi-Map League (`C1–C9`), Live Test & `v3_zerobc_diag` (`pos 5525–6000`)

- **Stage 2 (`v3_stage2_multiloadout.pt`, `3.14B` steps, `393.6k SPS`):** Meta avg `97.3%`, Offside cross-play `52.1%` vs `v2_c25` / `12.5%` vs `v2_c13`.
- **Stage 3 Cycles 1–9:**
  - `C1–C4` climbed (`v2_c25` peak `87.5%` on C2; `v2_c13` peak `62.5%` on C3; meta `96.4%–99.6%`).
  - `C5–C7` plateaued in RPS loops (`0/3` exploiters admitted on C6–C7). Diagnosed: (1) alphabetical `pool[-12:]` scouting dropped all `league_exploiter_*` & early champs; (2) `37.5%` wasted on solved R3–R6 bots; (3) cold-AdamW collapse (`lr=2.5e-4`, 0 warmup) + `ent=0.005–0.006` blowup; (4) `--async-ppo` 1-upd lag hurt sharp exploiters.
  - Fixed with `build_scout_pool`, `mode=10` `87.5%` PFSP / `12.5%` bots, `--lr-warmup-updates`, `ent=0.0015–0.0025`, and Sync PPO (`3072/mb4`: `424k–438k SPS` main, `555k` exploiter; discovered **~10 GB WDDM spill cliff**).
  - `C8`: `87.5%` `v2_c25`, `52.1%` `v2_c13`, `62.5%` `c7`. `C9`: `60.4%` `c8`, `39.6%` `v2_c13`. **User stopped C10** and requested live test.
- **Live Private Match Post-Mortem (`logs/v3_c8_private_live.log`):**
  - `v3_multimap_c8.pt` won against trolling opponent **but played awful degenerate cheese**: 16 `0-0` Darts by R4, `TowerBoost` on R1 (`T=20.8s`), **0 Farms, 0 Aces**, 1 `UpgDart_P1` all game, leaked to 9 lives R12.
  - **Root-cause audit:** `v3_pretrain_synth.pt` was *born* 0-Farm Dart-spam on Day 1 (and `v2_c25` had also drifted there, unlike `v1 c36b` & `v2 c13`).
  - **6 sim/bot loopholes closed:** grouped sends `1.7×–2.1×` too fast (`data/sends.toml`), `cooldown_s > 2.0` wrongly catching Spaced Pinks/Blacks/Whites (`→ >= 5.0`), pregame TowerBoost cooldown tick, `0-0` Dart too strong (`1050→780`, `7.5→5.5`), false `can_lead` on `3-0` Spike-o-pult, and `ProFarmBot`/split-lane openings. `v3_c8` vs `ProFarmBot` collapsed **`91.7% → 8.3%`**!
- **Zero-BC Pure-RL Diagnostic (`v3_zerobc_diag`, `1,300` upd, `511M` steps, `--balanced-init`):**
  - `--balanced-init` fixed Pointer-Head collapse (`ptr_gain 0.50 → 0.76`) and unlocked `PlaceFarm` (`2.02–2.15/g`), **but `UpgFarm_P1 ≈ 0.00`**, every Farm immediately sold, **`70–82` Dart buy/sells per game**, and **`0.0%` zero-shot vs `NFI`**.
  - **Decision:** Pivoted to **Light BC Warmstart → Pure Zero-Shaping RL**.

---

## Key Dead Ends in Chapter 2
- Legacy `C1–C36B` (child re-hit bug); BC-seeded Old School Exp #1 (`0%`); Old School high-ent Exp #3A.
- `768/512` Exp #1 cold AdamW `--lr 1.8e-4` (`0%`); single-basin Exp #5 (`45%`).
- `dxcam` at `56–85ms` settle & concurrent GPU training during calibration (period-4 aliasing); sprite-diff Wizard upgrade check; `Right-click` cancel & hardcoded dock clicks.
- `3072/mb4` Async Main League (`10.3–11.3 GB` WDDM spill → `25k–101k SPS`).
- Alphabetical `pool[-12:]` scouting; `--async-ppo` with `mb=8` on sharp exploiters.
- Pure Zero-BC discovery (`v3_zerobc_diag`: `UpgFarm_P1 ≈ 0.00`, `70–82` Dart churn/game).
- `data.jet` decryption (rejected); hand-fed tactical zones (rejected).

## Notable Logs & Checkpoints
- `logs/match9_live.log`, `logs/match10_live.log`, `logs/v3_multimap_log.md`, `logs/v3_c8_private_live.log`, `logs/overnight_boosts_state.json`.
- `checkpoints_archive/`: `v2_oldschool_{1b,c3,c5}.pt`, `v2_boosts_768_c{1..25}.pt`, `v3_pretrain_synth.pt`, `v3_stage2_multiloadout.pt`, `v3_multimap_c{1..9}.pt`.
