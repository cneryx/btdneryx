# Chapter 1 — v1 Offside, Overnight League & Live Bridge (Dec 13–14, 2026)

*Covers main thread positions `0–3,000` (`2026-12-13T06:14Z` → `2026-12-14T23:24Z`).*

---

## 1. Scoping, Rust Sim & Initial Live Calibration (`pos 0–420`)

- **Target scoped by user:** **BTDB1 Boosts Only, Dart–Farm–Ace (DFA), Offside-only**, written in **Rust**.
- **Initial engine & viewer:** Created `crates/btdb-sim` (60 Hz headless engine, O(1) arc-length LUT, swept segment-circle collision, Juggernaut bounces, Ace flight paths, SMFC/GZ, anti-stall round progression), `crates/btdb-cli`, `data/*.toml`, `792`-dim canonical left-perspective obs, `MacroBot`/`AgroBot`, and `viewer/index.html`.
- **First live 60fps Offside calibration:**
  - Extracted `Assets/Textures/High/offside.jpng` (`480×640`, initially `1319 px`, `17.68 RBS`).
  - Recorded `calibration/offside_r1_60fps.mp4` and tracked **3,729 Red bloon centroids** with OpenCV.
  - Caught a **35 px** deeper bottom-left valley (`(165.6, 529.1)` vs `(154, 494)`), fitted centerline to **`0.21 px` median error** (`1387.2 px`), measured exact Red speed **`94.77 px/s` → `14.64 RBS`** (~20% faster than community ~17.5 RBS estimate).
  - Corrected live HUD costs: Dart `$200`, Farm **`$1,100`** (was `$1,000`), Ace **`$850`** (was `$900`), **`80%` sellback** (`$200` Dart → `$160`).
- **Smoke run (`crates/btdb-py`, `rl/train_ppo.py`):** 64 envs, 60 updates (~`491k` steps, 54s), **`~9,910` SPS (`2,477×` RT)**, curriculum WR `60.8% → 100.0%`. Immediately exposed `GroupedReds` R1–R2 rush cheese.
- **Rules & Bloons Wiki sync (caught by user):**
  - **0 sends allowed on R1**, `23` sends (`NUM_ACTIONS=59`), exact `43` rounds + freeplay, **`$0` pop cash on sent bloons**.
  - Un-swapped Ace Tier-3 paths (`Neva-Miss` = P1, `ODS` = P2; `2-4 GZ = 400 dmg`, not `700`).
  - Farm economy (`Valuable Bananas = $3,500`, `0-0=$120`, `2-0=$420`, `3-0=$900`, `4-0=$3,600`), Dart v6.22–23 (`0.94s` cd, `8.0 px` footprint, Jugg range `175`, SMFC `7` monkeys / `0.05s` cd).
  - Natural R1 spacing: **20 Reds, `0.583s` mean / `0.598s` median** (`11.08s` span).
  - Live 12-min Battles TV match: **`8.0s` Pregame**, R1 `13.8s`, R2 `14.4s`, R3 `15.7s`, R4 `22.9s`, R5 `19.8s`, R12 starts at `~202s`.
  - Powers: Tower Boost (`20s` init, **`40s` cd**, `+80%` speed for `12s`), Bloon Boost (R2+, **`40s` cd**, `+20%` speed for `12s`), Red Hot Spikes (`3` uses, `20` pierce, Lead+Camo, `0.0s` cd after user correction). `OBS_DIM=796, NUM_ACTIONS=61`, `15/15` Rust tests pass.
- **First 1,000-update v6.24 run (`train_v624_1k.log`, `34m 56s`):** Built `scripts/render_dashboard.py`. AI discovered **zero-tower Spikes + life-leak R3 all-in** by pressing `GroupedReds` + `SpacedBlues` simultaneously due to independent `send_cooldowns`. Fixed to BTDB1's **single shared sequential send queue (`MAX_SEND_QUEUE=5`)**.

---

## 2. CUDA-Graph Speedup & Overnight Cycles 1–19 (`pos 452–1500`)

- **Staged CUDA-Graph + fused `PackedSequence` cuDNN GRU:** First 20 updates jumped **`8k → 54,370 SPS` (`13,592×` RT, ~7× speedup)**.
- **Cycles 1–8 (`train_cycle1..8*.log`, `1.032B` cumulative steps):**
  - **C1** (`61.9k SPS`, `32.8M`): Fixes — Dart speed `460→1050 px/s`, `gz/smfc_initial_cooldown_s=0.0`, per-bloon `boosted`, `chunk_masks` bounds (`<64→<16`), added `SellAce` (`61`) + `ToggleDartTarget` (`62`) → `NUM_ACTIONS=63`. Caught 6/16 blocked `DART_ZONES` and `ToggleDartTarget` `51.3%` spam.
  - **C2** (`98.1k SPS`, `98.3M`): Fixed all `16/16` legal zones, SMFC `11.0s`, Spectre `Normal` dmg, Jugg `1.40s` cd / `1+4` ceram dmg, 3 Ace flight paths, `256` envs, `512×384` GRU, PFSP, `gamma=0.997`. High `ent_coef=0.012→0.003` paid `~+5.2` free reward/match → `ToggleDartTarget 23.7%` + `SellDart 20.9%`.
  - **C3** (`102.5k SPS`, `114.7M`): `ent_coef=0.003→0.0003`, `Noop` bias `+1.5`, BRF `6×$600=$3,600`.
  - **Exploiter #1** (`83.5–87.5%` vs C3), **C4** (`104k SPS`, `avgR=15.6`), **Exploiter #2** (`85.2%` vs C4 — independently discovered `2-0` Plantation!), **C5** (`108k SPS`, `avgR=17.9`, autonomous GZ buy-nuke-sell).
  - **Exploiter #3:** Cold-start got shut out `0.0%`; unclipped warm-start peaked `72.5%` then collapsed to `0.0%`. Adding **KL early-stopping (`--target-kl 0.025`) + peak-WR saving** hit **`96.9%` (`31–1`)** vs C5.
  - **C6** (`107k SPS`, flipped Exp #3 `60.9%`), **Exp #4** (`96.8%` vs C6), **C7** (`107k SPS`, `shape=0.0`), **C8 Final** (`105k SPS`, pruned 35+ stale PFSP snapshots): **#1 Elo `1538.4` (`91.9%` WR, `+1031.3` over C1)** in 12-agent tournament (`elo_tournament_final.json`). **Exp #5 stress test** plateaued `49.2%–50.5%` (farmless local Nash).
- **ProFarmBot, BF16 Pipeline & Neural Farm-Main (`pos 729–1022`):**
  - Verifier audit caught 5 bugs in `bots.rs`; fixed `ProFarmBot v4` crashed C9 WR `100.0% → 9.4%`.
  - **BF16 + CUDA-Graph Pipelined PPO (`C10`):** `-C target-cpu=native`, `step_into_bf16`, `B+K` GRU graph, `512` pipelined envs → **`314.4k SPS` sustained (`339k` peak, ~3.1× speedup)**.
  - **ProFarmBot v5** (SMFC sell-rebuy, Republic-first) crushed C10 `96.9%`. **C11** beat `PFv5` `59.4–65.6%`, `0` Farms.
  - **C12 — Neural Farm-Main:** Fixed **upgrade affordability lockout bug** in `crates/btdb-py/src/lib.rs` (owning one `0-3`/`2-0` blocked upgrading a 2nd). Stage 1 `rl/bc_farm_main.py` (`28.6s`, `99.7%` acc / `98.5%` non-Noop) → Stage 2 RL (`309.4k SPS`): `96.9%` C11, `93.8%` `PFv5` (genuine Eco-Farm Hybrid).
  - **Trainer v3 & Pure Zero-Sum Reward Audit:** Removed lives-margin shaping, net-worth shaping, timeout tiebreakers (`max_ticks: 36000→60000`, pure `Winner::Draw`), fixed `60 Hz → 4 Hz` scripted bots, added async pipelined PPO & **Symmetric Dual-Player Pure Self-Play** → **`594k–637k SPS`**.
- **Pure Neural Self-Play Cycles 13–19 (`0%` scripted bots, `10.12B` cumulative steps):**
  - **C13** (`622k SPS`, `71.9%` C12, `81.3%` unseen `PFv5`), **Exp #6** (`26.6%`), **C14** (`565–603k SPS`, `#1 Elo 1531.1`) — caught **`3-0` Neva-Miss double-Rapid-Fire (`0.75s→1.20s`)**, `3-0` Spike-o-pult bouncing, and **`gamma=0.997` pregame `$280` Dart churn**.
  - **C15** (`576–625k SPS`, `gamma=0.9995, λ=0.97`): Pregame churn `$280→$0`, `ToggleDartTarget 38.1%→0.0%`, **`#1 Elo 1654.4`**.
  - **Exp #7** (`100.0%` `32–0` vs C15), **C16** (`#1 Elo 1557.9`, 0 losing matchups), **Farm Exp #8** (`93.8%` vs C16), **C17** (`#1 Elo 1682.8`), **Exp #9A** (farm-init `71.9%`) vs **Exp #9B** (self-init `46.9%` — local Nash!), **C18** (autonomous R4–R8 Spaced Pinks eco, `u43000: 1505.1`), **Exp #10A** (`81.2%`) / **#10B** (`84.4%`), **C19** (first **`72–0` unseen bot sweep**, `97.9%` Noop).
  - **ProFarmBot v6** (R20 multi-MOAB `2-4` GZ nuke micro) crushed C19 `81.2%` / C18 `95.3%` / C17 `98.4%`.

---

## 3. Breaking R20, >2,000 Elo & Trainer v4 (`pos 1501–2280`)

- **Farm-GZ Exploiters #11–#12 & Cycles 20–21:**
  - `Exp #11` (`93.8%` vs C19) → **C20** (`#1 neural 1500.2 Elo`, matchup-conditional Pinks vs Leads).
  - `Exp #12` (`98.4%` vs C20, `$11,071` bank by R18) → **C21** (first pure-SP `avgR` past R20: `22.6–23.4`, swept #1–#3 neural `1584.7–1603.1 Elo`).
- **Cycle 22–23 (`--gamma 0.9998 --gae-lambda 0.98`):**
  - `22A` (`mode=4`) swept all 3 bots **`72–0` (`100%`)**; `22B` (pure SP) kept `75.0%` vs `PFv6`.
  - **C23 "Meta Unifier":** **First >2,000 Elo (`u79500: 2003.5 Elo`, `77.8%` WR, `+167.5` above `PFv6`)**. Pure zero-sum RL discovered textbook **R22→R32 DFA transition** (`7× D(2-3) + SMFC + 4-2 Jugg` + **SMFC sell-and-rebuy micro** to R32 KO).
  - **C24** (pure Dual-SP): Passive-mirror drift (`12.5%` C20, `7.8%` C17). **C25** ("Eco-Start Unifier"): Swept bots `192–0`; confirmed `C23 u79500` unbeaten (`2016.4 Elo`).
- **Trainer v4 + `btdb-sim` Optimization (`+85.8%` to `+106.7%`):**
  - **20 Hz physics (`frame_skip=5`, `DT=0.05s`)**, exact 2-call `index_add` shifted GRU, trig-free `step_ace_flight`, `SpatialGrid` AVX2+FMA `SMALL_LIMIT: 64→256`, `CAMO_INF_LUT`, Bresenham hybrid Dual-SP.
  - Throughput: `mode=4` **`787.8k–843k` sustained (`1,009k` peak)**; `mode=0` **`805k–985k` (`1,073k` peak)**; Exploiter **`981.6k` full run**.
- **Cycles 26–30 (`18.32B → 24.11B` steps):**
  - **Exp #13A/B** both swept `C23` `64–0` → **C26 `u86577`: `2174.8 Elo` (`91.2%` WR, 13-for-13 unbeaten)**.
  - **Exp #14A** (`0.0%` shutout vs C26), `#14B/C` (`96.9%`) → **C27 `u92000`: `1986.2 Elo`**.
  - **C28** accidentally ran default `gamma=0.997` (dropped R15–R19 SMFC staging) → **C29** restored `0.9998/0.98` (1–2–3 sweep, **`avgR=30.5–30.8`** R31 SMFC mirrors) → **C30** (`u115000: 1696.3 Elo`, flipped `#16A` `3.1%→100%`).
- **Cycles 31–33 (Pure Neural Banana Farm Discovery, `27.64B` total steps):**
  - **C31** (`mode=0`, **`984.6k avg / 985.0k peak SPS`**): **`381.5–2.5` (`99.3%`)** vs non-C31 opponents! Independently discovered compounding `B(0-0)` Banana Farms — **but audit caught retroactive mid-round payout bug (`bunches_emitted_this_round=0`)**. Fixed in `state.rs` & `towers.toml` (`footprint_radius 24→28`).
  - **C32** (fixed sim): `2,198.8 Elo` (`86.4%` WR), stuck in `14× B(0-0)` basin.
  - **Exp #17A** (Farm-Upgrade `96.9%`) / **#17B** (`97.7%`) → **C33**: `1–2–3–4` sweep (`99.0%` vs unseen bots after 3.0B zero-bot steps).

---

## 4. Sim-to-Real, Live Bridge (`btdb_live/`) & Old School (`pos 2283–3000`)

- **Cycle 34 Sim-to-Real (`600.1M` steps, `844k SPS`):** Masked opponent cash/eco/spikes, private cooldowns/banks/targets, `round_all_spawned`, `stall_timer` + `±15%` bloon noise. Mean WR vs full-obs jumped **`50.0% → 75.0%` (`u138440`, 6-for-6)**.
- **Live Bridge built (`btdb_live/`):** `mss` capture, recognition-only `RapidOCR`, spotlight-calibrated background subtraction (`left` & `right`), Win32 `SendInput` **hardware scancodes** (`1/2/3`, `,`/`.`, `Backspace`, `Tab`), 1-frame pixel-diff placement confirm + instant `≥20%` cash-drop upgrade confirm (keeps 4 Hz micro), 2-strike zone / 3-strike path rollback caps.
- **Private Matches 1–8 & Old School (`C35–C36B`):**
  - Caught & fixed `...` emote neutral-wall click, Bloon Send pages, animated cash roll-down false rollback, phantom R2 MOABs, `lives_p1` clipping (`150→15`), Old School ability bar, and `Z13`/`Z15`/Farm/Ace overlaps.
  - **Match 5 (`C35`) exposed 2 huge sim bugs:** BTDB1 has **`juggernaut_max_bounces = 0`** (not BTD6's `3`), and Old School has **`0 TB / 0 BB / 0 Spikes`**.
  - **Cycle 36A** (`ent=0.012`) aborted after entropy exploded to `0.98`; **Cycle 36B** (`mode=4`, `ent 0.003→0.001`) hit **`78.7%` mean WR (7-for-7)** vs `C35`'s collapsed `20.3%` on `PFv6`.
  - Fixed T3 `IsDaemon: true` idle cleanup / Job Object kills via non-daemon task + `play_oldschool.bat --wait-for-match`.

---

## Key Dead Ends in Chapter 1
- Independent `send_cooldowns` (double-rate R2 rush exploit).
- Cold-start Exploiters (`0.0%`) & unclipped warm-start Exploiters (collapsed `72.5%→0.0%`).
- Single-basin `Self`-only Exploiters (`#5`, `#9B` stuck at `45%–47%`).
- High constant entropy (`ent=0.012`) & Cycle 36A (`ent=0.012 → 0.98` Ace jitter).
- Pure-SP passive-mirror drift (`C24`) & accidental `gamma=0.997` regression (`C14`, `C28`).
- Raw BC checkpoint in PFSP (`bc_farm_gz_c19.pt`: `6.2%–9.4%`).
- Unpruned 35+ snapshot PFSP pool (diluted elite weighting).

## Notable Logs & Checkpoints
- `logs/overnight_log.md`, `logs/elo_tournament_final.json`, `logs/elo_tournament_c14..c33.json`, `logs/train_cycle1..36b*.log`, `logs/match8_live.log`.
- `checkpoints_archive/`: `cycle8_final_u31500.pt`, `cycle12_farm_main_u4000.pt`, `cycle15_fixed_1b_u23200.pt`, `cycle19_1b_u53600.pt`, `cycle23_peak_u79500_2003elo.pt`, `cycle26_1b_u86577.pt`, `cycle31_puresp_u120000.pt`, `cycle32_puresp_1b_u126782.pt`, `cycle33_puresp_1b_u134181.pt`, `cycle34_sim2real_600m.pt`, `cycle36_oldschool_nobounce.pt`.
