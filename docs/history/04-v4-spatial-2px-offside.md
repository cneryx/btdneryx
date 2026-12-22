# Chapter 4 — v4 Unrestricted 2px Spatial Offside (Dec 22, 2026)

*Covers main thread positions `9,001–11,760` (`2026-12-22T00:31Z` → `2026-12-22T23:40Z`).*

---

## 1. Live Sandbox Physics Fixes & Pivot to `2px` Spatial Policy (`pos 9004–9694`)

- **Half-size non-MOAB bloon radii bug (`data/bloons.toml`):** User asked why bots needed `3–4× 0-3` Triple Darts by R5 instead of `2× 0-3`. Live 60fps Sandbox test showed `1× 0-3 @ Z4` popped **`47/50`** layers on 10 Spaced Pinks vs sim **`17/50`** — all 11 non-MOAB radii were **half** true `480×640` pixel size (`Red=9→18, Pink=11→22, Lead=11.5→23, Ceramic=12.5→25`). Applied `-11.5 px` Lead compensation to AoE radii in `towers.toml`/`towers_extra.toml`. `2× 0-3` across 120 zone pairs jumped from **`0/120` → `116–119/120`** surviving R6 eco!
- **Unrestricted Coarse-to-Fine `2px` Spatial Policy (`rl/train_spatial.py`):** User rejected 16 fixed zones and flat `20px`/`8px` grids → **`30×40 → 8×8` (`240×320 = 76,800` exact `2px` positions)** matching empirical `*_terrain.png` bit-for-bit (`19` `u64` coarse + `1` `u64` fine words, `61 MB` VRAM).
- **Spatial v1 → Heatmaps caught 3 math bugs (`9335–9432`):**
  - Profiled `nn.GRU` `autocast(bf16)` fp32-hidden fallback (`14.58 → 0.55 ms/step` in native `bf16` `pol_inf`!).
  - Fixed **`65×` amplified spatial entropy**, switched to **Decoupled Factored PPO** (`pg_type + 0.15*pg_coarse + 0.08*pg_fine` with exact joint V-trace), and added **independent per-tower `coarse_keys` MLPs** (v4.1).
  - Merged **`perf/spatial-sps` v1 (`1324f31`)**: `cuda_graph=True`, `async_vtrace=True`, `344k SPS` (`2.5×`), `0.000000` parity error.
- **Heatmap caught `0.35s` Sniper-Dart exploit (`08d26c4`):** Raising Dart speed `650→940 px/s` without scaling lifetime gave `329/494 px` range (Darts hugged `y=625` piercing all 3 W-legs!). Measured live `0-0` range `129 px` and `2-1` vanish distance `282 px` → **`base_projectile_lifetime_s = 0.20s`**.
- **Fast-forwarded `perf/spatial-sps-v2` (`a12619d`):** Single-map `F.linear` GEMM, 2-bucket CUDA graphs, `N=3072` → **`~536k SPS`**.
- **Heatmap caught linear MLP wall extrapolation (`1871048`):** Flat `(x, y)` MLP extrapolated a monotonic ramp giving corner `(456, 632)` logit **`+2.60`** vs track `+1.28`. Replaced with **2D Multi-Frequency Fourier (`16` sin/cos channels) + Residual `3×3` ConvNet** (`~112px` RF, 3 per-tower Conv heads, `~0.08 ms`). BC `L_coarse` dropped `2.5×` (`1.773→0.702`), `L_fine` `4.5×` (`0.077`).
- **Merged `perf/spatial-sps-v3` (`5cb8f69`):** GPU-fused Coarse+Fine CUDA Graphs (2 syncs/half-step) + `--dual-selfplay` → **`642.5k–691k` learner SPS**.

---

## 2. Spatial `v1` (`C1–C62`), `GrandmasterDfaBot` & Authentic Ace Pathing (`pos 9695–11041`)

- **Drills vs Pure-R1 A/B (`07daee4`):** Pure-R1 (`drills=False`) collapsed repeatedly into R10-Lead Amnesia + buy/sell cooldown-reset churn (`PlD 34–58/g`). 4-way A/B locked in **`85/15` drills + `--no-dual-selfplay` + `gamma=0.9997` + hardened `GreedyExploiterBot`**.
- **Clean `v1 C1–C24` (`db3f93a`, `7098628`):**
  - Zero churn! `C5` organically rediscovered `8.5 Farms/g`; `C13` broke 12-cycle Dart lock-in with `--coarse-explore-eps 0.05` + equal per-tower `--spatial-ent-coef`; `C19–C24` added `--type-explore-eps 0.005` → `C20` first `100%` `ProFarm` sweep; `C23` hit **`88.9%` 9-bot avg** (Mid-W Arch `(252,332)` = global #1 `2-3` Trip Dart spot: `934px` coverage).
- **`GrandmasterDfaBot` v1→v8 (`3ba0d12`, `bd4b31a`, `8c4a9c8`, `aefb3b2`, `a0ec2ed`, `ac0a026`):**
  - Informed by FMD YouTube guide (`Ygnnm1L7FSY`) extracted by Helium subagent (`mode=21/22/23/24/25`).
  - `v5` (`C32`): `97.1%` 10-bot avg; surgical dormant-head reset (`c32_unstuck`: `UpF0` `767×` higher) & Dart spatial reset (`c34_dart_unstuck`).
  - `v6` (`C46`): `97.1%` avg, crushed `C40` **`32–0`** (fixed `swap_remove` Jugg `Last`/`Strong` bug & `BloonStatusMap` OOB).
  - `v7` (`C48–C52`): User-specified pro R18 defense (`2-3` ODS + TB Trip Darts + Spikes / SMFC fallback). **`C48` achieved PERFECT `240–0` (`100.0%`) sweep across all 10 bots** (`C48–C52`: **`1,191–9` = `99.25%`**).
- **AlphaStar Exploiter `E1–E6` vs frozen `C52` (`a0a73db`):** `87.2%` live WR, **`16–0` (`100.0%`)** both vs `C52` and `C48` (first mirrors crossing into R19).
- **Authentic BTDB1 Monkey Ace Pathing (`8a40f7a`, `52a6f6a`):** Replaced `plane_x` wall-clamp (`x=478` hover exploit) & teleporting Lissajous curves with zero-trig continuous two-tangent-circle steering (`R=88, R_8=65, turn_radius=52`), `0.20s` per-tower cooldown, best-Ace selector, `240px` projectile culling, and `(plane_x, plane_y, flight_path)` in Ace's 3 unused obs slots (`61/61` tests pass).
- **Border-clearance fix (`a0ec2ed`) & `v1` retirement:** Fixed `can_place_static` missing outer image edges (`map.rs`). `C62` (resetting Critic on live actor) blew up (`vf=0.786, 0.0%` WR) because `enc`/`gru` remembered `x=478`, whereas a **40-update random-weight probe** immediately placed Dart dead-center on Mid-W Arch `(260.5, 308.8)` & Ace `(240.9, 294.6)`. Retired `v1` (archived `C61` & `E6` as bosses).
- **Key geometry discovery:** `4-0` Juggernaut from `(477, 563)` genuinely slices all 4 W-legs (`352px` max / `235px` avg — **`2.14×`** Mid-W Arch); Mid-W Arch `(252, 332)` is #1 for `2-3` Trip Darts (`934px`); **under Mid-W Arch `(252, 472)`** is #1 for Monkey Ace (`381–391px` Fig8 Top-Lobe Lock).

---

## 3. `v2` Pure RL From Scratch (`0` BC, `0` Shaping, `C1–C40`) (`pos 11053–11430`)

- **Attempt 1 (`mode=22`, `47.6%` SP):** Infant R8–R10 mirrors learned `x=477.5` anti-stall cheese (`0` Farms, `0%` bots) → cancelled.
- **Stage 1–3 (`0%` SP: `mode=3 → mode=5 → mode=25`, `4a84c47`):**
  - `C5` broke R10 Leads on its own; `C8` hit `95.8%` `ProFarm`.
  - After fixing `C11` excess-entropy regression (`--ent-floor 0.0025→0.0008`), **`v2 C16` achieved PERFECT `240/240` (`100.0%`) sweep across all 10 bots in just 16 cycles — zero BC, zero shaping!** (Beat `E6` `75.0%`.)
- **Stage 4–6 (Gentle `mode=22 → 23` + `exploiter_v2_e2.pt` + `boss_v1_c61.pt`):**
  - Abrupt jump to `mode=24` (`C17`) spiked `vf=1.598` → rewound to gentle `mode=22`. `C22` crushed `E6` `31–1` (`96.9%`), `v2_C16` `32–0`.
  - `E2` swept `v2_C22` `32–0`; `C28` beat `E6` `16–0` but lost `4–28` to Farm/Ace-playing `v1_C61`.
  - Pinned `boss_v1_c61.pt`: **`v2_C34`** flipped `v1_C61` to **`59.4%` (`19–13`)** and `E2` to **`81.3%`** by dumping 3 Spikes on R1 (`99.4%`) + 3 Bloon Boosts R2–R6 (`94.0%`).
  - **Ceiling proved:** Across 34 cycles, `PlFarm` sat at `-8.50 (0.001%)`, `PlAce` at `-7.13 (0.003%)`, and `UpF0/UpF1/UpA0/UpA1/SMFC/GZ` saw **`0` legal steps ever**.
- **Stage 7 (`drills=True` + neutralized 12 rows, `C35–C40`):** Regressed (`vs v1_C61 59.4%→39.1%`, `vs v2_C34 34.4%`); drills taught `SellF` rushing. Pivoted to `v3` AlphaStar-style warmstart on the fixed sim.

---

## 4. `v3` Clean AlphaStar Warmstart (`C1–C21+`, live) (`pos 11430–11760`)

- **BC Warmstart (`5e38071`):** Mixed `75% GM v8 + 25% Greedy` clashed (`L_coarse 0.40→1.22`, `12%` WR). Pure **`100% GM v8`** (`spatial_v3_bc_gm_pure.pt`, 180 upds): `L_type=0.177, L_coarse=0.331, L_fine=0.034`, `56.2%` vs `ProFarm` at `upd=0`, dead-center Mid-W Dart `(251,331)`, under-W Ace `(242.7, 489.1)`.
- **4 BC→RL Stabilization Fixes (`3e6b6fe`, `93b7e64`, `5280149`, `94573e2`):**
  1. `--ent-max` (`0.0004→0.0002`; default `0.0020` blew `entT 0.049→0.815`).
  2. `--vf-detach-trunk` + AlphaStar forward `--bc-kl-coef` + critic warmup at `1e-3` LR (stopped `vf_loss` crashing `51.3%→9.2%`).
  3. `--no-async-ppo` (exact on-policy sync PPO).
  4. **Per-tower conditional spatial baseline (`adv_sp_c`)** (`pg: -0.1008 → +0.0001`). Plus lowered `SellF/SellA` bias `-3.5` (`spatial_v3_bc_nosellspam.pt`).
- **Stage 1 (`mode=20` + `drills=True`, `C1–C8`):** `Train WR 58.6%→77.6%`, Meta avg `86.8%`; `PlAce`/`UpA1` spent cash at `$800` leaving `PlFarm` affordable only `69/30,705` steps.
- **Stage 2 (`mode=22` + `--no-drill-mix`, nudged `PlAce -1.8, PlFarm +3.0`, `C9–C16`):** 8 straight monotonic `Train WR` gains (`24.0%→35.5%`). **`C14` Farm breakout: `18×` jump (`0.3→5.4/g`, `98` placed!)**; `C15` migrated Farms top-right `(386,79)`. `v3_C16 vs boss_v2_c34`: `31.2%`, stretching games to `avgR=15.1, maxR=19`.
- **Stage 3 (`mode=22`, neutralized `SellF`, woke `UpA0 +4.5`, `C17–C21`, still running at thread snapshot):**
  - `C17`: `GM v8 25.0%` → `C18`: `41.7%` (Meta `89.6%`) → `C19`: `54.2%` (Meta `91.0%`) → `C20`: Meta **`95.1%`** (4/6 `100%`) → **`C21`**: **`GM v8 58.3%`**, **`Train WR 39.9%` (`R12.1`)**, Meta avg **`96.5%`** (all 6 bots `91.7%–100.0%`: `HFI/CBM/NIV 100%`, `TFW 95.8%`, `NFI/NFM 91.7%`).

---

## Key Dead Ends in Chapter 4
- Shared `coarse_key`, coupled spatial `logp`, 65× spatial entropy, flat `(x, y)` MLP wall extrapolation.
- Pure-R1 (`drills=False`) from scratch & `dual_sp=ON` on C1 (R10-Lead Amnesia + buy/sell churn).
- Resetting Critic on pre-trained `v1 C61` (`C62`: `0.0%`, `vf=0.786`).
- `v2` attempt 1 (`mode=22` `47.6%` SP → `x=477.5` cheese), `v2 C11` high entropy floor, `v2 C17` abrupt `mode=24` shock, `v2 C1–C40` 0-BC Farm discovery & `C35–C40` drills regression.
- Mixed BC teachers (`75% GM v8 + 25% Greedy`); launching `v3` straight into `mode=5`/`mode=25` (88–89% losses).

## Notable Commits, Logs & Checkpoints
- Commits: `1324f31`, `a12619d`, `08d26c4`, `1871048`, `5cb8f69`, `ee27446`, `a41301f`, `07daee4`, `db3f93a`, `7098628`, `3ba0d12`, `bd4b31a`, `8c4a9c8`, `aefb3b2`, `a0a73db`, `8a40f7a`, `52a6f6a`, `a0ec2ed`, `ac0a026`, `4a84c47`, `5e38071`, `3e6b6fe`, `93b7e64`, `5280149`, `94573e2`.
- Logs: `logs/spatial_offside_log.md`, `logs/spatial_exploiter_c52_log.md`, `logs/spatial_offside_v2_log.md`, `logs/spatial_v2_exploiter_c22_log.md`, `logs/spatial_offside_v3_log.md`.
- Checkpoints: `spatial_offside_c{32_unstuck,34_dart_unstuck,46_macro_unstuck,52,61,62}.pt`, `exploiter_c52_e6.pt`, `spatial_offside_v2_c{16,22,28,34,40}.pt`, `exploiter_v2_e2.pt`, `spatial_v3_bc_{gm_pure,nosellspam}.pt`, `spatial_offside_v3_c{8_stage2,16_stage3,21}.pt`.
