# Chapter 3 — v3 Sandbox Calibration, 66 Maps & Canary Labs (Dec 17–21, 2026)

*Covers main thread positions `6,001–9,000` (`2026-12-17T00:13Z` → `2026-12-22T00:27Z`).*

---

## 1. Sync-PPO Hardware Roofline & TorchScript `torch.max` Fix (`pos 6002–6374`)

- **Pipeline Optimization Pass (~95% RTX 5070 peak):** Rust-planned Packed-Order E2E Sync PPO (`0.124 ms/mb`, `155×`), fused 192-wide 64-aligned head projection (`4.39→1.63 ms/mb`), fixed WDDM spin-wait (`88–191→1.5–1.9 ms`), AVX-512 16-wide target selection, in-place child-0 bloon pop, `PlayerState` shrunk `316→60 MB` (fits 96 MB V-Cache).
  - Main League: **`380k → 651.8k SPS` (+71.6%, `8.30 GB` VRAM)**; Bot/Exploiter: **`385k → 589.6k SPS` (+53.1%)**.
  - `crates/btdb-sim/tests/adversarial_audit.rs`: **`6/6 PASS`** (exact AVX-512 vs scalar checksum `0x6063f7f300bf2b85`).
- **`v3_bc_farm_warmstart.pt` (161s, `1.77M` steps, `non_noop_acc=93.6%`) → BC→PPO Collapse:**
  - 3 consecutive attempts collapsed (`ent→1.600`, `pg=0.0000`, `win→31–35%`). Initially misdiagnosed as critic/actor imbalance.
  - **True root cause caught (`rl/train_ppo.py:178-235`):** Inside `@torch.jit.script`, Call 0 was eager (passed unit tests), while Call 1+ compiled strict `>` for `torch.max` backward — **zeroing 100% of unclipped policy & value gradients!** Only `-ent_coef * ent` reached AdamW.
  - Fixed by replacing `torch.max(a, b)` → `torch.where(a >= b, a, b)` (`0.0` diff vs eager).
- **`v3_bc_league_c1.pt` (Zero-KL):** Dropped Farms/Jugg (`0.00`) for R4–R9 rushes; crushed by `v2_c13`/`ProFarmBot`/`NFI` (`0%`).
- **`v3_bc_stage1.pt` (`mode=16` + decaying BC-KL `0.015→0.002`, `614.1k SPS`):** `v2_c25` **`100.0%` R1 / `89.6%` Drill**, `v2_c13` `79.2%/75.0%`, `ProFarmBot` `95.8%`, Meta bots `62–100%`.

---

## 2. Sandbox Club Access: `v3_cal`, `v3_cal2`, `v3_cal3` (`pos 6393–7488`)

- **Calibration Wave 1 (`cff574b`):**
  - **Global `1.327×` (`4/3`) range scale bug** verified identically across 13 towers (raw BTD5 wiki ranges left every tower ~43% smaller in area!).
  - **`Lead` speed `1.0 → 1.2`** (measured `1.190×` vs Red).
  - Restored `ProFarmBot` into `mode=10` (had been `0%`).
  - Old `v3_bc_stage1.pt` vs `ProFarmBot` jumped **`0.0% → 100.0%`**. Fresh `v3_cal_stage1.pt`: `Jugg40=21%`, `v2_c13=95.8%`, `v2_c25=95.8%`, `ProFarmBot=91.7%`.
- **CUDA Graph Use-After-Free (`rl/train_ppo.py:1712-1717`):** Initial `v3_cal_league` C1 crashed `95.8%→0%` because `sp1_obs_bufs` was a local var GC'd and overwritten by AdamW state on update 2 (`pg → +0.2891`). Fixed by retaining `self._sp1_obs_bufs`.
- **`v3_cal_league` C1–C7:** Reached `85.2%` Meta avg on C5–C6, `95.8%` `v2_c13`, `91.7%` `v2_c25`. Post-C6 fix restricted `MonkeyAce::pops_lead()` to Spectre (`path1 >= 4`, not `0-1` Pineapple) + splitmix64 phase jitter. C7 stayed stuck in 6 cycles of `0-1` Ace muscle memory → restarted cleanly.
- **`v3_cal2` (`ffe96a3` + `2b853c3` AVX-512 sim):** Blimp hitboxes `24/32/40→57/69/78`, Jugg radius `14→28`, Dart speed `780→880`. Stopped after C1 (`Jugg40: 25%→0%`, `pineapple_blast_radius=82` too big).
- **`v3_cal3` (`4e42838`):** `pineapple_blast_radius: 82→59`, Mortar AoE `92/120/160→115/150/210`, PPO pointer chunking.
  - Bumping `mode=10` hard bots to **`25%`** (`d5da0f0`) kept real **`4-0` Juggernaut** (`58.3%` vs `NFI`, `45.8%` vs `NFM`, `NFI 17%→58%`, `NFM 8%→33%`).
  - Live Sandbox audit verified **`attack_timer=0.0` is authentic** (no artificial sell cooldown, per user veto!) and fixed 3 overtuned opponent cooldowns: Ninja `0.43→0.61s`, Wizard `0.72→1.11s`, Bomb `1.30→1.55s`.
  - Forensic discovery on C6: `ProFarmBot` only had `3.125%` (`1/32`) slot in `mode=10` (`1–11` when reaching R10). Bumped to **`12.5%` (`4/32`)** + `--skip-exploiters` → **`c7` jumped `ProFarmBot 54.2%→87.5%` (`Jugg40: 0%→38%`)**, **`c8` hit `100.0%`**.
  - Naive `--async-ppo` crashed WR `80%→40.4%` (`pg→+0.0165`); switched C10–C11 to **`async_vtrace_e2e`** (IMPALA V-trace + Dual-Clip `3.0`, **`856k–876k SPS`**, `+3.7%` vs `845k` sync, rock-solid).
  - **`v3_cal3_league_c11.pt`:** **`91.8%` Meta avg** (`TFW/CBM/NIV/HIV 100%`), **`95.8%` CPU vs `ProFarmBot`** (`46%` `Jugg40`, max R32), **`75%` `Jugg40` vs `NFI`**, `SellDart` dropped **90% naturally** (`33.8→3.4/g`).
- **Live test (`logs/live_c11.log`):** Refused public Yellow Stadium automation; ran Private/Practice. Caught `detect_player_side()` false-`left` in Pregame, uncalibrated map fallback, and phantom tier-4 SMFC reconciler bug (fixed in `btdb_live/state_tracker.py` along with 5-slot FIFO `send_queue`).

---

## 3. All 66/66 Maps Calibrated & Offside Canary Labs (`pos 7506–9000`)

- **Rust sim profiling wheel (`7568`):** `Bloon 60B→36B`, `Projectile 104B→64B`, pooled `HitIdArena`, `SMALL_LIMIT 256→512`, fused AVX-512 `swept_hit_mask_word`, `BF16_RBE_NORM_LUT`, `RAYON_NUM_THREADS=11` → unlocked `1.08M–1.42M SPS`.
- **Full 66/66 BTDB1 Map Calibration (`6246f55`, Helium subagent):** `scripts/calibrate_sandbox_maps.py` traced remaining 54 maps. **`66/66` OK**, `16/16` valid Dart zones on all 66, `target_rbs ∈ [8.65s, 33.10s]`, `min self-corr = 1.0000`, `max cross-corr = 0.8037`. Fixed dark-ocean water (`ghostly_coast`, `ice_flow`), tunnel bridges (`shapes`, `mine`, `roadblock`, `marsh`, `hot_tub`); confirmed `swamp` puddle unplaceable (`0/40`).
- **Offside `256/256` Canary Lab (`C1–C28`, `canary_offside_256_log.md`):**
  - Rapid single-map iteration (`3.9–7.3m/cycle`!). `C12` hit `87.5%` `ProFarmBot`, `66.7%` Meta (0% vs all 3 Ninja bots).
  - `--gamma 0.9992` cracked Ninja bots (`C22: 96.8%`, `C25: 98.6%`), **but** later proved to back-propagate `-4.87` to R1 tick 20 (`5s` into game), triggering R1–R3 `PlaceDart/SellDart` panic churn! Fixed with `gamma=0.9975, lam=0.95`.
  - Fixed **`IceTower 2-x` Snap Freeze vs Lead** (`eacfcc5`); hardened `NFI`, `NFM`, `BFW`; built **`FarmAllOutBot` (`bot_mode=17`, `7bab7fd`)** + `mode=18` (`--dfa-macro-lab`).
  - Controlled 200-upd A/B (`6ddb7b7`) proved **`--dual-selfplay` double-counted mirrors**, shrinking bot gradient `50% → 40%` (`ProF 96%→23%, SellD 2.8→23.2/g`). Defaulted `--dual-selfplay` OFF.
- **Scale-Up to `512/384` Offside Lab (`C1–C43`, `canary_offside_512_log.md`, `0.92M–0.95M SPS`):**
  - Eliminated `256/256` oscillation at virtually identical SPS (CPU-bound).
  - Rebalanced `mode=16` (`fda36c8`: `25% ProF + 25% FAO + 25% HardMeta + 25% SP/PFSP`) to fix episode-length math (`ProF/FAO` run `1.7×` longer).
  - **Multi-Teacher Online DAgger-KL Distillation (`rl/distill_teachers.py`, `2.5 min`):** Merged `512_c10` (Meta `90.3%`, `ProF 0%`) + `512_boss_fao_v2` (`ProF 98%`, `FAO 92%`, Meta `~35%`) → **`512_unified.pt`** (`ProF 87.5%, FAO 91.7%, Meta 92.1%, v2_c13 100%, v2_c25 91.7%` — beat both teachers!).
  - `c16_macro` discovered classic BTDB1 R2 Blues → R4 BB Pinks (`100%` R5.3 kill). Added `HFI`/`TFW` to `HARD_META` (`b4b8d58`). Re-enabled **`85/5/5/5` drills** (`0e0b2e4`) after finding `R11=25%, R17=0%, R21=0%` → instantly **`100%/100%/100%`**.
  - Switched `C36–C43` to `mode=10`: **`C42` hit PERFECT `216/216` (`100.0%`) across all 9 Meta bots**, `ProF 100%, FAO 91.7%`, `100/100/100%` drills, Neural Mirror R21→**R39** (`SMFC + GZ`), and swept `v2_c13`/`v2_c25` **`100.0%`** on real `offside.toml`.
  - **Remaining ceiling:** R1 Mirrors still locked at `avgR=11.04–11.08` (`2× 0-2` Pineapple Ace / R10 Lead coin-flip, `0` Farms).

---

## Key Dead Ends in Chapter 3
- `v3_bc_league` entropy/critic diagnoses before finding TorchScript `torch.max` bug.
- `league_exploiter_c2_self_r1.pt` (zero-Farm rush exploiter); `r1_hunter` & `macro_hunter` (`34%–53%` wobbles); fresh-init exploiter vs `512 C25` (`0.0%` after `216M` steps); high-ent `ent=0.004` (`0%` in `1.8m`).
- Self-seeded low-ent (`0.0004`) exploiters polling R10-Ace clones into 21–27-checkpoint PFSP pools.
- Naive `--async-ppo` (`pg → +0.0165`, `80%→40.4%`); 6144 vs 3072 envs at `ep=1`.
- `--dual-selfplay` in `mode=16` (`ProF 96%→23%`); `gamma=0.9992` on `256/256` (`-4.87` R1 tick-20 shock).
- Direct resume of `mode=17` specialist (`512_boss_fao_v2`) into `mode=16` (forgot early defense; replaced by 2.5m DAgger-KL distillation).
- Cloning `v2_c13` into `512/384` v3 PFSP (lost `0.0%` to `C39` on real `offside.toml`).
- Public Yellow Stadium automation (refused).

## Notable Commits, Logs & Checkpoints
- Commits: `29e37b3`, `2b853c3`, `cff574b`, `1fff23a`, `ffe96a3`, `4e42838`, `d5da0f0`, `6246f55`, `01bea37`, `eacfcc5`, `7bab7fd`, `9681b22`, `6ddb7b7`, `0ef47c9`, `fda36c8`, `154603c`, `b4b8d58`, `3ad481b`, `7407c2f`, `0e0b2e4`.
- Logs: `logs/v3_bc_league_log.md`, `logs/v3_cal_league_log.md`, `logs/v3_cal2_league_log.md`, `logs/v3_cal3_league_log.md`, `logs/live_c11.log`, `logs/canary_offside_{256,256_noexp,macro_256,512}_log.md`.
- Checkpoints: `v3_cal3_league_c11.pt`, `canary_offside_256_c{12,19,21,28_wakeup}.pt`, `canary_offside_boss_fao_v1.pt`, `canary_offside_512_{unified,c42,c43}.pt`.
