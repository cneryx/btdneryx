# btdneryx — Project History & Experiment Log

A detailed technical breakdown of everything built, tested, calibrated, broken, fixed, and learned across the main development thread (**"Competitive AI for BTD Battles"**, `2026-12-13` → `2026-12-22`, 274 runs / 11,761 thread items, 60 commits).

> **Note:** All metrics, commit hashes, hyperparameters, bug fixes, and results below are compiled directly from the main thread history, cross-checked against `logs/*.md` and git history.

---

## Detailed Chronological Chapters

- [Chapter 1 — v1 Offside, Overnight League & Live Bridge (Dec 13–14)](history/01-v1-offside-and-overnight.md) — Scoping, Rust sim creation, first live 60fps calibration, Cycles 1–33 (`27.64B` steps, `>2,000` Elo, emergent R31 SMFC micro), Trainer v4 (`1.407M SPS`), Cycle 34 Sim-to-Real, `btdb_live/` Matches 1–8, and Old School `C35–C36B`.
- [Chapter 2 — v2 Clean-Slate & v3 Multi-Map Foundations (Dec 14–17)](history/02-v2-clean-slate-and-multimap.md) — Matches 9–10, projectile child re-hit fix, v2 Old School (`C1–C5`) & Boosts-Only (`C1–C25` overnight marathon), `UniversalDFAGruPolicy` + 17 meta towers, 12 real calibrated maps, WDDM VRAM spill fix, v3 Multi-Map `C1–C9`, live private match post-mortem, and `v3_zerobc_diag`.
- [Chapter 3 — v3 Sandbox Calibration, 66 Maps & Canary Labs (Dec 17–21)](history/03-v3-calibration-and-canary.md) — TorchScript `torch.max` & CUDA Graph UAF fixes, `1.327×` global range + `1.2×` Lead speed, `v3_cal`/`cal2`/`cal3`, **66/66 calibrated BTDB1 maps**, Offside `256/256` & `512/384` Canary labs, `FarmAllOutBot`, DAgger-KL multi-teacher distillation, and first `100.0%` Meta-Bot sweep (`C42`).
- [Chapter 4 — v4 Unrestricted 2px Spatial Offside (Dec 22)](history/04-v4-spatial-2px-offside.md) — Live Sandbox bloon-radius & `0.20s` Dart-lifetime calibration, `30×40 × 8×8` exact `2px` coarse-to-fine spatial head (`76,800` positions), 2D Fourier + Residual `3×3` ConvNet, `perf/spatial-sps` v1–v3, authentic two-tangent-circle Ace pathing, `GrandmasterDfaBot` v1–v8, spatial `v1` (`C1–C62`), pure-RL 0-BC `v2` (`C1–C40`), and AlphaStar BC-KL `v3` (`C1–C21`).

---

## Hardware & Scope

- **Game:** Bloons TD Battles 1 (Steam/Mobile v6.24) — primarily **Boosts Only, Dart–Farm–Ace (DFA)** on **Offside**, later expanding to **all 66 calibrated maps** and **17/22 opponent meta towers** (~95% of Boosts-Only meta).
- **Hardware:** AMD Ryzen 5 7600X3D (6c/12t, 96 MB 3D V-Cache), NVIDIA RTX 5070 (12.2 GB VRAM), 32 GB RAM.
- **Stack:** 60 Hz / 20 Hz deterministic Rust simulator (`crates/btdb-sim`), PyO3 + Rayon GIL-free vectorized env (`crates/btdb-py`), PyTorch 2.11 + CUDA 12.8 GRU-PPO / V-trace / Conv2D Spatial trainer (`rl/`), Win32 `BitBlt`/`dxcam` + `SendInput` live bridge (`btdb_live/`), HTML5 replay viewer (`viewer/`), and live HTTP dashboard (`tools/training_dashboard.py`).

---

## Architecture Evolution

```mermaid
flowchart LR
    V1["v1 Offside\n796-dim, 63 acts\n512/384 -> 768/512\n(16 fixed Dart zones)"]
    V2["v2 Clean-Slate\n(child re-hit fix)\nOld School C1-C5\nBoosts C1-C25"]
    V3["v3 Multi-Map\n1002-dim Pointer Head\n17 meta towers, 66 maps\nBC-KL cal/cal2/cal3"]
    CAN["Canary Offside\n256/256 & 512/384\nDAgger-KL distill\n100% Meta sweep"]
    V4["v4 Spatial 2px\n30x40 x 8x8 = 76,800 spots\n2D Fourier + 3x3 ConvNet\nv1 C62 -> v2 0-BC -> v3 BC-KL"]

    V1 --> V2 --> V3 --> CAN --> V4
```

| Era | Model / Obs / Action Space | Sim State | Peak / Sustained SPS | Headline Milestone |
|---|---|---|---:|---|
| **v1 Offside** (Dec 13–14) | `512/384` GRU, `796`-dim, `63` fixed-zone actions | First 60fps Offside trace (`14.64 RBS`, `0.21 px`), single send queue | `622k–687k` (late v1) | `>2,000` Elo (`C23 u79500`), R31 SMFC sell/rebuy micro, `C31` pure-RL Farm discovery |
| **v2 Old School** (Dec 14–15) | `512/384` GRU, `796`-dim, `63` actions (`0` boosts/spikes/bounces) | Fixed projectile child re-hit (`5×–47×` dmg bug), 20 Hz (`frame_skip=5`) | **`1.407M` peak** / `1.023M` | `96.2%` mean WR (`C3`), `100%` vs `ProFarmBot v7.1` (`C5`) |
| **v2 Boosts-Only** (Dec 15) | `768/512` GRU (`3.21M`), `796`-dim, `63` actions | Fixed child re-hit, `3× TB / 3× BB / 3× Spikes` | `835k–954k` | Overnight `C9–C25` (`7h 53m`), 4-cycle undefeated closing streak (`C25`) |
| **v3 Multi-Map** (Dec 15–17) | `UniversalDFAGruPolicy` (`768/512`, `3.45M`), `1002`-dim, Pointer Head | 17 meta towers, 9 meta bots, 12 real maps | `463k–712k` (`~60k`→`652k` after VRAM/AVX-512 fixes) | `99.6%` meta avg pre-fix; exposed 0-Farm cheese in live private test |
| **v3 Cal1–Cal3** (Dec 19–21) | Same `UniversalDFAGruPolicy`, `--sim2real` | `1.327×` ranges, `1.2×` Lead speed, blimp/blast/Mortar Sandbox fixes, `async_vtrace_e2e` | `845k–876k` | `v3_cal3_c11`: `91.8%` meta avg, `95.8%` CPU vs `ProFarmBot`, `75%` Jugg40 vs `NFI` |
| **Canary Offside** (Dec 21) | `256/256` & `512/384` `UniversalDFAGruPolicy` on Offside | **66/66 maps calibrated**, Ice `2-x` Snap Freeze fix, `FarmAllOutBot`, hardened `ProFarmBot` | `0.92M–1.26M` | `C42`: **216/216 (`100.0%`)** across all 9 meta bots + `100/100/100%` late-game drills |
| **v4 Spatial 2px** (Dec 22) | **2D Fourier + Residual `3×3` ConvNet**, `30×40 × 8×8` (`76,800` spots), decoupled factored PPO | Half-size bloon radii fixed (`2×`), `0.20s` Dart lifetime (`129 px`), authentic Ace two-tangent-circle pathing, border-clearance fix | `536k–691k` (learner SPS) | `v1 C48`: `240/240` sweep; `v2 C16`: `240/240` **0-BC 0-shaping**; `v3 C21`: `GM v8 58.3%`, Meta avg `96.5%` |

---

## Major Simulator Calibration & Physics Fixes

Every time live play or replay heatmaps revealed something weird, it turned out to be a real simulator bug rather than an RL limitation:

1. **Offside centerline & speed (Dec 13):** OpenCV fit to `3,729` live Red bloons found a `35 px` deeper bottom-left valley (`0.21 px` median error, `1387.2 px`) and **`14.64 RBS` (`94.77 px/s`)** — ~20% faster than community ~17.5 RBS estimates.
2. **Economy & rules sync (Dec 13):** Farm `$1,100` (not `$1,000`), Ace `$850` (not `$900`), Valuable Bananas `$3,500`, BRF `$3,600`, `80%` sellback, `8.0s` pregame, **no R1 sends**, `$0` pop cash on sent bloons, single shared 5-slot sequential send queue (`MAX_SEND_QUEUE=5`), `40s` boost cooldowns, `0.0s` Spike/GZ/SMFC cooldowns, Ace Tier-3 paths un-swapped (`Neva-Miss` P1, `ODS` P2, `GZ=400 dmg`).
3. **Mid-round Farm payout & Juggernaut bounces (Dec 14):** Fixed `bunches_emitted_this_round` initializing to `0` (retroactive payout exploit); removed BTD6-only `juggernaut_max_bounces=3` (`→0`); set Old School to `0` boosts / `0` spikes.
4. **Projectile child re-hit bug (Dec 14):** Multi-pierce projectiles (Juggernaut/Spike-o-pult) re-hit popped children every tick (`5×–47×` damage/shot). Fixed via child-ID inheritance + sibling `hit_ids`.
5. **Send cadences, `0-0` Dart, `can_lead` (Dec 16):** Grouped sends were `1.7×–2.1×` too fast; `cooldown_s > 2.0` wrongly caught Spaced Pinks/Blacks/Whites; pregame ticked TowerBoost cooldown; `3-0` Spike-o-pult falsely flagged `can_lead=1.0`.
6. **Global `1.327×` (`4/3`) range scale & `1.2×` Lead speed (Dec 19):** Live Sandbox Club Access showed raw BTD5 wiki ranges left every tower with ~43% less area in `480×640` coords, and Leads ran `1.190×` faster than Reds. Also calibrated blimp hitboxes (`24/32/40→57/69/78`), `pineapple_blast_radius` (`82→59→47.5`), Mortar AoE (`92/120/160→115/150/210`), Ninja/Wizard/Bomb cooldowns (`0.43→0.61s`, `0.72→1.11s`, `1.30→1.55s`), `IceTower 2-x` Snap Freeze vs Lead, and `MonkeyAce::pops_lead()` (Spectre only).
7. **Half-size non-MOAB bloon radii (Dec 22):** Live Sandbox `0-3` Triple Dart popped `47/50` layers vs sim `17/50` — all 11 non-MOAB radii were **half** their true pixel size (`Red=9→18, Pink=11→22, Lead=11.5→23, Ceramic=12.5→25`), with `-11.5 px` Lead compensation applied to AoE radii.
8. **`0.20s` Dart projectile lifetime (Dec 22):** After raising Dart speed to `940 px/s`, leaving `lifetime=0.35s` gave `329/494 px` sniper darts (spatial heatmap immediately caught Darts hugging `y=625`!). Measured live `0-0` range `129 px` and `2-1` vanish distance `282 px` → `0.20s`.
9. **Authentic Monkey Ace pathing & border clearance (Dec 22):** Removed `plane_x` wall clamp (`x=478` hover exploit), replaced teleporting Lissajous curves with zero-trig continuous two-tangent-circle steering (`R=88, R_8=65, turn_radius=52`), fixed `0.20s` per-tower cooldown, exposed `(plane_x, plane_y, flight_path)` in Ace obs, and fixed `can_place_static` edge bounds (`map.rs`) so Farms/Aces cannot park half off-screen.

---

## Performance Optimization Journey

| Milestone | Key Technique | SPS | Speedup |
|---|---|---:|---:|
| Baseline PyO3 PPO (Dec 13) | 64–128 envs, eager PyTorch | `3,896–9,910` | `1×` |
| Staged CUDA Graphs (Dec 13) | `PackedSequence` cuDNN GRU, zero-alloc `step_into` | `54k–113k` | `~11×` |
| BF16 Pipelined PPO (Dec 13) | `-C target-cpu=native`, `step_into_bf16`, `B+K` GRU graph | `309k–339k` | `~33×` |
| Async Symmetric Dual-SP (Dec 13) | `rollout_stream || ppo_stream`, `P0+P1` on-policy | `594k–687k` | `~65×` |
| Trainer v4 + Trig-Free Sim (Dec 14) | 20 Hz (`frame_skip=5`), `SMALL_LIMIT=256`, no `libm` trig | `788k–1.407M` | **`~140×`** |
| v3 VRAM Spill Fix (Dec 15) | `_ChunkedPointerLogits`, `empty_cache()`, LRU BF16 league cache | `30k → 266k` | `8.9×` |
| v3 Map-Table + AVX-512 (Dec 16–17) | Compact P1 obs, AVX-512 target select, `HitIds` arena, fused 192-wide head | `463k–652k` (44 maps) / `876k` (`async_vtrace_e2e`) | — |
| v4 Spatial Perf v1–v3 (Dec 22) | Native `bf16` `pol_inf` (fixing `14.6→0.55 ms` fp16 fallback), GPU-fused Coarse+Fine CUDA Graphs, single-map `F.linear` GEMM | `148k → 344k → 536k → 691k` | `~4.7×` (spatial) |

---

## Critical RL & Systems Bugs Caught

- **TorchScript `torch.max` silent gradient zeroing (`rl/train_ppo.py`):** Call 0 was eager (passed unit tests), while Call 1+ compiled `>` backward and zeroed 100% of unclipped policy/value gradients (`pg=0.0000`), turning AdamW into pure entropy maximization. Fixed with `torch.where(a >= b, a, b)`.
- **CUDA Graph Use-After-Free (`sp1_obs_bufs`):** Local variable freed during GC/warmup and overwritten by AdamW `exp_avg`/`exp_avg_sq` on update 2 (`pg → +0.2891`). Fixed by retaining `self._sp1_obs_bufs`.
- **WDDM shared-RAM spill cliff (~10 GB):** Exceeding ~10 GB driver VRAM on RTX 5070 collapsed SPS from `495k` to `25k–101k`.
- **65× amplified spatial entropy & linear MLP wall extrapolation (`rl/train_spatial.py`):** Averaging placement entropy over `~500` tokens vs `pg_loss` over `32,768` tokens blew up `entC`; flat `(x, y)` MLP extrapolated a monotonic ramp into corner `(456, 632)`. Fixed via Decoupled Factored PPO + independent per-tower `coarse_keys` + **2D Fourier + Residual `3×3` ConvNet**.
- **BC→RL collapse fixes (`v3`):** Critic-only warmup at `1e-3` LR, `--vf-detach-trunk`, AlphaStar forward `--bc-kl-coef`, `--ent-max`, exact sync PPO (`--no-async-ppo`), and **per-tower conditional spatial baseline (`adv_sp_c`)** (`pg: -0.1008 → +0.0001`).
- **Dual-SP mix inversion & drill skew:** `--dual-selfplay` double-counted mirror episodes, inflating empty-league SP from `37.5% → 54.5%` and starving bot/Farm gradients. And `15%` late-game drill envs finished `5–6×` faster, generating `~45–50%` of terminal episodes.

---

## Key Things Tried That Didn't Work (Dead Ends & Lessons)

| Approach | What Happened | What Replaced It |
|---|---|---|
| **Shaped rewards** (lives-margin, net-worth, timeout tiebreakers) | Created `-20%` sellback bias & passive stalling | Pure zero-sum `±10` / `0.0` Draw (`max_ticks=60000`) |
| **Pure 0-BC RL from scratch for Farming** (`v3_zerobc_diag`, `v2 C1–C40`) | Swept bots `240/240` with Dart-Jugg-Eco, leaving `UpgFarmP1 ≈ 0.00` (`PlFarm = -8.50`) | Light BC warmstart (`100% GM v8`) + `--bc-kl-coef` + `--vf-detach-trunk` |
| **Cold-start exploiters** vs strong champions | `0.0%` WR across `33M–216M` steps (sparse-reward cliff) | Warm-start exploiters with KL early-stopping (`--target-kl`) + peak-WR saving |
| **Single-basin (`Self`-only) exploiters** | Trapped in champion's own local Nash (e.g., `Exp #5: 45%`, `Exp #9B: 46.9%`) | Multi-basin 3-seed exploiters (`Self`, `#1 worst`, `#2 worst`) + cross-archetype Farm bosses |
| **Unpruned PFSP pool (21–35+ stale snapshots)** | Diluted new exploiters to `<2%` share via `+0.05` floor | Pruned elite pools (`6–12` sharp opponents) + pinned anchors |
| **High entropy (`ent=0.004–0.012`) & cold AdamW restarts** | Blew up `ent`, crashed WR (`0%–7%`), triggered `ToggleDartTarget`/`SellDart` spam | Low decayed entropy (`0.0004–0.0012`), LR/critic warmup, explicit `--ent-max` |
| **Resetting Critic on pre-trained actor (`v1 C62`)** | `vf=0.786`, `0.0%` WR, trunk still remembered `x=478` | Fresh lineage (`v2`/`v3`) from random or clean BC weights |
| **Mixed BC teachers (`75% GM v8 + 25% Greedy`)** | Conflicting spatial targets (`L_coarse 0.40 → 1.22`, `12%` WR) | Pure `100% GM v8` BC (`L_coarse 0.331`, `56.2%` vs `ProFarm`) |
| **Abrupt transition to heavy self-play (`v2 mode=24`)** | `vf=1.598` shock, forgot bots | Gentle ramp (`mode=20 → 22 → 23`) |
| **Naive `--async-ppo` without V-trace** | 1-upd lag blew `pg → +0.0165`, crashed WR `80%→40%` | Sync PPO (`--no-async-ppo`) or `async_vtrace_e2e` (Dual-Clip `3.0`) |
| **Decrypting `data.jet` / automating public arenas** | Rejected to stay strictly within legitimate/authorized bounds | Live Practice/Sandbox capture (all **66/66 maps**) & Private Friend Battles |

---

## Live Bridge & 66-Map Calibration

- **All 66 BTDB1 maps empirically calibrated** (`data/maps/*.toml`, `calibration/maps/*_{left,terrain,verify}.png`) via `scripts/calibrate_sandbox_maps.py` (`dxcam` + Win32 `BitBlt 150ms` settle + edge-aware dyadic quadtree + `1px` top-24 Dart spot hill-climb + dual natural/sent path tracing). Verified `66/66` OK, `16/16` valid Dart zones on all 66 maps, `min self-corr = 1.0000`, `max cross-corr = 0.8037`.
- **Live Bridge (`btdb_live/`):** Win32 `SendInput` scancodes (`1/2/3`, `,`/`.`, `Backspace`, `Tab`), recognition-only `RapidOCR`, spotlight-calibrated background subtraction (`left` & `right`), 1-frame pixel-diff placement confirm + instant `≥20%` cash-drop upgrade confirm (keeps 4 Hz micro), 5-slot FIFO `send_queue`, foreground guards, and rollback protection. Tested across Practice Mode and 10 consenting Private Friend Battles (plus `v3_c8` and `v3_cal3_c11` live diagnostics).
