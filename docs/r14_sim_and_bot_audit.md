# R14 Stage 0 Deep Engineering Audit — All-10 Scripted Bots, `mode=28` Architecture, Authentic BTDB1 v6.24 Sim Parity & V5 Obs/MDP Friction

**Audit Scope:** Read-only CPU engineering audit of:
1. All 10 scripted bots + `DfaReferenceBot` (`crates/btdb-sim/src/bots.rs`) and proposed `mode=28` env-slot architecture (`crates/btdb-py/src/lib.rs`, `rl/train_v5.py`).
2. Authentic BTDB1 v6.24 Boosts-Only physics, sends, Ground Zero buy-nuke-sell MDP friction, and V5 map-geometry observations (`data/sends.toml`, `data/towers.toml`, `crates/btdb-sim/src/state.rs`, `crates/btdb-sim/src/bloon.rs`, `crates/btdb-sim/src/obs.rs`, `crates/btdb-sim/src/v5_mdp.rs`, `crates/btdb-sim/src/map.rs`, `rl/train_v5.py`).

**Provenance Baseline:** `SIM_PHYSICS_VERSION = "btdb-sim-v2026.5-parity"`, `V5_MASK_VERSION = "v5-mask-2026.5-tgt1.5s-ace2s-24sends"`, `V5_OBS_DIM = 1102`, `V5_NUM_TYPES = 52`, post-R13 Stage 0 commit `57263f0`.

---

## Executive Severity Summary (Ranked `P0` / `P1` / `P2`)

| ID | Sev | Area | Finding Summary | Exact Location | Touches `sim_hash`? | R14 Stage 0 Action |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- |
| **F-01** | **P0** | V5 MDP / GZ | **6–9 step (`1.8s–3.3s`) GZ buy-nuke-sell latency + no cooldown-ready wake**: At `DT=0.05s, frame_skip=6` (`0.30s/act`), fresh `PlaceAce → 4×UpgP2 → Ability → Sell` takes `2.1s` (`2.7–3.3s` with farm sells), exceeding Bloon-Boosted Ceramic half-track time on Offside (`2.39s`) and starving PPO credit assignment (`GZ/g = 0.08–0.12`). | `v5_mdp.rs:820–990, 1079–1085`; `rl/train_v5.py:2257` | **No** (wrapper/RL only) | Add `0-4` GZ macro or reduce wait-sleep during live MOAB/BFB (`moab_hp > 0` forces `wait_rem = 1`); add late-game GZ fork curriculum |
| **F-02** | **P0** | Obs / OOD | **Actor GRU trunk is blind to loop/crossing/coverage geometry (`bloon_circles` `2–8%` OOD collapse)**: `V5DFAGruPolicy.forward_actor_step` never sees `cand_feats`; `obs[796..802)` has NO loop/crossing/track-px/coverage scalar, `obs[800]` (`max_farm_slots/16`) saturates at `1.0` on **46/71 (64.8%)** maps, and `obs[801]` (`same_paths`) aliases reversed single-curve maps (`offside`) with split-corridor maps (`marsh`). | `obs.rs:897–906`; `btdb-py/src/lib.rs:133–139`; `rl/train_v5.py:782–791` | **No** (if pooled from GPU `cand_feats` via zero-init residual) | Pool static GPU `cand_feats` (`128×17`) into `V5DFAGruPolicy.enc` via zero-init linear projection (zero `sim_hash` / `obs_dim` break!) + add circular-loop training proxy |
| **F-03** | **P0** | `DfaRef` Bot | **Post-R13 `keep_smfc_resell_buf` deadlocks `DfaReferenceBot` from R13→R19 on short maps vs 0-farm V5**: Early `if rnd < self.close_round { return; }` blocks Jugg #2, ODS Ace, 3-0 Republics, and 4-0 BRFs whenever a cooldown SMFC sits on Offside vs a 0-farm opponent. | `bots.rs:6772, 6948–6998` | **No** | Fix `keep_smfc_resell_buf` in Stage 0: allow Jugg #2, ODS, and Republics above `smfc_exact_buf` instead of early-returning |
| **F-04** | **P1** | Bots (OOD) | **Unguarded hardcoded Offside `(x,y)` coordinates in `GrandmasterDfaBot` & `ProFarmBot`**: All R16+ Aces and R18+ Trip/Fan Darts lack `map.slug == "offside"` guards; `2/5`–`5/8` hardcoded points land directly on the track (`<24px`) or `88–102px` away on `bloon_circles`, `battle_river`, `marsh`, and `battle_park`, distorting OOD9 evals! | `bots.rs:2722, 2925, 2946, 3148, 3164` (`GM`); `bots.rs:1249, 1344, 1383, 1417, 1435` (`PF`) | **No** | Guard all Offside coords with `if map.slug == "offside"` and fall back to `pick_spatial_dart_spot` / `pick_spatial_ace_spot` |
| **F-05** | **P1** | `DfaRef` Bot | **3 remaining subtle `DfaReferenceBot` bugs**: (a) `2c` SMFC emergency padding spawns `0-0` non-Camo fan darts and fires SMFC immediately even when `sent.has_camo` (whiffing R15–R17 Camo Regrow Rainbows); (b) `2a` GZ buy-nuke-sell is 1-action/step (`2.7s` latency) and wastes GZ on intact `4000 HP` ZOMG shells; (c) Priority 5 checks `fc_moab` before `bfb` on R20–R21 so `DfaRef` NEVER sends BFBs on R20–R21. | `bots.rs:5599, 5725–5801, 6214–6229, 7540–7543` | **No** | Fix all 3 in Stage 0 (zero `sim_hash` impact; add unit tests for R15 Camo Regrow + R20 BFB/ZOMG) |
| **F-06** | **P1** | `btdb-py` | **`mode=28` High-External Offside-Specialist Anchor (`26/32 = 81.25%` ext)**: `mode=27` spends `37.5%` (`192/512` envs) on scripted bots specialists already beat `93–100%`, starving neural PFSP slots. `mode=28` lifts external neural share by **`+30%`** (`320 → 416` envs at `N=512`), keeping `4/32 DfaRef + 1/32 ProFarm + 1/32 Meta` with balanced even/odd slot parity. | `btdb-py/src/lib.rs:2018–2040` | **No** | Add `mode=28` in R14 Stage 0; **enforce `--no-dual-selfplay`** (prevents `L % 8 != 0` minibatch collapse when `league_frac=0.90`!) |
| **F-07** | **P1** | Obs / GZ | **Binary-only per-tower `ability_ready` & shadowed `min_ability_cd_norm`**: `tower[8]` is `{0,1}` (cannot tell `44s` vs `1s` GZ CD), and `obs[1012]` takes `min` over all ability towers (shadowed to `0.0` whenever SMFC or a 2nd GZ is ready). Also `obs[1100]` (`own_farm_sell_liquidity`) omits Ace/SMFC sellback (`$17,360` per spent GZ). | `obs.rs:285, 845, 1098–1104, 1166` | **No** (obs-only; requires adapter if adding dims) | Defer obs-dim bump to next major checkpoint gen (or repurpose unused tail / next obs schema) |
| **F-08** | **P1** | Sim Parity | **MOAB-class eco-penalty drift in `data/sends.toml` (`Bfb`, `Zomg`, `FastCooldownZomg`)**: Sim uses `-140` (Spaced BFB vs authentic Mobile `-100`), `-600` (Spaced ZOMG vs Mobile `-400`), and `-900` (FC-ZOMG vs Mobile `-450`, `2×` too punitive!). `GroupedRainbows`, `RegrowRainbows`, `SpacedLeads`, `GroupedZebras`, `Moab`, `FastCooldownMoab`, `FastCooldownBfb`, and `Ground Zero` (`$17k`, `400 dmg`, `45s cd`, `0s init cd`) are **aligned** with BTDB1 v6.24. | `data/sends.toml:268–307` | **YES — TOUCHES `sim_hash`!** | **DEFER unless P0** (R20+ eco penalty drift does not block R14 exploitability/OOD/farming goals; bundle into next planned `v2026.6` sim-hash bump after live v6.24 HUD check of ZOMG cost `$5,500` vs `$9,000`) |
| **F-09** | **P2** | Bots (Meta) | **Meta bot & `FarmAllOutBot`/`ProFarmBot` send & defense blind spots**: (a) `ProFarmBot`, `FarmAllOutBot`, and all 6 Meta bots NEVER send `$550 GroupedRainbows` (`bs.grouped_rainbows`); (b) `CBM` builds zero MOAB Maulers/Assassins (only Cluster/Impact + single-target Misdirection that can't bounce ZOMGs); (c) `HFI` skips `2-0` Ice after R3 if un-rushed and rushes Chinook before AZ/Apache; (d) `NIV` anchors Village on `n0` without checking `ices[0]` overlap; (e) `GreedyExploiterBot`'s `pick_spatial_dart_spot` ignores uncovered split lanes in R1–R8. | `bots.rs:930–945, 1836–1860, 1909–1971, 4109–4260, 4435, 4750–4790` | **No** | Clean up `bs.grouped_rainbows` + `CBM` Mauler + `HFI` Ice in Stage 0 or Stage 1 bot refresh |
| **F-10** | **P2** | Sim Code | **Cosmetic / minor code hygiene**: (a) `state.rs:1037` stale comment claims `700 Normal damage` for GZ (code correctly uses `acfg.gz_damage = 400`); (b) `ProFarmBot` has duplicate Camo blocks (`bots.rs:1110–1136` vs `1203–1225`); (c) `VecOffsideEnv::step_slot` (V4 path, `btdb-py/src/lib.rs:1184`) calls `DfaReferenceBot::decide_into` without `oracle_opt` (V5 path at `7826` is fine). | `state.rs:1037`; `bots.rs:1110, 1203`; `btdb-py/src/lib.rs:1184` | **No** | Low-priority cleanup |

---

## Section 1 — Deep Audit of All 10 Scripted Bots (`crates/btdb-sim/src/bots.rs`)

### 1.1 `GrandmasterDfaBot` (`mode=21`, `bots.rs:2338–3401`) — Hardcoded Offside Coord Impact on OOD Maps

`GrandmasterDfaBot` guards its Phase 1 (`R1–R8`) Dart placements with `if map.slug == "offside"` (`bots.rs:2474, 2525, 2576, 2607`) and its R11–R17 Juggernaut placement (`bots.rs:3032`), **but forgets the guard in 5 critical Phase 2 (`R9+`) locations** AND inherits all unguarded locations inside `self.inner` (`ProFarmBot`):

| Site (`bots.rs`) | Trigger | Hardcoded Offside Coords | OOD Fallback? |
| :--- | :--- | :--- | :---: |
| `:2722` | Urgent R20+ GZ Ace buy | `(252,472), (252,496), (240,320), (200,240)` | **NO** |
| `:2925` | R18–R19 Single-MOAB 2-3 ODS Ace | `(252,472), (252,496), (240,320), (200,240)` | **NO** |
| `:2946` | R18–R19 4th–6th Trip Dart under TB | `(294,256), (238,316), (268,474), (170,454), (354,520)` | **NO** |
| `:3148` | R16–R17 Proactive 2-3 ODS Ace | `(252,472), (252,496), (240,320), (200,240)` | **NO** |
| `:3164` | R19+ Proactive GZ Ace | `(252,472), (252,496), (240,320), (200,240)` | **NO** |
| `ProFarmBot:1249, 1344, 1383, 1417, 1435` | Inherited R13+ Fan Darts & Aces | 8 Offside Fan-Dart coords + 4 Offside Ace coords | **NO** |

**Empirical Distance-to-Track Audit of Hardcoded Coords on OOD Maps (CPU Probe):**

| Map (`slug`) | `GM` R18 Hardcoded Darts (`bots.rs:2946`) `d_track` (px) | On-Track (`<24px`, forced snap) | `PF` Fan Darts (`bots.rs:1344`) `d_track` (px) | Impact on OOD Bot Strength |
| :--- | :--- | :---: | :--- | :--- |
| `offside` *(ref)* | `[41.8, 73.7, 37.8, 24.2, 22.3]` | `1/5` | `[41.8, 73.7, 49.0, 14.0, 37.8, 32.0, 24.2, 22.3]` | Optimal W-arch / center-pitch geometry |
| `bloon_circles` | `[5.7, 22.0, 40.7, 28.1, 26.5]` | `2/5` | `[5.7, 22.0, 24.0, 34.5, 40.7, 26.3, 28.1, 26.5]` | Mid-game Darts miss interior loop centers (`(152,190)`, `(214,485)`); Aces orbit wrong quadrant |
| `battle_river` | `[17.4, 36.7, 21.2, 51.1, 29.6]` | `2/5` | `[17.4, 36.7, 5.9, 41.0, 21.2, 13.7, 51.1, 29.6]` | Snaps across river/track boundaries; misses tight bends |
| `marsh` | `[42.2, 28.4, 51.2, 7.3, 102.2]` | `1/5` | `[42.2, 28.4, 9.6, 17.0, 51.2, 87.8, 7.3, 102.2]` | `(354,520)` (`102.2px`) & `(344,190)` (`87.8px`) barely clip base `129px` range! |
| `battle_park` | `[7.3, 67.3, 49.2, 29.3, 18.1]` | `2/5` | `[7.3, 67.3, 1.1, 11.3, 49.2, 16.6, 29.3, 18.1]` | **5/8** Fan-Dart coords sit `<24px` on the track, snapping randomly to low-coverage walls |

**Additional `GrandmasterDfaBot` findings:**
- **Severity of OOD degradation:** Moderate in R1–R12 (because Phase 1 R1–R8 Darts & Farms properly use `pick_spatial_dart_spot` / `pick_spatial_farm_spot`), **severe in R16–R25+** where all Fan Club Darts and ODS/GZ Aces revert to Offside coordinates. Notably, this makes `Grandmaster` *easier* than `ProFarm` on `battle_river` (confirmed by R12 OOD9 telemetry: `r12_s2` scored `98%` vs `GM` but only `54%` vs `PF` on `battle_river`!).
- **Single-MOAB busy-wait (`bots.rs:2953–2956`):** `if moab_max_frac < 0.52 && p.lives >= 50 { return; }` blocks farming, counter-rushing, and Camo upgrades once 1× 2-3 ODS + 6 Trips exist until the MOAB passes `52%` track.
- **Lane-0 progress bug (`bots.rs:2383`):** Uses `map.ai_path` / `map.sent_path` length for all lanes instead of `map.path_for_lane(b.is_sent, b.lane_idx)`.
- **`sim_hash` impact:** **None.**

### 1.2 `ProFarmBot`, `FarmAllOutBot`, and `GreedyExploiterBot`

| Bot (`mode`, lines) | Strengths | Verified Bugs / Blind Spots | `sim_hash`? |
| :--- | :--- | :--- | :---: |
| **`ProFarmBot`** (`mode=5`, `:609–1657`) | Map-agnostic R1–R10 Darts (`pick_best_coverage_zone`) & Farms (`tactical_zones.farm_slots`); solid R10–R13 Jugg/SMFC/TB discipline | (1) **Unguarded Offside coords** for ALL Aces (`:1249, 1383, 1417, 1435`) and ALL R16+ Fan Club Darts (`:1344`); (2) **Never sends `$550 GroupedRainbows`** (`bs.grouped_rainbows` absent in `:930–945` & `:1557–1620`); (3) Duplicate Camo sections (`:1110–1136` vs `:1203–1225`); (4) Lane-0-only `inv_len` (`:696`). | **No** |
| **`FarmAllOutBot`** (`mode=17`, `:1658–1907`) | Seed-rotated R13 (50%) / R15 (25%) / R18 (25%) sell-farms kill waves; preserves defensive towers during rush | (1) Inherits `ProFarmBot` unguarded OOD Ace/Fan-Dart coords; (2) **Never sends `$550 GroupedRainbows`** (`:1836–1860`, only Regrow/Camo-Regrow/Zebras — misses the most RBE-efficient R13 rush vs Juggs); (3) Sells only 1 Farm per `0.30s` step while sending, occasionally sending a Zebra before enough Farm cash liquidates for Rainbows; (4) Lane-0 `inv_len` (`:1767`). | **No** |
| **`GreedyExploiterBot`** (`mode=19`, `:2025–2337`) | 100% spatial-grid map-agnostic in R1–R8 (`pick_spatial_dart_spot` / `pick_spatial_farm_spot`); fast R1/R2 Farm #1 snowball | (1) `pick_spatial_dart_spot` (`:1909–1971`) ignores uncovered lanes on split-path / 2-lane maps (`a_game`, `indoor_pools`, `marsh`, `off_piste`), allowing R1–R6 leaks on lane 1; (2) Hands off to `FarmAllOutBot` at `R >= 9` (`:2051`), inheriting its OOD coords and lack of `GroupedRainbows`. | **No** |

### 1.3 All 6 Meta Bots (`MetaLoadoutBot`, `bots.rs:3655–4837`)

All 6 Meta bots are **map-agnostic** (`pick_best_coverage_zone` + `tactical_zones.farm_slots`) and use dynamic Mortar aiming (`extra_towers.rs:1324`), **but share two global weaknesses:**
1. **No `$550 GroupedRainbows` / `$990 RegrowRainbows` / `$220 GroupedZebras` punish (`bots.rs:4750–4790`):** Farm/Cobra Meta bots ONLY send `$2,200 CamoRegrowRainbows` on R13–R17 (requiring `$2,400` cash), rarely punishing greedy R11–R13 opponents.
2. **Late farm-sell panic (`bots.rs:4618`):** Generic farm liquidation only triggers when `actions.is_empty() && max_frac > 0.55` (too late on short maps).

Per-loadout audit of the 6 core Meta bots:
- **`NFM` (`NinjaFarmMortar`, `mode=9`, `:4059–4108`):** Places global-range Mortar #1 at `slot_pref=6` (`rank_skip=2`, stealing a high-value track-adjacent Dart zone); never upgrades Ninja #1 past `4-1` (`4-2` Distraction skipped); lacks R18 MOAB farm-sell to finish `1-4` Sabo (`:4105`).
- **`HFI` (`HeliFarmIce`, `mode=12`, `:4210–4260`):** **Bug (`:4214`)**: `ices[0]` only upgrades to `2-0` Snap Freeze if `round <= 3 || early_rush`; if un-rushed on R4+, `ices[0]` stays `0-0`/`1-0` (0 pop damage!) until R12 (`:4235`). Also invests `$15k+` into a 2nd `2-4` Chinook at R16 *before* `2-4` Absolute Zero (R17) or `4-2` Apache (R18), creating an R18 MOAB vulnerability.
- **`NFI` (`NinjaFarmIce`, `mode=6`, `:3919–3993`):** Cleanest of the 6 Meta bots (`2-0` Snap Freeze → `1-3` Flash Bomb → `4-1` Bloonjitsu → `2-3` Shards → `1-4` Sabo → `2-4` AZ). Minor: dead branch `if round >= 12 && ices.is_empty()` (`:3972`); never upgrades `n0` to `4-2`; no R18 MOAB farm-sell before Bloonjitsu stacking.
- **`TFW` (`TackFarmWiz`, `mode=7`, `:3995–4036`):** Places `wizs[1]` at R13 and upgrades `wizs[1]` to `0-4` Phoenix while leaving `wizs[0]` at `2-3` forever (`:4029` filters `path1 == 0`); no `0-4` Maelstrom sell-rebuy micro; Camo detection (`2-2` Wizard) is queued behind `2-3` Tack + `2-1` Wizard, creating a brief R12 Camo Lead window if cash-starved.
- **`CBM` (`CobraBombMortar`, `mode=11`, `:4109–4209`):** **Severe R18+ MOAB/ZOMG flaw**: Upgrades BOTH Bombs down Path 1 (`3-2` Cluster + `4-0` Bloon Impact) and builds **ZERO `x-3` MOAB Maulers or `x-4` MOAB Assassins**! Its only MOAB answer is `2-4` Misdirection COBRA (`:4206`), which has a single-target cooldown and **cannot bounce ZOMGs** (`state.rs:1084`).
- **`NIV` (`NinjaIceVillage`, `mode=14`, `:4295–4485`):** Pure-Eco scaling (`eco` up to `3,000`) works well, **but** Village placement (`:4435`) anchors only on `n0`'s `(x, y)` without checking if `ices[0]` is inside Village range (often missing MIB/Jungle Drums on `ices[0]` on large/split maps!). Also never punishes R13–R17 opponents unless 0-Camo or 0-Lead (`:4660–4690`).

### 1.4 `DfaReferenceBot` (`mode=22`/`26`, `bots.rs:4838–7621`) — Post-R13 Stage 0 Audit

After R13 Stage 0's 4-bug fix (`57263f0`), `DfaReferenceBot` passes all 3 R12–R13 survival unit tests (including `battle_park` 5-Rainbow poke preservation and R12 30× Zebra all-out). However, **4 remaining subtle bugs** were found:

1. **P0 — `keep_smfc_resell_buf` Early-Return Deadlock on Short Maps vs 0-Farm Opponents (`bots.rs:6772, 6948–6998`):**
   - Against 0-farm opponents (`!opp_has_farms`, i.e., **99%+ of current V5 neural policies**) on `short_map` (`sent_rbs < 19.0`, including `offside`), if `DfaRef` buys SMFC on R13, `2c-bis` (`:6454`) intentionally retains the cooldown SMFC.
   - `keep_smfc_resell_buf` (`:6772`) then enters `bots.rs:6948–6998` and executes **`if rnd < self.close_round { return; }`** at `:6996`!
   - **Effect:** For the entire 50s SMFC cooldown across R13–R19, `DfaReferenceBot` is **blocked from ever reaching Priority 3e–4** — it cannot build Jugg #2 (`:7002`), Pineapple/ODS Ace (`:7068`), 3-0 Republics (`:7434`), or 4-0 BRFs (`:7448`), and caps Farms at `2× 2-0`!
   - **Fix (no `sim_hash` change):** Replace the unconditional `return;` at `:6996` with a cash-reserve subtraction (`let eff_cash = (cash - smfc_exact_buf).max(0.0)`) so Jugg #2, ODS Ace, and Republic upgrades proceed cleanly whenever `surplus` covers them.

2. **P1 — R15–R17 Camo Regrow Rainbow Blind Spot in `2c` SMFC Fan-Dart Padding (`bots.rs:6214–6229, 6776–6797, 7321`):**
   - When `massive_r13_flood` triggers SMFC, `2c` places up to 5 fresh **`0-0` Dart Monkeys** (`path1 = 0`, blind to Camo!) and fires `ActivateAbility` on the **exact same tick** (`:6226`), even when `sent.has_camo == true`.
   - Furthermore, Priority 3d (`:6776`) ONLY upgrades `p2 == 3 || p2 >= 4` to `2-x` Camo — `0-0` fan darts aren't upgraded to `2-0` until `:7321` (below Jugg #2, ODS, Trip #3/#4, and 1-3 ODS!). Against R15–R17 Camo Regrow Rainbows, 5 of the 7 Super Monkeys shoot **zero** Camo bloons.
   - **Fix (no `sim_hash` change):** When `sent.has_camo` is active inside `2c`, reserve `$250` (`$90 + $160`) per fan dart or upgrade `0-0` fan darts to `2-0` before placing extra blind `0-0` darts, and move `sent.has_camo` fan-dart `2-0` promotion into Priority 3d.

3. **P1 — R20+ Ground Zero Micro: Non-Atomic 9-Step Latency (`bots.rs:5725–5801`) & Intact-ZOMG Nuke Waste (`bots.rs:5599`):**
   - Unlike `2b` SMFC resell (atomic multi-action vector in 1 tick at `:6075–6085`), `2a` Emergency GZ emits only **1 action per decision call** (`0.30s` at `frame_skip=6`): selling 1 CD GZ + 2 Farms + `PlaceAce` + `4× UpgradeP2` + `ActivateAbility` takes **`2.70s`**, during which Bloon-Boosted Ceramics/MOABs from `max_frac >= 0.40` leak and kill `DfaRef`.
   - At `:5599`, `gz_trigger` fires on `sent.moab_hp >= 350.0 && sent.max_moab_frac >= 0.25`. Against an intact ZOMG (`4,000 HP`), firing GZ at `frac=0.25` deals only 10% shell damage for `$4,340` net cost instead of letting SMFC pop the ZOMG down to BFBs/MOABs first (or gating ZOMG GZ until `max_moab_frac >= 0.55` or non-ZOMG MOAB/BFB children appear).
   - **Fix (no `sim_hash` change):** Make `2a` GZ liquidation + `PlaceAce` atomic (mirroring `2b`), and distinguish intact ZOMG (`max_layer == 13 && moab_hp > 2000`) from BFB/MOAB/Ceramic children in `gz_trigger`.

4. **P1 — Priority 5 Never Sends BFBs on R20–R21 (`bots.rs:7540–7543`) & Long-Map Exit-Zone Distortion (`bots.rs:4959, 5490`):**
   - At `:7540–7543`: `can_send(bs.fc_moab, 1500.0).or_else(|| can_send(bs.bfb, 2500.0))` — because `fc_moab` unlocks on R20 with `1.0s` cooldown and `$1,500` cost, it **always preempts `bfb` (`$2,500`)**, so `DfaReferenceBot` never sends a single BFB on R20–R21! Flip to `can_send(bs.bfb, 2500.0).or_else(|| can_send(bs.fc_moab, 1500.0))` on R20–R21.
   - On `bloon_circles` (`33.10s` RBS) and `battle_park` (`27.82s` RBS), `rbs_scale` (`:5490`) is a flat `1.35` step for all `sent_rbs >= 22.0` (continuous `(sent_rbs / 18.0).clamp(1.0, 1.85)` scales more faithfully across `battle_river` → `battle_park` → `bloon_circles`). Also `order_dart_trip_exit` (`df[idx][15] >= 0.78`, `:4970`) pushes Darts out of `bloon_circles`'s multi-loop center onto the weak single-pass exit stub `[103.9, 448.3] → [0.0, 465.4]`.

---

## Section 2 — `mode=28` Architecture (High-External Offside-Specialist Bot Anchor)

### 2.1 Motivation vs. `mode=27`

In `crates/btdb-py/src/lib.rs:2018–2040`, `mode=27` allocates `20/32` (`62.50%`) to external neural policies and `12/32` (`37.50%`) to scripted bots (`6 DfaRef + 2 ProFarm + 1 FarmAllOut + 1 Grandmaster + 2 NFM/HFI`). For R14 Offside-specialist mains (e.g., `r13_s2_jugg`-style mains targeting fresh `85.2M` exploitability closure), `37.5%` bot allocation wastes `192/512` envs on bots already beaten `93–100%`, directly starving neural PFSP slots (causing under-sampled blind spots such as `r13_s2_jugg`'s `5.7%` vs `r12_s1` at `3.06%` PFSP weight).

### 2.2 Proposed `mode=28` Specification (`26/32 = 81.25%` External Neural)

```rust
// crates/btdb-py/src/lib.rs inside assign_modes()
28 => {
    // R14 High-External Offside-Specialist Bot Anchor (81.25% External Neural + 18.75% Hard Bot Anchor):
    //   - 26/32 (81.250%): External neural policies (0) — +30% more neural PFSP/SP slots vs mode=27!
    //   -  4/32 (12.500%): Native DfaReferenceBot (22) — evenly spaced (2 even, 2 odd slots)
    //   -  1/32 ( 3.125%): ProFarmBot (5) — even slot
    //   -  1/32 ( 3.125%): Rotating Hard Meta Bot (NFM=9 / HFI=12 / TFW=7) — odd slot
    // Exact 3-even / 3-odd bot-slot parity preserves uniform modulo distribution across M=30 map pools!
    const META_ROT: [u8; 3] = [9, 12, 7]; // Optional 4-way [9, 12, 7, 6] gives exact 4/4/4/4 at N=512
    let slot = i % 32;
    let blk = i / 32;
    match slot {
        2 | 11 | 18 | 27 => 22,                      //  4/32 DfaReferenceBot
        6 => 5,                                      //  1/32 ProFarmBot
        23 => META_ROT[blk % META_ROT.len()],        //  1/32 NFM / HFI / TFW cycling
        _ => 0,                                      // 26/32 External Neural
    }
}
```

### 2.3 Exact Env-Slot & Minibatch Math (`N = 512`, `N_v5 = 512`, `--no-dual-selfplay`)

| Metric | `mode=27` (`N=512`, `--no-dual-selfplay`) | **`mode=28` (`N=512`, `--no-dual-selfplay`)** | Delta |
| :--- | :---: | :---: | :---: |
| Blocks (`512 / 32`) | `16` exact | `16` exact | — |
| External Neural (`n_ext`) | `320` (`62.50%`) | **`416` (`81.25%`)** | **`+96` envs (`+30.0%`)** |
| `DfaReferenceBot` (`22`) | `96` (`18.75%`) | **`64` (`12.50%`)** | `-32` envs |
| `ProFarmBot` (`5`) | `32` (`6.25%`) | **`16` (`3.125%`)** | `-16` envs |
| `FarmAllOut` (`17`) + `GM` (`21`) | `32` (`6.25%`) | **`0` (`0.00%`)** | `-32` envs |
| Hard Meta (`NFM/HFI/TFW`) | `32` (`16 NFM + 16 HFI`) | **`16` (`6 NFM + 5 HFI + 5 TFW`)** | `-16` envs (+ `TFW` coverage) |
| Effective learners `L` (`--no-dual-selfplay`) | `512` (`512 % 8 == 0`, `64/mb`) | **`512` (`512 % 8 == 0`, `64/mb`)** | Exact 8-minibatch alignment |
| `n_pfsp` / `n_sp` (`league_frac = 0.90`) | `288` / `32` | **`374` / `42`** | **`+86` PFSP envs (`+29.9%`)** |
| `n_pfsp` / `n_sp` (`league_frac = 0.85`) | `272` / `48` | **`354` / `62`** | **`+82` PFSP envs (`+30.1%`)** |
| With `v4_league_frac = 0.08` (`N_v5=471, N_v4=41`) | `n_ext = 294`, `L = 512` | **`n_ext = 383` (`81.3%`), `L = 512`** | Exact `512 % 8 == 0` |

> **CRITICAL DIVISIBILITY GUARD (`rl/train_v5.py:2651, 3174–3175`):**
> `mode=28` at `N=512` **MUST be paired with `--no-dual-selfplay`** (so `L = 512`, `512 % 8 == 0`, `n_mbs = 8`). If `--no-dual-selfplay` is accidentally omitted with `league_frac = 0.90` (`n_sp = 42`), `L = 512 + 42 = 554`, and `while (L % n_mbs) != 0` silently collapses `n_mbs` from `8` down to **`2`** (`554 / 2 = 277`), cutting PPO gradient steps per update by `4×`! (If dual-SP is ever desired with `mode=28`, choose `league_frac = 0.8846` → `n_sp = 48` → `L = 560`, `560 % 8 == 0`, or `0.8462` → `n_sp = 64` → `L = 576`, `576 % 8 == 0`.)
> **Note on `sim_hash`:** Adding `mode=28` in `crates/btdb-py/src/lib.rs` has **ZERO `sim_hash` impact**.

---

## Section 3 — Authentic BTDB1 v6.24 Sim-to-Real Physics & Obs Parity Audit

### 3.1 Bloon Sends Audit (`data/sends.toml`, `crates/btdb-sim/src/state.rs:823–880, 1371–1411`)

| Send (`data/sends.toml`) | Current Sim Config | Authentic BTDB1 v6.24 Mobile/Steam Boosts-Only | Status & `sim_hash` Flag |
| :--- | :--- | :--- | :--- |
| `GroupedRainbows` (`:309–320`) | R13, `$550`, `+3.0` eco, `cnt=3`, `spacing=0.15s`, `cd=0.75s` | R13, `$550`, `+3.0` eco, `cnt=3`, tight grouped burst (`load=0.75s` → `4.0`/s, `$733`/s) | **ALIGNED** (`v2026.5` fixed the old `cnt=4, eco=0` bug) |
| `RegrowRainbows` (`:207–218`) | R13, `$990` (`1.8×`), `+3.0` eco, `cnt=3`, `0.15s`, `0.75s` | R13, `$990` (`1.8×` Regrow mult), `+3.0` eco, `cnt=3` | **ALIGNED** |
| `SpacedLeads` (`:129–140`) | R10, `$90`, `+3.6` eco, `cnt=2`, `spacing=1.05s`, `cd=2.10s` | R10, `$90`, `+3.6` eco, `cnt=2`, spaced `~1.05s` | **ALIGNED** |
| `GroupedZebras` (`:194–205`) | R11, `$220`, `+6.0` eco, `cnt=3`, `spacing=0.18s`, `cd=0.95s` | R11, `$220`, `+6.0` eco, `cnt=3`, grouped `~0.18s` | **ALIGNED** |
| `Moab` (`:242–253`) | R18, `$1500`, `-24.0` eco, `cnt=1`, `cd=11.0s` | R18, `$1500`, `-24.0` eco, `cd=11s` | **ALIGNED** |
| `FastCooldownMoab` (`:255–266`) | R20, `$1500`, `-56.0` eco, `cnt=1`, `cd=1.00s` | R20, `$1500`, `-56.0` eco, `cd=1.0s` | **ALIGNED** |
| **`Bfb`** (`:268–279`) | R20, `$2500`, **`-140.0` eco**, `cnt=1`, `cd=10.0s` | R20, `$2500`, **`-100.0` eco** (Mobile v4.1+ reduced Spaced BFB penalty from `-140` to `-100`) | **P1 DRIFT — TOUCHES `sim_hash` → DEFER unless P0** |
| `FastCooldownBfb` (`:281–292`) | R22, `$2500`, `-140.0` eco, `cnt=1`, `cd=1.00s` | R22, `$2500`, `-140.0` eco, `cd=1.0s` | **ALIGNED** |
| **`Zomg`** (`:294–305`) | R22, **`$9000`**, **`-600.0` eco**, `cnt=1`, `cd=12.0s` | R22, Mobile v6.24 eco penalty is **`-400.0`** (verify live v6.24 HUD price `$5,500` vs `$9,000` before bumping!) | **P1 DRIFT — TOUCHES `sim_hash` → DEFER unless P0** |
| **`FastCooldownZomg`** (`:295–307`) | R24, `$10000`, **`-900.0` eco**, `cnt=1`, `cd=1.00s` | R24, Mobile v6.24 eco penalty is **`-450.0`** (`2×` smaller penalty than sim's `-900`!) | **P1 DRIFT — TOUCHES `sim_hash` → DEFER unless P0** |

**Queue Mechanics Audit (`state.rs:845–880, 1371–1411`):**
- Shared 5-slot FIFO queue (`MAX_SEND_QUEUE = 5`) with `load_s = spec.cooldown_s.max((spec.count as f32) * spec.spacing_s)` and independent per-send cooldowns for blimps (`cooldown_s >= 5.0`) accurately replicates BTDB1 send throughput.
- Eco applies on queue (`state.rs:846`), while `cum_visible_eco_gain` (`state.rs:1377`) increments only on spawn so the opponent cannot peek unspawned sends — clean sim2real isolation.

### 3.2 Ground Zero Physics & Hidden V5 MDP Friction Audit

**Physics Parity (`data/towers.toml:162–164`, `state.rs:1036–1068`, `bloon.rs:517–521`):**
- **Cost:** `$850 base + [$200, $350, $3,300, $17,000] = $21,700` total (`$17,000` matches BTDB1 Update 6.18+; 80% sellback = `$17,360` → `$4,340` net rebuy).
- **Damage & Cascade:** `gz_damage = 400`, `DamageType::Normal`, `gz_ability_cooldown_s = 45.0s`, `gz_initial_cooldown_s = 0.0s`. In `bloon.rs:517–521`, leftover damage from `400` cascades through MOAB shells (`200 HP` → `200` leftover → wipes all 4 Ceramics and all descendants in 1 nuke!). **Authentic BTDB1 v6.24.** *(Minor P2: `state.rs:1037` comment erroneously says `700 Normal damage`, while code correctly reads `acfg.gz_damage = 400`.)*
- **Action Mask (`v5_mdp.rs:647–650`):** `Ability` (type `16`, `ptr_masks[10]`) has **zero** artificial RL cooldown (unlike `SetTarget*` 1.5s and `SetAce*` 2.0s), so `ActivateAbility` is legal immediately on the next macro frame after buying `0-4`.

**Why V5 Still Fails to Learn GZ Buy-Nuke-Sell (`GZ/g = 0.08–0.12` on Late-Game Forks) — 5 Structural Frictions:**

1. **P0 — 6–9 Sequential Macro-Step Execution Bottleneck (`1.80s–3.30s` Wall-Game Latency):**
   - At `TICK_HZ = 20.0`, `DT = 0.05s`, `frame_skip = 6` (`0.30s` per decision), a fresh GZ buy-nuke-sell requires **7 consecutive coordinated actions** on the exact same tower slot: `PlaceAce` (`0.3s`) → `UpgP2 × 4` (`1.2s`) → `Ability` (`0.3s`) → `Sell` (`0.3s`) = **`2.10s`** (plus `0.30s` per Farm sold → **`2.70–3.30s`** total!).
   - On `offside` (`14.36s` RBS), a Bloon-Boosted Ceramic (`3.0×` speed) crosses `50%` of the entire track in **`2.39s`**. Under stochastic PPO exploration (`H(type) ≈ 1.4–1.6`), chaining 6–7 exact sequential steps without a single `Wait`/`Send`/`SetTarget` interruption has negligible exploration probability (`< 10^-4`), starving credit assignment.
2. **P1 — Multi-Wait Sleep (`Wait4 = 1.2s`, `Wait12 = 3.6s`) Ignores Live MOABs & Cash/Ability Readiness (`v5_mdp.rs:1079–1085`):**
   - `woke[pi]` only fires on `done || round_changed || life_lost || opp_bb_activated || new_sent_spawned || intent_wake[pi]`.
   - With `--disable-reserve` (`rl/train_v5.py:2257`), `intent_wake` is permanently `false`. Once a BFB/ZOMG has already spawned, sampling `Wait12` sleeps for **`3.6 seconds`** until `life_lost` — fatal for GZ micro!
3. **P1 — Blind Per-Tower Cooldown & Shadowed `min_ability_cd_norm` (`obs.rs:285, 845, 1166`):**
   - Each tower slot encodes only binary `ability_ready ∈ {0, 1}` (`tower[8]`). The sole continuous cooldown scalar (`obs[1012] = min_ab_cd / 50.0`) takes `min` across **all** own ability towers, collapsing to `0.0` whenever an SMFC or second GZ is ready — making it impossible to distinguish a spent GZ (`44s` left → must sell-rebuy!) from an almost-ready GZ (`2s` left → hold cash!).
4. **P1 — `$4,700` Capital Trap & Hard Affordability Masking (`v5_mdp.rs:581–615`):**
   - Before reaching `$17,000` cash, `UpgradeP2` on a `0-3` Ace is masked `False`. Unless the policy *first* sells Farms/spent GZ to push cash above `$17,000`, the `0-4` upgrade never even enters the legal support to be explored!
5. **P2 — `own_farm_sell_liquidity` (`obs[1100]`, `obs.rs:1098–1104`) Excludes Ace/SMFC Sellback:**
   - Selling a spent `0-4` GZ generates `$17,360` (80% of rebuy cost), yet `obs[1100]` only sums Banana Farm sell values, hiding GZ-cycle liquidity from the actor/critic.

### 3.3 Map Geometry Observations Audit (`obs[796..802)`) — Why `bloon_circles` Collapsed (`2%–8%`)

**Live `btdb_env` Measurement of `obs[796..802)` Across Key & All 71 Calibrated Maps:**

Layout (`obs.rs:897–906`, `btdb-py/src/lib.rs:133–139`):
`[ai_rbs / 25.0, sent_rbs / 25.0, num_ai_lanes * 0.25, water_frac, max_farm_slots / 16.0, same_paths]`

| Map (`slug`) | Track px `(AI, Sent)` | `obs[796]` `ai_rbs/25` | `obs[797]` `sent_rbs/25` | `obs[798]` `lanes*0.25` | `obs[799]` `water_frac` | `obs[800]` `farms/16` | `obs[801]` `same_paths` | True Geometry |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `offside` | `(1231, 1231)` | `0.5742` | `0.5742` | `0.25` | `0.0000` | **`1.0000`** *(sat)* | **`0.0`** *(aliased!)* | Single curve, **reversed** sent path, 0 loops |
| `battle_river` | `(2254, 2254)` | `0.9531` | `0.9531` | `0.25` | `0.0069` | `0.6250` | `1.0` | Winding S-river, water-split |
| `marsh` | `(1774, 2110)` | `0.9570` | `1.1406` | `0.25` | `0.0635` | `0.6875` | **`0.0`** | **Distinct** AI vs Sent loops |
| `battle_park` | `(2569, 2569)` | `1.1094` | `1.1094` | `0.25` | `0.0134` | **`1.0000`** *(sat)* | `1.0` | Long 3-switchback classic |
| `bloon_circles` | `(3042, 3042)` | `1.3203` | `1.3203` | `0.25` | `0.0040` | **`1.0000`** *(sat)* | `1.0` | **~4.6 overlapping loops**, `3042px` coiled center |

**Exact Findings Across All 71 Maps (`data/maps/*.toml`):**
1. **`ai_rbs` & `sent_rbs` are NOT saturated (`0/71` clamped):** Range across all 71 maps is `ai_rbs ∈ [7.91s, 33.01s]` (`[0.316, 1.320]`) and `sent_rbs ∈ [6.88s, 40.04s]` (`[0.275, 1.602]`), well below the `2.0` (`50.0s`) clamp.
2. **`max_farm_slots / 16.0` (`obs[800]`) IS heavily saturated (`46/71 = 64.8%` maps = `1.0000`):** `offside`, `bloon_circles`, `battle_park`, `indoor_pools`, `off_piste`, and `zen_garden` all emit `1.0000`.
3. **`same_paths` (`obs[801]`) is semantically aliased:** `52/71` maps have `same_paths = 0.0`, conflating **4 pure-reversal single-corridor maps** (`offside`, `concrete_alley`, `snowy_castle`, `yin_yang` — where 1 Dart defends both AI & Sent!) with **48 genuinely split-corridor maps** (`marsh`, `a_game`, `indoor_pools`, `ink_blot` — where AI & Sent require separate defenses!).
4. **Actor GRU (`rl/train_v5.py:782–791`) NEVER sees `cand_feats` (`128 × 17`) before selecting `action_type`:**
   - `forward_actor_step` reads ONLY `(obs, h, z)`. `cand_feats` is only queried by `place_q` *after* `PlaceDart`/`PlaceFarm`/`PlaceAce` is already sampled!
   - Thus, when deciding **strategic macro actions** (`SendGroupedRainbows` vs `PlaceFarm` vs `Upgrade`), the Actor GRU has **ZERO signal** for:
     - Loop overlap / self-crossings (`bloon_circles` has ~4.6 coiled loops where a single interior Dart covers `3–5×` more track than on `offside`, making R11–R13 rushes catastrophically negative EV);
     - Physical track length in pixels (`3042 px` vs `1231 px`, which sets bloon-histogram bucket width: `190.1 px/bucket` on `bloon_circles` vs `77.0 px/bucket` on `offside`, AND causes non-adjacent buckets `2, 5, 9, 13` to overlap physically!);
     - Effective Red speed (`px/s`) and `num_sent_lanes`.
   - Combined with `bloon_circles` being strictly OOD (`ai_rbs = 1.3203` vs max training map `vortex = 1.086`), the Actor GRU simply extrapolates its Offside/short-map R11–R13 rush policy onto a 4.6-loop ultra-long map and loses `92–98%`!

---

## Section 4 — Concrete R14 Stage 0 Engineering Recommendations

### 4.1 Zero-`sim_hash` Stage 0 Changes (Safe to Ship Immediately — Preserves All Checkpoints & Fork Archives!)

1. **Add `mode=28` in `crates/btdb-py/src/lib.rs`** (`26/32` external neural + `4/32 DfaRef` + `1/32 ProFarm` + `1/32 NFM/HFI/TFW`, balanced `3-even/3-odd` bot slots) and mandate `--no-dual-selfplay` in `scripts/run_nash_psro.py` for `mode=28` runs so `L = 512` (`512 % 8 == 0`, exact 8 minibatches).
2. **Harden `DfaReferenceBot` (`crates/btdb-sim/src/bots.rs`) — 4 Targeted Fixes:**
   - Fix `keep_smfc_resell_buf` early-return deadlock (`:6948–6998`) so Jugg #2, ODS, and Republics proceed above `smfc_exact_buf`.
   - Fix `2c` SMFC Camo fan-dart blindness (`:6214–6229`, `:6776–6797`) when `sent.has_camo` is active.
   - Make `2a` GZ liquidation + `PlaceAce` atomic (`:5725–5801`) and guard `gz_trigger` (`:5599`) against wasting `$4,340` nukes on intact `4000 HP` ZOMGs.
   - Swap `bs.bfb` ahead of `bs.fc_moab` on R20–R21 (`:7540–7543`) and replace the binary `rbs_scale` step (`:5490`) with continuous scaling.
3. **Fix OOD Hardcoded Coordinates in `GrandmasterDfaBot` & `ProFarmBot` (`crates/btdb-sim/src/bots.rs`):**
   - Guard `:2722, 2925, 2946, 3148, 3164` (`GM`) and `:1249, 1344, 1383, 1417, 1435` (`PF`) with `if map.slug == "offside"` and fall back to `pick_spatial_dart_spot` / `pick_spatial_ace_spot`. *(Note: fixes OOD9 benchmark integrity — re-baseline prior checkpoints on OOD9 if comparing apples-to-apples!)*
   - Optional Stage 0 polish: add `bs.grouped_rainbows` to `ProFarmBot` / `FarmAllOutBot` / Meta bots and add `x-3` MOAB Mauler to `CBM` + fix `HFI` `2-0` Ice gate.
4. **Zero-`sim_hash`, Warm-Start-Compatible Map Geometry Injection for `bloon_circles` & OOD Generalization (`rl/train_v5.py`):**
   - Pool static GPU `cand_feats` (`(M, 3, 128, 17)` — already resident on GPU!) per map into a ~34-dim summary (mean + max + top-4 mean of Dart `cov55`/`cov132`/`straight`/`bend`/`sent_frac`, Farm `pack_density`, Ace `micro`/`passive`) and inject it into `V5DFAGruPolicy.enc` and `critic_enc` via a **zero-initialized `nn.Linear(34, hidden)` residual**!
   - **Zero `sim_hash` change, zero `V5_OBS_DIM` change, 100% warm-start compatible with R13 checkpoints**, and gives the Actor GRU direct visibility into loop coverage & track density on unseen circular maps.
   - Pair with including at least 1 long circular/looped non-held-out training proxy (e.g., `vortex` / `battle_park` if not held-out, or a synthetic multi-loop map in `BattleMap::generate_synthetic`) so the `ai_rbs > 1.1` / high-loop regime is in-distribution during training.
5. **Reduce GZ Buy-Nuke-Sell Friction in V5 RL Wrapper (`crates/btdb-sim/src/v5_mdp.rs`):**
   - **No `sim_hash` change:** Force `wait_rem = 1` (prevent `Wait4`/`Wait12` sleep) whenever live `moab_hp > 0` or `sent_rbe_55 > 120` so multi-wait never sleeps through a BFB/ZOMG push.
   - Evaluate a dedicated **R20–R26 GZ Fork Drill** (or optional `QuickBuyGZ` macro only if pure-RL fork drills still stay `< 0.3 GZ/g`, keeping standard 52-action sim2real purity as the default).

### 4.2 Deferred `sim_hash`-Changing Items (DO NOT Touch in R14 Stage 0!)

- **`data/sends.toml` MOAB-class eco-penalty sync (`Bfb -140 → -100`, `Zomg -600 → -400`, `FastCooldownZomg -900 → -450`, plus live v6.24 HUD verification of Spaced ZOMG `$5,500` vs `$9,000`):** Touches `sim_hash` (invalidates all oracle caches and fork archives). **Defer** to a dedicated `v2026.6` sim-parity release once R14 exploitability and OOD generalization targets are closed.
- **`obs.rs` schema expansion (per-tower continuous `ability_cd_norm`, `path_spatial_overlap`, `track_len_px`, un-clamped `max_farm_slots / 32`, total Ace+Farm liquidity):** Does not touch `sim_hash`, but changes `V5_OBS_DIM` (`1102 → 1102+k`). Prefer the zero-init GPU `cand_feats` map-summary residual first in R14 so all R12/R13 PFSP checkpoints stay drop-in compatible with zero adapter friction!
