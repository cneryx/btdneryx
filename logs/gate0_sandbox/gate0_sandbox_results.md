# Gate 0 Live BTDB1 v6.24 Sandbox Physics Verification Report

**Environment:** Live `Bloons TD Battles` (`Battles-Win` v6.24, `2498x1405`) — **Offside Sandbox Mode ONLY** (mirrored right pitch converted to canonical `480x640`).  
**Harness:** [sandbox_gate0_physics.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/sandbox_gate0_physics.py)  
**Machine-readable results:** [gate0_sandbox_results.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/gate0_sandbox_results.json)

---

## Executive Summary (4/4 Checks Completed & Visually Verified)

| Check | Question | Live BTDB1 v6.24 Measurement | Current Sim (`towers.toml` / `bloons.toml`) | Actionable Finding |
|---|---|---|---|---|
| **1a** | `4-2` Juggernaut real damage & 2× pop HUD bug | **1 real dmg** vs Red/Blue/Lead (Blue -> 1 Red alive), **5 dmg** vs Ceramic (`2 hits` exact -> `2` intact Rainbows, zero cascade). HUD counts **`+2`** per 1-HP bloon (**2× bug confirmed 3/3**), **`+0`** on unpopped HP damage, **`+1`** when Ceramic shell breaks! | `juggernaut_damage = 1`, `juggernaut_ceramic_bonus = 4` (matches!) | Real damage matches `1 + 4 = 5`; HUD pops are **2× inflated on 1-HP bloons** and **1× per shell on Ceramics** (explains odd cascade totals like `1 + 4 + 8 + 16 = 29`!). |
| **1b** | `4-2` Juggernaut reload, ball speed & lifespan | Reload: **`1.42 s`** (median of 5 intervals: `1.39–1.43 s`). **Ball speed: `700 px/s`** (`695–706 px/s` on 550 px flights!). **Travel reach: `>= 551 px` (`>= 0.79 s`)** across full pitch, `0` wall bounces. | `cooldown = 1.40 s`, **`speed = 360.0 px/s`**, `lifetime = 1.65 s` (`594 px`), `bounces = 0` | **MAJOR DISCREPANCY:** Real Juggernaut ball travels at **`~700 px/s`** (**1.94× faster** than `towers.toml`'s `360 px/s`!). Cooldown (`1.40–1.42 s`) & `0` bounces match; set `speed ≈ 700.0` & `lifetime ≈ 0.85 s` (`~595 px`). |
| **2** | Off-pitch `1-3` ODS Ace (`(254,520)` O Path) inward firing | **STILL FIRES FULL 16-DART VOLLEYS WHILE OFF-PITCH (`y > 640`)!** Darts cross `y = 640` inward onto the pitch and actively damage Ceramics (`f36..f66`). | Must **NOT** mute Ace firing when plane is outside `[0..480, 0..640]`. | **100% Confirmed:** Off-pitch Ace keeps firing; inward-aimed darts enter pitch and hit bloons. |
| **3** | `0-4` Ground Zero (`400 dmg`) vs 1 MOAB (`200 HP`) soak | **FULL WIPE (NO MOAB SOAK STOP)!** 1 GZ (`pre_gz=0`) completely obliterated the MOAB **and all 4 child Ceramics** (`0` bloons left on full `480x640` pitch; HUD pops **`+5`** on both `r0` & `r1`: `0->5`, `5->10`). | Verify GZ cascades leftover `200 dmg` into MOAB's 4 child Ceramics (rather than stopping at the `200 HP` shell). | **CRITICAL FINDING:** Real BTDB1 v6.24 GZ one-shots MOAB + all 4 child Ceramics cleanly (`616 RBE` wiped). |
| **4** | `0-0` Dart (`129 px`) vs 1 MOAB targeting range `R_moab` | **Broadside (straight `seg 18`):** `176.2 px` FIRED vs `184.5 px` IDLE -> **`R_moab ≈ 180 px` (`+51 px` offset)**. **Corner/tail-facing:** `195.1 px` FIRED vs `199.7 px` IDLE -> **`R_moab ≈ 197 px` (`+68 px` offset)**. | `base_range = 129.0 px`, `moab.radius = 57.0 px` (`129 + 57 = 186 px`) | **Confirmed:** Towers target MOABs by full blimp hull edge (`~+51 px` broadside, `~+68 px` nose/tail), **NOT** center-only (`+0 px`). Also discovered BTDB1 HUD `Pops:` stays `0` on unpopped MOAB HP damage! |

---

## Detailed Evidence & Visually Verified Proofs

### Check 1 — `4-2` Juggernaut (`(336, 454)`, `First`, `Sell: $2528`, Pips `4-2`)
- **Tower panel proof:** [check1_jugg_panel.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check1_jugg_panel.png)
- **Check 1a — Single-Bloon Pop Audit (`n=3` Red, `n=2` Blue, `n=2` Lead Hit 1, `n=2+3` Ceramic):**
  - **1 Red (`1 RBE`):** HUD `0 -> 2 -> 4 -> 6` (**`+2`** on 3/3 repeats) — 100% proves the BTDB1 Mobile/Steam **2× Juggernaut HUD pop-count bug** ([check1a_audit_red_r0.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check1a_audit_red_r0.png)).
  - **1 Blue (`2 RBE`):** HUD `6 -> 8 -> 10` (**`+2`** per hit), while video strip [check1a_audit_blue_r0_strip.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check1a_audit_blue_r0_strip.png) visually proves **1 intact Red bloon survives** -> Juggernaut deals **1 real damage** to normal bloons (NOT 2!).
  - **1 Lead (Hit 1 only):** HUD `10 -> 12 -> 14` (**`+2`** per hit), Lead pops into 2 intact Blacks ([check1a_audit_lead_hit1_r0.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check1a_audit_lead_hit1_r0.png)).
  - **1 Ceramic (`10 HP + 2 Rainbows`):**
    - Hit 1 ([check1a_ceramic_hit1.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check1a_ceramic_hit1.png)): cracks Ceramic (`5 dmg`, `5 HP` left; `+0` HUD pops).
    - Hit 2 ([check1a_ceramic_hit2.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check1a_ceramic_hit2.png)): breaks remaining `5 HP` into **exactly 2 intact Rainbows** (zero leftover cascade); HUD increments by **`+1`** (`14 -> 15`, `15 -> 16`, [check1a_audit_ceram_r0.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check1a_audit_ceram_r0.png)).
    - Full cascade (`r0`/`r2` = `+29`): `1 (Ceramic) + 2×2 (Rainbows) + 4×2 (Zebras) + 8×2 (Black/White) = 29` exact!
- **Check 1b — Reload Cooldown, Ball Speed & Lifespan:**
  - 5 back-to-back launch intervals across `check1a_ceramic`, `check1b_jugg`, and `check1b_long`: `1.393 s`, `1.409 s`, `1.422 s`, `1.431 s`, `1.434 s` -> **median `1.422 s`** (mean `1.418 s`, vs `1.40 s` in `towers.toml`).
  - Ball linear-fit speed across 7 tracked balls:
    - `(336, 454)` 4-ball burst ([check1b_jugg_trajectories.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check1b_jugg_trajectories.png)): `645.9`, `689.0`, `725.6`, `710.6 px/s` (median **`699.8 px/s`**).
    - `(80, 580)` full-pitch diagonal ([check1b_long_trajectories.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check1b_long_trajectories.png)): `694.7`, `706.2 px/s` (median **`700.4 px/s`**, `rms = 4.4 px` over 25 frames, reaching **`547.4 px`** and **`550.8 px`** in `0.79 s` right up to the right wall / top banner without expiring in open air, `0` bounces).

### Check 2 — Off-Pitch `1-3` ODS Monkey Ace (`(254, 520)`, `O Path`, `Sell: $4160`)
- **Annotated Proof:** [check2_offpitch_ace_proof.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check2_offpitch_ace_proof.png)
- **Panel Crop:** [check2_ace_panel.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check2_ace_panel.png)
- Across `f36..f48` (`t=1.14..1.52 s`), the Ace plane is completely hidden behind the bottom brick wall (`y_canon > 640`), yet a full radial dart fan emerges across `y = 640` traveling straight up across the Ace pad onto the pitch.
- Across `f54..f66` (`t=1.70..2.08 s`), a second radial volley fires while the plane is still off-pitch (`y_canon ≈ 645`), and its inward-traveling darts visibly **crack a Ceramic bloon** on the lower track at `f66`.

### Check 3 — `0-4` Ground Zero Ace (`(60, 100)`, `Sell: $17360`, Pips `0-4`) vs 1 MOAB
- **Ability Dock UI Verification:** On the **Towers** tab in Sandbox Mode, the yellow radiation Ground Zero icon sits at normalized UV `(0.2085, 0.4599)` ([check3_gz_active_towers.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check3_gz_active_towers.png)).
- **Proof Strips:** [check3_gz_moab_proof.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check3_gz_moab_proof.png) and full-pitch verification [check3_gz_moab_fullpitch_verify.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check3_gz_moab_fullpitch_verify.png).
- **Pop Crops (`n=2`):**
  - `r0`: `pre_gz = 0` -> `after = 5` (`delta = +5`) ([check3_gz_moab_r0_pops.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check3_gz_moab_r0_pops.png))
  - `r1`: `pre_gz = 5` -> `after = 10` (`delta = +5`) ([check3_gz_moab_r1_pops.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check3_gz_moab_r1_pops.png))
- **Result:** Ground Zero (`400 dmg`) does **NOT** stop at the `200 HP` MOAB shell — it cascades through and wipes all 4 child Ceramics and all their descendants instantly, leaving `0` bloons alive anywhere on the `480x640` pitch.

### Check 4 — `0-0` Dart Monkey (`base_range = 129.0 px`, `Sell: $160`) vs 1 MOAB Targeting Threshold
- **Important HUD Discovery:** Damaging a MOAB without popping its `200 HP` shell registers **`Pops: 0`** on the BTDB1 v6.24 HUD (verified even at `dist = 60.4 px` in [check4v2_d060_closest.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check4v2_d060_closest.png)). Targeting acquisition was therefore verified via **isolated single-Dart pre/post rotation diff + visible in-flight darts**:
  - **Clean Straightaway Broadside (`seg 18`, perpendicular to MOAB side):**
    - `B0 (52, 185)`, `d = 135.1 px`: **FIRED** (`diff = 30.49`)
    - `B3 (28, 148)`, `d = 176.2 px`: **FIRED** (`diff = 29.50`, [check4_multi_B_proof.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check4_multi_B_proof.png))
    - `s_185 (35, 138)`, `d = 184.5 px`: **IDLE** (`diff = 0.00`, [check4_pin_s_185.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check4_pin_s_185.png))
    - `s_194 (35, 128)`, `d = 194.3 px`: **IDLE** (`diff = 0.00`)
    - -> **Broadside `R_moab ∈ [176.2, 184.5] px`** (**`offset = +47.2 .. +55.5 px`**, centered around `+51 px`, very close to `bloons.toml` `radius = 57.0 px`!).
  - **Corner / Tail-Facing (`y = 100`, closest track point `(305.3, 169.4)`):**
    - `d180 (140, 100)`, `d = 179.3 px`: **FIRED** (in-flight dart visibly impacting MOAB hull in [check4v2_d180_closest.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check4v2_d180_closest.png))
    - `c_185 (134, 100)`, `d = 184.8 px`: **FIRED** (`diff = 49.80`)
    - `c_190 (128, 100)`, `d = 190.4 px`: **FIRED** (`diff = 45.59`, [check4_pin_c_190.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check4_pin_c_190.png))
    - `c_195 (123, 100)`, `d = 195.1 px`: **FIRED** (`diff = 42.18`, [check4_pin_c_195.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check4_pin_c_195.png))
    - `c_200 (118, 100)`, `d = 199.7 px`: **IDLE** (`diff = 0.00`, [check4_pin_c_200.png](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate0_sandbox/check4_pin_c_200.png))
    - -> **Tail-facing `R_moab ∈ [195.1, 199.7] px`** (**`offset = +66.1 .. +70.7 px`**), showing BTDB1 uses the elongated MOAB blimp hull hitbox (`~51 px` half-width broadside, `~68 px` half-length nose-to-tail; a single circular approximation of `radius = 57.0 px` sits right between broadside and tail-on!).
