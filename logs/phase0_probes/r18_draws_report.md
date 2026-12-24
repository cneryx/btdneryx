# Phase 0.1 Probe — R18 Draw Forensics

- **Timestamp (UTC):** `2026-12-24T08:02:49Z`
- **Git Rev:** `4454785`
- **Verified `sim_hash`:** `c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228`
- **Protocol:** Native `T=1.0/stoch`, `sim2real=True`, stateless per-env RNG, mirrored seeds `97001..97050` x 2 seats (`100` games/matchup), pre-auto-reset tick-by-tick capture on every draw.
- **Per-draw JSONL:** `logs/phase0_probes/r18_draws.jsonl` (`125` draws logged)

## 1. Headline Matchup & Draw Summary

| Matchup | W-D-L (Cand) | Score `(W+0.5D)/N` | Draws | Draw Rate | Draw Rounds | Draw Causes |
| :--- | :---: | ---: | ---: | ---: | :--- | :--- |
| `lam095_s301_vs_v4_macro_v1` | `47-51-2` | **72.50%** | `51` | 51.0% | `{'18': 51}` | `{'same_tick_double_ko': 51}` |
| `lam099_s302_vs_v4_macro_v1` | `24-74-2` | **61.00%** | `74` | 74.0% | `{'18': 74}` | `{'same_tick_double_ko': 74}` |
| **Pooled** | `71-125-4` | **66.75%** | **`125`** | **62.5%** | `{'18': 125}` | `{'same_tick_double_ko': 125}` |

## 2. Fatal Leak Attribution (Exact Tick `k-1` Pre-Death State Before Auto-Reset)

- **Fatal leak source pair (P0 vs P1):** `{'P0=Sent | P1=Sent': 125}`
- **Fatal leak source across all `250` dying seats:** `{'Sent': 250}`
- **Fatal leak bloon `Source:Kind` across all dying seats:** `{'Sent:Moab': 250}`
- **Fatal leak spawn round & source:** `{'R18(Sent)': 250}`
- **Terminal tick `[min, median, max]`:** `[6431, 6539.0, 6797]` | **Sub-tick inside 6-tick step:** `{'4': 125}`

## 3. R18 Sends (`Moab` / `FastCooldownCeramic`) & Unspent Tower Boosts

- **R18 sends (`Moab` / `FastCooldownCeramic`):** `{'both_sent_r18_any': 125, 'both_sent_moab': 125, 'either_sent_moab': 125, 'both_sent_fcceram': 122, 'either_sent_fcceram': 125, 'avg_r18_moab_p0': 1.22, 'avg_r18_moab_p1': 1.24, 'avg_r18_fcceram_p0': 3.82, 'avg_r18_fcceram_p1': 3.74}`
- **Unspent Tower Boosts (at least 1 seat had TB left):** `91/125` (`72.8%`)
- **Unspent Tower Boosts (both seats had TB left):** `18/125` (`14.4%`)
- **P0 TB left histogram:** `{'0': 70, '1': 36, '2': 16, '3': 3}` | **P1 TB left histogram:** `{'0': 71, '1': 38, '2': 13, '3': 3}`
- **TB active at death `[P0, P1]`:** `[29, 43]` | **TB on cooldown at death `[P0, P1]`:** `[15, 11]`

## 4. Mirrored & `+/-1-Step` Timing Sensitivity

- **`first_r18_send_step(P0) - first_r18_send_step(P1)`:** `{'0': 125}`
- **`first_moab_step(P0) - first_moab_step(P1)`:** `{'0': 125}`
- **`first_fcceram_step(P0) - first_fcceram_step(P1)`:** `{'-37': 1, '-23': 1, '-10': 1, '-9': 1, '-8': 1, '-7': 1, '-5': 1, '-4': 1, '-3': 3, '-2': 3, '-1': 15, '0': 61, '1': 17, '2': 1, '3': 6, '4': 4, '6': 2, '15': 1, '16': 1}`
- **Direct `+/-1-step` shift from R18 start (open-loop replay of recorded actions):**
  - Exact replay: `{'DRAW': 125}`
  - P0 delayed +1 step (`0.30s`): `{'P1_WIN': 125}`
  - P1 delayed +1 step (`0.30s`): `{'P0_WIN': 125}`
- **Mirrored seed pairs (`seat=0` vs `seat=1` on identical seeds):** `{'s0=D,s1=D': 41, 's0=W,s1=D': 21, 's0=D,s1=W': 19, 's0=W,s1=W': 15, 's0=L,s1=D': 2, 's0=W,s1=L': 1, 's0=D,s1=L': 1}` (both-draw pairs=`41`, median `|tick_s0 - tick_s1|`=`54.0`)

## 5. Sample Draw Traces (First 3 Draws)

### Sample 1: `lam095_s301_vs_v4_macro_v1` seed=`97033` seat=`0` (`lam095_s301` vs `v4_macro_v1`)
- **Terminal:** `R18` tick `6449` (`t=322.445s`, cause=`same_tick_double_ko`)
- **Lives (last 6 steps):** `R18@t6414(89/127) -> R18@t6420(89/127) -> R18@t6426(89/127) -> R18@t6432(89/127) -> R18@t6438(89/127) -> R18@t6444(89/127)`
- **Final 6-tick step tick-by-tick:** `t6444(89/127) -> t6445(89/127) -> t6446(89/127) -> t6447(89/127) -> t6448(89/127) -> t6449(0/0)`
- **P0 pre-death:** lives=`89`, cash=`$267.7`, TB_left=`0` (act=`0.7s`, cd=`28.7s`), R18 Moab=`1`, R18 FCCeram=`3`, fatal=`[('Sent', 'Moab', 1439, 18, 3.44)]`
- **P1 pre-death:** lives=`127`, cash=`$484.2`, TB_left=`0` (act=`0.0s`, cd=`0.0s`), R18 Moab=`1`, R18 FCCeram=`5`, fatal=`[('Sent', 'Moab', 1369, 18, 3.44)]`
- **Timing perturbation:** `{'exact_replay': 'DRAW@R18', 'p0_delayed_1step': 'P1_WIN@R18', 'p1_delayed_1step': 'P0_WIN@R18'}`

### Sample 2: `lam095_s301_vs_v4_macro_v1` seed=`97009` seat=`0` (`lam095_s301` vs `v4_macro_v1`)
- **Terminal:** `R18` tick `6455` (`t=322.745s`, cause=`same_tick_double_ko`)
- **Lives (last 6 steps):** `R18@t6420(126/60) -> R18@t6426(126/60) -> R18@t6432(126/60) -> R18@t6438(126/60) -> R18@t6444(126/60) -> R18@t6450(126/60)`
- **Final 6-tick step tick-by-tick:** `t6450(126/60) -> t6451(126/60) -> t6452(126/60) -> t6453(126/60) -> t6454(126/60) -> t6455(0/0)`
- **P0 pre-death:** lives=`126`, cash=`$111.3`, TB_left=`0` (act=`0.0s`, cd=`26.6s`), R18 Moab=`1`, R18 FCCeram=`3`, fatal=`[('Sent', 'Moab', 1466, 18, 3.44)]`
- **P1 pre-death:** lives=`60`, cash=`$468.2`, TB_left=`0` (act=`0.0s`, cd=`0.0s`), R18 Moab=`1`, R18 FCCeram=`5`, fatal=`[('Sent', 'Moab', 1437, 18, 3.44), ('AI', 'Green', 1466, 18, 3.87)]`
- **Timing perturbation:** `{'exact_replay': 'DRAW@R18', 'p0_delayed_1step': 'P1_WIN@R18', 'p1_delayed_1step': 'P0_WIN@R18'}`

### Sample 3: `lam095_s301_vs_v4_macro_v1` seed=`97028` seat=`0` (`lam095_s301` vs `v4_macro_v1`)
- **Terminal:** `R18` tick `6455` (`t=322.745s`, cause=`same_tick_double_ko`)
- **Lives (last 6 steps):** `R18@t6420(110/88) -> R18@t6426(110/88) -> R18@t6432(110/88) -> R18@t6438(110/88) -> R18@t6444(110/88) -> R18@t6450(110/88)`
- **Final 6-tick step tick-by-tick:** `t6450(110/88) -> t6451(110/88) -> t6452(110/88) -> t6453(110/88) -> t6454(110/88) -> t6455(0/0)`
- **P0 pre-death:** lives=`110`, cash=`$70.9`, TB_left=`0` (act=`0.0s`, cd=`0.0s`), R18 Moab=`1`, R18 FCCeram=`4`, fatal=`[('Sent', 'Moab', 1485, 18, 3.44)]`
- **P1 pre-death:** lives=`88`, cash=`$352.4`, TB_left=`0` (act=`0.0s`, cd=`0.0s`), R18 Moab=`1`, R18 FCCeram=`4`, fatal=`[('Sent', 'Moab', 1563, 18, 3.44)]`
- **Timing perturbation:** `{'exact_replay': 'DRAW@R18', 'p0_delayed_1step': 'P1_WIN@R18', 'p1_delayed_1step': 'P0_WIN@R18'}`

