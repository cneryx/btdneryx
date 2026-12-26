# R14 Zero-Init GPU `cand_feats` Map-Summary Residual (`F-02`) — Drop-In Patch Spec

**Target Finding:** `docs/r14_sim_and_bot_audit.md` **Finding F-02 (P0 — Actor GRU blind to loop/crossing/coverage geometry, causing `bloon_circles` `2%–8%` OOD collapse)**.
**Verified Prototype:** `tests/test_r14_cand_map_summary_proto.py` (`100% PASS`, CPU-only across all 66 active cached maps + real `checkpoints_r12_qre_psro/psro/v5_psro_g1_s2/latest.pt`).

---

## 1. Design Summary & Invariants

| Property | Guarantee |
| :--- | :--- |
| **`sim_hash` impact** | **ZERO** (`btdb-sim` & `data/oracle_cache/` untouched) |
| **`V5_OBS_DIM` impact** | **ZERO** (stays `1102` / `1103` with `--rand-lock`) |
| **Summary dimension `D_map`** | **`48`** (`V5_MAP_SUMMARY_DIM = 48`, TensorCore-aligned `3 × 16`, static `(M, 48)` GPU tensor ≈ `3 KB` for `M=30`) |
| **Extra H2D / D2H copies** | **ZERO** — precomputed ONCE on GPU from existing `cand_feats_gpu (M, 3, 128, 17)` and indexed via existing static `map_ids` (`_g_mi0`, `g_learn_mi`, `g_mi1_all`, `buf_mids`) |
| **CUDA-Graph compatibility** | **100% static-shape, zero recapture** (`map_summaries_gpu.index_select(0, map_ids)` inside `_v5_oracle_step_static`) |
| **Warm-start drift (step 0)** | **Exact `0.00e+00`** max abs diff in `type_logits`, `h_out`, `h_new`, `raw_val`, `hc_new`, `tower_ptr_logits`, and `oracle_place_logits` when loading ANY `map_summary_dim=0` checkpoint (`r12_s2`, `r13_s1_gen`) |
| **Update-1 gradient flow** | **Immediate non-zero gradients** into `actor_map_proj.{weight,bias}` (`opt_actor`) and `critic_map_proj.{weight,bias}` (`opt_critic`, auto-routed by `_is_critic_param` via `critic_*` prefix!) |
| **Parameter overhead** | `+50,176` params (`2 × (48 × 512 + 512)`, `~0.19 MB` FP32 / `~0.095 MB` BF16) |
| **Backwards compatibility** | Default `map_summary_dim: int = 0` creates `None` projections; existing checkpoints and mixed-PFSP leagues (`map_summary_dim=0` + `map_summary_dim=48`) coexist seamlessly |

---

## 2. Exact `build_cand_map_summary(cand_feats)` Feature Layout (`D_map = 48`)

Input: `cand_feats` shape `(M, 3, K, 17)` (already on GPU in `rl/train_v5.py`, `scripts/eval_v5_scoreboard.py`, and `btdb_live/v5_adapter.py`).
Source 17-feature layout (`crates/btdb-sim/src/placement_oracle.rs:28, 1559–1635`):
`[0: valid, 1: x_norm, 2: y_norm, 3: role_0, 4: role_1, 5: role_2, 6: score_ai, 7: score_sent, 8: pct, 9: dist_track, 10: cov55, 11: cov132, 12: straight, 13: bend, 14: ai_frac, 15: sent_frac, 16: clearance]`.

All pooling uses NaN-safe masked statistics (`_masked_pool_stats`) over `valid = cand_feats[..., 0] > 0.5` with `top_k = 8` (masking invalid slots to `-1e9`, gathering `valid` on `topk` indices, and dividing by `top_valid.sum().clamp_min(1.0)` so maps with `< 8` valid slots such as `in_ruins`'s `5` Farm spots have zero NaNs and zero padding dilution):

| Dims | Block | Kind | Exact Features Pooled | F-02 Blind Spot Solved |
| :---: | :--- | :---: | :--- | :--- |
| `0..23` (`23`) | **A — Dart Combat & Track Geometry** | `Dart (0)` | `valid_frac` (`1`); `cov55`, `cov132`, `straight`, `bend` × `[mean, max, top8]` (`12`); `mean(clamp((cov132 - 0.80)/0.40, 0, 1))` (`1`, smooth BF16-safe loop depth); `dist_track`, `clearance`, `role_0 (trip)`, `role_1 (jugg)`, `role_2 (smfc)` × `[mean]` (`5`); `score_ai`, `score_sent` × `[mean, top8]` (`4`) | Exposes coiled loops (`bloon_circles` `cov132_top8=1.618` vs `offside` `0.988`), straightaways, bends, and land starvation (`shipwreck`) |
| `23..29` (`6`) | **B — AI / Sent Path Alignment** | `Dart (0)` | `mean(|ai_frac - sent_frac|)`, `mean(|ai_frac + sent_frac - 1|)`, `mean(clamp(1 - |ai - sent|/0.25, 0, 1))`, `mean(clamp(1 - |ai + sent - 1|/0.25, 0, 1))`, `mean(|score_ai - score_sent|)`, `mean(score_sent - score_ai)` | **Resolves `obs[801]` (`same_paths`) aliasing** with smooth Lipschitz-continuous ramps (strict `<0.008` BF16-vs-FP32 sim2real parity!) between reversed single-corridor (`offside`) vs shared same-dir (`bloon_circles`) vs split-corridor (`marsh`) + AI/Sent asymmetry |
| `29..39` (`10`) | **C — Farm Real Estate & Economy** | `Farm (1)` | `valid_frac` (`1`); `role_0 (farm_total)` `[mean]` (`1`); `role_1 (non_interference)` `[mean, top8]` (`2`); `role_2 (pack_density)` `[mean, max, top8]` (`3`); `dist_track`, `clearance`, `cov132` × `[mean]` (`3`) | **Resolves `obs[800]` (`max_farm_slots/16`) saturation** (`in_ruins=0.039`, `battle_river=0.250`, `battle_park=0.508`, `bloon_circles=0.789`, `offside=1.000`) |
| `39..48` (`9`) | **D — Ace Flight & Micro** | `Ace (2)` | `valid_frac` (`1`); `role_0 (ace_micro)` `[mean]` (`1`); `role_1 (ace_passive)`, `role_2 (ace_micro_gain)` × `[mean, max, top8]` (`6`); `cov132` `[mean]` (`1`) | Exposes ODS passive efficiency, lobe-micro ceiling, and Ace pad availability (`ice_flow=0.258`, `battle_river=0.648`, `bloon_circles=1.000`) |

### Empirical 66-Map Discriminability Check (`data/oracle_cache/*_k128_f17_v2.json`)

- **Shape & Bounds:** `(66, 48)` `float32`, **`0` NaNs/Infs**, global range **`[-0.7019, 2.0000]`** (well inside `[-2, 2]`), strict **`< 0.008` BF16-vs-FP32 sim2real parity**.
- **Feature Spread:** `min_feat_std = 0.0420` across all 48 dims (**zero dead or constant dimensions**).
- **Global 66-Map Separation (`2,145` pairs):** Minimum pairwise L2 = **`0.5154`** (`baggage_claim <-> super_monkey_lane`).
- **`bloon_circles` Pairwise L2 Separation:**
  - `offside`: **`2.4981`** | `inlets`: **`1.8452`** | `marsh`: **`1.8001`** | `vortex`: **`1.5846`** | `battle_river`: **`1.5001`** | `area_52`: **`1.4571`** | `battle_park`: **`1.3667`**
- **Verified Real-Checkpoint Warm-Start (`checkpoints_r12_qre_psro/psro/v5_psro_g1_s2/latest.pt`, `1102`-dim `map_summary_dim=0` → `48`):**
  - Single-step & PackedSequence step-0 max abs drift: **`0.00e+00`** (`logits`, `val`, `place`, `ptr`).
  - Mixed-PFSP in-place slot reload drift (`48 → 0` legacy slot): **`0.00e+00`**.
  - Step-1 gradient norms: `actor_map_proj (W=2.4365e+00, b=4.2305e-01)`, `critic_map_proj (W=7.3338e-01, b=1.3330e-01)`.
  - Post-step-1 `bloon_circles` vs `offside` sensitivity (identical `obs`): `max|d_logits| = 2.2139e-02`, `|d_val| = 2.6320e-02`.

---

## 3. Drop-In Patch Spec (Exact Line Numbers)

### 3.1 `rl/train_v5.py`

1. **Constants & `build_cand_map_summary` (right before `class V5DFAGruPolicy` at `rl/train_v5.py:535`):**
   - Add `V5_MAP_SUMMARY_DIM = 48`, `_masked_pool_stats(...)`, and `build_cand_map_summary(cand_feats: torch.Tensor, top_k: int = 8) -> torch.Tensor` verbatim from `tests/test_r14_cand_map_summary_proto.py`.

2. **`V5DFAGruPolicy.__init__` (`rl/train_v5.py:545–576` & `_init_weights` at `670–755`):**
   - Add `map_summary_dim: int = 0` parameter to `__init__` and store `self.map_summary_dim = int(map_summary_dim)`.
   - After `self.critic_head` (`:607`):
     ```python
     if self.map_summary_dim > 0:
         self.actor_map_proj: Optional[nn.Linear] = nn.Linear(self.map_summary_dim, hidden)
         self.critic_map_proj: Optional[nn.Linear] = nn.Linear(self.map_summary_dim, hidden)
     else:
         self.actor_map_proj = None
         self.critic_map_proj = None
     ```
   - In `_init_weights` (`:695`):
     ```python
     if self.actor_map_proj is not None:
         nn.init.zeros_(self.actor_map_proj.weight)
         nn.init.zeros_(self.actor_map_proj.bias)
     if self.critic_map_proj is not None:
         nn.init.zeros_(self.critic_map_proj.weight)
         nn.init.zeros_(self.critic_map_proj.bias)
     ```
   - Note: `_is_critic_param` (`:1686`) checks `name.startswith("critic_")`, so `actor_map_proj` automatically routes to `opt_actor` and `critic_map_proj` automatically routes to `opt_critic` with **zero changes to `_make_adamw_groups`**.

3. **Actor & Critic Trunk Methods (`rl/train_v5.py:783–877`):**
   - `forward_actor_step(self, obs, h, z=None, map_summary: Optional[torch.Tensor] = None)` (`:783`):
     ```python
     x = self.enc(self._concat_z(obs, z))
     if self.actor_map_proj is not None and map_summary is not None:
         x = x + self.actor_map_proj(map_summary.to(dtype=x.dtype))
     ```
   - `forward_critic_step(self, obs_priv, hc, z=None, map_summary: Optional[torch.Tensor] = None)` (`:794`):
     ```python
     xc = self.critic_enc(self._concat_z(obs_priv, z))
     if self.critic_map_proj is not None and map_summary is not None:
         xc = xc + self.critic_map_proj(map_summary.to(dtype=xc.dtype))
     ```
   - `forward_actor_packed(..., map_summary_packed: Optional[torch.Tensor] = None)` (`:805–840`): add `if self.actor_map_proj is not None and map_summary_packed is not None: x = x + self.actor_map_proj(map_summary_packed.to(dtype=x.dtype))` inside BOTH the `use_bf16` autocast block (`:816`) and the FP32 branch (`:837`).
   - `forward_critic_packed(..., map_summary_packed: Optional[torch.Tensor] = None)` (`:842–877`): same for `self.critic_map_proj` inside BOTH the `use_bf16` autocast block (`:853`) and the FP32 branch (`:874`).

4. **`act_v5_batch` (`rl/train_v5.py:1422–1470`):**
   - Add optional parameter `map_summaries: Optional[torch.Tensor] = None` (default `None`) right after `oracle_cand_xy` (`:1441`).
   - Before `forward_actor_step` (`:1461`):
     ```python
     ms_batch = (
         map_summaries.index_select(0, map_ids_gpu)
         if (map_summaries is not None and getattr(model, "map_summary_dim", 0) > 0)
         else None
     )
     ```
   - Pass `map_summary=ms_batch` to `model.forward_actor_step` (`:1462`) and `model.forward_critic_step` (`:1464`).

5. **Checkpoint Save / Adapt / Load (`rl/train_v5.py:1718–1858`):**
   - `save_v5_checkpoint` (`:1734`): add `"map_summary_dim": int(getattr(model, "map_summary_dim", 0)),` to `payload`.
   - `_adapt_v5_state_dict` (`:1756`): add `target_map_summary_dim: int = 0`. When `target_map_summary_dim > 0`, insert zero-initialized `actor_map_proj.{weight,bias}` and `critic_map_proj.{weight,bias}` matching `enc.0.weight` `(hidden, dtype, device)` if absent (or validate exact shape if present).
   - `load_v5_model` (`:1787`): add `target_map_summary_dim: int = 0`. Infer `ckpt_ms_dim = int(ckpt.get("map_summary_dim", 0))` (fallback: `int(ckpt["model"]["actor_map_proj.weight"].shape[1])` if key present). Validate no conflicting non-zero dims, set `eff_ms_dim = max(ckpt_ms_dim, int(target_map_summary_dim))`, pass `map_summary_dim=eff_ms_dim` to `V5DFAGruPolicy(...)` (`:1834`) and `target_map_summary_dim=eff_ms_dim` to `_adapt_v5_state_dict(...)` (`:1849`).

6. **CUDA-Graph Static Step `_v5_oracle_step_static` (`rl/train_v5.py:2027–2070`):**
   - Add optional parameter `map_summaries: Optional[torch.Tensor] = None` (default `None`).
   - Before `forward_actor_step` (`:2063`):
     ```python
     ms_batch = (
         map_summaries.index_select(0, map_ids)
         if (map_summaries is not None and getattr(model, "map_summary_dim", 0) > 0)
         else None
     )
     ```
   - Pass `map_summary=ms_batch` to `model.forward_actor_step` (`:2064`) and `model.forward_critic_step` (`:2066`).

7. **Training Setup, PFSP League & CLI (`rl/train_v5.py:2494–2705`, `3386–3665`, `4630–5045`, `5275–5340`, `5485–5660`, `6105`):**
   - **CLI `parse_args` (`:6105`):** Add `--map-summary-dim`, `type=int`, `default=0` (set `--map-summary-dim 48` for R14 runs; `0` preserves 100% legacy behavior).
   - **Precompute static GPU summaries (`:2496`):**
     ```python
     map_summary_dim = int(getattr(args, "map_summary_dim", 0))
     if map_summary_dim > 0 and place_mode != "oracle_ptr":
         raise ValueError("--map-summary-dim > 0 requires --spatial-arch oracle_ptr")
     map_summaries_gpu = (
         build_cand_map_summary(cand_feats_gpu).to(device=device, dtype=amp_dtype)
         if place_mode == "oracle_ptr"
         else None
     )
     ```
     *(Always computing `map_summaries_gpu` when `place_mode == "oracle_ptr"` takes `< 0.2 ms` once at startup and lets PFSP opponents with `map_summary_dim=48` work even if the learner has `map_summary_dim=0`!)*
   - **Model & `pol_inf` creation (`:2508–2550`):** Pass `map_summary_dim=map_summary_dim` to `V5DFAGruPolicy(...)` (`:2509`, `:2537`) and `target_map_summary_dim=map_summary_dim` to `load_v5_model(...)` (`:2521`). Note: if `--init-ckpt` itself has `map_summary_dim > 0` and `--map-summary-dim 0` was omitted, either set `map_summary_dim = max(map_summary_dim, loaded.map_summary_dim)` BEFORE constructing `model`/`pol_inf`, or warn explicitly!
   - **Resume optimizer guard (`:2568`):** Extend condition to:
     `if int(init_ckpt_dict.get("obs_dim", model_obs_dim)) == model_obs_dim and int(init_ckpt_dict.get("map_summary_dim", 0)) == model.map_summary_dim:`
   - **Mixed-PFSP League (`:2598–2680`, `:5790`):**
     - Track `opp_map_summary_dim = model.map_summary_dim`; update `opp_map_summary_dim = max(opp_map_summary_dim, int(m_lg.map_summary_dim))` while loading `--league-dir` (`:2629`).
     - Pass `target_map_summary_dim=opp_map_summary_dim` to `_adapt_v5_state_dict(...)` at `:2633` AND `:5791` (cycle snapshot append).
     - Pass `map_summary_dim=opp_map_summary_dim` when allocating `opp_slots[s_i]` at `:2670`.
     - Because `_adapt_v5_state_dict` inserts exact-zero `actor_map_proj`/`critic_map_proj` tensors for legacy `map_summary_dim=0` league checkpoints, `_load_sd_inplace` (`:2691`) cleanly zeros out those parameters when rotating from a `48`-dim opponent to a `0`-dim opponent with **zero stale weights and zero CUDA-Graph recapture**!
   - **CUDA-Graph Rollout Call Sites (`:3386`, `:3423`, `:3561`, `:3601`, `:3631`, `:3651`):** Pass `map_summaries=map_summaries_gpu` to all 6 `_v5_oracle_step_static(...)` calls.
   - **Non-CUDA-Graph Rollout Call Sites (`:4621`, `:4758`, `:4899`, `:4971`, `:5034`):** Pass `map_summaries=map_summaries_gpu` to all 5 `act_v5_batch(...)` calls.
   - **Bootstrap `next_val` Critic Calls (`:5286`, `:5306`, `:5328`):**
     - `mi0_T = mids_pin.to(device, non_blocking=use_cuda)` → pass `map_summary=map_summaries_gpu.index_select(0, mi0_T)` (`:5286`).
     - If `use_v4_sparring`: `mi0_v4_T = mids_v4_pin.to(device, non_blocking=use_cuda)` → pass `map_summary=map_summaries_gpu.index_select(0, mi0_v4_T)` (`:5306`).
     - If `dual_sp`: pass `map_summary=map_summaries_gpu.index_select(0, mi0_T.index_select(0, sp_env_t))` (`:5328`).
   - **PPO Packed Update (`:5475–5660`):**
     - Right after `obs_p_priv = obs_flat.index_select(0, f_idx)` (`:5476`):
       ```python
       ms_p = (
           map_summaries_gpu.index_select(0, mi_flat.index_select(0, f_idx))
           if (map_summaries_gpu is not None and model.map_summary_dim > 0)
           else None
       )
       ```
     - Pass `map_summary_packed=(ms_p if use_cuda else ms_p.float()) if ms_p is not None else None` into:
       1. `critic_only` `model.forward_critic_packed(...)` (`:5487`),
       2. main `model.forward_actor_packed(...)` (`:5517`),
       3. main `model.forward_critic_packed(...)` (`:5652`).

---

### 3.2 `scripts/eval_v5_scoreboard.py`

1. **`_load_v5_for_eval` (`scripts/eval_v5_scoreboard.py:415–425`):**
   - Calls `load_v5_model(...)` from `rl.train_v5` — **automatically loads `map_summary_dim` from checkpoint metadata with zero changes!**
2. **`evaluate_v5_vs_bot` (`scripts/eval_v5_scoreboard.py:638–668`, `751–775`):**
   - Import `build_cand_map_summary` alongside `act_v5_batch` (`:638`).
   - Right after `cand_feats_g = ...` (`:661`):
     ```python
     map_summaries_g = build_cand_map_summary(cand_feats_g).to(device=device, dtype=amp_dtype)
     ```
     (and `map_summaries_g = None` in the `else` branch at `:666`).
   - Pass `map_summaries=map_summaries_g` into `act_v5_batch(...)` (`:769`).
3. **`evaluate_v5_h2h_half` (`scripts/eval_v5_scoreboard.py:882–925`, `1027–1048`):**
   - Import `build_cand_map_summary` alongside `act_v5_batch` (`:882`).
   - Right after `cand_feats_g = ...` (`:917`):
     ```python
     map_summaries_g = build_cand_map_summary(cand_feats_g).to(device=device, dtype=amp_dtype)
     ```
     (initialized to `None` at `:913`).
   - Pass `map_summaries=map_summaries_g` into both `act_v5_batch(...)` calls (`:1032` and `:1042`).

---

### 3.3 `btdb_live/v5_adapter.py`

1. **`_LoadedV5Member` (`btdb_live/v5_adapter.py:970–984`):**
   - Add `map_summary_dim: int = 0` and `map_summary_cache: Dict[str, torch.Tensor] = field(default_factory=dict)` (or initialize `{}` in `_load_v5_member`).
2. **`_load_v5_member` (`btdb_live/v5_adapter.py:1056–1113`):**
   - Infer `map_summary_dim` safely with state_dict fallback right after `spatial_feat_dim` (`:1081`):
     ```python
     map_summary_dim = int(
         ckpt.get(
             "map_summary_dim",
             state_dict["actor_map_proj.weight"].shape[1] if "actor_map_proj.weight" in state_dict else 0,
         )
     )
     ```
   - Pass `map_summary_dim=map_summary_dim` into `V5DFAGruPolicy(...)` (`:1083`) and store it on `_LoadedV5Member` (`:1098`).
3. **`V5LiveAgent._ensure_oracle_keys_cached` (`btdb_live/v5_adapter.py:1203–1215`):**
   - Import `build_cand_map_summary` from `rl.train_v5`.
   - Compute `map_sum_t = build_cand_map_summary(cand_feats_t).to(device=self.device, dtype=torch.float32)` `(1, 48)` once per map slug and cache `m.map_summary_cache[slug] = map_sum_t` for every member `m`.
4. **`V5LiveAgent.act` (`btdb_live/v5_adapter.py:1296–1302`):**
   - Fetch `map_sum_t = m.map_summary_cache.get(self.map_slug) if m.map_summary_dim > 0 else None`.
   - Pass `map_summary=map_sum_t` to `m.model.forward_actor_step(obs_t, self.hx, z=z_t, map_summary=map_sum_t)` (`:1299`) and `m.model.forward_critic_step(obs_t, self.hc, z=z_t, map_summary=map_sum_t)` (`:1300`).

---

## 4. Post-R13 3-Minute Integration & Smoke Checklist

1. Apply the 3 file patches above (`rl/train_v5.py`, `scripts/eval_v5_scoreboard.py`, `btdb_live/v5_adapter.py`).
2. Run CPU parity & gradient test:
   ```powershell
   $env:CUDA_VISIBLE_DEVICES=""; .venv\Scripts\python.exe tests\test_r14_cand_map_summary_proto.py
   ```
3. Run 2-update GPU CUDA-Graph smoke test warm-starting from R13/R12 checkpoint with `--map-summary-dim 48 --num-envs 64 --rollout-steps 32 --updates 2` (verify zero CUDA-Graph errors, non-zero `actor_map_proj`/`critic_map_proj` norms, clean checkpoint roundtrip in `eval_v5_scoreboard.py` and `btdb_live/v5_adapter.py`).
4. Launch R14 generalizer (`--map-summary-dim 48`) warm-started from `r13_s1_gen` with **exact `0.00e+00` step-0 drift**!
