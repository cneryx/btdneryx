# Stage-10.0 Pure-RL Architecture Design: Weight-Preserving Decoupled Tower-Type & Live-Farm-Income Encoder (`tower_encoder_mode="decoupled_v1"`)

**Status:** Engineering Design Spec (Pre-Implementation, Read-Only Audit Complete)  
**Target Codebase:** `btdb-sim-v2026.5-parity` (`sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`, `V5_MASK_VERSION = v5-mask-2026.5-tgt1.5s-ace2s-24sends`)  
**Policy Class Location:** `V5DFAGruPolicy` in [`rl/train_v5.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/rl/train_v5.py#L543-L1085) *(note: `rl/models_v5.py` does not exist; new decoupled modules will live in `rl/decoupled_tower_encoder.py` mirroring `rl/cand_map_summary.py`, imported cleanly by `rl/train_v5.py`)*  
**Core Invariants:**
- **Zero `sim_hash` drift:** 0 bytes changed in `crates/**` or `data/**`; consumes the exact canonical `1102`-dim (and `1103`-dim `has_ep_locked_feature`) V5 observation tensor.
- **Zero Action Bans:** `forbid_subbrf_farm_p2 = False` — `0-1`, `0-2`, `0-3`/`2-3` Monkey Banks, `0-4`/`2-4` BIAs, and `4-2` BRFs remain 100% legal and learnable via pure win/loss RL (`shaping = 0.0`).
- **Exact `0.00e+00` Step-0 Weight-Preserving Warm-Start:** Splits pretrained `[220..796)` weights into 3 strictly disjoint type-gated branches (`Dart`, `Farm`, `Ace`) + zero-initialized live-farm-income & entity-pooling residuals (same pattern as `actor_map_res`/`critic_map_res`), retaining **100.00%** of Stage-8's learned micro, placement, anti-rush, and late-game skills at step 0 with **zero distillation step** while permanently breaking all weight/gradient sharing between Dart/Ace `path2` and Farm `path2`.
- **100% Backwards Compatibility:** Default `tower_encoder_mode="flat"` preserves bit-identical weights, state-dict keys, and logits for every legacy V5 checkpoint across trainer, CUDA-Graph eval, scoreboard, and `btdb_live`.

---

## 1. Root-Cause Audit: Why Legacy `V5DFAGruPolicy` Confounds `0-1` / `1-1` Banana Farms

Auditing [`rl/train_v5.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/rl/train_v5.py#L543-L960), [`crates/btdb-sim/src/obs.rs`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/obs.rs#L1-L340), [`crates/btdb-sim/src/state.rs`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/state.rs#L1445-L1470), [`crates/btdb-sim/src/tower.rs`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/tower.rs#L365-L386), and [`data/towers.toml`](file:///C:/Users/Chris/.t3/projects/btdneryx/data/towers.toml#L82-L108) confirms two coupled structural causes behind Stage-7/8's pure-RL `0-1`/`1-1` *Long Life Bananas* drift:

1. **Exact BTDB1 v6.24 Ground Truth (`data/towers.toml` & `state.rs`):**
   - In `btdb-sim`, non-bank bananas are auto-collected on emission. Both mid-round ([`state.rs:1456-1461`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/state.rs#L1456-L1461)) and end-of-round ([`state.rs:2941-2948`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/state.rs#L2941-L2948)) payouts check `if tower.path2 >= 2 { val *= 1.50; }`.
   - Therefore **`p2 == 1` (*Long Life Bananas*) adds exact `$0.00/round` income, `0` eco/round, and `0` DPS**, while burning `$250` liquid cash (`-$50` permanent net worth after `0.80` sellback) and lowering farm ROI (`income / invested_cost`).
   - Only `p2 == 2` (*Valuable Bananas*, `1.5x`), `p2 == 3` (*Monkey Bank*, `[675, 735, 945]` + `10%` interest + `+30` eco/round, cap `$5,000`), and `p2 == 4` (*BIA*, `[1500, 1560, 1770]` + `20%` interest + `+80` eco/round, cap `$20,000`) generate economic return.

2. **Three Shared-Weight Confounding Channels in Legacy `V5DFAGruPolicy`:**
   - **Leak 1 — `critic_enc.0` (`Linear(1106, 512)`):** All 48 tower slots `[220..508)` (own) and `[508..796)` (opp) enter a single first-layer linear projection. Because `push_tower` dynamically assigns the lowest free slot `0..23`, the same linear column `W[:, 220 + 12*s + 7]` is **shared across Dart `path2`, Ace `path2`, and Farm `path2`**. On Dart (`Sharp -> Razor -> Triple Darts -> SMFC`) and Ace (`Pineapple -> Spy Plane -> ODS -> GZ`), `path2` strongly predicts winning. That positive linear gradient bleeds directly onto `0-1`/`1-1` Farms, producing phantom positive `dV(0-0 -> 0-1) > 0` (compounded by `+$200` on `obs[1100]` `own_farm_sell_liquidity` vs a tiny `-0.015` shift in `ln(cash+1)/12`!).
   - **Leak 2 — `enc.0` (`Linear(1106, 512)`):** Identical shared slot-indexed `path2` column inside the actor trunk.
   - **Leak 3 — `tower_key_mlp` (`Linear(12, 64) -> SiLU -> Linear(64, 64)`):** The 24-slot Tower Pointer Head shares first-layer weights across Dart, Farm, and Ace slots, leaking high `UpgradeP2` (`verb_idx = 1`) query-key alignment from `0-0`/`1-0` Darts & Aces directly onto `0-0`/`1-0` Farms.

3. **Observation Audit (`crates/btdb-sim/src/obs.rs`):**
   - **Bank balance IS ALREADY in `obs`!** Slot offset `+10` (`bank_norm`) already encodes `clamp(bank_balance / bank_capacity, 0.0, 1.0)` for own Banks/BIAs (and for opp Banks/BIAs in unmasked `obs_priv`; masked to `0.0` on opp in `--sim2real` `obs_act`).
   - Screen-legal econ tail `[1094..1102)` already provides `opp_visible_farm_income_per_round / 5000`, `opp_visible_farm_sell_liquidity / 10000`, `own_farm_sell_liquidity / 10000`, and `own_farm_income_per_round / 5000`.
   - **Missing explicit signals (100% computable from `obs` with zero `sim_hash` change):** Per-farm invested cost, per-farm & total ROI (`income / invested_cost`), next-round Bank/BIA compound interest gain & cap saturation (`bank_is_full`), Bank/BIA end-of-round eco rate (`+30` / `+80`), explicit farm tier counts, and per-slot marginal `next_p1_cash_gain` / `next_p2_cash_gain`.

---

## 2. Architecture Specification: Weight-Preserving `tower_encoder_mode="decoupled_v1"`

### 2.1 Exact Algebra of the Weight-Copying Decoupling Trick (`0.00e+00` Step-0 Drift)

In BTDB1 DFA's canonical `obs` tensor, every tower slot $s \in \{0, \dots, 47\}$ has mutually exclusive binary type masks $(m_{s,\text{dart}}, m_{s,\text{farm}}, m_{s,\text{ace}}) \in \{0, 1\}^3$ satisfying $m_{s,\text{dart}} + m_{s,\text{farm}} + m_{s,\text{ace}} = \text{present}_s$, and every empty slot ($\text{present}_s = 0$) satisfies $T_s \equiv \mathbf{0}$. Therefore, identically for every legal DFA observation:

$$T_s \;\equiv\; m_{s,\text{dart}} T_s \;+\; m_{s,\text{farm}} T_s \;+\; m_{s,\text{ace}} T_s \quad \forall s \in \{0, \dots, 47\}$$

Expanding the legacy first linear layer $W_{\text{old}} x + b_{\text{old}}$ into a **non-tower branch** ($x_{\text{nt},z} = \text{cat}(x_{[:220]}, x_{[796:]}, z) \in \mathbb{R}^{530}$, physically excluding `[220..796)`) plus **three strictly disjoint type-gated tower branches**:

$$\text{pre}_{\text{base}} \;=\; W_{\text{nt}} x_{\text{nt},z} + b_{\text{nt}} \;+\; W_{\text{dart}}(m_{\text{dart}} \odot T) \;+\; W_{\text{farm}}(m_{\text{farm}} \odot T) \;+\; W_{\text{ace}}(m_{\text{ace}} \odot T)$$

**Exact Mathematical & Gradient Properties:**
1. **At initialization ($u = 0$):**
   - Copying $W_{\text{nt}} = \text{cat}(W_{\text{old},[:,:220]}, W_{\text{old},[:,796:]})$, $b_{\text{nt}} = b_{\text{old}}$, and $W_{\text{dart}} = W_{\text{farm}} = W_{\text{ace}} = W_{\text{old},[:,220:796]}$ makes $\text{pre}_{\text{base}} \equiv W_{\text{old}} x + b_{\text{old}}$ with **exact `0.00e+00` output drift** on every legal observation!
   - **Critic Surgical Confounding Excision:** In the critic (`critic_enc_farm`), we explicitly zero all 48 inherited `path2` columns (`critic_enc_farm.weight[:, 7::12].zero_()`) at $u = 0$. This **instantly amputates** the confounded Dart/Ace `path2` prior from Farm valuation on step 0 while preserving 100% of Stage-8's critic representations for global economy, bloons, lives, Darts, Aces, and Farm `path1` (`0-0..4-0`)! *(In the actor, keeping `enc_farm` verbatim yields `0.00e+00` step-0 policy drift; optional `--zero-actor-farm-p2-init` flag can also zero `enc_farm[:, 7::12]` if desired, though verbatim copy + decoupled critic warmup is the primary recommendation.)*
2. **For all updates $u \ge 1$:**
   - Because $W_{\text{dart}}, W_{\text{farm}}, W_{\text{ace}}$ are **three independent `nn.Parameter` tensors** gated by disjoint masks $(m_{\text{dart}}, m_{\text{farm}}, m_{\text{ace}})$:
     - $\nabla_{W_{\text{farm}}} \mathcal{L}$ receives gradient **strictly and exclusively** from slots where `is_farm == 1`.
     - $\nabla_{W_{\text{dart}}} \mathcal{L}$ receives gradient **strictly and exclusively** from slots where `is_dart == 1`.
     - $\nabla_{W_{\text{ace}}} \mathcal{L}$ receives gradient **strictly and exclusively** from slots where `is_ace == 1`.
   - **Zero shared weights and zero gradient bleed between Dart/Ace `path2` and Farm `path2` permanently!**
3. **Single-GEMM CUDA-Graph Execution:**
   - Although stored as 4 clean named `nn.Linear` submodules (`enc_nontower`, `enc_dart`, `enc_farm`, `enc_ace` and `critic_enc_nontower`, `critic_enc_dart`, `critic_enc_farm`, `critic_enc_ace`), `forward` executes them as **ONE fused TensorCore GEMM**:
     ```python
     x_cat = torch.cat((x_nt_z, t_dart_flat, t_farm_flat, t_ace_flat), dim=-1)    # (..., 2258 or 2259)
     w_cat = torch.cat((w_nt, w_dart, w_farm, w_ace), dim=1)                      # (512, 2258 or 2259)
     pre   = F.linear(x_cat, w_cat, b_nt)                                         # ONE BF16 GEMM!
     x     = F.silu(self.enc_ln(pre))                                             # exact legacy LN + SiLU
     ```
   - *(Phase-2 safety note: in pure DFA, `is_dart + is_farm + is_ace == present` identically; for any future non-DFA opponent tower `is_other = present & ~(is_dart | is_farm | is_ace)`, gating `t_dart` by `is_dart | is_other` preserves backward compatibility without ever touching `t_farm`.)*

### 2.2 Complete Forward Dataflow (Weight-Preserving Base + Zero-Init Live-Farm-Income & Per-Type Pool Residuals)

```mermaid
flowchart LR
    OBS["obs (..., 1102 or 1103)"] --> NT["Non-Tower + z<br/>530 (or 531) dims — NO [220..796)!"]
    OBS --> TW["48 Tower Slots<br/>obs[..., 220:796] -> (..., 2, 24, 12)"]

    TW --> TD["m_dart * T (576d)<br/>W_dart (copy of old)"]
    TW --> TF["m_farm * T (576d)<br/>W_farm (copy; critic p2 cols=0)"]
    TW --> TA["m_ace * T (576d)<br/>W_ace (copy of old)"]

    NT --> GEMM["Fused Pre-Norm Linear<br/>(2258 -> 512) -> LN -> SiLU"]
    TD --> GEMM
    TF --> GEMM
    TA --> GEMM

    TW --> ECON["Exact Live Farm Econ (32d)<br/>own 16d + opp 16d (int32 LUTs)"]
    TW --> POOL["Per-Type Entity Encoders<br/>dart(16->64->48), farm(24->64->48), ace(16->64->48)<br/>own+opp sum/4 & max (576d)"]

    ECON --> FRES["farm_inc_res (ZERO-INIT fc2)<br/>LN(32)->128->SiLU->512"]
    POOL --> PRES["tower_pool_res (ZERO-INIT fc2)<br/>Linear(576->512)"]

    GEMM --> ADD["+ actor_map_res (48->512)<br/>+ farm_inc_res (0 at u=0)<br/>+ tower_pool_res (0 at u=0)"]
    FRES --> ADD
    PRES --> ADD
    ADD --> GRU["GRU(512->384) -> Head"]
```

**Critical Optimizer Partition Invariant (`_is_critic_param`):**
- In [`rl/train_v5.py:2404`](file:///C:/Users/Chris/.t3/projects/btdneryx/rl/train_v5.py#L2404), `_is_critic_param(name)` returns `name.startswith("critic_")`.
- **Actor modules** (all routed to `opt_actor`): `enc_nontower`, `enc_dart`, `enc_farm`, `enc_ace`, `enc_ln`, `actor_map_res`, `actor_farm_inc_res`, `actor_tower_pool_res`, `actor_tower_key.*`.
- **Critic modules** (all prefixed `"critic_"`, automatically routed to `opt_critic`): `critic_enc_nontower`, `critic_enc_dart`, `critic_enc_farm`, `critic_enc_ace`, `critic_enc_ln`, `critic_map_res`, `critic_farm_inc_res`, `critic_tower_pool_res`.
- **Zero changes needed in `_is_critic_param` or `_make_adamw_groups`!**

---

### 2.3 Decoupled 24-Slot Tower Pointer Head (`actor_tower_key`, Exact `0.00e+00` Step-0 Parity)

Replaces shared `self.tower_key_mlp` with three strictly separated type-gated pointer key branches + a zero-initialized per-slot Farm economic residual:
- `dart_key_mlp`: `Linear(12, 64) -> SiLU -> Linear(64, 64)` — **verbatim copy** of legacy `tower_key_mlp`.
- `ace_key_mlp`: `Linear(12, 64) -> SiLU -> Linear(64, 64)` — **verbatim copy** of legacy `tower_key_mlp`.
- `farm_key_mlp`: `Linear(12, 64) -> SiLU -> Linear(64, 64)` — **verbatim copy** of legacy `tower_key_mlp` (zero shared parameters/gradients with Dart/Ace from step 1 onward!).
- `farm_key_econ_res`: `LayerNorm(16) -> Linear(16, 64) -> SiLU -> Linear(64, 64)` with **`fc2.weight = 0, fc2.bias = 0`** taking the 16 per-slot live Farm economic features (`dead_long_life`, `p1_oh[1..4]`, `p2_oh[1..4]`, `ban_cash`, `bk_gain`, `bk_eco`, `bk_bal`, `bk_full`, `roi_eff`, `next_p1_gain`, `next_p2_gain` — see Section 2.4).
- Combined statically via exact disjoint own-slot masks (`K, 24, 64`):
  ```python
  k_dart = self.dart_key_mlp(t_own * is_dart_f)
  k_farm = self.farm_key_mlp(t_own * is_farm_f) + self.farm_key_econ_res(farm_econ_slot_16)
  k_ace  = self.ace_key_mlp(t_own * is_ace_f)
  keys   = is_dart_f * k_dart + is_farm_f * k_farm + is_ace_f * k_ace
  ```
- **Result:** Exact `0.00e+00` pointer-logit drift at $u = 0$ on ALL 24 slots (Dart, Farm, Ace), zero cross-type gradient leakage for $u \ge 1$, and immediate step-1 gradients into `farm_key_econ_res` exposing exact `next_p1_gain` (`> 0` on `0-0..3-0`), `next_p2_gain` (`0.0` on ALL `x-0 -> x-1`, `> 0` on `x-1->x-2`, `x-2->x-3` Bank, `x-3->x-4` BIA!), `bank_is_full` (for `CollectBank`), and `roi_eff`!

---

### 2.4 Exact BTDB1 v6.24 Live Farm Income Features (Vectorized `int32` LUTs, Zero `sim_hash` Drift)

All constants are stored as **`torch.int32` non-persistent buffers (`persistent=False`)** so `pol_inf.to(dtype=torch.bfloat16)` NEVER truncates dollar values, and all arithmetic runs in **`float32`** before casting normalized `O(1)` outputs to `obs.dtype`:

- `FARM_BASE_COST = 1100` (`data/towers.toml`)
- `FARM_P1_CUM_COST = [0, 400, 1900, 5100, 17600]` (`path1_costs = [400, 1500, 3200, 12500]`)
- `FARM_P2_CUM_COST = [0, 250, 3750, 6550, 12250]` (`path2_costs = [250, 3500, 2800, 5700]`)
- `FARM_P1_BASE_INC = [120, 180, 420, 900, 3600]` (`[2, 3, 7, 15, 6] * [60, 60, 60, 60, 600]`)
- `BANK_DEP_BY_P1   = [675, 735, 945, 945, 945]` | `BANK_RATE = 0.10` | `BANK_CAP = 5000.0` | `BANK_ECO = 30.0`
- `BIA_DEP_BY_P1    = [1500, 1560, 1770, 1770, 1770]` | `BIA_RATE = 0.20` | `BIA_CAP = 20000.0` | `BIA_ECO = 80.0`
- `VALUABLE_MULT = 1.50` (applied strictly iff `p2 == 2`, never `p2 == 1`!)

**Bit-Exact Tier Decoding (verified against [`obs.rs:861-863`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/obs.rs#L861-L863)):**
`p1_i = torch.round(T[..., 6].float() * 4.0).long().clamp(0, 4)` and `p2_i = torch.round(T[..., 7].float() * 4.0).long().clamp(0, 4)` are 100% bit-exact in both FP32 and BF16 (`{0.0, 0.25, 0.50, 0.75, 1.00}`).

```python
is_f      = is_farm.float()
is_nonbk  = is_f * (p2_i <= 2).float()
is_bank3  = is_f * (p2_i == 3).float()
is_bia4   = is_f * (p2_i == 4).float()
is_bk_any = is_bank3 + is_bia4

# 1. Non-bank banana cash/round (p2 == 1 Long Life adds EXACT 0.0!)
vb_mult   = torch.where(p2_i == 2, 1.50, 1.00)
ban_cash  = is_nonbk * FARM_P1_BASE_INC[p1_i].float() * vb_mult

# 2. Bank (x-3) & BIA (x-4) deposit, stored balance (obs +10), compound interest, cap saturation, eco
bk_dep    = is_bank3 * BANK_DEP_BY_P1[p1_i].float() + is_bia4 * BIA_DEP_BY_P1[p1_i].float()
bk_rate   = is_bank3 * 0.10 + is_bia4 * 0.20
bk_cap    = is_bank3 * 5000.0 + is_bia4 * 20000.0
bk_eco    = is_bank3 * 30.0 + is_bia4 * 80.0
bk_norm   = is_bk_any * T[..., 10].float().clamp(0.0, 1.0)         # exact own; unmasked opp in obs_priv; 0 opp in sim2real
bk_bal    = bk_norm * bk_cap
bk_full   = is_bk_any * (bk_norm >= 0.995).float()
bk_next   = torch.minimum((bk_bal + bk_dep) * (1.0 + bk_rate), bk_cap)
bk_gain   = is_bk_any * (bk_next - bk_bal).clamp_min(0.0)          # drops to $0 when full -> incentivizes CollectBank!
bk_int    = is_bk_any * (bk_gain - torch.minimum(bk_dep, (bk_cap - bk_bal).clamp_min(0.0))).clamp_min(0.0)

# 3. Invested cost & ROI efficiency (strictly DROPS on 0-1/1-1/2-1/3-1; RISES on 1-0/2-0/3-0/4-0/4-2/Bank/BIA!)
invested  = is_f * (1100.0 + FARM_P1_CUM_COST[p1_i].float() + FARM_P2_CUM_COST[p2_i].float())
eff_cash  = ban_cash + bk_gain
roi_eff   = torch.where(is_farm, eff_cash / invested.clamp_min(1.0), torch.zeros_like(eff_cash))
dead_ll   = is_f * ((p2_i == 1) & (p1_i < 4)).float()               # 0-1/1-1/2-1/3-1 ONLY (0.0 on 4-1 BRF!)

# 4. Marginal cash/round gain of next legal Path-1 / Path-2 click (next_p2_gain == 0.0 on ALL x-0 farms!)
can_p1    = is_farm & ((p1_i < 4) & ~((p1_i >= 2) & (p2_i >= 3)))
p1_next   = (p1_i + 1).clamp(max=4)
next_p1_gain = torch.where(
    can_p1,
    is_nonbk * (FARM_P1_BASE_INC[p1_next].float() - FARM_P1_BASE_INC[p1_i].float()) * vb_mult
    + is_bank3 * (BANK_DEP_BY_P1[p1_next] - BANK_DEP_BY_P1[p1_i]).float()
    + is_bia4 * (BIA_DEP_BY_P1[p1_next] - BIA_DEP_BY_P1[p1_i]).float(),
    torch.zeros_like(ban_cash),
)
next_p2_gain = torch.zeros_like(ban_cash)
next_p2_gain = torch.where(is_farm & (p2_i == 1), 0.50 * FARM_P1_BASE_INC[p1_i].float(), next_p2_gain)
next_p2_gain = torch.where(
    is_farm & (p2_i == 2) & (p1_i <= 2),
    (BANK_DEP_BY_P1[p1_i].float() - 1.50 * FARM_P1_BASE_INC[p1_i].float()).clamp_min(0.0),
    next_p2_gain,
)
next_p2_gain = torch.where(
    is_farm & (p2_i == 3) & (p1_i <= 2),
    (BIA_DEP_BY_P1[p1_i] - BANK_DEP_BY_P1[p1_i]).float(),
    next_p2_gain,
)
```

**32-Dim Live Farm Economy Summary Vector (`farm_inc_res` input: Own `0..15`, Opp `16..31`):**
Per player:
`[n_farms/16, n_00_10/16, n_20/16, n_30/16, n_40/16, n_x2_vb/16, n_bank3/8, n_bia4/8, total_ban_cash/10000, total_bk_gain/10000, total_bk_eco/400, total_bk_bal/40000, n_bk_full/8, total_invested/40000, total_roi_eff, n_dead_ll/16]`.

**Per-Type Entity Pooling Residual (`tower_pool_res`, 576->512 zero-init):**
- `dart_enc` (`16->64->48`): `[x, y, p1_oh[1..4], p2_oh[1..4], ab_ready, smfc_active, tgt_oh[1..3], is_own]`
- `ace_enc` (`16->64->48`): `[x, y, p1_oh[1..4], p2_oh[1..4], ab_ready, plane_x, plane_y, fp_oh[1..2], is_own]`
- `farm_enc` (`24->64->48`): `[x, y, p1_oh[1..4], p2_oh[1..4], dead_ll, ban_cash/5400, bk_dep/2000, bk_gain/4000, bk_int/3333, bk_eco/80, bk_norm, bk_bal/20000, bk_full, invested/22450, roi_eff, next_p1_gain/3000, next_p2_gain/2000, is_own]`
- NaN-safe, CUDA-Graph-safe masked `sum/4` + masked `max` (using `-1e4` sentinel multiplied by `has_any.to(emb.dtype)` — exact `0.0` when a type has 0 towers on board) per type per player -> `6 * 2 * 48 = 576` dims -> `Linear(576, 512)` zero-initialized!

---

## 3. Parameter Count, CUDA-Graph Overhead & Codebase Integration

### 3.1 Exact Parameter Count & RTX 5070 Timing (`obs_dim=1102, z_dim=4, hidden=512, gru_dim=384, ptr_dim=64, map_summary_dim=48, num_types=52`)

| Component | Legacy `"flat"` | Weight-Preserving `"decoupled_v1"` | Delta |
| :--- | ---: | ---: | ---: |
| Actor Base Trunk (`enc_nontower` + `enc_{dart,farm,ace}` + `LN`) | `567,808` | `1,157,632` | `+589,824` |
| Actor Zero-Init `actor_farm_inc_res` (`LN(32)->128->512`) | `0` | `70,336` | `+70,336` |
| Actor Zero-Init `actor_tower_pool_res` (`dart/farm/ace_enc` + `576->512`) | `0` | `308,560` | `+308,560` |
| Actor Decoupled Pointer Key (`{dart,farm,ace}_key_mlp` + `farm_key_econ_res`) | `4,992` | `23,456` | `+18,464` |
| Actor Rest (`map_res`, `gru`, `actor_type`, `ptr_q`, `oracle_*`) | `1,185,492` | `1,185,492` | `0` |
| Critic Base Trunk (`critic_enc_*` + `LN`) | `567,808` | `1,157,632` | `+589,824` |
| Critic Zero-Init `critic_farm_inc_res` + `critic_tower_pool_res` | `0` | `378,896` | `+378,896` |
| Critic Rest (`critic_map_res`, `critic_gru`, `critic_head`) | `1,158,401` | `1,158,401` | `0` |
| **Total Model Parameters** | **`3,484,501`** | **`5,440,405`** | **`+1,955,904 (+56.1%)`** |
| **BF16 VRAM / FP32 Checkpoint Size** | `6.97 MB / 13.94 MB` | `10.88 MB / 21.76 MB` | `+3.91 MB / +7.82 MB` |

**CUDA-Graph & CPU Latency Estimates:**
- **RTX 5070 Rollout (`N=512`, BF16 CUDA Graph):** The fused `(512, 2258) @ (2258, 512)` GEMM costs ~`1.18 GFLOP` (`~12 us` on RTX 5070 TensorCores); `farm_inc_res` + `tower_pool_res` + `actor_tower_key` add `< 0.08 ms/step` -> **total `< 0.12 ms/step` GPU delta**. Projected `750u` main wall-clock (`K_sim=6, v4_frac=0`): **`~19.2–19.6 min`** (vs Stage-8's `18.3 min`, `~+5–7%`).
- **`btdb_live` CPU Tick (`B=1`, FP32):** `+~1.5 ms` -> total `< 6 ms/tick` (`50x` under the `300 ms` live budget).

### 3.2 Complete Call-Site Audit & Mixed-Architecture PFSP Support

| File | Exact Change Needed | Legacy `"flat"` Drift |
| :--- | :--- | :---: |
| `rl/decoupled_tower_encoder.py` *(new)* | Implements `extract_decoupled_tower_features`, `DecoupledTowerTrunk`, `DecoupledTowerKeyHead`, `load_decoupled_from_flat_strict_compat(...)` (exact weight-copying split + optional critic `W_farm[:, 7::12]` zeroing + zero-init residuals). | None |
| [`rl/train_v5.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/rl/train_v5.py#L543) | 1. Add `tower_encoder_mode: str = "flat"` to `V5DFAGruPolicy` + CLI `--tower-encoder-mode {flat,decoupled_v1}` + `--zero-critic-farm-p2-init` (default `True` when upgrading `flat -> decoupled_v1`).<br>2. Save `"tower_encoder_mode"` in `save_v5_checkpoint`; infer via `_infer_ckpt_tower_encoder_mode(ckpt)` (metadata + `"enc_farm.weight"` state-dict fallback).<br>3. **CRITICAL FIX in [`_adapt_v5_state_dict`](file:///C:/Users/Chris/.t3/projects/btdneryx/rl/train_v5.py#L2515):** adapt `enc_nontower.weight` / `critic_enc_nontower.weight` with `target_in = (target_obs_dim - 576) + z_dim` when `tower_encoder_mode == "decoupled_v1"` (so `1102 <-> 1103` `ep_locked` adaptation never corrupts shapes).<br>4. **Mixed-Arch PFSP (`opp_slots`, lines [`3821-3950`](file:///C:/Users/Chris/.t3/projects/btdneryx/rl/train_v5.py#L3821-L3950) & [`4924-5015`](file:///C:/Users/Chris/.t3/projects/btdneryx/rl/train_v5.py#L4924-L5015)):** track `league_tower_modes: List[str]`. For uniform `"flat"` leagues (`cycle_updates=0`), allocate `"flat"` `opp_slots` independently of learner mode. For mixed `"flat"` + `"decoupled_v1"` leagues (or `cycle_updates > 0`), allocate per-slot `{"flat": m_flat, "decoupled_v1": m_dec}` pairs (`+22 MB` VRAM for `k_sim=6`) with pre-captured static per-slot CUDA Graphs `g_pfsp_slot[s_i][mode]` — zero wasted compute, zero graph re-capture! | `0.00e+00` |
| [`scripts/eval_v5_scoreboard.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/eval_v5_scoreboard.py#L420) | Surface `"tower_encoder_mode"` in `_extract_ckpt_meta`. `_load_v5_for_eval`, `_V5OracleSingleGraphRunner`, and `_V5OracleDualGraphRunner` (`decoupled_v1` vs `flat` H2H) work with **zero changes**. | `0.00e+00` |
| [`scripts/eval_offside_farm_suite.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/eval_offside_farm_suite.py#L280) | Surface `meta["tower_encoder_mode"]` in report header + add full Farm Upgrade Breakdown telemetry (Section 4.3). `V5PolicyRunner` & `_V5OraclePlusV4GraphRunner` work with **zero changes**. | `0.00e+00` |
| [`btdb_live/v5_adapter.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/btdb_live/v5_adapter.py#L1298) | **CRITICAL FIX in `_load_v5_member` (line 1303):** detect `tower_encoder_mode` FIRST (`ckpt.get("tower_encoder_mode")` or `"enc_farm.weight" in state_dict`). When `"decoupled_v1"`, read `enc_nontower.weight` (`in_dim = shape[1]`), infer `obs_dim = ckpt.get("obs_dim", in_dim - z_dim + 576)`, and pass `tower_encoder_mode="decoupled_v1"` to `V5DFAGruPolicy`. Mixed `flat`+`decoupled_v1` `v5_deploy_router_v1` ensembles work seamlessly. | `0.00e+00` |

---

## 4. Warm-Start Policy Selection, Prior-Bias Diagnostic & Full Farm Telemetry

### 4.1 Warm-Start Checkpoint Policy & Training Schedule
- **MUST initialize from UNMASKED Stage-8 checkpoints (`forbid_subbrf_farm_p2 = False`)** — specifically:
  - [`checkpoints_offside_farm_s8/farm_s8_wB/ckpt_u750.pt`](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_offside_farm_s8/farm_s8_wB/ckpt_u750.pt) (`18/20` Tier-1, `91.79%` M4, `99.45%` 10-Bot, `61.50%` vs `exp_farm8_cross`)
  - [`checkpoints_offside_farm_s8/farm_s8_flagship/ckpt_u750.pt`](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_offside_farm_s8/farm_s8_flagship/ckpt_u750.pt) (`15/20` Tier-2, `99.89%` EF, `88.50% / 80.00%` M5d)
  - [`checkpoints_offside_farm_s8/farm_s8_jugg_tempo/ckpt_u750.pt`](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_offside_farm_s8/farm_s8_jugg_tempo/ckpt_u750.pt) (`92.46%` M4, `88.0/82.8/88.0%` vs cross-exploiters)
- **DO NOT initialize from a hard-masked (`forbid_subbrf_farm_p2 = True`) checkpoint:** under hard masking, the actor never executes sub-BRF Farm P2 upgrades, so its logits for `0-2`/`2-2` Valuable Bananas, `0-3`/`2-3` Monkey Bank, `0-4`/`2-4` BIA, and `CollectBank` drift uncalibrated/deeply negative, starving Bank/BIA exploration.
- **Native Zero-Distillation Stage-10 Launch Schedule (Directly inside `train_v5.py`):**
  1. Load Stage-8 `"flat"` checkpoint via `--tower-encoder-mode decoupled_v1 --init-ckpt <stage8_u750.pt> --zero-critic-farm-p2-init`:
     - Actor achieves **exact `0.00e+00` step-0 logit drift** (`92%` M4 / `99.5%` 10-Bot preserved instantaneously!).
     - Critic preserves 100% of combat/bloon/cash/Dart/Ace/Farm-P1 knowledge while surgically zeroing `critic_enc_farm[:, 7::12]` + attaching zero-init `critic_farm_inc_res` & `critic_tower_pool_res`.
  2. **`--critic-warmup-updates 60 --critic-lr 1e-3`** (`~2 min` on RTX 5070): Actor frozen at Stage-8 skill while the unconfounded decoupled critic + live-farm-income branch calibrate cleanly on authentic high-skill trajectories.
  3. **Mild KL-Anchor Stabilization (`u61..u150`) + `600u` Pure Unrestricted RL Tail (`u151..u750`):**
     - `--kl-anchor-ckpt <stage8_ckpt> --kl-anchor-coef 0.05 --kl-anchor-coef-end 0.0 --kl-anchor-anneal-end 150`
     - `u151..u750`: strict pure win/loss RL (`KLA = 0.0`, `beta_subbrf = 0.0`, `conv_steer = 0.0`, `shaping = 0.0`, **`forbid_subbrf_farm_p2 = False`**).

### 4.2 Mandatory Warm-Start Upgrade Prior-Bias Diagnostic (`scripts/probe_stage10_prior_bias.py`, `< 15s`)

Immediately after `flat -> decoupled_v1` conversion (at **$u = 0$, before any gradient step**), evaluate exact masked joint probabilities $P(\text{act\_type}) \cdot P(\text{farm\_slot} \mid \text{act\_type})$ and raw pointer logits across canonical legal/affordable Offside states:

| Probe State (All Legal & Affordable) | Measured Policy Prior at $u = 0$ | Diagnostic & Exploration Guidance |
| :--- | :--- | :--- |
| `0-0 -> 0-1` & `1-0 -> 1-1` Farm | `P(UpgP2, farm)` & logit margin vs `UpgP1` | Baseline inherited `0-1`/`1-1` rate to track decline under decoupled critic |
| `0-1 -> 0-2` & `2-1 -> 2-2` Farm | `P(UpgP2, farm)` (*Valuable Bananas*) | Verifies `x-2` is reachable whenever `x-1` exists |
| `0-2 -> 0-3` & `2-2 -> 2-3` Farm | `P(UpgP2, farm)` (**Monkey Bank**) | **Cold-start flag if `< 0.5%`!** |
| `0-3 -> 0-4` & `2-3 -> 2-4` Farm | `P(UpgP2, farm)` (**BIA**) | **Cold-start flag if `< 0.5%`!** |
| `0-3` Bank & `0-4` BIA at `bank_norm in {0.25, 0.75, 1.00}` | `P(CollectBank)` (`act_type = 17`) | **Critical check:** if `P(CollectBank | full) < 1%`, banks won't cash out! |
| `4-0 -> 4-1` & `4-1 -> 4-2` BRF | `P(UpgP2, brf)` | Verifies `4-2` BRF upgrade prior stays healthy |
| Control: `0-0->1-0`, `1-0->2-0`, `2-0->3-0`, `3-0->4-0`, `Dart 0-2->0-3` | `P(UpgP1, farm)` & `P(UpgP2, dart)` | Confirms `0.00e+00` drift vs Stage-8 teacher |

**Pure-RL Remedies if Bank/BIA or `CollectBank` Prior is Near-Zero (`< 0.5%`):**
1. **Mid-Game Bank/BIA Fork Seeding (`5%` of fork pool, zero shaping):** Include a small slice of legal mid-game Offside snapshots containing `0-2`/`2-2` farms (with cash for Bank) and `0-3`/`2-4` Banks at `80–100%` fill so the policy & decoupled critic directly experience `CollectBank` cash windfalls and BIA `+80 eco/r` compounding without any reward shaping!
2. **Early Exploration Floor (`u61..u200`, annealed to `0.0`):** Use `--sub-ent-mult 0.10` (pointer entropy) and mild `--type-explore-eps 0.015 -> 0.0` (`u61..u200`) so `CollectBank` (type 17, legal ONLY when a Bank has balance `> 0`) and `x-2->x-3` / `x-3->x-4` transitions receive active samples while remaining 100% pure RL in the `u201..u750` tail.

### 4.3 Full Farm Upgrade Breakdown Telemetry (Training Logs & Eval Scorecards)

Add exact transition-level Farm telemetry to BOTH `rl/train_v5.py` periodic logs AND `scripts/eval_offside_farm_suite.py` / `scripts/eval_v5_scoreboard.py` JSON+MD outputs (strictly separating wasted `x-1` clicks from `x-2` VB, `x-3` Banks, `x-4` BIAs, and `4-2` BRFs!):

| Telemetry Group | Exact Per-Game Metrics | Purpose |
| :--- | :--- | :--- |
| **Path-1 Economy** | `upg_f_00_10`, `upg_f_10_20`, `upg_f_20_30`, `upg_f_30_40` | Full P1 conversion funnel (`0-0 -> 1-0 -> 2-0 -> 3-0 -> 4-0`) |
| **Sub-BRF `x-1` (Long Life)** | `upg_f_wasted_01_11` (`0-0->0-1`, `1-0->1-1`), `upg_f_wasted_21_31` (`2-0->2-1`, `3-0->3-1`), `stranded_x1_frac` (`1 - upg_f_vb_x2 / max(upg_f_x1, 1)`) | Separates confounded dead-weight `0-1`/`1-1` waste from legitimate Bank/VB stepping stones! |
| **Sub-BRF `x-2` (Valuable Bananas)** | `upg_f_vb_02_12`, `upg_f_vb_22_32` | Tracks true `1.5x` income upgrades |
| **Bank & BIA (`x-3` / `x-4`)** | `upg_f_bank_x3` (`0-2->0-3`, `1-2->1-3`, `2-2->2-3`), `upg_f_bia_x4` (`0-3->0-4`..`2-3->2-4`), `peak_bank_x3`, `peak_bia_x4` | Confirms Banks & BIAs remain 100% legal and tracks organic pure-RL adoption |
| **Bank Collection** | `collect_bank_cnt`, `collect_bank_mean_fill` (mean `bank_norm` at click), `bank_full_wasted_rounds` | Measures whether agent collects Banks efficiently near `100%` capacity |
| **BRF Path-2** | `upg_f_brf_41` (`4-0->4-1`), `upg_f_brf_42` (`4-1->4-2`) | Tracks late-game `$5,400/r` BRF completion |
| **Peak Board** | `max_20_plus`, `peak_30_plus_r18`, `peak_42_brf_r22`, `peak_dead_ll` | Compares directly against frozen Stage-8 Tier-1/Tier-2 benchmarks |

---

## 5. Exact Pre-Launch Causal Verification Protocol (4 Mandatory Gates)

Before launching a full Stage-10 GPU campaign, ALL FOUR gates must pass:

### Gate 1 — CPU Structural, Exact-Parity & Zero-Leakage Unit Suite (`tests/test_stage10_decoupled_encoder.py`, `< 10s` CPU)
1. **Exact `0.00e+00` Step-0 Weight-Preserving Parity Test:**
   - Convert a real Stage-8 `"flat"` checkpoint (`farm_s8_wB/ckpt_u750.pt`) into `"decoupled_v1"` (with `zero_critic_farm_p2_init=False` first to test exact identity, then `True` to verify surgical excision).
   - **PASS:** Across `B = 64` realistic multi-tower DFA observations (both `obs_dim=1102` and `1103`, FP32 and BF16), `max |actor_t_logits_dec - actor_t_logits_flat| < 1e-5` (FP32), `max |ptr_logits_dec - ptr_logits_flat| < 1e-5` (FP32), `max |place_logits_dec - place_logits_flat| == 0.0`!
   - With `zero_critic_farm_p2_init=True`: `critic(obs_with_dart_and_ace_only)` matches legacy critic to `< 1e-5`, while `|V_critic(0-1 Farm) - V_critic(0-0 Farm)|` drops identically to `0.0` on fixed cash/liquidity!
2. **Strict Zero Cross-Type Gradient Leakage Test (Negative Control vs Legacy `"flat"`):**
   - Place Dart (slot 0), Farm (slot 1), Ace (slot 2). Run 10 synthetic AdamW steps training the critic to predict `V = 1.0` whenever `dart.path2 > 0` or `ace.path2 > 0` (with no Farms on board).
   - **PASS (`decoupled_v1`):** `||grad(critic_enc_farm)|| == 0.0`, `||grad(critic_farm_inc_res)|| == 0.0`, AND `|dV_after(0-1 vs 0-0 Farm) - dV_before(0-1 vs 0-0 Farm)| == 0.00e+00`! *(Verify legacy `"flat"` FAILS this test with strong positive confounding drift!)*
3. **Bit-Exact BTDB1 v6.24 Farm Economics Test (FP32 & BF16):**
   - Exhaustively test every legal `(p1, p2)` Farm state at `bank_norm in {0.0, 0.5, 1.0}` against `data/towers.toml` & `btdb-sim`:
     - `ban_cash(p1, 1) - ban_cash(p1, 0) == 0.0` and `roi_eff(p1, 1) < roi_eff(p1, 0)` strictly for all `p1 in 0..4`.
     - `next_p2_gain(p1, 0) == 0.0` for all `p1 in 0..4`.
     - Bank (`[675, 735, 945]`, `10%`, `$5k`, `+30` eco) & BIA (`[1500, 1560, 1770]`, `20%`, `$20k`, `+80` eco) match `state.rs` to `< 1e-4`; `bk_gain == 0.0` when `bank_norm == 1.0`.
     - Exact `int32` LUT parity under `model.to(dtype=torch.bfloat16)`.
4. **Backwards-Compat, Round-Trip & `sim_hash` Tests:**
   - Legacy `"flat"` `1102`/`1103` checkpoints load with `0.00e+00` drift across `load_v5_model`, `eval_v5_scoreboard`, and `btdb_live.v5_adapter.V5LiveAgent`.
   - `"decoupled_v1"` round-trips through `save_v5_checkpoint -> load_v5_model -> V5LiveAgent` (`1102` & `1103`) with `0.00e+00` drift; `_is_critic_param` cleanly partitions 100% of params; `btdb_env.sim_hash("data") == "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"`.

### Gate 2 — CUDA-Graph Parity & Mixed-PFSP Smoke Test (`~25s` GPU)
- Capture `_V5OracleSingleGraphRunner`, `_V5OracleDualGraphRunner` (`decoupled_v1` vs `flat` and `decoupled_v1` vs `decoupled_v1`), `_V5OraclePlusV4GraphRunner`, and `train_v5.py` (`g_step_main`, `g_step_anchor`, mixed-arch `g_pfsp_slot`).
- **PASS:** `0` greedy action mismatches over `64 x 50` steps; `max |t_logit_cg - t_logit_eager| < 1e-2` (BF16) / `< 1e-5` (FP32); `3u` mixed-league training smoke completes at `<= 1.12x` legacy step latency.

### Gate 3 — Step-0 Retention & Prior-Bias Diagnostic (`~20s` GPU)
- Run `probe_stage10_prior_bias.py` on converted `farm_s8_wB` + `farm_s8_flagship` at $u = 0$ and run `--tier seed`.
- **PASS:** Exact retention of Stage-8 `DfaRef` (`>= 98%`), `R13Punisher` (`>= 96%`), and `EarlyFarm%`; full prior-bias table logged for `0-1/1-1`, `0-2/2-2`, `0-3/2-3` Bank, `0-4/2-4` BIA, `CollectBank`, and `4-2` BRF (flagging whether Bank/BIA fork seeding is needed).

### Gate 4 — Counterfactual Critic `dV` Probe After `100u` Warmup (`~3.5 min` GPU, `scripts/probe_stage10_critic_dv.py`)
Train warm-started `decoupled_v1` (`farm_s8_wB` init, `forbid_subbrf_farm_p2 = False`, `shaping = 0.0`, `beta_subbrf = 0.0`) for `100u` (`60u` critic warmup + `40u` light PPO). Harvest `N = 200` authentic Offside states per category (with synced critic hidden state `hc`) and measure exact single-step counterfactual `dV = V(s') - V(s)` (updating `cash`, `farm.{p1,p2}`, `own_farm_sell_liquidity`, `own_farm_income_per_round` bit-identically to `obs.rs`) with paired 5,000-resample bootstrap 95% CIs:

| Counterfactual Probe (`N=200` states each) | Exact State Perturbation | **Mandatory PASS Criterion** | Diagnostic Meaning |
| :--- | :--- | :--- | :--- |
| **1. `0-0 -> 0-1` Farm** *(confounding test)* | `cash -$250`, `p2: 0->0.25`, `liq +$200`, `inc +$0` | **`mean dV <= +0.000`** (`CI95_hi <= +0.002`) | Proves `0-1` phantom value is **ELIMINATED** |
| **2. `1-0 -> 1-1` Farm** *(confounding test)* | `cash -$250`, `p2: 0->0.25`, `liq +$200`, `inc +$0` | **`mean dV <= +0.000`** (`CI95_hi <= +0.002`) | Proves `1-1` phantom value is **ELIMINATED** |
| **3. `0-0 -> 1-0` Farm** *(positive P1)* | `cash -$400`, `p1: 0->0.25`, `liq +$320`, `inc +$60/r` | **`mean dV > 0`** & `dV(1-0) - dV(0-1) > +0.003` (`p < 0.001`) | Proves critic rewards real P1 income |
| **4. `1-0 -> 2-0` Plantation** *(positive P1)* | `cash -$1500`, `p1: 0.25->0.50`, `liq +$1200`, `inc +$240/r` | **`mean dV > 0`** & `dV(2-0) - dV(1-1) > +0.005` (`p < 0.001`) | Proves Plantation dominates `1-1` cleanly |
| **5. `2-0 -> 3-0` Republic** *(mid eco)* | `cash -$3200`, `p1: 0.50->0.75`, `liq +$2560`, `inc +$480/r` | **`mean dV > 0`** (safe R10–R16 states) | Proves Republic scaling is positively valued |
| **6. `0-2 -> 0-3` Monkey Bank** *(legal P2)* | `cash -$2800`, `p2: 0.50->0.75`, `liq +$2240`, `inc +$495/r + 30eco` | **`dV(0-3) > dV(0-1)` (`p < 0.001`)** & `mean dV >= -0.002` | Proves Banks remain learnable (not suppressed) |
| **7. `0-3 -> 0-4` BIA** *(legal P2)* | `cash -$5700`, `p2: 0.75->1.00`, `liq +$4560`, `inc +$825/r + 50eco` | **`dV(0-4) > dV(0-1)` (`p < 0.001`)** | Proves BIA eco/income jump is recognized |
| **8. `4-1 -> 4-2` BRF** *(late P2)* | `cash -$3500`, `p2: 0.25->0.50`, `liq +$2800`, `inc +$1800/r` | **`mean dV >= +0.005`** (`CI95_lo > 0`) | Proves `4-2` BRF is strongly rewarded |
| **9. `0-2 -> 0-3` Trip Dart** *(combat control)* | `cash -$475`, `dart.p2: 0.50->0.75` | **`mean dV >= +0.005`** (`CI95_lo > 0`) | Proves Dart `path2` combat valuation is intact |

*(Follow-up Gate 4b: run a `200u` unrestricted pure-RL probe `u101..u300` with `KLA=0, beta_subbrf=0, forbid_subbrf_farm_p2=False` and confirm `upg_f_wasted_01_11 <= 0.35/g` holds organically without any action ban or shaping!)*
