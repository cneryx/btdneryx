"""
Stage-10.0 Weight-Preserving Decoupled Tower-Type & Live-Farm-Income Encoder (`decoupled_v1`).

Implements `docs/stage10_decoupled_encoder_design.md`:
  - Zero `sim_hash` drift: consumes the exact canonical V5 observation tensor (`1102` / `1103` dims).
  - Exact BTDB1 v6.24 vectorized `float32` live Banana Farm income extractor backed by `torch.int32`
    `persistent=False` LUT buffers (100% immune to BF16 mantissa truncation).
  - Strictly disjoint type-gated first-layer tower projections (`Dart`, `BananaFarm`, `MonkeyAce`),
    physically excluding `[220..796)` from `enc_nontower` / `critic_enc_nontower` and executing as
    ONE fused BF16 TensorCore GEMM in forward.
  - Zero-initialized residual blocks (`FarmIncomeResidual`, `PerTypeTowerPoolResidual`, and
    `DecoupledTowerKeyHead.farm_key_econ_res`) yielding exact `0.00e+00` step-0 actor parity when
    expanding a pretrained `"flat"` V5 checkpoint via `expand_flat_to_decoupled_v1_state_dict`.
  - Surgical critic confounding excision (`critic_enc_farm.weight[:, 7::12].zero_()`) amputating
    inherited Dart/Ace `path2` gradient bleed from Farm valuation at step 0 while preserving 100%
    of Dart, Ace, combat, bloon, cash, and Farm Path-1 knowledge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from rl.cand_map_summary import adapt_state_dict_for_cand_map_summary

# ---------------------------------------------------------------------------
# Constants (Verified against data/towers.toml & crates/btdb-sim/src/obs.rs)
# ---------------------------------------------------------------------------

VALID_TOWER_ENCODER_MODES: Tuple[str, ...] = ("flat", "decoupled_v1")

TOWERS_START: int = 220
OWN_TOWERS_END: int = 508
TOWERS_END: int = 796
TOWERS_TOTAL_DIM: int = TOWERS_END - TOWERS_START  # 576 (48 slots * 12 feats)
NUM_SLOTS_PER_PLAYER: int = 24
NUM_TOTAL_SLOTS: int = 48
TOWER_FEAT_DIM: int = 12

FARM_ECON_SUMMARY_DIM: int = 32   # 16 own + 16 opp
FARM_KEY_ECON_DIM: int = 16       # per-slot own farm economic features for pointer head
TOWER_POOL_DIM: int = 576         # 2 players * 3 types * 2 stats (sum/4, max) * 48 emb

# Exact BTDB1 v6.24 Banana Farm constants (data/towers.toml)
FARM_BASE_COST: int = 1100
FARM_P1_CUM_COST_TUPLE: Tuple[int, ...] = (0, 400, 1900, 5100, 17600)
FARM_P2_CUM_COST_TUPLE: Tuple[int, ...] = (0, 250, 3750, 6550, 12250)
FARM_P1_BASE_INC_TUPLE: Tuple[int, ...] = (120, 180, 420, 900, 3600)
BANK_DEP_BY_P1_TUPLE: Tuple[int, ...] = (675, 735, 945, 945, 945)
BIA_DEP_BY_P1_TUPLE: Tuple[int, ...] = (1500, 1560, 1770, 1770, 1770)

VALUABLE_BANANAS_MULT: float = 1.50
BANK_INTEREST_RATE: float = 0.10
BANK_CAPACITY: float = 5000.0
BANK_ECO_PER_ROUND: float = 30.0
BIA_INTEREST_RATE: float = 0.20
BIA_CAPACITY: float = 20000.0
BIA_ECO_PER_ROUND: float = 80.0


def infer_tower_encoder_mode(
    ckpt: Optional[Mapping[str, Any]] = None,
    state_dict: Optional[Mapping[str, torch.Tensor]] = None,
) -> str:
    """Infer `tower_encoder_mode` (`'flat'` or `'decoupled_v1'`) from checkpoint metadata or state_dict."""
    if ckpt is not None:
        raw = ckpt.get("tower_encoder_mode")
        if raw is not None and str(raw).strip():
            mode = str(raw).strip()
            if mode not in VALID_TOWER_ENCODER_MODES:
                raise ValueError(f"Unknown tower_encoder_mode={mode!r} in checkpoint metadata")
            return mode
        if state_dict is None and isinstance(ckpt.get("model"), Mapping):
            state_dict = ckpt["model"]
    if state_dict is not None:
        if "enc_farm.weight" in state_dict or "enc_nontower.weight" in state_dict:
            return "decoupled_v1"
    return "flat"


# ---------------------------------------------------------------------------
# Non-Persistent int32 LUT Holder (100% Immune to BF16 Cast)
# ---------------------------------------------------------------------------


class FarmEconLutBuffers(nn.Module):
    """
    Holds exact BTDB1 v6.24 Banana Farm integer lookup tables as `torch.int32` non-persistent buffers.
    PyTorch `.to(dtype=torch.bfloat16)` only casts floating-point tensors, so these `int32` LUTs
    stay bit-exact in both FP32 and BF16 models without polluting checkpoint `state_dict`s.
    """

    farm_p1_cum_cost: torch.Tensor
    farm_p2_cum_cost: torch.Tensor
    farm_p1_base_inc: torch.Tensor
    bank_dep_by_p1: torch.Tensor
    bia_dep_by_p1: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "farm_p1_cum_cost",
            torch.tensor(FARM_P1_CUM_COST_TUPLE, dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer(
            "farm_p2_cum_cost",
            torch.tensor(FARM_P2_CUM_COST_TUPLE, dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer(
            "farm_p1_base_inc",
            torch.tensor(FARM_P1_BASE_INC_TUPLE, dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer(
            "bank_dep_by_p1",
            torch.tensor(BANK_DEP_BY_P1_TUPLE, dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer(
            "bia_dep_by_p1",
            torch.tensor(BIA_DEP_BY_P1_TUPLE, dtype=torch.int32),
            persistent=False,
        )


# ---------------------------------------------------------------------------
# Vectorized Live Farm Economics & Tower Feature Extraction (FP32 Math)
# ---------------------------------------------------------------------------


def extract_live_farm_economics(
    towers: torch.Tensor,
    luts: FarmEconLutBuffers,
) -> Dict[str, torch.Tensor]:
    """
    Computes exact BTDB1 v6.24 live Banana Farm economic quantities in `float32` for any tower
    tensor of shape `(..., S, 12)` (e.g., `(B, 2, 24, 12)` or `(B, 24, 12)`).

    All dollar arithmetic executes in `float32` using `int32` LUTs:
      - `p2 == 1` (Long Life Bananas) adds EXACT `$0.00/round` (`ban_cash(p1, 1) == ban_cash(p1, 0)`)
        and strictly lowers `roi_eff` because invested cost increases by `$250`.
      - `p2 == 2` (Valuable Bananas) multiplies non-bank cash by exact `1.50x`.
      - `p2 == 3` (Monkey Bank): deposit `[675, 735, 945]`, `10%` interest, `$5,000` cap, `+30` eco/r.
      - `p2 == 4` (BIA): deposit `[1500, 1560, 1770]`, `20%` interest, `$20,000` cap, `+80` eco/r.
      - `next_p2_gain == 0.0` identically on ALL `x-0 -> x-1` farms (`p2 == 0`).
    """
    t_f = towers.float()
    present = t_f[..., 0] > 0.5
    is_dart = present & (t_f[..., 1] > 0.5)
    is_farm = present & (t_f[..., 2] > 0.5)
    is_ace = present & (t_f[..., 3] > 0.5)
    is_other = present & ~(is_dart | is_farm | is_ace)

    p1_i = torch.round(t_f[..., 6] * 4.0).long().clamp(0, 4)
    p2_i = torch.round(t_f[..., 7] * 4.0).long().clamp(0, 4)

    is_f = is_farm.float()
    is_nonbk = is_f * (p2_i <= 2).float()
    is_bank3 = is_f * (p2_i == 3).float()
    is_bia4 = is_f * (p2_i == 4).float()
    is_bk_any = is_bank3 + is_bia4

    # 1. Non-bank banana cash/round (p2 == 1 adds exact 0.0)
    vb_mult = torch.where(p2_i == 2, 1.50, 1.00)
    base_inc = luts.farm_p1_base_inc[p1_i].float()
    ban_cash = is_nonbk * base_inc * vb_mult

    # 2. Bank (x-3) & BIA (x-4) deposit, stored balance (obs slot +10), compound interest, cap, eco
    bk_dep_p1 = luts.bank_dep_by_p1[p1_i].float()
    bia_dep_p1 = luts.bia_dep_by_p1[p1_i].float()
    bk_dep = is_bank3 * bk_dep_p1 + is_bia4 * bia_dep_p1
    bk_rate = is_bank3 * BANK_INTEREST_RATE + is_bia4 * BIA_INTEREST_RATE
    bk_cap = is_bank3 * BANK_CAPACITY + is_bia4 * BIA_CAPACITY
    bk_eco = is_bank3 * BANK_ECO_PER_ROUND + is_bia4 * BIA_ECO_PER_ROUND

    bk_norm = is_bk_any * t_f[..., 10].clamp(0.0, 1.0)
    bk_bal = bk_norm * bk_cap
    bk_full = is_bk_any * (bk_norm >= 0.995).float()
    bk_next = torch.minimum((bk_bal + bk_dep) * (1.0 + bk_rate), bk_cap)
    bk_gain = is_bk_any * (bk_next - bk_bal).clamp_min(0.0)
    bk_dep_room = torch.minimum(bk_dep, (bk_cap - bk_bal).clamp_min(0.0))
    bk_int = is_bk_any * (bk_gain - bk_dep_room).clamp_min(0.0)

    # 3. Invested cost & ROI efficiency (strictly drops on x-1, rises on P1/VB/Bank/BIA)
    invested = is_f * (
        float(FARM_BASE_COST)
        + luts.farm_p1_cum_cost[p1_i].float()
        + luts.farm_p2_cum_cost[p2_i].float()
    )
    eff_cash = ban_cash + bk_gain
    roi_eff = torch.where(is_farm, eff_cash / invested.clamp_min(1.0), torch.zeros_like(eff_cash))
    dead_ll = is_f * ((p2_i == 1) & (p1_i < 4)).float()

    # 4. Marginal cash/round gain of next legal Path-1 / Path-2 click
    #    (next_p2_gain == 0.0 on ALL x-0 -> x-1!)
    can_p1 = is_farm & (p1_i < 4) & ~((p1_i >= 2) & (p2_i >= 3))
    p1_next = (p1_i + 1).clamp(max=4)
    delta_nonbk_p1 = (luts.farm_p1_base_inc[p1_next].float() - base_inc) * vb_mult
    delta_bank_p1 = luts.bank_dep_by_p1[p1_next].float() - bk_dep_p1
    delta_bia_p1 = luts.bia_dep_by_p1[p1_next].float() - bia_dep_p1
    next_p1_gain = torch.where(
        can_p1,
        is_nonbk * delta_nonbk_p1 + is_bank3 * delta_bank_p1 + is_bia4 * delta_bia_p1,
        torch.zeros_like(ban_cash),
    )

    next_p2_gain = torch.zeros_like(ban_cash)
    next_p2_gain = torch.where(is_farm & (p2_i == 1), 0.50 * base_inc, next_p2_gain)
    next_p2_gain = torch.where(
        is_farm & (p2_i == 2) & (p1_i <= 2),
        (bk_dep_p1 - 1.50 * base_inc).clamp_min(0.0),
        next_p2_gain,
    )
    next_p2_gain = torch.where(
        is_farm & (p2_i == 3) & (p1_i <= 2),
        (bia_dep_p1 - bk_dep_p1).clamp_min(0.0),
        next_p2_gain,
    )

    return {
        "t_f": t_f,
        "present": present,
        "is_dart": is_dart,
        "is_farm": is_farm,
        "is_ace": is_ace,
        "is_other": is_other,
        "p1_i": p1_i,
        "p2_i": p2_i,
        "is_f": is_f,
        "is_nonbk": is_nonbk,
        "is_bank3": is_bank3,
        "is_bia4": is_bia4,
        "ban_cash": ban_cash,
        "bk_dep": bk_dep,
        "bk_eco": bk_eco,
        "bk_norm": bk_norm,
        "bk_bal": bk_bal,
        "bk_full": bk_full,
        "bk_gain": bk_gain,
        "bk_int": bk_int,
        "invested": invested,
        "eff_cash": eff_cash,
        "roi_eff": roi_eff,
        "dead_ll": dead_ll,
        "next_p1_gain": next_p1_gain,
        "next_p2_gain": next_p2_gain,
    }


def build_farm_econ_summary_32(
    econ: Dict[str, torch.Tensor],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """
    Aggregates `(..., 2, 24)` live farm economic tensors into `(..., 32)` (Own 0..15, Opp 16..31).
    """
    is_f = econ["is_f"]       # (..., 2, 24)
    p1_i = econ["p1_i"]
    p2_i = econ["p2_i"]

    n_farms = is_f.sum(dim=-1)
    n_00_10 = (is_f * ((p1_i <= 1) & (p2_i <= 2)).float()).sum(dim=-1)
    n_20 = (is_f * ((p1_i == 2) & (p2_i <= 2)).float()).sum(dim=-1)
    n_30 = (is_f * ((p1_i == 3) & (p2_i <= 2)).float()).sum(dim=-1)
    n_40 = (is_f * (p1_i == 4).float()).sum(dim=-1)
    n_x2_vb = (is_f * (p2_i == 2).float()).sum(dim=-1)
    n_bank3 = econ["is_bank3"].sum(dim=-1)
    n_bia4 = econ["is_bia4"].sum(dim=-1)

    tot_ban_cash = econ["ban_cash"].sum(dim=-1)
    tot_bk_gain = econ["bk_gain"].sum(dim=-1)
    tot_bk_eco = econ["bk_eco"].sum(dim=-1)
    tot_bk_bal = econ["bk_bal"].sum(dim=-1)
    n_bk_full = econ["bk_full"].sum(dim=-1)
    tot_invested = econ["invested"].sum(dim=-1)
    tot_roi_eff = torch.where(
        n_farms > 0.5,
        (tot_ban_cash + tot_bk_gain) / tot_invested.clamp_min(1.0),
        torch.zeros_like(tot_invested),
    )
    n_dead_ll = econ["dead_ll"].sum(dim=-1)

    per_player = torch.stack(
        (
            n_farms * (1.0 / 16.0),
            n_00_10 * (1.0 / 16.0),
            n_20 * (1.0 / 16.0),
            n_30 * (1.0 / 16.0),
            n_40 * (1.0 / 16.0),
            n_x2_vb * (1.0 / 16.0),
            n_bank3 * (1.0 / 8.0),
            n_bia4 * (1.0 / 8.0),
            tot_ban_cash * (1.0 / 10000.0),
            tot_bk_gain * (1.0 / 10000.0),
            tot_bk_eco * (1.0 / 400.0),
            tot_bk_bal * (1.0 / 40000.0),
            n_bk_full * (1.0 / 8.0),
            tot_invested * (1.0 / 40000.0),
            tot_roi_eff,
            n_dead_ll * (1.0 / 16.0),
        ),
        dim=-1,
    )  # (..., 2, 16)
    return per_player.reshape(*per_player.shape[:-2], FARM_ECON_SUMMARY_DIM).to(dtype=out_dtype)


def build_per_type_entity_features(
    econ: Dict[str, torch.Tensor],
    out_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Constructs per-slot type-specific entity feature tensors for `(..., 2, 24)` slots:
      - `dart_feats`: `(..., 2, 24, 16)`
      - `farm_feats`: `(..., 2, 24, 24)`
      - `ace_feats` : `(..., 2, 24, 16)`
    All masked cleanly by their respective type flags.
    """
    t_f = econ["t_f"]           # (..., 2, 24, 12)
    p1_i = econ["p1_i"]         # (..., 2, 24)
    p2_i = econ["p2_i"]         # (..., 2, 24)
    x_pos = t_f[..., 4]
    y_pos = t_f[..., 5]

    p1_1 = (p1_i == 1).float()
    p1_2 = (p1_i == 2).float()
    p1_3 = (p1_i == 3).float()
    p1_4 = (p1_i == 4).float()

    p2_1 = (p2_i == 1).float()
    p2_2 = (p2_i == 2).float()
    p2_3 = (p2_i == 3).float()
    p2_4 = (p2_i == 4).float()

    # Player ownership indicator: 1.0 for own (index 0), 0.0 for opp (index 1)
    is_own = torch.zeros_like(x_pos)
    is_own[..., 0, :] = 1.0

    # Dart (16d): [x, y, p1_oh[1..4], p2_oh[1..4], ab_ready, smfc_active, tgt_oh[1..3], is_own]
    tgt_i = torch.round(t_f[..., 11] * 3.0).long().clamp(0, 3)
    dart_raw = torch.stack(
        (
            x_pos, y_pos,
            p1_1, p1_2, p1_3, p1_4,
            p2_1, p2_2, p2_3, p2_4,
            t_f[..., 8],
            t_f[..., 9],
            (tgt_i == 1).float(),
            (tgt_i == 2).float(),
            (tgt_i == 3).float(),
            is_own,
        ),
        dim=-1,
    )
    dart_mask = (econ["is_dart"] | econ["is_other"]).float().unsqueeze(-1)
    dart_feats = (dart_raw * dart_mask).to(dtype=out_dtype)

    # Ace (16d): [x, y, p1_oh[1..4], p2_oh[1..4], ab_ready, plane_x, plane_y, fp_oh[1..2], is_own]
    fp_i = torch.round(t_f[..., 11] * 2.0).long().clamp(0, 2)
    ace_raw = torch.stack(
        (
            x_pos, y_pos,
            p1_1, p1_2, p1_3, p1_4,
            p2_1, p2_2, p2_3, p2_4,
            t_f[..., 8],
            t_f[..., 9],
            t_f[..., 10],
            (fp_i == 1).float(),
            (fp_i == 2).float(),
            is_own,
        ),
        dim=-1,
    )
    ace_mask = econ["is_ace"].float().unsqueeze(-1)
    ace_feats = (ace_raw * ace_mask).to(dtype=out_dtype)

    # Farm (24d): [x, y, p1_oh[1..4], p2_oh[1..4], dead_ll, ban_cash/5400, bk_dep/2000,
    #              bk_gain/4000, bk_int/3333, bk_eco/80, bk_norm, bk_bal/20000, bk_full,
    #              invested/22450, roi_eff, next_p1_gain/3000, next_p2_gain/2000, is_own]
    farm_raw = torch.stack(
        (
            x_pos, y_pos,
            p1_1, p1_2, p1_3, p1_4,
            p2_1, p2_2, p2_3, p2_4,
            econ["dead_ll"],
            econ["ban_cash"] * (1.0 / 5400.0),
            econ["bk_dep"] * (1.0 / 2000.0),
            econ["bk_gain"] * (1.0 / 4000.0),
            econ["bk_int"] * (1.0 / 3333.0),
            econ["bk_eco"] * (1.0 / 80.0),
            econ["bk_norm"],
            econ["bk_bal"] * (1.0 / 20000.0),
            econ["bk_full"],
            econ["invested"] * (1.0 / 22450.0),
            econ["roi_eff"],
            econ["next_p1_gain"] * (1.0 / 3000.0),
            econ["next_p2_gain"] * (1.0 / 2000.0),
            is_own,
        ),
        dim=-1,
    )
    farm_mask = econ["is_f"].unsqueeze(-1)
    farm_feats = (farm_raw * farm_mask).to(dtype=out_dtype)
    return dart_feats, farm_feats, ace_feats


def build_farm_key_econ_slot_16(
    econ_own: Dict[str, torch.Tensor],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """
    Constructs the `(..., 24, 16)` per-slot own Banana Farm economic feature tensor consumed by
    `DecoupledTowerKeyHead.farm_key_econ_res`. Strictly masked to `0.0` on all non-Farm slots.
    """
    p1_i = econ_own["p1_i"]
    p2_i = econ_own["p2_i"]
    raw = torch.stack(
        (
            econ_own["dead_ll"],
            (p1_i == 1).float(),
            (p1_i == 2).float(),
            (p1_i == 3).float(),
            (p1_i == 4).float(),
            (p2_i == 1).float(),
            (p2_i == 2).float(),
            (p2_i == 3).float(),
            (p2_i == 4).float(),
            econ_own["ban_cash"] * (1.0 / 5400.0),
            econ_own["bk_gain"] * (1.0 / 4000.0),
            econ_own["bk_norm"],
            econ_own["bk_full"],
            econ_own["roi_eff"],
            econ_own["next_p1_gain"] * (1.0 / 3000.0),
            econ_own["next_p2_gain"] * (1.0 / 2000.0),
        ),
        dim=-1,
    )
    return (raw * econ_own["is_f"].unsqueeze(-1)).to(dtype=out_dtype)


def extract_decoupled_tower_features(
    obs: torch.Tensor,
    luts: FarmEconLutBuffers,
) -> Dict[str, torch.Tensor]:
    """
    Single-pass vectorized extractor producing all inputs needed by the decoupled trunk:
      - `t_dart_flat`, `t_farm_flat`, `t_ace_flat`: `(..., 576)` type-gated raw slot vectors
      - `farm_econ_32`: `(..., 32)` live own+opp Banana Farm economic summary
      - `dart_feats`, `farm_feats`, `ace_feats`: per-type entity features for `PerTypeTowerPoolResidual`
      - `is_dart_or_other`, `is_farm`, `is_ace`: `(..., 2, 24)` exact boolean masks
    """
    lead = obs.shape[:-1]
    dt = obs.dtype
    t_raw = obs[..., TOWERS_START:TOWERS_END].reshape(*lead, 2, NUM_SLOTS_PER_PLAYER, TOWER_FEAT_DIM)
    econ = extract_live_farm_economics(t_raw, luts)

    is_dart_or_other = econ["is_dart"] | econ["is_other"]
    is_farm = econ["is_farm"]
    is_ace = econ["is_ace"]

    m_d = is_dart_or_other.to(dtype=dt).unsqueeze(-1)
    m_f = is_farm.to(dtype=dt).unsqueeze(-1)
    m_a = is_ace.to(dtype=dt).unsqueeze(-1)

    t_dart_flat = (t_raw * m_d).reshape(*lead, TOWERS_TOTAL_DIM)
    t_farm_flat = (t_raw * m_f).reshape(*lead, TOWERS_TOTAL_DIM)
    t_ace_flat = (t_raw * m_a).reshape(*lead, TOWERS_TOTAL_DIM)

    farm_econ_32 = build_farm_econ_summary_32(econ, out_dtype=dt)
    dart_feats, farm_feats, ace_feats = build_per_type_entity_features(econ, out_dtype=dt)

    return {
        "t_dart_flat": t_dart_flat,
        "t_farm_flat": t_farm_flat,
        "t_ace_flat": t_ace_flat,
        "farm_econ_32": farm_econ_32,
        "dart_feats": dart_feats,
        "farm_feats": farm_feats,
        "ace_feats": ace_feats,
        "is_dart_or_other": is_dart_or_other,
        "is_farm": is_farm,
        "is_ace": is_ace,
        "econ": econ,
    }


# ---------------------------------------------------------------------------
# Zero-Initialized Residual Blocks & Decoupled Pointer Key Head
# ---------------------------------------------------------------------------


class FarmIncomeResidual(nn.Module):
    """Zero-initialized live Banana Farm economy residual: `LN(32) -> 128 -> SiLU -> hidden`."""

    def __init__(self, hidden: int = 512, in_dim: int = FARM_ECON_SUMMARY_DIM, mid_dim: int = 128) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.mid_dim = int(mid_dim)
        self.hidden = int(hidden)
        self.ln = nn.LayerNorm(self.in_dim)
        self.fc1 = nn.Linear(self.in_dim, self.mid_dim)
        self.fc2 = nn.Linear(self.mid_dim, self.hidden)
        self.reset_zero_init()

    def reset_zero_init(self) -> None:
        nn.init.ones_(self.ln.weight)
        nn.init.zeros_(self.ln.bias)
        nn.init.orthogonal_(self.fc1.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, farm_econ_32: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(self.ln(farm_econ_32))))


class PerTypeTowerPoolResidual(nn.Module):
    """
    Zero-initialized per-type entity pooling residual (`dart`, `farm`, `ace` strictly separated).
    Pools `sum/4.0` and NaN-safe masked `max` per type per player (`2 * 3 * 2 * 48 = 576` dims)
    through a zero-initialized `Linear(576, hidden)`.
    """

    def __init__(self, hidden: int = 512, emb_dim: int = 48) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.emb_dim = int(emb_dim)
        self.dart_enc = nn.Sequential(
            nn.Linear(16, 64),
            nn.SiLU(),
            nn.Linear(64, self.emb_dim),
        )
        self.farm_enc = nn.Sequential(
            nn.Linear(24, 64),
            nn.SiLU(),
            nn.Linear(64, self.emb_dim),
        )
        self.ace_enc = nn.Sequential(
            nn.Linear(16, 64),
            nn.SiLU(),
            nn.Linear(64, self.emb_dim),
        )
        self.out_proj = nn.Linear(12 * self.emb_dim, self.hidden)
        self.reset_zero_init()

    def reset_zero_init(self) -> None:
        for net in (self.dart_enc, self.farm_enc, self.ace_enc):
            for m in net:
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                    nn.init.zeros_(m.bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    @staticmethod
    def _masked_sum_max(emb: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        CUDA-Graph-safe, NaN-safe, zero-leakage masked `sum/4.0` and masked `max` over slot dim `-2`.
        `emb`: `(..., 2, 24, E)`, `mask`: `(..., 2, 24)` bool.
        """
        m_f = mask.to(dtype=emb.dtype).unsqueeze(-1)
        emb_m = emb * m_f
        s = emb_m.sum(dim=-2) * 0.25

        has_any = mask.any(dim=-1, keepdim=True)  # (..., 2, 1)
        neg_sentinel = emb.new_full((), -1e4)
        emb_neg = torch.where(mask.unsqueeze(-1), emb, neg_sentinel)
        mx_raw = emb_neg.max(dim=-2).values
        mx = torch.where(has_any, mx_raw, torch.zeros_like(mx_raw))
        return s, mx

    def forward(
        self,
        dart_feats: torch.Tensor,
        farm_feats: torch.Tensor,
        ace_feats: torch.Tensor,
        is_dart_or_other: torch.Tensor,
        is_farm: torch.Tensor,
        is_ace: torch.Tensor,
    ) -> torch.Tensor:
        d_s, d_m = self._masked_sum_max(self.dart_enc(dart_feats), is_dart_or_other)
        f_s, f_m = self._masked_sum_max(self.farm_enc(farm_feats), is_farm)
        a_s, a_m = self._masked_sum_max(self.ace_enc(ace_feats), is_ace)
        lead = d_s.shape[:-2]
        # Each is (..., 2, E) -> concat along feature dim -> (..., 2, 6*E) -> flatten to (..., 12*E)
        pooled = torch.cat((d_s, d_m, f_s, f_m, a_s, a_m), dim=-1).reshape(*lead, 12 * self.emb_dim)
        return self.out_proj(pooled)


class DecoupledTowerKeyHead(nn.Module):
    """
    Strictly separated 3-branch 24-slot Tower Pointer key encoder (`dart_key_mlp`, `farm_key_mlp`,
    `ace_key_mlp`) plus zero-initialized per-slot Farm economic residual (`farm_key_econ_res`).
    """

    def __init__(self, ptr_dim: int = 64) -> None:
        super().__init__()
        self.ptr_dim = int(ptr_dim)
        self.dart_key_mlp = nn.Sequential(
            nn.Linear(TOWER_FEAT_DIM, self.ptr_dim),
            nn.SiLU(),
            nn.Linear(self.ptr_dim, self.ptr_dim),
        )
        self.farm_key_mlp = nn.Sequential(
            nn.Linear(TOWER_FEAT_DIM, self.ptr_dim),
            nn.SiLU(),
            nn.Linear(self.ptr_dim, self.ptr_dim),
        )
        self.ace_key_mlp = nn.Sequential(
            nn.Linear(TOWER_FEAT_DIM, self.ptr_dim),
            nn.SiLU(),
            nn.Linear(self.ptr_dim, self.ptr_dim),
        )
        self.farm_key_econ_res = nn.Sequential(
            nn.LayerNorm(FARM_KEY_ECON_DIM),
            nn.Linear(FARM_KEY_ECON_DIM, self.ptr_dim),
            nn.SiLU(),
            nn.Linear(self.ptr_dim, self.ptr_dim),
        )
        self.luts = FarmEconLutBuffers()
        self.reset_weights()

    def reset_weights(self) -> None:
        for mlp in (self.dart_key_mlp, self.farm_key_mlp, self.ace_key_mlp):
            for m in mlp:
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                    nn.init.zeros_(m.bias)
        self.reset_farm_econ_zero_init()

    def reset_farm_econ_zero_init(self) -> None:
        nn.init.ones_(self.farm_key_econ_res[0].weight)
        nn.init.zeros_(self.farm_key_econ_res[0].bias)
        nn.init.orthogonal_(self.farm_key_econ_res[1].weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.farm_key_econ_res[1].bias)
        nn.init.zeros_(self.farm_key_econ_res[3].weight)
        nn.init.zeros_(self.farm_key_econ_res[3].bias)

    def forward(self, t_own: torch.Tensor) -> torch.Tensor:
        """
        `t_own`: `(K, 24, 12)` own tower slots -> `(K, 24, ptr_dim)` decoupled tower keys.
        Exact `0.00e+00` cross-type gradient leakage between Dart, Farm, and Ace slots.
        """
        dt = t_own.dtype
        econ_own = extract_live_farm_economics(t_own, self.luts)
        m_dart = (econ_own["is_dart"] | econ_own["is_other"]).to(dtype=dt).unsqueeze(-1)
        m_farm = econ_own["is_farm"].to(dtype=dt).unsqueeze(-1)
        m_ace = econ_own["is_ace"].to(dtype=dt).unsqueeze(-1)

        k_dart = self.dart_key_mlp(t_own * m_dart)
        farm_slot_16 = build_farm_key_econ_slot_16(econ_own, out_dtype=dt)
        k_farm = self.farm_key_mlp(t_own * m_farm) + self.farm_key_econ_res(farm_slot_16)
        k_ace = self.ace_key_mlp(t_own * m_ace)
        return m_dart * k_dart + m_farm * k_farm + m_ace * k_ace


def fused_decoupled_trunk_forward(
    obs: torch.Tensor,
    z: Optional[torch.Tensor],
    z_dim: int,
    enc_nontower: nn.Linear,
    enc_dart: nn.Linear,
    enc_farm: nn.Linear,
    enc_ace: nn.Linear,
    enc_ln: nn.LayerNorm,
    farm_inc_res: FarmIncomeResidual,
    tower_pool_res: PerTypeTowerPoolResidual,
    luts: FarmEconLutBuffers,
) -> torch.Tensor:
    """
    Executes the decoupled trunk as ONE fused BF16/FP32 TensorCore GEMM plus the two zero-init
    residuals (`farm_inc_res` and `tower_pool_res`):

        pre = F.linear(cat(x_nt_z, t_dart, t_farm, t_ace), cat(W_nt, W_dart, W_farm, W_ace), b_nt)
        out = SiLU(LN(pre)) + farm_inc_res(farm_econ_32) + tower_pool_res(...)
    """
    feats = extract_decoupled_tower_features(obs, luts)

    x_nt_left = obs[..., :TOWERS_START]
    x_nt_right = obs[..., TOWERS_END:]
    if z_dim > 0:
        if z is None:
            z_pad = obs.new_zeros((*obs.shape[:-1], z_dim))
            x_cat = torch.cat(
                (x_nt_left, x_nt_right, z_pad, feats["t_dart_flat"], feats["t_farm_flat"], feats["t_ace_flat"]),
                dim=-1,
            )
        else:
            x_cat = torch.cat(
                (
                    x_nt_left,
                    x_nt_right,
                    z.to(dtype=obs.dtype, device=obs.device),
                    feats["t_dart_flat"],
                    feats["t_farm_flat"],
                    feats["t_ace_flat"],
                ),
                dim=-1,
            )
    else:
        x_cat = torch.cat(
            (x_nt_left, x_nt_right, feats["t_dart_flat"], feats["t_farm_flat"], feats["t_ace_flat"]),
            dim=-1,
        )

    w_cat = torch.cat(
        (enc_nontower.weight, enc_dart.weight, enc_farm.weight, enc_ace.weight),
        dim=1,
    )
    pre = F.linear(x_cat, w_cat, enc_nontower.bias)
    base = F.silu(enc_ln(pre))
    res_inc = farm_inc_res(feats["farm_econ_32"])
    res_pool = tower_pool_res(
        feats["dart_feats"],
        feats["farm_feats"],
        feats["ace_feats"],
        feats["is_dart_or_other"],
        feats["is_farm"],
        feats["is_ace"],
    )
    return base + res_inc + res_pool


# ---------------------------------------------------------------------------
# Weight-Preserving Expansion (`flat` -> `decoupled_v1`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecoupledExpansionReport:
    mode: str
    zero_critic_farm_p2_init: bool
    zero_actor_farm_p2_init: bool
    copied_keys: int
    zero_init_modules: Tuple[str, ...]


def expand_flat_to_decoupled_v1_state_dict(
    flat_sd: Mapping[str, torch.Tensor],
    target_model: nn.Module,
    *,
    zero_critic_farm_p2_init: bool = True,
    zero_actor_farm_p2_init: bool = False,
) -> Tuple[Dict[str, torch.Tensor], DecoupledExpansionReport]:
    """
    Weight-preserving expansion from a legacy `"flat"` `V5DFAGruPolicy` state_dict into a
    `"decoupled_v1"` `V5DFAGruPolicy` state_dict:
      - Actor base trunk (`enc_nontower`, `enc_dart`, `enc_farm`, `enc_ace`, `enc_ln`) and
        pointer head (`actor_tower_key.{dart,farm,ace}_key_mlp`): verbatim weight copy
        -> exact `0.00e+00` step-0 actor logit & pointer parity!
      - Critic base trunk (`critic_enc_*`, `critic_enc_ln`): verbatim weight copy with
        `critic_enc_farm.weight[:, 7::12]` explicitly zeroed when `zero_critic_farm_p2_init=True`!
      - All new residual blocks (`actor_farm_inc_res`, `actor_tower_pool_res`,
        `critic_farm_inc_res`, `critic_tower_pool_res`, `actor_tower_key.farm_key_econ_res`)
        preserve their clean orthogonal + zero-output initialization (`0.0` output at step 0).
    """
    if getattr(target_model, "tower_encoder_mode", "flat") != "decoupled_v1":
        raise ValueError(
            f"expand_flat_to_decoupled_v1_state_dict requires target_model.tower_encoder_mode='decoupled_v1', "
            f"got {getattr(target_model, 'tower_encoder_mode', None)!r}"
        )

    # Already a decoupled_v1 state dict -> pass through cleanly with cand_map_summary compat
    if "enc_farm.weight" in flat_sd and "enc_nontower.weight" in flat_sd:
        adapted = adapt_state_dict_for_cand_map_summary(target_model, flat_sd)
        out = {k: v.clone() for k, v in adapted.items()}
        return out, DecoupledExpansionReport(
            mode="direct_decoupled_v1",
            zero_critic_farm_p2_init=False,
            zero_actor_farm_p2_init=False,
            copied_keys=len(out),
            zero_init_modules=(),
        )

    src = dict(flat_sd)
    # Reconcile legacy actor_map_proj / critic_map_proj naming before copying
    for legacy_k, res_k in (
        ("actor_map_proj.weight", "actor_map_res.fc2.weight"),
        ("actor_map_proj.bias", "actor_map_res.fc2.bias"),
        ("critic_map_proj.weight", "critic_map_res.fc2.weight"),
        ("critic_map_proj.bias", "critic_map_res.fc2.bias"),
    ):
        if legacy_k in src and res_k not in src:
            src[res_k] = src.pop(legacy_k)

    if "enc.0.weight" not in src or "critic_enc.0.weight" not in src:
        raise KeyError("Expected flat state_dict containing 'enc.0.weight' and 'critic_enc.0.weight'")

    # Start from freshly initialized target state_dict so all zero-init residuals keep clean init
    out: Dict[str, torch.Tensor] = {k: v.clone() for k, v in target_model.state_dict().items()}
    target_nt_in = int(out["enc_nontower.weight"].shape[1])
    z_dim = int(getattr(target_model, "z_dim", 4))

    def _split_first_linear(
        old_w: torch.Tensor,
        old_b: torch.Tensor,
        prefix: str,
        zero_farm_p2: bool,
    ) -> None:
        # old_w: (H, old_obs_dim + z_dim) where [220:796] are the 48 tower slots
        old_in = int(old_w.shape[1])
        old_obs = old_in - z_dim
        if old_obs < TOWERS_END:
            raise ValueError(f"Flat weight {prefix} has old_obs={old_obs} < {TOWERS_END}")
        w_left = old_w[:, :TOWERS_START]
        w_towers = old_w[:, TOWERS_START:TOWERS_END]
        w_right_obs = old_w[:, TOWERS_END:old_obs]
        w_z = old_w[:, old_obs:] if z_dim > 0 else old_w[:, :0]

        target_nt_obs = target_nt_in - z_dim
        cur_nt_obs = int(w_left.shape[1] + w_right_obs.shape[1])
        if cur_nt_obs < target_nt_obs:
            pad = torch.zeros(
                (old_w.shape[0], target_nt_obs - cur_nt_obs),
                dtype=old_w.dtype,
                device=old_w.device,
            )
            w_nt = torch.cat((w_left, w_right_obs, pad, w_z), dim=1).contiguous()
        elif cur_nt_obs > target_nt_obs:
            # Drop trailing obs cols (e.g. ep_locked 1103 -> 1102) before z
            keep_right = target_nt_obs - int(w_left.shape[1])
            w_nt = torch.cat((w_left, w_right_obs[:, :keep_right], w_z), dim=1).contiguous()
        else:
            w_nt = torch.cat((w_left, w_right_obs, w_z), dim=1).contiguous()

        w_farm = w_towers.clone().contiguous()
        if zero_farm_p2:
            w_farm[:, 7::TOWER_FEAT_DIM] = 0.0

        out[f"{prefix}_nontower.weight"] = w_nt.to(dtype=out[f"{prefix}_nontower.weight"].dtype, device=out[f"{prefix}_nontower.weight"].device)
        out[f"{prefix}_nontower.bias"] = old_b.clone().to(dtype=out[f"{prefix}_nontower.bias"].dtype, device=out[f"{prefix}_nontower.bias"].device)
        out[f"{prefix}_dart.weight"] = w_towers.clone().contiguous().to(dtype=out[f"{prefix}_dart.weight"].dtype, device=out[f"{prefix}_dart.weight"].device)
        out[f"{prefix}_farm.weight"] = w_farm.to(dtype=out[f"{prefix}_farm.weight"].dtype, device=out[f"{prefix}_farm.weight"].device)
        out[f"{prefix}_ace.weight"] = w_towers.clone().contiguous().to(dtype=out[f"{prefix}_ace.weight"].dtype, device=out[f"{prefix}_ace.weight"].device)

    _split_first_linear(
        src["enc.0.weight"],
        src["enc.0.bias"],
        prefix="enc",
        zero_farm_p2=bool(zero_actor_farm_p2_init),
    )
    out["enc_ln.weight"] = src["enc.1.weight"].clone().to(dtype=out["enc_ln.weight"].dtype, device=out["enc_ln.weight"].device)
    out["enc_ln.bias"] = src["enc.1.bias"].clone().to(dtype=out["enc_ln.bias"].dtype, device=out["enc_ln.bias"].device)

    _split_first_linear(
        src["critic_enc.0.weight"],
        src["critic_enc.0.bias"],
        prefix="critic_enc",
        zero_farm_p2=bool(zero_critic_farm_p2_init),
    )
    out["critic_enc_ln.weight"] = src["critic_enc.1.weight"].clone().to(dtype=out["critic_enc_ln.weight"].dtype, device=out["critic_enc_ln.weight"].device)
    out["critic_enc_ln.bias"] = src["critic_enc.1.bias"].clone().to(dtype=out["critic_enc_ln.bias"].dtype, device=out["critic_enc_ln.bias"].device)

    # Copy 24-slot Tower Pointer key MLP into all 3 strictly separated branches
    for branch in ("dart_key_mlp", "farm_key_mlp", "ace_key_mlp"):
        for layer_idx in ("0", "2"):
            for param_kind in ("weight", "bias"):
                src_k = f"tower_key_mlp.{layer_idx}.{param_kind}"
                dst_k = f"actor_tower_key.{branch}.{layer_idx}.{param_kind}"
                out[dst_k] = src[src_k].clone().to(dtype=out[dst_k].dtype, device=out[dst_k].device)

    # Copy all remaining shared keys verbatim
    copied_keys = 14 + 12  # split trunk + 3 pointer branches
    skip_prefixes = ("enc.", "critic_enc.", "tower_key_mlp.")
    for k, v in src.items():
        if k.startswith(skip_prefixes):
            continue
        if k in out:
            if tuple(v.shape) != tuple(out[k].shape):
                raise ValueError(
                    f"Shape mismatch copying key {k!r}: flat={tuple(v.shape)} != decoupled_v1={tuple(out[k].shape)}"
                )
            out[k] = v.clone().to(dtype=out[k].dtype, device=out[k].device)
            copied_keys += 1

    zero_mods = (
        "actor_farm_inc_res",
        "actor_tower_pool_res",
        "critic_farm_inc_res",
        "critic_tower_pool_res",
        "actor_tower_key.farm_key_econ_res",
    )
    return out, DecoupledExpansionReport(
        mode="expanded_flat_to_decoupled_v1",
        zero_critic_farm_p2_init=bool(zero_critic_farm_p2_init),
        zero_actor_farm_p2_init=bool(zero_actor_farm_p2_init),
        copied_keys=copied_keys,
        zero_init_modules=zero_mods,
    )


def load_decoupled_from_flat_strict_compat(
    target_model: nn.Module,
    flat_sd: Mapping[str, torch.Tensor],
    *,
    zero_critic_farm_p2_init: bool = True,
    zero_actor_farm_p2_init: bool = False,
) -> DecoupledExpansionReport:
    """Expands a `"flat"` state_dict (or loads a `"decoupled_v1"` state_dict) strictly into `target_model`."""
    sd_exp, report = expand_flat_to_decoupled_v1_state_dict(
        flat_sd,
        target_model,
        zero_critic_farm_p2_init=zero_critic_farm_p2_init,
        zero_actor_farm_p2_init=zero_actor_farm_p2_init,
    )
    target_model.load_state_dict(sd_exp, strict=True)
    return report
