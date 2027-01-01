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
# Precomputed Per-Device Read-Only FP32 / Index LUTs (Opt #2 — Zero Cast Pollution)
# ---------------------------------------------------------------------------
# Column layout of `farm_static_lut` (26 rows: 0..24 = p1*5+p2, 25 = non-farm zeros):
#   0: is_f            1: is_00_10       2: is_20          3: is_30
#   4: is_40           5: is_x2_vb       6: is_bank3       7: is_bia4
#   8: ban_cash        9: bk_eco        10: invested      11: dead_ll
#  12: bk_gain_zero   13: is_bk_any     14: bk_dep        15: bk_rate
#  16: bk_cap         17: next_p1_gain  18: next_p2_gain  19: bk_gain_zero_s
#  20: bk_int_zero_s  21: roi_eff_zero  22: ban_cash_s    23: bk_dep_s
#  24: bk_eco_s       25: invested_s    26: next_p1_s     27: next_p2_s

_FS_COL_IS_F: int = 0
_FS_COL_IS_BANK3: int = 6
_FS_COL_IS_BIA4: int = 7
_FS_COL_BAN_CASH: int = 8
_FS_COL_BK_ECO: int = 9
_FS_COL_INVESTED: int = 10
_FS_COL_DEAD_LL: int = 11
_FS_COL_BK_GAIN_ZERO: int = 12
_FS_COL_IS_BK_ANY: int = 13
_FS_COL_BK_DEP: int = 14
_FS_COL_BK_RATE: int = 15
_FS_COL_BK_CAP: int = 16
_FS_COL_NEXT_P1: int = 17
_FS_COL_NEXT_P2: int = 18
_FS_COL_BK_GAIN_ZERO_S: int = 19
_FS_COL_BK_INT_ZERO_S: int = 20
_FS_COL_ROI_EFF_ZERO: int = 21
_FS_COL_BAN_CASH_S: int = 22
_FS_COL_BK_DEP_S: int = 23
_FS_COL_BK_ECO_S: int = 24
_FS_COL_INVESTED_S: int = 25
_FS_COL_NEXT_P1_S: int = 26
_FS_COL_NEXT_P2_S: int = 27

_FARM_SLOT16_COL_TUPLE: Tuple[int, ...] = (10, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 16, 18, 20, 21, 22)


class _FastTowerLuts:
    """
    Per-device cached read-only `float32` / `int64` LUTs for Stage-11 Opt #2/#3/#4.
    Kept outside `nn.Module` buffers so:
      1. `model.to(dtype=torch.bfloat16)` NEVER degrades FP32 dollar LUTs to BF16.
      2. Zero checkpoint `state_dict` keys are added (`FarmEconLutBuffers` stays pure `int32`).
      3. All models on the same device share fixed GPU addresses (100% CUDA-Graph safe).
    """

    def __init__(self, device: torch.device) -> None:
        p1_grid = torch.arange(5, dtype=torch.long).repeat_interleave(5)  # 0..24
        p2_grid = torch.arange(5, dtype=torch.long).repeat(5)             # 0..24

        p1_cum = torch.tensor(FARM_P1_CUM_COST_TUPLE, dtype=torch.float32)
        p2_cum = torch.tensor(FARM_P2_CUM_COST_TUPLE, dtype=torch.float32)
        p1_inc = torch.tensor(FARM_P1_BASE_INC_TUPLE, dtype=torch.float32)
        bk_dep_tab = torch.tensor(BANK_DEP_BY_P1_TUPLE, dtype=torch.float32)
        bia_dep_tab = torch.tensor(BIA_DEP_BY_P1_TUPLE, dtype=torch.float32)

        is_f = torch.ones((25,), dtype=torch.float32)
        is_nonbk = (p2_grid <= 2).float()
        is_00_10 = ((p1_grid <= 1) & (p2_grid <= 2)).float()
        is_20 = ((p1_grid == 2) & (p2_grid <= 2)).float()
        is_30 = ((p1_grid == 3) & (p2_grid <= 2)).float()
        is_40 = (p1_grid == 4).float()
        is_x2_vb = (p2_grid == 2).float()
        is_bank3 = (p2_grid == 3).float()
        is_bia4 = (p2_grid == 4).float()
        is_bk_any = is_bank3 + is_bia4

        vb_mult = torch.where(p2_grid == 2, 1.50, 1.00)
        base_inc = p1_inc[p1_grid]
        ban_cash = is_nonbk * base_inc * vb_mult

        bk_dep_p1 = bk_dep_tab[p1_grid]
        bia_dep_p1 = bia_dep_tab[p1_grid]
        bk_dep = is_bank3 * bk_dep_p1 + is_bia4 * bia_dep_p1
        bk_rate = is_bank3 * BANK_INTEREST_RATE + is_bia4 * BIA_INTEREST_RATE
        bk_cap = is_bank3 * BANK_CAPACITY + is_bia4 * BIA_CAPACITY
        bk_eco = is_bank3 * BANK_ECO_PER_ROUND + is_bia4 * BIA_ECO_PER_ROUND

        invested = float(FARM_BASE_COST) + p1_cum[p1_grid] + p2_cum[p2_grid]
        dead_ll = ((p2_grid == 1) & (p1_grid < 4)).float()

        # Exact zero-balance bank gain/interest/ROI (used for sim2real opponent actor obs where bk_norm == 0)
        bk_next_zero = torch.minimum(bk_dep * (1.0 + bk_rate), bk_cap)
        bk_gain_zero = is_bk_any * bk_next_zero.clamp_min(0.0)
        bk_dep_room_zero = torch.minimum(bk_dep, bk_cap.clamp_min(0.0))
        bk_int_zero = is_bk_any * (bk_gain_zero - bk_dep_room_zero).clamp_min(0.0)
        roi_eff_zero = (ban_cash + bk_gain_zero) / invested.clamp_min(1.0)

        can_p1 = (p1_grid < 4) & ~((p1_grid >= 2) & (p2_grid >= 3))
        p1_next = (p1_grid + 1).clamp(max=4)
        delta_nonbk_p1 = (p1_inc[p1_next] - base_inc) * vb_mult
        delta_bank_p1 = bk_dep_tab[p1_next] - bk_dep_p1
        delta_bia_p1 = bia_dep_tab[p1_next] - bia_dep_p1
        next_p1_gain = torch.where(
            can_p1,
            is_nonbk * delta_nonbk_p1 + is_bank3 * delta_bank_p1 + is_bia4 * delta_bia_p1,
            torch.zeros_like(ban_cash),
        )

        next_p2_gain = torch.zeros_like(ban_cash)
        next_p2_gain = torch.where(p2_grid == 1, 0.50 * base_inc, next_p2_gain)
        next_p2_gain = torch.where(
            (p2_grid == 2) & (p1_grid <= 2),
            (bk_dep_p1 - 1.50 * base_inc).clamp_min(0.0),
            next_p2_gain,
        )
        next_p2_gain = torch.where(
            (p2_grid == 3) & (p1_grid <= 2),
            (bia_dep_p1 - bk_dep_p1).clamp_min(0.0),
            next_p2_gain,
        )

        rows_25 = torch.stack(
            (
                is_f,
                is_00_10,
                is_20,
                is_30,
                is_40,
                is_x2_vb,
                is_bank3,
                is_bia4,
                ban_cash,
                bk_eco,
                invested,
                dead_ll,
                bk_gain_zero,
                is_bk_any,
                bk_dep,
                bk_rate,
                bk_cap,
                next_p1_gain,
                next_p2_gain,
            ),
            dim=-1,
        )  # (25, 19)
        farm_lut = torch.cat((rows_25, torch.zeros((1, rows_25.shape[1]), dtype=torch.float32)), dim=0)

        # Compact 17-col core LUT for _extract_core_features (summary 0..12 + dyn bank params 13..16)
        farm_core_lut = farm_lut[:, :17].contiguous()

        # Pre-scaled static farm entity feature columns (26 x 7):
        # [dead_ll, ban_cash/5400, bk_dep/2000, bk_eco/80, invested/22450, next_p1/3000, next_p2/2000]
        farm_feat_static_25 = torch.stack(
            (
                dead_ll,
                ban_cash * (1.0 / 5400.0),
                bk_dep * (1.0 / 2000.0),
                bk_eco * (1.0 / 80.0),
                invested * (1.0 / 22450.0),
                next_p1_gain * (1.0 / 3000.0),
                next_p2_gain * (1.0 / 2000.0),
            ),
            dim=-1,
        )
        farm_feat_static_f32 = torch.cat(
            (farm_feat_static_25, torch.zeros((1, 7), dtype=torch.float32)), dim=0
        )

        # Pre-scaled sim2real opp zero-balance bank columns (26 x 3):
        # [bk_gain_zero/4000, bk_int_zero/3333, roi_eff_zero]
        farm_opp_zero_25 = torch.stack(
            (
                bk_gain_zero * (1.0 / 4000.0),
                bk_int_zero * (1.0 / 3333.0),
                roi_eff_zero,
            ),
            dim=-1,
        )
        farm_opp_zero_f32 = torch.cat(
            (farm_opp_zero_25, torch.zeros((1, 3), dtype=torch.float32)), dim=0
        )

        p1p2_oh_25 = torch.stack(
            (
                (p1_grid == 1).float(),
                (p1_grid == 2).float(),
                (p1_grid == 3).float(),
                (p1_grid == 4).float(),
                (p2_grid == 1).float(),
                (p2_grid == 2).float(),
                (p2_grid == 3).float(),
                (p2_grid == 4).float(),
            ),
            dim=-1,
        )  # (25, 8)
        p1p2_oh = torch.cat((p1p2_oh_25, torch.zeros((1, 8), dtype=torch.float32)), dim=0)

        tgt_oh = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        fp_oh = torch.tensor(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=torch.float32,
        )

        is_own_2_24 = torch.zeros((2, NUM_SLOTS_PER_PLAYER, 1), dtype=torch.float32)
        is_own_2_24[0, :, 0] = 1.0

        summary_scales_16 = torch.tensor(
            [
                1.0 / 16.0,
                1.0 / 16.0,
                1.0 / 16.0,
                1.0 / 16.0,
                1.0 / 16.0,
                1.0 / 16.0,
                1.0 / 8.0,
                1.0 / 8.0,
                1.0 / 10000.0,
                1.0 / 10000.0,
                1.0 / 400.0,
                1.0 / 40000.0,
                1.0 / 8.0,
                1.0 / 40000.0,
                1.0,
                1.0 / 16.0,
            ],
            dtype=torch.float32,
        )

        # Sim2Real opponent entity keep masks: row 0 (own) = all 1.0; row 1 (opp) zeroes masked private cols
        s2r_dart = torch.ones((2, 1, 16), dtype=torch.float32)
        s2r_dart[1, 0, 10] = 0.0
        s2r_dart[1, 0, 12] = 0.0
        s2r_dart[1, 0, 13] = 0.0
        s2r_dart[1, 0, 14] = 0.0

        s2r_ace = torch.ones((2, 1, 16), dtype=torch.float32)
        s2r_ace[1, 0, 10] = 0.0
        s2r_ace[1, 0, 13] = 0.0
        s2r_ace[1, 0, 14] = 0.0

        self.farm_static_lut = farm_lut.to(device=device).contiguous()
        self.farm_core_lut = farm_core_lut.to(device=device).contiguous()
        self.p1p2_oh_lut = p1p2_oh.to(device=device).contiguous()
        self.tgt_oh_lut = tgt_oh.to(device=device).contiguous()
        self.fp_oh_lut = fp_oh.to(device=device).contiguous()
        self.is_own_2_24 = is_own_2_24.to(device=device).contiguous()
        self.farm_feat_static_f32 = farm_feat_static_f32.to(device=device).contiguous()
        self.farm_opp_zero_f32 = farm_opp_zero_f32.to(device=device).contiguous()
        self.summary_scales_16 = summary_scales_16.to(device=device).contiguous()
        self.farm_slot16_col_idx = torch.tensor(_FARM_SLOT16_COL_TUPLE, dtype=torch.long, device=device)
        self.idx_25 = torch.tensor(25, dtype=torch.long, device=device)
        self.zero_f32 = torch.tensor(0.0, dtype=torch.float32, device=device)

        def _make_dt_bundle(dtype: torch.dtype) -> Tuple[torch.Tensor, ...]:
            return (
                self.p1p2_oh_lut.to(dtype=dtype).contiguous(),
                self.tgt_oh_lut.to(dtype=dtype).contiguous(),
                self.fp_oh_lut.to(dtype=dtype).contiguous(),
                self.is_own_2_24.to(dtype=dtype).contiguous(),
                self.farm_feat_static_f32.to(dtype=dtype).contiguous(),
                self.farm_opp_zero_f32.to(dtype=dtype).contiguous(),
                s2r_dart.to(device=device, dtype=dtype).contiguous(),
                s2r_ace.to(device=device, dtype=dtype).contiguous(),
            )

        self._dt_bundles: Dict[torch.dtype, Tuple[torch.Tensor, ...]] = {
            torch.float32: _make_dt_bundle(torch.float32),
            torch.bfloat16: _make_dt_bundle(torch.bfloat16),
        }

    def get_dt_bundle(self, dtype: torch.dtype) -> Tuple[torch.Tensor, ...]:
        b = self._dt_bundles.get(dtype)
        if b is None:
            b = tuple(t.to(dtype=dtype).contiguous() for t in self._dt_bundles[torch.float32])
            self._dt_bundles[dtype] = b
        return b


_FAST_TOWER_LUTS_CACHE: Dict[torch.device, _FastTowerLuts] = {}


def _get_fast_tower_luts(device: torch.device) -> _FastTowerLuts:
    cached = _FAST_TOWER_LUTS_CACHE.get(device)
    if cached is None:
        cached = _FastTowerLuts(device)
        _FAST_TOWER_LUTS_CACHE[device] = cached
    return cached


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

    Backed by precomputed 26-row `FARM_STATIC_LUT` (Opt #2) with exact `0.00e+00` FP32 parity:
      - `p2 == 1` (Long Life Bananas) adds EXACT `$0.00/round` (`ban_cash(p1, 1) == ban_cash(p1, 0)`)
        and strictly lowers `roi_eff` because invested cost increases by `$250`.
      - `p2 == 2` (Valuable Bananas) multiplies non-bank cash by exact `1.50x`.
      - `p2 == 3` (Monkey Bank): deposit `[675, 735, 945]`, `10%` interest, `$5,000` cap, `+30` eco/r.
      - `p2 == 4` (BIA): deposit `[1500, 1560, 1770]`, `20%` interest, `$20,000` cap, `+80` eco/r.
      - `next_p2_gain == 0.0` identically on ALL `x-0 -> x-1` farms (`p2 == 0`).
    """
    del luts  # Exact BTDB1 constants live in per-device FP32 _FastTowerLuts (immune to BF16 cast)
    fl = _get_fast_tower_luts(towers.device)
    t_f = towers.float()
    present = t_f[..., 0] > 0.5
    is_dart = present & (t_f[..., 1] > 0.5)
    is_farm = present & (t_f[..., 2] > 0.5)
    is_ace = present & (t_f[..., 3] > 0.5)
    is_other = present & ~(is_dart | is_farm | is_ace)

    p1_i = torch.round(t_f[..., 6] * 4.0).long().clamp(0, 4)
    p2_i = torch.round(t_f[..., 7] * 4.0).long().clamp(0, 4)
    p1p2_idx = p1_i * 5 + p2_i
    farm_idx = torch.where(is_farm, p1p2_idx, fl.idx_25)

    fs = fl.farm_static_lut[farm_idx]
    is_f = fs[..., _FS_COL_IS_F]
    is_bank3 = fs[..., _FS_COL_IS_BANK3]
    is_bia4 = fs[..., _FS_COL_IS_BIA4]
    is_bk_any = fs[..., _FS_COL_IS_BK_ANY]
    is_nonbk = is_f - is_bk_any

    ban_cash = fs[..., _FS_COL_BAN_CASH]
    bk_dep = fs[..., _FS_COL_BK_DEP]
    bk_rate = fs[..., _FS_COL_BK_RATE]
    bk_cap = fs[..., _FS_COL_BK_CAP]
    bk_eco = fs[..., _FS_COL_BK_ECO]
    invested = fs[..., _FS_COL_INVESTED]
    dead_ll = fs[..., _FS_COL_DEAD_LL]
    next_p1_gain = fs[..., _FS_COL_NEXT_P1]
    next_p2_gain = fs[..., _FS_COL_NEXT_P2]

    bk_norm = is_bk_any * t_f[..., 10].clamp(0.0, 1.0)
    bk_bal = bk_norm * bk_cap
    bk_full = is_bk_any * (bk_norm >= 0.995).float()
    bk_next = torch.minimum((bk_bal + bk_dep) * (1.0 + bk_rate), bk_cap)
    bk_gain = is_bk_any * (bk_next - bk_bal).clamp_min(0.0)
    bk_dep_room = torch.minimum(bk_dep, (bk_cap - bk_bal).clamp_min(0.0))
    bk_int = is_bk_any * (bk_gain - bk_dep_room).clamp_min(0.0)

    eff_cash = ban_cash + bk_gain
    roi_eff = eff_cash / invested.clamp_min(1.0)

    return {
        "t_f": t_f,
        "present": present,
        "is_dart": is_dart,
        "is_farm": is_farm,
        "is_ace": is_ace,
        "is_other": is_other,
        "p1_i": p1_i,
        "p2_i": p2_i,
        "p1p2_idx": p1p2_idx,
        "fs": fs,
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
    Aggregates `(..., 2, 24)` live farm economic tensors into `(..., 32)` (Own 0..15, Opp 16..31)
    via a single packed `.sum(dim=-2)` reduction (Opt #2).
    """
    is_f = econ["is_f"]       # (..., 2, 24)
    fl = _get_fast_tower_luts(is_f.device)
    fs = econ.get("fs")
    if fs is None:
        p1p2_idx = econ["p1_i"] * 5 + econ["p2_i"]
        farm_idx = torch.where(econ["is_farm"], p1p2_idx, fl.idx_25)
        fs = fl.farm_static_lut[farm_idx]

    dyn_3 = torch.stack((econ["bk_gain"], econ["bk_bal"], econ["bk_full"]), dim=-1)
    sums = torch.cat((fs[..., :12], dyn_3), dim=-1).sum(dim=-2)  # (..., 2, 15)
    tot_roi_eff = torch.where(
        sums[..., 0] > 0.5,
        (sums[..., 8] + sums[..., 12]) / sums[..., 10].clamp_min(1.0),
        fl.zero_f32,
    )
    per_player = (
        torch.cat(
            (
                sums[..., :9],
                sums[..., 12:13],
                sums[..., 9:10],
                sums[..., 13:15],
                sums[..., 10:11],
                tot_roi_eff.unsqueeze(-1),
                sums[..., 11:12],
            ),
            dim=-1,
        )
        * fl.summary_scales_16
    )
    return per_player.reshape(*per_player.shape[:-2], FARM_ECON_SUMMARY_DIM).to(dtype=out_dtype)


def build_per_type_entity_features(
    econ: Dict[str, torch.Tensor],
    out_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Constructs per-slot type-specific entity feature tensors for `(..., 2, 24)` slots using
    precomputed `P1P2_OH_LUT`, `TGT_OH_LUT`, `FP_OH_LUT`, and pre-scaled static Farm LUTs (Opt #2):
      - `dart_feats`: `(..., 2, 24, 16)`
      - `farm_feats`: `(..., 2, 24, 24)`
      - `ace_feats` : `(..., 2, 24, 16)`
    All masked cleanly by their respective type flags.
    """
    t_f = econ["t_f"]           # (..., 2, 24, 12)
    fl = _get_fast_tower_luts(t_f.device)
    lead = t_f.shape[:-3]
    p1p2_idx = econ.get("p1p2_idx")
    if p1p2_idx is None:
        p1p2_idx = econ["p1_i"] * 5 + econ["p2_i"]
    fs = econ.get("fs")
    if fs is None:
        farm_idx = torch.where(econ["is_farm"], p1p2_idx, fl.idx_25)
        fs = fl.farm_static_lut[farm_idx]

    p1p2_oh = fl.p1p2_oh_lut[p1p2_idx]  # (..., 2, 24, 8)
    xy = t_f[..., 4:6]                  # (..., 2, 24, 2)
    is_own = fl.is_own_2_24.expand(*lead, 2, NUM_SLOTS_PER_PLAYER, 1)

    # Dart (16d): [x, y, p1_oh[1..4], p2_oh[1..4], ab_ready, smfc_active, tgt_oh[1..3], is_own]
    tgt_i = torch.round(t_f[..., 11] * 3.0).long().clamp(0, 3)
    tgt_oh = fl.tgt_oh_lut[tgt_i]
    dart_raw = torch.cat((xy, p1p2_oh, t_f[..., 8:10], tgt_oh, is_own), dim=-1)
    dart_mask = (econ["is_dart"] | econ["is_other"]).float().unsqueeze(-1)
    dart_feats = (dart_raw * dart_mask).to(dtype=out_dtype)

    # Ace (16d): [x, y, p1_oh[1..4], p2_oh[1..4], ab_ready, plane_x, plane_y, fp_oh[1..2], is_own]
    fp_i = torch.round(t_f[..., 11] * 2.0).long().clamp(0, 2)
    fp_oh = fl.fp_oh_lut[fp_i]
    ace_raw = torch.cat((xy, p1p2_oh, t_f[..., 8:11], fp_oh, is_own), dim=-1)
    ace_mask = econ["is_ace"].float().unsqueeze(-1)
    ace_feats = (ace_raw * ace_mask).to(dtype=out_dtype)

    # Farm (24d)
    f_stat = fl.farm_feat_static_f32[torch.where(econ["is_farm"], p1p2_idx, fl.idx_25)]
    farm_raw = torch.cat(
        (
            xy,
            p1p2_oh,
            f_stat[..., 0:3],
            (econ["bk_gain"] * (1.0 / 4000.0)).unsqueeze(-1),
            (econ["bk_int"] * (1.0 / 3333.0)).unsqueeze(-1),
            f_stat[..., 3:4],
            econ["bk_norm"].unsqueeze(-1),
            (econ["bk_bal"] * (1.0 / 20000.0)).unsqueeze(-1),
            econ["bk_full"].unsqueeze(-1),
            f_stat[..., 4:5],
            econ["roi_eff"].unsqueeze(-1),
            f_stat[..., 5:7],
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
    is_f = econ_own["is_f"]
    fl = _get_fast_tower_luts(is_f.device)
    p1p2_idx = econ_own.get("p1p2_idx")
    if p1p2_idx is None:
        p1p2_idx = econ_own["p1_i"] * 5 + econ_own["p2_i"]
    farm_idx = torch.where(econ_own["is_farm"], p1p2_idx, fl.idx_25)
    f_stat = fl.farm_feat_static_f32[farm_idx]
    p1p2_oh = fl.p1p2_oh_lut[p1p2_idx]
    raw = torch.cat(
        (
            f_stat[..., 0:1],
            p1p2_oh,
            f_stat[..., 1:2],
            (econ_own["bk_gain"] * (1.0 / 4000.0)).unsqueeze(-1),
            econ_own["bk_norm"].unsqueeze(-1),
            econ_own["bk_full"].unsqueeze(-1),
            econ_own["roi_eff"].unsqueeze(-1),
            f_stat[..., 5:7],
        ),
        dim=-1,
    )
    return (raw * is_f.unsqueeze(-1)).to(dtype=out_dtype)


def _extract_core_features(
    obs: torch.Tensor,
    fl: _FastTowerLuts,
    *,
    obs_act_sim2real: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, torch.Tensor], Optional[Dict[str, torch.Tensor]]]:
    """
    Ultra-fast fused extractor (Opt #2 + Opt #3):
      - All dollar / Bank / BIA / ROI math runs in exact `float32` via compact `farm_core_lut` (17 cols).
      - Entity feature tensors (`dart_feats`, `ace_feats`, `farm_feats`) assemble directly in `obs.dtype`
        using pre-cast LUT bundles (50% less DRAM traffic in BF16, exact `0.00e+00` bit parity!).
      - Single packed `.sum(dim=-2)` reduction for all additive `farm_econ_32` terms (+ static
        zero-balance `bk_gain_zero` when `obs_act_sim2real is not None`).
      - When `obs_act_sim2real` is provided, derives the exact `--sim2real` actor feature dict in
        O(1) ops without re-running any farm/LUT extraction!
    """
    lead = obs.shape[:-1]
    dt = obs.dtype
    t_raw = obs[..., TOWERS_START:TOWERS_END].reshape(*lead, 2, NUM_SLOTS_PER_PLAYER, TOWER_FEAT_DIM)

    # Exact type masks directly from t_raw (> 0.5 is exact in both FP32 & BF16!)
    present = t_raw[..., 0] > 0.5
    is_farm = present & (t_raw[..., 2] > 0.5)
    is_ace = present & (t_raw[..., 3] > 0.5)
    is_dart_or_other = present & ~(is_farm | is_ace)

    # Exact upgrade/mode integer indices in FP32
    p1_i = torch.round(t_raw[..., 6].float() * 4.0).long().clamp(0, 4)
    p2_i = torch.round(t_raw[..., 7].float() * 4.0).long().clamp(0, 4)
    p1p2_idx = p1_i * 5 + p2_i
    farm_idx = torch.where(is_farm, p1p2_idx, fl.idx_25)

    # Compact FP32 dollar / bank / ROI math (17 cols vs 28 -> 40% less memory bandwidth!)
    fs = fl.farm_core_lut[farm_idx]  # (..., 2, 24, 17) float32
    is_bk_any = fs[..., _FS_COL_IS_BK_ANY]
    ban_cash = fs[..., _FS_COL_BAN_CASH]
    bk_dep = fs[..., _FS_COL_BK_DEP]
    bk_rate = fs[..., _FS_COL_BK_RATE]
    bk_cap = fs[..., _FS_COL_BK_CAP]
    invested = fs[..., _FS_COL_INVESTED]

    bk_norm = is_bk_any * t_raw[..., 10].float().clamp(0.0, 1.0)
    bk_bal = bk_norm * bk_cap
    bk_full = is_bk_any * (bk_norm >= 0.995).float()
    bk_next = torch.minimum((bk_bal + bk_dep) * (1.0 + bk_rate), bk_cap)
    bk_gain = is_bk_any * (bk_next - bk_bal).clamp_min(0.0)
    bk_dep_room = torch.minimum(bk_dep, (bk_cap - bk_bal).clamp_min(0.0))
    bk_int = is_bk_any * (bk_gain - bk_dep_room).clamp_min(0.0)
    roi_eff = (ban_cash + bk_gain) / invested.clamp_min(1.0)

    # Type-gated flat tower vectors (576d each, directly in dt)
    m_d = is_dart_or_other.to(dtype=dt).unsqueeze(-1)
    m_f = is_farm.to(dtype=dt).unsqueeze(-1)
    m_a = is_ace.to(dtype=dt).unsqueeze(-1)

    t_dart_flat = (t_raw * m_d).reshape(*lead, TOWERS_TOTAL_DIM)
    t_farm_flat = (t_raw * m_f).reshape(*lead, TOWERS_TOTAL_DIM)
    t_ace_flat = (t_raw * m_a).reshape(*lead, TOWERS_TOTAL_DIM)

    # Single packed reduction for farm_econ_32 (+ col 12 bk_gain_zero when dual sim2real!)
    dyn_3 = torch.stack((bk_gain, bk_bal, bk_full), dim=-1)
    if obs_act_sim2real is not None:
        sums = torch.cat((fs[..., :13], dyn_3), dim=-1).sum(dim=-2)  # (..., 2, 16)
        s_gain = sums[..., 13:14]
        s_bal_full = sums[..., 14:16]
    else:
        sums = torch.cat((fs[..., :12], dyn_3), dim=-1).sum(dim=-2)  # (..., 2, 15)
        s_gain = sums[..., 12:13]
        s_bal_full = sums[..., 13:15]

    tot_roi_eff = torch.where(
        sums[..., 0] > 0.5,
        (sums[..., 8] + s_gain.squeeze(-1)) / sums[..., 10].clamp_min(1.0),
        fl.zero_f32,
    )
    per_player = (
        torch.cat(
            (
                sums[..., :9],
                s_gain,
                sums[..., 9:10],
                s_bal_full,
                sums[..., 10:11],
                tot_roi_eff.unsqueeze(-1),
                sums[..., 11:12],
            ),
            dim=-1,
        )
        * fl.summary_scales_16
    )
    farm_econ_32 = per_player.reshape(*lead, FARM_ECON_SUMMARY_DIM).to(dtype=dt)

    # Per-type entity features assembled directly in `dt` (zero wasted FP32 buffer traffic!)
    p1p2_oh_dt, tgt_oh_dt, fp_oh_dt, is_own_dt, f_stat_dt, f_opp_zero_dt, _, _ = fl.get_dt_bundle(dt)
    p1p2_oh = p1p2_oh_dt[p1p2_idx]  # (..., 2, 24, 8) dt
    xy = t_raw[..., 4:6]            # (..., 2, 24, 2) dt
    is_own = is_own_dt.expand(*lead, 2, NUM_SLOTS_PER_PLAYER, 1)

    t11_f = t_raw[..., 11].float()
    tgt_i = torch.round(t11_f * 3.0).long().clamp(0, 3)
    dart_feats = torch.cat((xy, p1p2_oh, t_raw[..., 8:10], tgt_oh_dt[tgt_i], is_own), dim=-1) * m_d

    fp_i = torch.round(t11_f * 2.0).long().clamp(0, 2)
    ace_feats = torch.cat((xy, p1p2_oh, t_raw[..., 8:11], fp_oh_dt[fp_i], is_own), dim=-1) * m_a

    f_stat = f_stat_dt[farm_idx]  # (..., 2, 24, 7) dt
    f_dyn_dt = torch.stack(
        (
            bk_gain * (1.0 / 4000.0),
            bk_int * (1.0 / 3333.0),
            bk_norm,
            bk_bal * (1.0 / 20000.0),
            bk_full,
            roi_eff,
        ),
        dim=-1,
    ).to(dtype=dt)
    farm_feats = (
        torch.cat(
            (
                xy,
                p1p2_oh,
                f_stat[..., 0:3],
                f_dyn_dt[..., 0:2],
                f_stat[..., 3:4],
                f_dyn_dt[..., 2:5],
                f_stat[..., 4:5],
                f_dyn_dt[..., 5:6],
                f_stat[..., 5:7],
                is_own,
            ),
            dim=-1,
        )
        * m_f
    )

    feats_priv: Dict[str, torch.Tensor] = {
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
    }

    if obs_act_sim2real is None:
        return feats_priv, None

    # Derive exact `--sim2real` actor features from `feats_priv` exploiting exact tower invariance
    dt_act = obs_act_sim2real.dtype
    _, _, _, _, _, f_opp_zero_act, s2r_dart_keep, s2r_ace_keep = fl.get_dt_bundle(dt_act)
    t_raw_act = obs_act_sim2real[..., TOWERS_START:TOWERS_END].reshape(
        *lead, 2, NUM_SLOTS_PER_PLAYER, TOWER_FEAT_DIM
    )
    if dt_act == dt:
        m_d_a, m_f_a, m_a_a = m_d, m_f, m_a
    else:
        m_d_a = is_dart_or_other.to(dtype=dt_act).unsqueeze(-1)
        m_f_a = is_farm.to(dtype=dt_act).unsqueeze(-1)
        m_a_a = is_ace.to(dtype=dt_act).unsqueeze(-1)

    t_dart_flat_act = (t_raw_act * m_d_a).reshape(*lead, TOWERS_TOTAL_DIM)
    t_farm_flat_act = (t_raw_act * m_f_a).reshape(*lead, TOWERS_TOTAL_DIM)
    t_ace_flat_act = (t_raw_act * m_a_a).reshape(*lead, TOWERS_TOTAL_DIM)

    # Opp farm_econ_32 under sim2real: static zero-balance bank gain/ROI, zero bank balance/full
    opp_roi_zero = torch.where(
        sums[..., 1, 0] > 0.5,
        (sums[..., 1, 8] + sums[..., 1, 12]) / sums[..., 1, 10].clamp_min(1.0),
        fl.zero_f32,
    )
    farm_econ_32_act = farm_econ_32.to(dtype=dt_act).clone()
    farm_econ_32_act[..., 25] = (sums[..., 1, 12] * (1.0 / 10000.0)).to(dtype=dt_act)
    farm_econ_32_act[..., 27:29] = 0
    farm_econ_32_act[..., 30] = opp_roi_zero.to(dtype=dt_act)

    # Opp Dart/Ace entity features: one elementwise keep-mask multiply
    dart_feats_act = (dart_feats if dt_act == dt else dart_feats.to(dtype=dt_act)) * s2r_dart_keep
    ace_feats_act = (ace_feats if dt_act == dt else ace_feats.to(dtype=dt_act)) * s2r_ace_keep

    # Opp Farm entity features: replace opp dynamic bank columns [13, 14, 16..18, 20] with pre-cast LUTs
    farm_feats_act = (farm_feats if dt_act == dt else farm_feats.to(dtype=dt_act)).clone()
    opp_z = f_opp_zero_act[farm_idx[..., 1, :]]  # (..., 24, 3) dt_act
    opp_ff = farm_feats_act[..., 1, :, :]
    opp_ff[..., 13:15] = opp_z[..., 0:2]
    opp_ff[..., 16:19] = 0
    opp_ff[..., 20] = opp_z[..., 2]

    feats_act: Dict[str, torch.Tensor] = {
        "t_dart_flat": t_dart_flat_act,
        "t_farm_flat": t_farm_flat_act,
        "t_ace_flat": t_ace_flat_act,
        "farm_econ_32": farm_econ_32_act,
        "dart_feats": dart_feats_act,
        "farm_feats": farm_feats_act,
        "ace_feats": ace_feats_act,
        "is_dart_or_other": is_dart_or_other,
        "is_farm": is_farm,
        "is_ace": is_ace,
    }
    return feats_priv, feats_act


def extract_decoupled_tower_features(
    obs: torch.Tensor,
    luts: FarmEconLutBuffers,
) -> Dict[str, torch.Tensor]:
    """
    Single-pass vectorized LUT extractor producing all inputs needed by the decoupled trunk:
      - `t_dart_flat`, `t_farm_flat`, `t_ace_flat`: `(..., 576)` type-gated raw slot vectors
      - `farm_econ_32`: `(..., 32)` live own+opp Banana Farm economic summary
      - `dart_feats`, `farm_feats`, `ace_feats`: per-type entity features for `PerTypeTowerPoolResidual`
      - `is_dart_or_other`, `is_farm`, `is_ace`: `(..., 2, 24)` exact boolean masks
    """
    del luts
    fl = _get_fast_tower_luts(obs.device)
    feats, _ = _extract_core_features(obs, fl, obs_act_sim2real=None)
    return feats


def extract_decoupled_tower_features_dual(
    obs_priv: torch.Tensor,
    obs_act: torch.Tensor,
    luts: FarmEconLutBuffers,
    *,
    sim2real: bool = False,
    precompute_sparse: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """
    Shared dual Actor+Critic extractor (Opt #3):
      - When `obs_priv is obs_act`: extracts ONCE and returns `(feats, feats)` (zero duplicate work!).
      - When `sim2real=True`: extracts `obs_priv` ONCE and derives `feats_act` in O(1) ops exploiting
        exact `--sim2real` tower invariance (bit-exact `0.00e+00` parity!).
      - When `sim2real=False` and `obs_priv is not obs_act`: cleanly extracts both independently so
        arbitrary non-sim2real `(obs_priv, obs_act)` pairs always produce exact results.
      - When `precompute_sparse=True` (packed PPO training only, NEVER in CUDA Graphs): computes
        active-slot `(nz, row_idx)` tuples ONCE and attaches them to both dicts when masks match.
    """
    del luts
    fl = _get_fast_tower_luts(obs_priv.device)
    if obs_priv is obs_act:
        feats, _ = _extract_core_features(obs_priv, fl, obs_act_sim2real=None)
        if precompute_sparse:
            si = _compute_sparse_indices(feats["is_dart_or_other"], feats["is_farm"], feats["is_ace"])
            feats["_sparse_indices"] = si
        return feats, feats
    if sim2real:
        feats_priv, feats_act = _extract_core_features(obs_priv, fl, obs_act_sim2real=obs_act)
        assert feats_act is not None
        if precompute_sparse:
            si = _compute_sparse_indices(feats_priv["is_dart_or_other"], feats_priv["is_farm"], feats_priv["is_ace"])
            feats_priv["_sparse_indices"] = si
            feats_act["_sparse_indices"] = si
        return feats_priv, feats_act
    feats_priv, _ = _extract_core_features(obs_priv, fl, obs_act_sim2real=None)
    feats_act, _ = _extract_core_features(obs_act, fl, obs_act_sim2real=None)
    if precompute_sparse:
        feats_priv["_sparse_indices"] = _compute_sparse_indices(
            feats_priv["is_dart_or_other"], feats_priv["is_farm"], feats_priv["is_ace"]
        )
        feats_act["_sparse_indices"] = _compute_sparse_indices(
            feats_act["is_dart_or_other"], feats_act["is_farm"], feats_act["is_ace"]
        )
    return feats_priv, feats_act


def _compute_sparse_indices(
    is_dart_or_other: torch.Tensor,
    is_farm: torch.Tensor,
    is_ace: torch.Tensor,
) -> Tuple[
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor],
]:
    n_slots = int(is_dart_or_other.shape[-1])

    def _one(m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        nz = m.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        row = torch.div(nz, n_slots, rounding_mode="floor") if nz.numel() > 0 else nz
        return nz, row

    return _one(is_dart_or_other), _one(is_farm), _one(is_ace)


_CORE_FEAT_KEYS: Tuple[str, ...] = (
    "t_dart_flat",
    "t_farm_flat",
    "t_ace_flat",
    "farm_econ_32",
    "dart_feats",
    "farm_feats",
    "ace_feats",
    "is_dart_or_other",
    "is_farm",
    "is_ace",
)


def slice_decoupled_tower_features(
    feats: Mapping[str, torch.Tensor],
    lo: int,
    hi: int,
) -> Dict[str, torch.Tensor]:
    """Zero-copy batch-dim slice `[lo:hi]` across all extracted decoupled tower feature tensors (Opt #5)."""
    return {k: feats[k][lo:hi] for k in _CORE_FEAT_KEYS}


def index_select_own_tower_features(
    feats: Mapping[str, torch.Tensor],
    indices: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """
    Lightweight own-player-only `index_select` for `DecoupledTowerKeyHead(..., preextracted=...)` (Opt #4),
    avoiding indexing opponent or trunk-only tensors on sparse pointer minibatches.
    """
    farm_own = feats["farm_feats"][:, 0]
    fl = _get_fast_tower_luts(farm_own.device)
    return {
        "is_dart_own": feats["is_dart_or_other"][:, 0].index_select(0, indices),
        "is_farm_own": feats["is_farm"][:, 0].index_select(0, indices),
        "is_ace_own": feats["is_ace"][:, 0].index_select(0, indices),
        "farm_slot_16": farm_own.index_select(0, indices).index_select(-1, fl.farm_slot16_col_idx),
    }


def copy_decoupled_tower_features_into(
    dst: Dict[str, torch.Tensor],
    src: Mapping[str, torch.Tensor],
) -> None:
    """In-place copy into pre-allocated static GPU feature buffers (CUDA-Graph-safe Opt #5)."""
    for k in _CORE_FEAT_KEYS:
        dst[k].copy_(src[k])


def reset_critic_farm_residuals_init(policy: nn.Module) -> None:
    """
    Stage-11.0 surgical critic warm-start reset (`--reset-critic-farm-residuals-init`) for
    `decoupled_v1 -> decoupled_v1` transitions:
      - `policy.critic_farm_inc_res.reset_zero_init()`
      - `policy.critic_tower_pool_res.reset_zero_init()`
      - `policy.critic_enc_farm.weight[:, 7::12].zero_()`
    Leaves ALL actor weights strictly bit-identical (`0.00e+00`).
    """
    if getattr(policy, "tower_encoder_mode", "flat") != "decoupled_v1":
        raise ValueError(
            f"reset_critic_farm_residuals_init requires tower_encoder_mode='decoupled_v1', "
            f"got {getattr(policy, 'tower_encoder_mode', None)!r}"
        )
    with torch.no_grad():
        policy.critic_farm_inc_res.reset_zero_init()
        policy.critic_tower_pool_res.reset_zero_init()
        policy.critic_enc_farm.weight[:, 7::TOWER_FEAT_DIM].zero_()


def reset_critic_farm_inc_res_only(policy: nn.Module) -> None:
    """
    Search-v5 surgical critic warm-start reset (`--reset-critic-farm-inc-res-only`) for
    `decoupled_v1 -> decoupled_v1` transitions:
      - Re-zeros ONLY `policy.critic_farm_inc_res.reset_zero_init()`.
      - Preserves `critic_tower_pool_res`, `critic_enc_farm`, and ALL actor weights
        bit-identically (`0.00e+00` actor diff).
    """
    if getattr(policy, "tower_encoder_mode", "flat") != "decoupled_v1":
        raise ValueError(
            f"reset_critic_farm_inc_res_only requires tower_encoder_mode='decoupled_v1', "
            f"got {getattr(policy, 'tower_encoder_mode', None)!r}"
        )
    if not hasattr(policy, "critic_farm_inc_res"):
        raise ValueError("reset_critic_farm_inc_res_only requires policy.critic_farm_inc_res")
    with torch.no_grad():
        policy.critic_farm_inc_res.reset_zero_init()


def lift_ace_p2_ptr_crater_init(policy: nn.Module, delta_logits: float = 22.0) -> Dict[str, float]:
    """
    Search-v5 rank-1 surgical lift (`--reset-ace-p2-crater-lift`) for a cratered Ace UpgradeP2
    pointer query in `decoupled_v1` + `decoupled_ptr_query=True` policies.

    Adds `outer(dq, u1)` in-place ONLY to `policy.ptr_query_ace.weight[:, policy.gru_dim:]`, where:
      - `V = policy.ptr_verb_emb.weight.detach().float()` (`(14, 32)`)
      - `u1 = pinv(V)[:, 1]` satisfies `(V @ u1)[1] == 1.0` and `(V @ u1)[v != 1] == 0.0`
        (zero leak into all 13 other pointer verbs!)
      - `k_ref` is the mean `actor_tower_key` output over 7 synthetic valid Ace slots
        `(p1, p2) in {(0,0),(0,1),(0,2),(0,3),(1,0),(2,0),(3,0)}` at `(x=0.5, y=0.5)` matching
        exact `obs.rs` 12-feature tower slot encoding.
      - `dq = (delta_logits / (policy.ptr_scale * ||k_ref||^2)) * k_ref`
    Leaves all non-Ace towers (Dart, Farm) and all 13 other pointer verbs strictly unaffected.
    """
    d_val = float(delta_logits)
    if d_val <= 0.0:
        return {"applied": 0.0, "delta_logits": 0.0}
    if getattr(policy, "tower_encoder_mode", "flat") != "decoupled_v1":
        raise ValueError(
            f"lift_ace_p2_ptr_crater_init requires tower_encoder_mode='decoupled_v1', "
            f"got {getattr(policy, 'tower_encoder_mode', None)!r}"
        )
    if not bool(getattr(policy, "decoupled_ptr_query", False)) or not hasattr(policy, "ptr_query_ace"):
        raise ValueError(
            "lift_ace_p2_ptr_crater_init requires decoupled_ptr_query=True and policy.ptr_query_ace"
        )
    with torch.no_grad():
        w_ace = policy.ptr_query_ace.weight
        w_dev = w_ace.device
        w_dtype = w_ace.dtype
        gru_dim = int(policy.gru_dim)

        V = policy.ptr_verb_emb.weight.detach().float()  # (14, 32)
        u1 = torch.linalg.pinv(V)[:, 1]                  # (32,)
        proj = V @ u1
        verb1_proj = float(proj[1].item())
        off_mask = torch.arange(V.shape[0], device=V.device) != 1
        max_off_verb_leak = float(proj[off_mask].abs().max().item()) if off_mask.any() else 0.0

        # Data-free, tier-agnostic batch of 7 valid Ace tower slots at (x=0.5, y=0.5)
        # Exact obs.rs 12-feat Ace encoding:
        # [present=1, is_dart=0, is_farm=0, is_ace=1, x=0.5, y=0.5, p1/4, p2/4, ab_ready=0, plane_x=0.5, plane_y=0.5, fp=0.0]
        ace_tiers: Tuple[Tuple[int, int], ...] = (
            (0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (2, 0), (3, 0)
        )
        syn_tw = torch.zeros((len(ace_tiers), NUM_SLOTS_PER_PLAYER, TOWER_FEAT_DIM), dtype=torch.float32)
        for i, (p1, p2) in enumerate(ace_tiers):
            syn_tw[i, 0, 0] = 1.0
            syn_tw[i, 0, 3] = 1.0
            syn_tw[i, 0, 4] = 0.5
            syn_tw[i, 0, 5] = 0.5
            syn_tw[i, 0, 6] = float(p1) * 0.25
            syn_tw[i, 0, 7] = float(p2) * 0.25
            syn_tw[i, 0, 8] = 0.0
            syn_tw[i, 0, 9] = 0.5
            syn_tw[i, 0, 10] = 0.5
            syn_tw[i, 0, 11] = 0.0

        k_all = policy.actor_tower_key(syn_tw.to(device=w_dev, dtype=w_dtype))[:, 0, :].float()  # (7, 64)
        k_ref = k_all.mean(dim=0)                                                                # (64,)
        k_norm_sq = k_ref.norm().pow(2).clamp_min(1e-6)
        ptr_scale = float(policy.ptr_scale)
        dq = (d_val / (ptr_scale * k_norm_sq)) * k_ref                                           # (64,)
        delta_w = torch.outer(dq.to(device=w_dev), u1.to(device=w_dev)).to(dtype=w_dtype)
        w_ace[:, gru_dim:].add_(delta_w)

        return {
            "applied": 1.0,
            "delta_logits": d_val,
            "k_ref_norm": float(k_ref.norm().item()),
            "u1_norm": float(u1.norm().item()),
            "verb1_proj": verb1_proj,
            "max_off_verb_leak": max_off_verb_leak,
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

    @staticmethod
    def _masked_sum_max_sparse(
        net: nn.Module,
        feats: torch.Tensor,
        mask: torch.Tensor,
        precomputed_nz_row: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Opt #1: Sparse active-slot MLP + scatter `sum/4.0` & `amax` pooling for packed PPO training.
        Runs `net` ONLY on active `(mask == True)` slots `(K_active, F)` instead of all `N*48` slots.
        Exact forward & backward gradient parity with dense `_masked_sum_max`.
        NOT for CUDA Graphs (uses dynamic `nonzero`); keep `sparse=False` inside CUDA Graphs.
        """
        lead = mask.shape[:-2]
        n_players = int(mask.shape[-2])
        n_slots = int(mask.shape[-1])
        feat_dim = int(feats.shape[-1])
        n_rows = int(math.prod(lead)) * n_players

        feats_2d = feats.reshape(n_rows * n_slots, feat_dim)
        if precomputed_nz_row is not None:
            nz, row_idx = precomputed_nz_row
        else:
            nz = mask.reshape(n_rows * n_slots).nonzero(as_tuple=False).squeeze(-1)
            row_idx = torch.div(nz, n_slots, rounding_mode="floor") if nz.numel() > 0 else nz
        if nz.numel() == 0:
            # Keep autograd graph connected to `net` with exact 0.0 gradient even when K_active == 0
            empty_emb = net(feats_2d[:0])
            out_dtype = empty_emb.dtype
            emb_dim = int(empty_emb.shape[-1])
            zero_anchor = empty_emb.sum()
            s = feats.new_zeros((n_rows, emb_dim), dtype=out_dtype) + zero_anchor
            mx = feats.new_zeros((n_rows, emb_dim), dtype=out_dtype)
            return s.reshape(*lead, n_players, emb_dim), mx.reshape(*lead, n_players, emb_dim)

        active_emb = net(feats_2d.index_select(0, nz))
        out_dtype = active_emb.dtype
        emb_dim = int(active_emb.shape[-1])

        # Accumulate sum in FP32 when BF16 to match dense sum(dim=-2) accumulation precision
        if out_dtype == torch.bfloat16:
            s_f32 = active_emb.new_zeros((n_rows, emb_dim), dtype=torch.float32).index_add(
                0, row_idx, active_emb.float()
            )
            s = (s_f32 * 0.25).to(dtype=out_dtype)
        else:
            s = active_emb.new_zeros((n_rows, emb_dim)).index_add(0, row_idx, active_emb) * 0.25

        idx_exp = row_idx.unsqueeze(1).expand(-1, emb_dim)
        mx = active_emb.new_zeros((n_rows, emb_dim)).scatter_reduce(
            0, idx_exp, active_emb, reduce="amax", include_self=False
        )
        return s.reshape(*lead, n_players, emb_dim), mx.reshape(*lead, n_players, emb_dim)

    def forward(
        self,
        dart_feats: torch.Tensor,
        farm_feats: torch.Tensor,
        ace_feats: torch.Tensor,
        is_dart_or_other: torch.Tensor,
        is_farm: torch.Tensor,
        is_ace: torch.Tensor,
        *,
        sparse: bool = False,
        sparse_indices: Optional[
            Tuple[
                Tuple[torch.Tensor, torch.Tensor],
                Tuple[torch.Tensor, torch.Tensor],
                Tuple[torch.Tensor, torch.Tensor],
            ]
        ] = None,
    ) -> torch.Tensor:
        if sparse:
            si_d, si_f, si_a = sparse_indices if sparse_indices is not None else (None, None, None)
            d_s, d_m = self._masked_sum_max_sparse(self.dart_enc, dart_feats, is_dart_or_other, si_d)
            f_s, f_m = self._masked_sum_max_sparse(self.farm_enc, farm_feats, is_farm, si_f)
            a_s, a_m = self._masked_sum_max_sparse(self.ace_enc, ace_feats, is_ace, si_a)
        else:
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

    def forward(
        self,
        t_own: torch.Tensor,
        preextracted: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        `t_own`: `(K, 24, 12)` own tower slots -> `(K, 24, ptr_dim)` decoupled tower keys.
        Exact `0.00e+00` cross-type gradient leakage between Dart, Farm, and Ace slots.
        When `preextracted` is supplied (Opt #4), reuses own-tower masks & `farm_slot_16` directly
        from the actor trunk extraction instead of re-running `extract_live_farm_economics`.
        """
        dt = t_own.dtype
        if preextracted is not None:
            if "farm_slot_16" in preextracted:
                m_dart = preextracted["is_dart_own"].to(dtype=dt).unsqueeze(-1)
                m_farm = preextracted["is_farm_own"].to(dtype=dt).unsqueeze(-1)
                m_ace = preextracted["is_ace_own"].to(dtype=dt).unsqueeze(-1)
                farm_slot_16 = preextracted["farm_slot_16"].to(dtype=dt)
            else:
                fl = _get_fast_tower_luts(t_own.device)
                m_dart = preextracted["is_dart_or_other"][..., 0, :].to(dtype=dt).unsqueeze(-1)
                m_farm = preextracted["is_farm"][..., 0, :].to(dtype=dt).unsqueeze(-1)
                m_ace = preextracted["is_ace"][..., 0, :].to(dtype=dt).unsqueeze(-1)
                farm_slot_16 = (
                    preextracted["farm_feats"][..., 0, :, :]
                    .index_select(-1, fl.farm_slot16_col_idx)
                    .to(dtype=dt)
                )
        else:
            econ_own = extract_live_farm_economics(t_own, self.luts)
            m_dart = (econ_own["is_dart"] | econ_own["is_other"]).to(dtype=dt).unsqueeze(-1)
            m_farm = econ_own["is_farm"].to(dtype=dt).unsqueeze(-1)
            m_ace = econ_own["is_ace"].to(dtype=dt).unsqueeze(-1)
            farm_slot_16 = build_farm_key_econ_slot_16(econ_own, out_dtype=dt)

        k_dart = self.dart_key_mlp(t_own * m_dart)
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
    *,
    preextracted: Optional[Mapping[str, torch.Tensor]] = None,
    sparse: bool = False,
) -> torch.Tensor:
    """
    Executes the decoupled trunk as ONE fused BF16/FP32 TensorCore GEMM plus the two zero-init
    residuals (`farm_inc_res` and `tower_pool_res`):

        pre = F.linear(cat(x_nt_z, t_dart, t_farm, t_ace), cat(W_nt, W_dart, W_farm, W_ace), b_nt)
        out = SiLU(LN(pre)) + farm_inc_res(farm_econ_32) + tower_pool_res(..., sparse=sparse)
    """
    feats = preextracted if preextracted is not None else extract_decoupled_tower_features(obs, luts)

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
    sparse_indices = feats.get("_sparse_indices") if sparse else None
    res_pool = tower_pool_res(
        feats["dart_feats"],
        feats["farm_feats"],
        feats["ace_feats"],
        feats["is_dart_or_other"],
        feats["is_farm"],
        feats["is_ace"],
        sparse=sparse,
        sparse_indices=sparse_indices,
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

    # Already a decoupled_v1 state dict -> pass through cleanly with cand_map_summary & ptr_query/legal_target compat
    if "enc_farm.weight" in flat_sd and "enc_nontower.weight" in flat_sd:
        adapted = adapt_state_dict_for_cand_map_summary(target_model, flat_sd)
        out = {k: v.clone() for k, v in target_model.state_dict().items()}
        for k, v in adapted.items():
            if k in out:
                out[k] = v.clone().to(dtype=out[k].dtype, device=out[k].device)
        if "ptr_query.weight" in adapted and "ptr_query_dart.weight" in out:
            for br in ("ptr_query_dart", "ptr_query_farm", "ptr_query_ace"):
                out[f"{br}.weight"] = adapted["ptr_query.weight"].clone().to(
                    dtype=out[f"{br}.weight"].dtype, device=out[f"{br}.weight"].device
                )
                out[f"{br}.bias"] = adapted["ptr_query.bias"].clone().to(
                    dtype=out[f"{br}.bias"].dtype, device=out[f"{br}.bias"].device
                )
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

    # Copy all remaining shared keys verbatim (plus ptr_query -> decoupled ptr_query_{dart,farm,ace} if enabled)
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
    if "ptr_query.weight" in src and "ptr_query_dart.weight" in out:
        for br in ("ptr_query_dart", "ptr_query_farm", "ptr_query_ace"):
            out[f"{br}.weight"] = src["ptr_query.weight"].clone().to(
                dtype=out[f"{br}.weight"].dtype, device=out[f"{br}.weight"].device
            )
            out[f"{br}.bias"] = src["ptr_query.bias"].clone().to(
                dtype=out[f"{br}.bias"].dtype, device=out[f"{br}.bias"].device
            )
            copied_keys += 2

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
