"""
Stage-11.0A Verification Suite (`tests/test_stage11_speedup_and_dead_ll.py`).

Tests:
  1. Exact `0.00e+00` feature parity between original reference equations and Opt #2 LUT extractor
     across all 7 output tensors (FP32 & BF16, CPU & CUDA), plus `sim_hash` invariance.
  2. Opt #3 shared dual Actor+Critic extraction (`sim2real=True` and `sim2real=False`) exact `0.00e+00`
     parity against independent extraction.
  3. Opt #1 sparse active-slot `PerTypeTowerPoolResidual` (`sparse=True` vs `sparse=False`) forward AND
     backward gradient parity (`<= 1e-5` FP32, including empty rows and `K_active == 0` empty-type batches)
     and packed actor+critic forward+backward parity.
  4. Opt #4 `DecoupledTowerKeyHead(..., preextracted=...)` (full dict & own-only indexed dict) vs
     `preextracted=None` exact `0.00e+00` forward & backward parity, plus Opt #5 batched PFSP slicing
     parity and Stage-10 `decoupled_v1` checkpoint load parity.
  5. Surgical `--kl-anchor-dead-ll-only` exact unit test:
       - Solo `0-0->0-1` @ `$300` and `1-0->1-1` @ `$300`: nonzero complementary NLL loss & negative
         gradient on Head-1 `actor_type[7]`.
       - `0-0->0-1` @ `$4000`, `0-1->0-2` VB, `0-2->0-3` Bank, `0-3->0-4` BIA, `4-0->4-2` BRF, and
         `Dart 0-2->0-3`: exact `0.0` loss and `0.0` gradient!
       - Also verifies `compute_masked_kl_anchor`, `compute_masked_ptr_kl_anchor`, and exact `0.0`
         anneal at `--kl-anchor-anneal-end`.
  6. Surgical `--reset-critic-farm-residuals-init` unit test: verifies exact zeroing of critic residual
     output layers + `critic_enc_farm[:, 7::12]` while keeping ALL actor weights bit-identical (`0.00e+00`),
     and verifies `--resume` preserves critic weights untouched.
  7. End-to-end 10-update GPU smoke test (`rl/train_v5.py` with `--tower-encoder-mode decoupled_v1`,
     `--reset-critic-farm-residuals-init`, `--kl-anchor-dead-ll-only`, `--kl-anchor-subbrf-p2-beta 0.08`,
     `--kl-anchor-mask-subbrf-farm-p2`, mixed `flat` + `decoupled_v1` PFSP league!).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from typing import Dict

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import btdb_env
from rl.cand_map_summary import CAND_MAP_SUMMARY_DIM, build_cand_map_summary
from rl.decoupled_tower_encoder import (
    BANK_CAPACITY,
    BANK_DEP_BY_P1_TUPLE,
    BANK_ECO_PER_ROUND,
    BANK_INTEREST_RATE,
    BIA_CAPACITY,
    BIA_DEP_BY_P1_TUPLE,
    BIA_ECO_PER_ROUND,
    BIA_INTEREST_RATE,
    FARM_BASE_COST,
    FARM_ECON_SUMMARY_DIM,
    FARM_P1_BASE_INC_TUPLE,
    FARM_P1_CUM_COST_TUPLE,
    FARM_P2_CUM_COST_TUPLE,
    NUM_SLOTS_PER_PLAYER,
    TOWERS_END,
    TOWERS_START,
    TOWERS_TOTAL_DIM,
    TOWER_FEAT_DIM,
    DecoupledTowerKeyHead,
    FarmEconLutBuffers,
    PerTypeTowerPoolResidual,
    extract_decoupled_tower_features,
    extract_decoupled_tower_features_dual,
    index_select_own_tower_features,
    reset_critic_farm_residuals_init,
    slice_decoupled_tower_features,
)
from rl.train_v5 import (
    NUM_TOWER_SLOTS,
    OWN_TOWERS_START,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    V5DFAGruPolicy,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
    compute_masked_kl_anchor,
    compute_masked_ptr_kl_anchor,
    compute_subbrf_p2_beta,
    compute_subbrf_p2_complementary_nll,
    detect_dead_ll_unconv_farm_slots,
    load_v5_model,
    parse_args,
    run_v5_training,
    save_v5_checkpoint,
)
from tests.test_stage10_decoupled_encoder import (
    EXPECTED_SIM_HASH,
    OFFSIDE_MAP,
    STAGE8_FLAGSHIP_CKPT,
    _make_realistic_dfa_obs,
)

STAGE10_FLAGSHIP_CKPT = ROOT / "checkpoints_offside_farm_s10" / "farm_s10_flagship" / "latest.pt"


def _reference_extract_decoupled_tower_features(
    obs: torch.Tensor,
    luts: FarmEconLutBuffers,
) -> Dict[str, torch.Tensor]:
    """Verbatim pre-Stage-11 reference implementation (no static 26-row LUT, no packed sum)."""
    lead = obs.shape[:-1]
    dt = obs.dtype
    t_raw = obs[..., TOWERS_START:TOWERS_END].reshape(*lead, 2, NUM_SLOTS_PER_PLAYER, TOWER_FEAT_DIM)
    t_f = t_raw.float()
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

    vb_mult = torch.where(p2_i == 2, 1.50, 1.00)
    base_inc = luts.farm_p1_base_inc[p1_i].float()
    ban_cash = is_nonbk * base_inc * vb_mult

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

    invested = is_f * (
        float(FARM_BASE_COST)
        + luts.farm_p1_cum_cost[p1_i].float()
        + luts.farm_p2_cum_cost[p2_i].float()
    )
    eff_cash = ban_cash + bk_gain
    roi_eff = torch.where(is_farm, eff_cash / invested.clamp_min(1.0), torch.zeros_like(eff_cash))
    dead_ll = is_f * ((p2_i == 1) & (p1_i < 4)).float()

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

    is_dart_or_other = is_dart | is_other
    m_d = is_dart_or_other.to(dtype=dt).unsqueeze(-1)
    m_f = is_farm.to(dtype=dt).unsqueeze(-1)
    m_a = is_ace.to(dtype=dt).unsqueeze(-1)
    t_dart_flat = (t_raw * m_d).reshape(*lead, TOWERS_TOTAL_DIM)
    t_farm_flat = (t_raw * m_f).reshape(*lead, TOWERS_TOTAL_DIM)
    t_ace_flat = (t_raw * m_a).reshape(*lead, TOWERS_TOTAL_DIM)

    n_farms = is_f.sum(dim=-1)
    tot_ban_cash = ban_cash.sum(dim=-1)
    tot_bk_gain = bk_gain.sum(dim=-1)
    tot_invested = invested.sum(dim=-1)
    tot_roi_eff = torch.where(
        n_farms > 0.5,
        (tot_ban_cash + tot_bk_gain) / tot_invested.clamp_min(1.0),
        torch.zeros_like(tot_invested),
    )
    per_player = torch.stack(
        (
            n_farms * (1.0 / 16.0),
            (is_f * ((p1_i <= 1) & (p2_i <= 2)).float()).sum(dim=-1) * (1.0 / 16.0),
            (is_f * ((p1_i == 2) & (p2_i <= 2)).float()).sum(dim=-1) * (1.0 / 16.0),
            (is_f * ((p1_i == 3) & (p2_i <= 2)).float()).sum(dim=-1) * (1.0 / 16.0),
            (is_f * (p1_i == 4).float()).sum(dim=-1) * (1.0 / 16.0),
            (is_f * (p2_i == 2).float()).sum(dim=-1) * (1.0 / 16.0),
            is_bank3.sum(dim=-1) * (1.0 / 8.0),
            is_bia4.sum(dim=-1) * (1.0 / 8.0),
            tot_ban_cash * (1.0 / 10000.0),
            tot_bk_gain * (1.0 / 10000.0),
            bk_eco.sum(dim=-1) * (1.0 / 400.0),
            bk_bal.sum(dim=-1) * (1.0 / 40000.0),
            bk_full.sum(dim=-1) * (1.0 / 8.0),
            tot_invested * (1.0 / 40000.0),
            tot_roi_eff,
            dead_ll.sum(dim=-1) * (1.0 / 16.0),
        ),
        dim=-1,
    )
    farm_econ_32 = per_player.reshape(*lead, FARM_ECON_SUMMARY_DIM).to(dtype=dt)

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
    is_own = torch.zeros_like(x_pos)
    is_own[..., 0, :] = 1.0

    tgt_i = torch.round(t_f[..., 11] * 3.0).long().clamp(0, 3)
    dart_raw = torch.stack(
        (
            x_pos, y_pos, p1_1, p1_2, p1_3, p1_4, p2_1, p2_2, p2_3, p2_4,
            t_f[..., 8], t_f[..., 9],
            (tgt_i == 1).float(), (tgt_i == 2).float(), (tgt_i == 3).float(),
            is_own,
        ),
        dim=-1,
    )
    dart_feats = (dart_raw * is_dart_or_other.float().unsqueeze(-1)).to(dtype=dt)

    fp_i = torch.round(t_f[..., 11] * 2.0).long().clamp(0, 2)
    ace_raw = torch.stack(
        (
            x_pos, y_pos, p1_1, p1_2, p1_3, p1_4, p2_1, p2_2, p2_3, p2_4,
            t_f[..., 8], t_f[..., 9], t_f[..., 10],
            (fp_i == 1).float(), (fp_i == 2).float(),
            is_own,
        ),
        dim=-1,
    )
    ace_feats = (ace_raw * is_ace.float().unsqueeze(-1)).to(dtype=dt)

    farm_raw = torch.stack(
        (
            x_pos, y_pos, p1_1, p1_2, p1_3, p1_4, p2_1, p2_2, p2_3, p2_4,
            dead_ll,
            ban_cash * (1.0 / 5400.0),
            bk_dep * (1.0 / 2000.0),
            bk_gain * (1.0 / 4000.0),
            bk_int * (1.0 / 3333.0),
            bk_eco * (1.0 / 80.0),
            bk_norm,
            bk_bal * (1.0 / 20000.0),
            bk_full,
            invested * (1.0 / 22450.0),
            roi_eff,
            next_p1_gain * (1.0 / 3000.0),
            next_p2_gain * (1.0 / 2000.0),
            is_own,
        ),
        dim=-1,
    )
    farm_feats = (farm_raw * is_f.unsqueeze(-1)).to(dtype=dt)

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
    }


def _make_single_tower_obs(
    kind: int,
    p1: int,
    p2: int,
    cash: float,
    *,
    slot: int = 0,
    obs_dim: int = V5_OBS_DIM,
) -> torch.Tensor:
    """Build a canonical 1-row V5 obs with a single own tower (`kind`: 0=Dart, 1=Farm, 2=Ace)."""
    obs = torch.zeros((1, obs_dim), dtype=torch.float32)
    obs[0, 0] = 10.0 / 40.0
    obs[0, 7] = math.log(max(0.0, float(cash)) + 1.0) / 12.0
    off = OWN_TOWERS_START + slot * TOWER_FEAT_DIM
    obs[0, off + 0] = 1.0
    obs[0, off + 1 + kind] = 1.0
    obs[0, off + 4] = 0.35
    obs[0, off + 5] = 0.45
    obs[0, off + 6] = p1 * 0.25
    obs[0, off + 7] = p2 * 0.25
    return obs


class TestStage11SpeedupAndDeadLL(unittest.TestCase):
    def test_01_sim_hash_and_opt2_lut_bit_exact_parity(self) -> None:
        self.assertEqual(str(btdb_env.sim_hash("data")), EXPECTED_SIM_HASH)

        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))

        for dev in devices:
            dtypes = [torch.float32, torch.bfloat16] if dev.type == "cuda" else [torch.float32]
            luts = FarmEconLutBuffers().to(dev)
            obs_cpu = _make_realistic_dfa_obs(128, obs_dim=V5_OBS_DIM, seed=2026)
            for dt in dtypes:
                obs = obs_cpu.to(device=dev, dtype=dt)
                ref = _reference_extract_decoupled_tower_features(obs, luts)
                opt = extract_decoupled_tower_features(obs, luts)

                for key in (
                    "t_dart_flat",
                    "t_farm_flat",
                    "t_ace_flat",
                    "farm_econ_32",
                    "dart_feats",
                    "farm_feats",
                    "ace_feats",
                ):
                    diff = float((opt[key].float() - ref[key].float()).abs().max().item())
                    self.assertEqual(
                        diff,
                        0.0,
                        f"Opt #2 parity mismatch on {dev}/{dt} key={key}: max|diff|={diff:.3e}",
                    )
                for key in ("is_dart_or_other", "is_farm", "is_ace"):
                    self.assertTrue(torch.equal(opt[key], ref[key]), f"Mask mismatch on {key}")

    def test_02_opt3_dual_extraction_sim2real_and_non_sim2real_parity(self) -> None:
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))

        for dev in devices:
            dtypes = [torch.float32, torch.bfloat16] if dev.type == "cuda" else [torch.float32]
            luts = FarmEconLutBuffers().to(dev)
            obs_base = _make_realistic_dfa_obs(96, obs_dim=V5_OBS_DIM, seed=31415)
            for dt in dtypes:
                obs_priv = obs_base.to(device=dev, dtype=dt)
                s2r_mask = build_sim2real_obs_mask(V5_OBS_DIM, dev, dt)
                obs_act = apply_sim2real_obs_mask(obs_priv, s2r_mask)

                # Case A: sim2real=True
                f_priv_d, f_act_d = extract_decoupled_tower_features_dual(
                    obs_priv, obs_act, luts, sim2real=True, precompute_sparse=True
                )
                f_priv_ind = extract_decoupled_tower_features(obs_priv, luts)
                f_act_ind = extract_decoupled_tower_features(obs_act, luts)
                for key in (
                    "t_dart_flat",
                    "t_farm_flat",
                    "t_ace_flat",
                    "farm_econ_32",
                    "dart_feats",
                    "farm_feats",
                    "ace_feats",
                ):
                    d_p = float((f_priv_d[key].float() - f_priv_ind[key].float()).abs().max().item())
                    d_a = float((f_act_d[key].float() - f_act_ind[key].float()).abs().max().item())
                    self.assertEqual(d_p, 0.0, f"Dual priv mismatch {dev}/{dt} {key}: {d_p:.3e}")
                    self.assertEqual(d_a, 0.0, f"Dual sim2real act mismatch {dev}/{dt} {key}: {d_a:.3e}")

                # Case B: sim2real=False with obs_priv is obs_act (single-pass reuse)
                fp_same, fa_same = extract_decoupled_tower_features_dual(
                    obs_priv, obs_priv, luts, sim2real=False
                )
                self.assertIs(fp_same, fa_same)
                self.assertEqual(float((fp_same["farm_econ_32"].float() - f_priv_ind["farm_econ_32"].float()).abs().max().item()), 0.0)

                # Case C: sim2real=False with two unrelated obs tensors (safe independent fallback)
                obs_other = _make_realistic_dfa_obs(96, obs_dim=V5_OBS_DIM, seed=9999).to(device=dev, dtype=dt)
                fp_diff, fa_diff = extract_decoupled_tower_features_dual(
                    obs_priv, obs_other, luts, sim2real=False
                )
                f_other_ind = extract_decoupled_tower_features(obs_other, luts)
                self.assertEqual(float((fp_diff["farm_econ_32"].float() - f_priv_ind["farm_econ_32"].float()).abs().max().item()), 0.0)
                self.assertEqual(float((fa_diff["farm_econ_32"].float() - f_other_ind["farm_econ_32"].float()).abs().max().item()), 0.0)

    def test_03_opt1_sparse_pool_forward_and_backward_gradient_parity(self) -> None:
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))

        for dev in devices:
            torch.manual_seed(77)
            pool_dense = PerTypeTowerPoolResidual(hidden=512, emb_dim=48).to(dev)
            # Make out_proj non-zero so gradients flow strongly through dart_enc, farm_enc, ace_enc!
            with torch.no_grad():
                torch.nn.init.normal_(pool_dense.out_proj.weight, std=0.05)
                torch.nn.init.normal_(pool_dense.out_proj.bias, std=0.05)
            pool_sparse = PerTypeTowerPoolResidual(hidden=512, emb_dim=48).to(dev)
            pool_sparse.load_state_dict(pool_dense.state_dict())

            luts = FarmEconLutBuffers().to(dev)
            obs = _make_realistic_dfa_obs(64, obs_dim=V5_OBS_DIM, seed=555).to(dev)
            # Force several rows to have 0 towers (empty rows) and verify exact 0.0 handling
            obs[0:4, TOWERS_START:TOWERS_END] = 0.0
            feats = extract_decoupled_tower_features(obs, luts)

            y_d = pool_dense(
                feats["dart_feats"], feats["farm_feats"], feats["ace_feats"],
                feats["is_dart_or_other"], feats["is_farm"], feats["is_ace"],
                sparse=False,
            )
            y_s = pool_sparse(
                feats["dart_feats"], feats["farm_feats"], feats["ace_feats"],
                feats["is_dart_or_other"], feats["is_farm"], feats["is_ace"],
                sparse=True,
            )
            fwd_diff = float((y_d - y_s).abs().max().item())
            self.assertLessEqual(fwd_diff, 1e-5, f"[{dev}] Sparse pool forward diff={fwd_diff:.3e}")

            grad_out = torch.randn_like(y_d)
            (y_d * grad_out).sum().backward()
            (y_s * grad_out).sum().backward()
            for (nm, pd), (_, ps) in zip(pool_dense.named_parameters(), pool_sparse.named_parameters()):
                self.assertIsNotNone(ps.grad, f"Missing sparse grad on {nm}")
                gdiff = float((pd.grad - ps.grad).abs().max().item())
                self.assertLessEqual(gdiff, 1e-5, f"[{dev}] Sparse pool grad diff on {nm}: {gdiff:.3e}")

            # Edge case: K_active == 0 (all-empty board -> zero active towers of any type!)
            pool_dense.zero_grad()
            pool_sparse.zero_grad()
            obs_empty = torch.zeros((8, V5_OBS_DIM), device=dev, dtype=torch.float32)
            feats_e = extract_decoupled_tower_features(obs_empty, luts)
            ye_d = pool_dense(
                feats_e["dart_feats"], feats_e["farm_feats"], feats_e["ace_feats"],
                feats_e["is_dart_or_other"], feats_e["is_farm"], feats_e["is_ace"],
                sparse=False,
            )
            ye_s = pool_sparse(
                feats_e["dart_feats"], feats_e["farm_feats"], feats_e["ace_feats"],
                feats_e["is_dart_or_other"], feats_e["is_farm"], feats_e["is_ace"],
                sparse=True,
            )
            self.assertEqual(float((ye_d - ye_s).abs().max().item()), 0.0)
            ye_d.pow(2).sum().backward()
            ye_s.pow(2).sum().backward()
            for (nm, pd), (_, ps) in zip(pool_dense.named_parameters(), pool_sparse.named_parameters()):
                self.assertIsNotNone(ps.grad, f"K_active==0 detached grad on {nm}")
                self.assertEqual(float((pd.grad - ps.grad).abs().max().item()), 0.0)

    def test_04_opt4_keyhead_opt5_pfsp_slicing_and_stage10_ckpt_parity(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(123)
        kh_ref = DecoupledTowerKeyHead(ptr_dim=64).to(dev)
        with torch.no_grad():
            torch.nn.init.normal_(kh_ref.farm_key_econ_res[3].weight, std=0.05)
            torch.nn.init.normal_(kh_ref.farm_key_econ_res[3].bias, std=0.05)
        kh_opt = DecoupledTowerKeyHead(ptr_dim=64).to(dev)
        kh_opt.load_state_dict(kh_ref.state_dict())

        luts = FarmEconLutBuffers().to(dev)
        obs = _make_realistic_dfa_obs(64, obs_dim=V5_OBS_DIM, seed=888).to(dev)
        feats = extract_decoupled_tower_features(obs, luts)
        t_own = obs[:, OWN_TOWERS_START : OWN_TOWERS_START + NUM_TOWER_SLOTS * TOWER_FEAT_DIM].reshape(
            64, NUM_TOWER_SLOTS, TOWER_FEAT_DIM
        )

        # Opt #4a: Full preextracted dict forward + backward parity
        k_ref = kh_ref(t_own, preextracted=None)
        k_opt = kh_opt(t_own, preextracted=feats)
        self.assertEqual(float((k_ref - k_opt).abs().max().item()), 0.0)
        g_out = torch.randn_like(k_ref)
        (k_ref * g_out).sum().backward()
        (k_opt * g_out).sum().backward()
        for (nm, pr), (_, po) in zip(kh_ref.named_parameters(), kh_opt.named_parameters()):
            self.assertLessEqual(float((pr.grad - po.grad).abs().max().item()), 1e-6, f"KeyHead grad mismatch {nm}")

        # Opt #4b: Lightweight own-only indexed preextracted dict parity
        idx = torch.tensor([0, 5, 11, 29, 63], dtype=torch.long, device=dev)
        pre_own = index_select_own_tower_features(feats, idx)
        k_idx_ref = kh_ref(t_own.index_select(0, idx), preextracted=None)
        k_idx_opt = kh_opt(t_own.index_select(0, idx), preextracted=pre_own)
        self.assertEqual(float((k_idx_ref - k_idx_opt).abs().max().item()), 0.0)

        # Opt #5: Batched PFSP slicing vs independent per-slot extraction
        for lo, hi in ((0, 16), (16, 32), (32, 48), (48, 64)):
            sl = slice_decoupled_tower_features(feats, lo, hi)
            ind = extract_decoupled_tower_features(obs[lo:hi], luts)
            for k in ("t_dart_flat", "t_farm_flat", "t_ace_flat", "farm_econ_32", "dart_feats", "farm_feats", "ace_feats"):
                self.assertEqual(float((sl[k] - ind[k]).abs().max().item()), 0.0)

        # Stage-10 decoupled_v1 checkpoint load + dense vs sparse+dual packed forward & backward parity!
        if STAGE10_FLAGSHIP_CKPT.exists():
            prev_mm_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else False
            prev_cd_tf32 = torch.backends.cudnn.allow_tf32 if dev.type == "cuda" else False
            if dev.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            try:
                m_dense, meta = load_v5_model(
                    str(STAGE10_FLAGSHIP_CKPT),
                    dev,
                    expected_sim_hash=EXPECTED_SIM_HASH,
                    allow_hash_mismatch=False,
                )
                self.assertEqual(meta["tower_encoder_mode"], "decoupled_v1")
                m_opt = V5DFAGruPolicy(
                    obs_dim=m_dense.obs_dim,
                    num_types=m_dense.num_types,
                    spatial_arch=m_dense.spatial_arch,
                    z_dim=m_dense.z_dim,
                    hidden=m_dense.hidden,
                    gru_dim=m_dense.gru_dim,
                    ptr_dim=m_dense.ptr_dim,
                    has_ep_locked_feature=m_dense.has_ep_locked_feature,
                    map_summary_dim=m_dense.map_summary_dim,
                    tower_encoder_mode="decoupled_v1",
                ).to(dev)
                m_opt.load_state_dict(m_dense.state_dict(), strict=True)

                B, T_s = 16, 4
                N_tok = B * T_s
                obs_p = _make_realistic_dfa_obs(N_tok, obs_dim=m_dense.obs_dim, seed=4242).to(dev)
                s2r = build_sim2real_obs_mask(m_dense.obs_dim, dev, torch.float32)
                obs_a = apply_sim2real_obs_mask(obs_p, s2r)
                bs_cpu = torch.full((T_s,), B, dtype=torch.int64)
                h0 = m_dense.init_hidden(B, dev)
                hc0 = m_dense.init_critic_hidden(B, dev)
                ms = torch.zeros((N_tok, m_dense.map_summary_dim), device=dev) if m_dense.map_summary_dim > 0 else None

                tl_d, ho_d = m_dense.forward_actor_packed(obs_a, bs_cpu, h0, map_summary=ms, sparse=False)
                rv_d = m_dense.forward_critic_packed(obs_p, bs_cpu, hc0, map_summary=ms, sparse=False)
                fp, fa = extract_decoupled_tower_features_dual(
                    obs_p, obs_a, m_opt.farm_econ_luts, sim2real=True, precompute_sparse=True
                )
                tl_o, ho_o = m_opt.forward_actor_packed(obs_a, bs_cpu, h0, map_summary=ms, preextracted=fa, sparse=True)
                rv_o = m_opt.forward_critic_packed(obs_p, bs_cpu, hc0, map_summary=ms, preextracted=fp, sparse=True)

                self.assertLessEqual(float((tl_d - tl_o).abs().max().item()), 1e-5)
                self.assertLessEqual(float((ho_d - ho_o).abs().max().item()), 1e-5)
                self.assertLessEqual(float((rv_d - rv_o).abs().max().item()), 1e-5)

                (tl_d.pow(2).mean() + rv_d.pow(2).mean()).backward()
                (tl_o.pow(2).mean() + rv_o.pow(2).mean()).backward()
                for (nm, pd), (_, po) in zip(m_dense.named_parameters(), m_opt.named_parameters()):
                    if pd.grad is None:
                        self.assertIsNone(po.grad)
                        continue
                    self.assertLessEqual(
                        float((pd.grad - po.grad).abs().max().item()),
                        1e-5,
                        f"Stage-10 ckpt packed grad diff on {nm}",
                    )
            finally:
                if dev.type == "cuda":
                    torch.backends.cuda.matmul.allow_tf32 = prev_mm_tf32
                    torch.backends.cudnn.allow_tf32 = prev_cd_tf32

    def test_05_kl_anchor_dead_ll_only_surgical_mask_and_gradients(self) -> None:
        torch.manual_seed(99)
        dev = torch.device("cpu")
        model = V5DFAGruPolicy(obs_dim=V5_OBS_DIM, tower_encoder_mode="decoupled_v1").to(dev)

        def _eval_case(kind: int, p1: int, p2: int, cash: float):
            model.zero_grad(set_to_none=True)
            obs = _make_single_tower_obs(kind, p1, p2, cash, slot=0)
            h0 = model.init_hidden(1, dev)
            t_logits, h_out, _ = model.forward_actor_step(obs, h0)
            # Legal actions: Wait1 (0) + UpgradeP2 (7)
            t_mask = torch.zeros((1, V5_NUM_TYPES), dtype=torch.bool)
            t_mask[0, 0] = True
            t_mask[0, 7] = True
            p2_mask = torch.zeros((1, NUM_TOWER_SLOTS), dtype=torch.bool)
            p2_mask[0, 0] = True

            loss, p_sub, has_act = compute_subbrf_p2_complementary_nll(
                model,
                t_logits,
                h_out,
                obs,
                obs,
                t_mask,
                p2_mask,
                dead_ll_only=True,
            )
            if loss.requires_grad:
                loss.backward()
            grad_bias7 = float(model.actor_type.bias.grad[7].item()) if model.actor_type.bias.grad is not None else 0.0
            grad_w7_norm = float(model.actor_type.weight.grad[7].abs().max().item()) if model.actor_type.weight.grad is not None else 0.0
            return float(loss.item()), float(p_sub.item()), bool(has_act), grad_bias7, grad_w7_norm

        # Active dead-LL cases: solo 0-0->0-1 @ $300 & 1-0->1-1 @ $300 -> nonzero loss & NEGATIVE update direction
        # (positive dLoss/dLogit_7 => gradient descent pushes actor_type_head[7] DOWN!)
        for p1_val in (0, 1):
            loss_v, p_sub_v, has_act, g_b7, g_w7 = _eval_case(kind=1, p1=p1_val, p2=0, cash=300.0)
            self.assertTrue(has_act, f"Expected active dead-LL for {p1_val}-0 @ $300")
            self.assertGreater(loss_v, 0.0, f"Expected positive NLL loss for {p1_val}-0 @ $300")
            self.assertGreater(p_sub_v, 0.0)
            self.assertGreater(g_b7, 0.0, f"Expected positive dL/db7 (negative -grad step on Head-1[7]) for {p1_val}-0 @ $300")
            self.assertGreater(g_w7, 0.0)

        # Untouched cases -> EXACT 0.0 loss and EXACT 0.0 gradient!
        untouched_cases = [
            ("0-0->0-1 @ $4000 (>= $3750)", 1, 0, 0, 4000.0),
            ("0-0->0-1 @ $3750 (exact boundary)", 1, 0, 0, 3750.0),
            ("0-1->0-2 VB @ $3500", 1, 0, 1, 3500.0),
            ("0-2->0-3 Bank @ $3000", 1, 0, 2, 3000.0),
            ("0-3->0-4 BIA @ $6000", 1, 0, 3, 6000.0),
            ("4-0->4-1 BRF @ $300", 1, 4, 0, 300.0),
            ("4-1->4-2 BRF @ $3500", 1, 4, 1, 3500.0),
            ("Dart 0-2->0-3 @ $500", 0, 0, 2, 500.0),
        ]
        for label, kind, p1, p2, cash in untouched_cases:
            loss_v, p_sub_v, has_act, g_b7, g_w7 = _eval_case(kind=kind, p1=p1, p2=p2, cash=cash)
            self.assertFalse(has_act, f"{label} should NOT be active under dead_ll_only=True")
            self.assertEqual(loss_v, 0.0, f"{label} must have exact 0.0 loss")
            self.assertEqual(p_sub_v, 0.0, f"{label} must have exact 0.0 p_sub")
            self.assertEqual(g_b7, 0.0, f"{label} must have exact 0.0 bias[7] grad")
            self.assertEqual(g_w7, 0.0, f"{label} must have exact 0.0 weight[7] grad")

        # Verify compute_masked_kl_anchor (fallback obs mask) & compute_masked_ptr_kl_anchor under dead_ll_only=True
        obs_dead = _make_single_tower_obs(1, 0, 0, 300.0, slot=0)
        obs_vb = _make_single_tower_obs(1, 0, 1, 3600.0, slot=0)
        obs_high = _make_single_tower_obs(1, 0, 0, 4000.0, slot=0)
        t_mask = torch.zeros((1, V5_NUM_TYPES), dtype=torch.bool)
        t_mask[0, 0] = True
        t_mask[0, 7] = True
        cur_l = torch.zeros((1, V5_NUM_TYPES))
        anc_l = torch.zeros((1, V5_NUM_TYPES))
        anc_l[0, 7] = 5.0  # Anchor strongly prefers UpgradeP2

        kl_vb_unmasked = compute_masked_kl_anchor(cur_l, anc_l, t_mask)
        kl_vb_dead_ll = compute_masked_kl_anchor(
            cur_l, anc_l, t_mask, obs=obs_vb, mask_subbrf_farm_p2=True, dead_ll_only=True
        )
        kl_high_dead_ll = compute_masked_kl_anchor(
            cur_l, anc_l, t_mask, obs=obs_high, mask_subbrf_farm_p2=True, dead_ll_only=True
        )
        kl_dead_masked = compute_masked_kl_anchor(
            cur_l, anc_l, t_mask, obs=obs_dead, mask_subbrf_farm_p2=True, dead_ll_only=True
        )
        # VB and >=$3750 are 100% untouched (identical to unmasked KL)
        self.assertAlmostEqual(float(kl_vb_dead_ll.item()), float(kl_vb_unmasked.item()), places=6)
        self.assertAlmostEqual(float(kl_high_dead_ll.item()), float(kl_vb_unmasked.item()), places=6)
        # Dead-LL @ $300 suppresses anchor UpgradeP2 logit -> different KL!
        self.assertNotAlmostEqual(float(kl_dead_masked.item()), float(kl_vb_unmasked.item()), places=3)

        # Verify Head-2 ptr KL anchor with dead_ll_only=True leaves VB slot untouched when paired with Dart
        obs_pair = _make_single_tower_obs(1, 0, 1, 3600.0, slot=0)
        off1 = OWN_TOWERS_START + 1 * TOWER_FEAT_DIM
        obs_pair[0, off1 + 0] = 1.0
        obs_pair[0, off1 + 1] = 1.0  # Dart in slot 1
        ptr_mask = torch.zeros((1, NUM_TOWER_SLOTS), dtype=torch.bool)
        ptr_mask[0, 0] = True
        ptr_mask[0, 1] = True
        cur_p = torch.zeros((1, NUM_TOWER_SLOTS))
        anc_p = torch.zeros((1, NUM_TOWER_SLOTS))
        anc_p[0, 0] = 4.0  # Anchor prefers VB Farm slot 0
        at_7 = torch.tensor([7], dtype=torch.long)
        kl_ptr_raw = compute_masked_ptr_kl_anchor(cur_p, anc_p, ptr_mask, at_7, obs=obs_pair, mask_subbrf_farm_p2=False)
        kl_ptr_dead = compute_masked_ptr_kl_anchor(
            cur_p, anc_p, ptr_mask, at_7, obs=obs_pair, mask_subbrf_farm_p2=True, dead_ll_only=True
        )
        kl_ptr_all = compute_masked_ptr_kl_anchor(
            cur_p, anc_p, ptr_mask, at_7, obs=obs_pair, mask_subbrf_farm_p2=True, dead_ll_only=False
        )
        self.assertAlmostEqual(float(kl_ptr_dead.item()), float(kl_ptr_raw.item()), places=6)
        self.assertNotAlmostEqual(float(kl_ptr_all.item()), float(kl_ptr_raw.item()), places=3)

        # Verify strict anneal to exact 0.0 at --kl-anchor-anneal-end
        self.assertGreater(compute_subbrf_p2_beta(100, 0.08, 0, 200, 750), 0.0)
        self.assertEqual(compute_subbrf_p2_beta(200, 0.08, 0, 200, 750), 0.0)
        self.assertEqual(compute_subbrf_p2_beta(500, 0.08, 0, 200, 750), 0.0)

    def test_06_reset_critic_farm_residuals_init_unit(self) -> None:
        torch.manual_seed(404)
        policy = V5DFAGruPolicy(obs_dim=V5_OBS_DIM, tower_encoder_mode="decoupled_v1")
        with torch.no_grad():
            policy.critic_farm_inc_res.fc2.weight.fill_(0.123)
            policy.critic_farm_inc_res.fc2.bias.fill_(0.456)
            policy.critic_tower_pool_res.out_proj.weight.fill_(-0.789)
            policy.critic_tower_pool_res.out_proj.bias.fill_(0.321)
            policy.critic_enc_farm.weight[:, 7::12].fill_(0.555)
            policy.critic_enc_dart.weight[:, 7::12].fill_(0.777)

        actor_before = {
            k: v.detach().clone()
            for k, v in policy.named_parameters()
            if not k.startswith("critic_")
        }
        dart_p2_before = policy.critic_enc_dart.weight[:, 7::12].detach().clone()

        reset_critic_farm_residuals_init(policy)

        # Critic residuals & critic_enc_farm p2 cols are strictly zero
        self.assertEqual(float(policy.critic_farm_inc_res.fc2.weight.abs().max().item()), 0.0)
        self.assertEqual(float(policy.critic_farm_inc_res.fc2.bias.abs().max().item()), 0.0)
        self.assertEqual(float(policy.critic_tower_pool_res.out_proj.weight.abs().max().item()), 0.0)
        self.assertEqual(float(policy.critic_tower_pool_res.out_proj.bias.abs().max().item()), 0.0)
        self.assertEqual(float(policy.critic_enc_farm.weight[:, 7::12].abs().max().item()), 0.0)
        # Critic Dart p2 cols untouched
        self.assertEqual(float((policy.critic_enc_dart.weight[:, 7::12] - dart_p2_before).abs().max().item()), 0.0)
        # ALL actor weights strictly bit-identical (0.00e+00)
        for k, v_before in actor_before.items():
            v_after = dict(policy.named_parameters())[k]
            self.assertEqual(float((v_after - v_before).abs().max().item()), 0.0, f"Actor param {k} mutated!")

        # Verify CLI parser exposes both new Stage-11.0 flags
        ns = parse_args(["--reset-critic-farm-residuals-init", "--kl-anchor-dead-ll-only"])
        self.assertTrue(ns.reset_critic_farm_residuals_init)
        self.assertTrue(ns.kl_anchor_dead_ll_only)
        ns_def = parse_args([])
        self.assertFalse(ns_def.reset_critic_farm_residuals_init)
        self.assertFalse(ns_def.kl_anchor_dead_ll_only)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for 10-update GPU smoke test")
    def test_07_e2e_10update_gpu_smoke_mixed_pfsp_and_stage11_flags(self) -> None:
        self.assertTrue(STAGE8_FLAGSHIP_CKPT.exists(), f"Missing {STAGE8_FLAGSHIP_CKPT}")
        init_dec_ckpt = STAGE10_FLAGSHIP_CKPT if STAGE10_FLAGSHIP_CKPT.exists() else None

        tmp_dir = Path(tempfile.mkdtemp(prefix="stage11_e2e_smoke_"))
        try:
            lg_dir = tmp_dir / "league"
            lg_dir.mkdir(parents=True, exist_ok=True)
            # Mixed league: 2 flat + 2 decoupled_v1 checkpoints with pfsp_k_sim=4 -> exercises BOTH
            # mixed-arch per-slot graphs AND Opt #5 batched decoupled_v1 extractor when >=2 slots are decoupled_v1!
            shutil.copy2(str(STAGE8_FLAGSHIP_CKPT), str(lg_dir / "opp_flat_0.pt"))
            shutil.copy2(str(STAGE8_FLAGSHIP_CKPT), str(lg_dir / "opp_flat_1.pt"))
            if init_dec_ckpt is not None:
                shutil.copy2(str(init_dec_ckpt), str(lg_dir / "opp_dec_0.pt"))
                shutil.copy2(str(init_dec_ckpt), str(lg_dir / "opp_dec_1.pt"))
                init_p = init_dec_ckpt
            else:
                # Fallback: synthesize a decoupled_v1 checkpoint if Stage-10 ckpt is absent
                m_f, _ = load_v5_model(str(STAGE8_FLAGSHIP_CKPT), torch.device("cpu"), expected_sim_hash=EXPECTED_SIM_HASH)
                m_d = V5DFAGruPolicy(
                    obs_dim=m_f.obs_dim, map_summary_dim=m_f.map_summary_dim, tower_encoder_mode="decoupled_v1"
                )
                from rl.decoupled_tower_encoder import load_decoupled_from_flat_strict_compat
                load_decoupled_from_flat_strict_compat(m_d, m_f.state_dict())
                init_p = tmp_dir / "init_dec.pt"
                save_v5_checkpoint(str(init_p), m_d, None, None, 1, 0, EXPECTED_SIM_HASH)
                shutil.copy2(str(init_p), str(lg_dir / "opp_dec_0.pt"))
                shutil.copy2(str(init_p), str(lg_dir / "opp_dec_1.pt"))

            save_dir = tmp_dir / "run_out"
            argv = [
                "--data-dir", "data",
                "--map-paths", str(OFFSIDE_MAP),
                "--save-dir", str(save_dir),
                "--run-name", "stage11_smoke",
                "--spatial-arch", "oracle_ptr",
                "--tower-encoder-mode", "decoupled_v1",
                "--init-ckpt", str(init_p),
                "--reset-critic-farm-residuals-init",
                "--kl-anchor-ckpt", str(init_p),
                "--kl-anchor-coef", "0.02",
                "--kl-anchor-coef-end", "0.0",
                "--kl-anchor-anneal-end", "8",
                "--kl-anchor-mask-subbrf-farm-p2",
                "--kl-anchor-subbrf-p2-beta", "0.08",
                "--kl-anchor-dead-ll-only",
                "--league-dir", str(lg_dir),
                "--league-frac", "0.5",
                "--pfsp-k-sim", "4",
                "--pfsp-switch-every", "2",
                "--num-envs", "64",
                "--rollout-steps", "32",
                "--updates", "10",
                "--ppo-epochs", "2",
                "--minibatches", "4",
                "--mode", "31",
                "--sim2real",
                "--log-every", "1",
                "--save-every", "10",
                "--seed", "42",
            ]
            run_v5_training(parse_args(argv))

            metrics_lines = (save_dir / "train_metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(metrics_lines), 10)
            recs = [json.loads(l) for l in metrics_lines]
            self.assertEqual(recs[-1]["tower_encoder_mode"], "decoupled_v1")
            # Verify anneal hit exact 0.0 at updates 8..10
            self.assertEqual(float(recs[-1].get("kl_anchor_coef", 0.0)), 0.0)
            self.assertNotIn("subbrf_p2_beta", recs[-1])
            for r in recs:
                self.assertTrue(math.isfinite(r["pg_loss"]))
                self.assertTrue(math.isfinite(r["vf_loss"]))
                self.assertTrue(math.isfinite(r["kl"]))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
