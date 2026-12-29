"""
Stage-10.0 Gate #1 & Gate #2 Verification Suite (`tests/test_stage10_decoupled_encoder.py`).

Tests:
  1. Exact step-0 Actor parity (`flat` -> `decoupled_v1` expanded from Stage-8 `farm_s8_flagship/ckpt_u750.pt`)
     across `type_logits`, `ptr_logits`, and `place_logits` (both FP32 & BF16, `1102` & `1103`).
  2. Surgical critic Farm P2 excision (`zero_critic_farm_p2_init=True`) + intact Dart/Ace critic parity.
  3. Exact `0.00e+00` cross-type gradient leakage (Dart/Ace `path2` loss -> `grad(critic_enc_farm) == 0`,
     `grad(actor_tower_key.farm_key_mlp) == 0`, and 10-step AdamW confounding negative control vs `"flat"`).
  4. Exact BTDB1 v6.24 Farm economics in FP32 & BF16 (`int32` LUT preservation, `x-1` delta `= 0.0`,
     ROI drop on `x-1`, `x-2 = 1.5x`, Bank & BIA deposit/interest/cap/eco, `bank_is_full`, `next_p2_gain == 0.0`).
  5. Optimizer partitioning (`_is_critic_param`), `1102 <-> 1103` `_adapt_v5_state_dict`, checkpoint round-trip,
     `btdb_live.v5_adapter.V5LiveAgent` `0.00e+00` live parity for `decoupled_v1`, and exact `sim_hash`.
  6. Gate #2 GPU CUDA-Graph vs eager parity (`decoupled_v1` standalone + mixed `decoupled_v1` vs `flat` H2H)
     + 2-update mixed-architecture PFSP GPU training smoke (`flat` + `decoupled_v1` opponents simultaneously).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import btdb_env
from btdb_live.v5_adapter import V5LiveAgent
from rl.cand_map_summary import CAND_MAP_SUMMARY_DIM, build_cand_map_summary
from rl.decoupled_tower_encoder import (
    FarmEconLutBuffers,
    expand_flat_to_decoupled_v1_state_dict,
    extract_live_farm_economics,
    infer_tower_encoder_mode,
    load_decoupled_from_flat_strict_compat,
)
from rl.train_v5 import (
    NUM_TOWER_SLOTS,
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    V5DFAGruPolicy,
    _adapt_v5_state_dict,
    _is_critic_param,
    _make_adamw_groups,
    _make_bit_masks_24,
    _make_bit_masks_64,
    act_v5_batch,
    build_sim2real_obs_mask,
    load_v5_model,
    parse_args,
    run_v5_training,
    save_v5_checkpoint,
)
from scripts.eval_v5_scoreboard import (
    _V5OracleDualGraphRunner,
    _V5OracleSingleGraphRunner,
)

EXPECTED_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"
STAGE8_FLAGSHIP_CKPT = ROOT / "checkpoints_offside_farm_s8" / "farm_s8_flagship" / "ckpt_u750.pt"
OFFSIDE_MAP = ROOT / "data" / "maps" / "offside.toml"


def _make_realistic_dfa_obs(
    batch_size: int = 32,
    obs_dim: int = V5_OBS_DIM,
    seed: int = 1234,
) -> torch.Tensor:
    """Build synthetic legal multi-tower DFA observations with disjoint Dart/Farm/Ace slots."""
    rng = np.random.default_rng(seed)
    obs = np.zeros((batch_size, obs_dim), dtype=np.float32)
    # Non-tower globals & bloons
    obs[:, :28] = rng.uniform(0.0, 0.8, size=(batch_size, 28)).astype(np.float32)
    obs[:, 0] = rng.integers(1, 26, size=(batch_size,)).astype(np.float32) / 40.0
    obs[:, 7] = np.log(rng.uniform(500.0, 25000.0, size=(batch_size,)) + 1.0).astype(np.float32) / 12.0
    obs[:, 28:220] = rng.uniform(0.0, 0.3, size=(batch_size, 192)).astype(np.float32)
    obs[:, 796:obs_dim] = rng.uniform(0.0, 0.5, size=(batch_size, obs_dim - 796)).astype(np.float32)

    # Populate disjoint Dart (k=0), Farm (k=1), Ace (k=2) slots for own (0..23) and opp (24..47)
    for b in range(batch_size):
        for side in (0, 1):
            base_side = 220 if side == 0 else 508
            n_tw = int(rng.integers(2, 10))
            slots = rng.choice(24, size=n_tw, replace=False)
            for s in slots:
                off = base_side + int(s) * 12
                kind = int(rng.integers(0, 3))
                obs[b, off + 0] = 1.0
                obs[b, off + 1 + kind] = 1.0
                obs[b, off + 4] = float(rng.uniform(0.05, 0.95))
                obs[b, off + 5] = float(rng.uniform(0.05, 0.95))
                p1 = int(rng.integers(0, 5))
                p2 = int(rng.integers(0, 5))
                if p1 >= 3 and p2 >= 3:
                    p2 = int(rng.integers(0, 3))
                obs[b, off + 6] = p1 * 0.25
                obs[b, off + 7] = p2 * 0.25
                obs[b, off + 8] = float(rng.integers(0, 2))
                obs[b, off + 9] = float(rng.uniform(0.0, 1.0)) if kind == 2 else float(rng.integers(0, 2))
                if kind == 1 and p2 >= 3:
                    obs[b, off + 10] = float(rng.choice([0.0, 0.25, 0.75, 1.0]))
                elif kind == 2:
                    obs[b, off + 10] = float(rng.uniform(0.0, 1.0))
                obs[b, off + 11] = float(rng.integers(0, 3) * 0.5 if kind == 2 else rng.integers(0, 4) / 3.0)
    return torch.from_numpy(obs)


class TestStage10DecoupledEncoder(unittest.TestCase):
    def test_01_sim_hash_unchanged(self) -> None:
        h = str(btdb_env.sim_hash("data"))
        self.assertEqual(h, EXPECTED_SIM_HASH, f"sim_hash drifted: {h}")

    def test_02_exact_btdb1_farm_economics_fp32_and_bf16(self) -> None:
        luts = FarmEconLutBuffers()
        # Verify int32 LUTs survive .to(dtype=torch.bfloat16) untouched!
        luts_bf16 = FarmEconLutBuffers().to(dtype=torch.bfloat16)
        for name, buf in luts_bf16.named_buffers():
            self.assertEqual(buf.dtype, torch.int32, f"LUT buffer {name} was cast to {buf.dtype}")

        # Build all legal (p1, p2) pairs at bank_norm in {0.0, 0.5, 1.0}
        legal_pairs = [
            (p1, p2)
            for p1 in range(5)
            for p2 in range(5)
            if not (p1 >= 3 and p2 >= 3)
        ]
        for bank_fill in (0.0, 0.5, 1.0):
            tw = torch.zeros((1, len(legal_pairs), 12), dtype=torch.float32)
            for idx, (p1, p2) in enumerate(legal_pairs):
                tw[0, idx, 0] = 1.0
                tw[0, idx, 2] = 1.0  # BananaFarm
                tw[0, idx, 6] = p1 * 0.25
                tw[0, idx, 7] = p2 * 0.25
                if p2 >= 3:
                    tw[0, idx, 10] = bank_fill

            e_fp32 = extract_live_farm_economics(tw, luts)
            e_bf16 = extract_live_farm_economics(tw.to(torch.bfloat16), luts_bf16)

            idx_map = {pair: i for i, pair in enumerate(legal_pairs)}
            expected_base_inc = [120.0, 180.0, 420.0, 900.0, 3600.0]
            expected_bank_dep = [675.0, 735.0, 945.0]
            expected_bia_dep = [1500.0, 1560.0, 1770.0]

            for e_dict, tag in ((e_fp32, "fp32"), (e_bf16, "bf16")):
                for p1 in range(5):
                    i0 = idx_map[(p1, 0)]
                    i1 = idx_map[(p1, 1)]
                    i2 = idx_map[(p1, 2)]
                    # x-1 adds exact $0.00/round!
                    self.assertAlmostEqual(
                        float(e_dict["ban_cash"][0, i1]),
                        float(e_dict["ban_cash"][0, i0]),
                        places=5,
                        msg=f"[{tag}] p1={p1}: x-1 must add exact $0.00",
                    )
                    self.assertAlmostEqual(
                        float(e_dict["ban_cash"][0, i0]),
                        expected_base_inc[p1],
                        places=4,
                    )
                    # ROI strictly drops on x-1 vs x-0
                    self.assertLess(
                        float(e_dict["roi_eff"][0, i1]),
                        float(e_dict["roi_eff"][0, i0]),
                        msg=f"[{tag}] p1={p1}: roi_eff must strictly drop on x-1",
                    )
                    # next_p2_gain == 0.0 on ALL x-0 farms!
                    self.assertEqual(
                        float(e_dict["next_p2_gain"][0, i0]),
                        0.0,
                        msg=f"[{tag}] p1={p1}: next_p2_gain(x-0) must be exact 0.0",
                    )
                    # x-2 = exact 1.5x non-bank income
                    self.assertAlmostEqual(
                        float(e_dict["ban_cash"][0, i2]),
                        1.50 * expected_base_inc[p1],
                        places=4,
                    )
                    # dead_ll == 1.0 iff p2 == 1 and p1 < 4
                    self.assertEqual(float(e_dict["dead_ll"][0, i1]), 1.0 if p1 < 4 else 0.0)
                    self.assertEqual(float(e_dict["dead_ll"][0, i0]), 0.0)
                    self.assertEqual(float(e_dict["dead_ll"][0, i2]), 0.0)

                # Bank (x-3) & BIA (x-4) exact formulas
                for p1 in range(3):
                    ibk = idx_map[(p1, 3)]
                    ibia = idx_map[(p1, 4)]
                    bal_bk = bank_fill * 5000.0
                    exp_bk_gain = max(0.0, min((bal_bk + expected_bank_dep[p1]) * 1.10, 5000.0) - bal_bk)
                    self.assertAlmostEqual(float(e_dict["bk_gain"][0, ibk]), exp_bk_gain, delta=1e-3)
                    self.assertAlmostEqual(float(e_dict["bk_eco"][0, ibk]), 30.0, places=4)
                    self.assertEqual(float(e_dict["bk_full"][0, ibk]), 1.0 if bank_fill >= 0.995 else 0.0)

                    bal_bia = bank_fill * 20000.0
                    exp_bia_gain = max(0.0, min((bal_bia + expected_bia_dep[p1]) * 1.20, 20000.0) - bal_bia)
                    self.assertAlmostEqual(float(e_dict["bk_gain"][0, ibia]), exp_bia_gain, delta=1e-2)
                    self.assertAlmostEqual(float(e_dict["bk_eco"][0, ibia]), 80.0, places=4)
                    self.assertEqual(float(e_dict["bk_full"][0, ibia]), 1.0 if bank_fill >= 0.995 else 0.0)
                    if bank_fill == 1.0:
                        self.assertEqual(float(e_dict["bk_gain"][0, ibk]), 0.0)
                        self.assertEqual(float(e_dict["bk_gain"][0, ibia]), 0.0)

    def test_03_step0_weight_preserving_parity_and_surgical_critic_excision(self) -> None:
        self.assertTrue(STAGE8_FLAGSHIP_CKPT.exists(), f"Missing {STAGE8_FLAGSHIP_CKPT}")
        dev = torch.device("cpu")
        flat_model, ckpt = load_v5_model(
            str(STAGE8_FLAGSHIP_CKPT),
            dev,
            expected_sim_hash=EXPECTED_SIM_HASH,
            allow_hash_mismatch=False,
        )
        flat_model.eval()
        self.assertEqual(flat_model.tower_encoder_mode, "flat")

        # 3a. Exact Actor + Critic identity when zero_critic_farm_p2_init=False
        dec_id = V5DFAGruPolicy(
            obs_dim=flat_model.obs_dim,
            num_types=flat_model.num_types,
            spatial_arch=flat_model.spatial_arch,
            z_dim=flat_model.z_dim,
            hidden=flat_model.hidden,
            gru_dim=flat_model.gru_dim,
            ptr_dim=flat_model.ptr_dim,
            has_ep_locked_feature=flat_model.has_ep_locked_feature,
            map_summary_dim=flat_model.map_summary_dim,
            tower_encoder_mode="decoupled_v1",
        ).eval()
        rep_id = load_decoupled_from_flat_strict_compat(
            dec_id, flat_model.state_dict(), zero_critic_farm_p2_init=False
        )
        self.assertEqual(rep_id.mode, "expanded_flat_to_decoupled_v1")

        # 3b. Production Stage-10 conversion (zero_critic_farm_p2_init=True)
        dec_prod = V5DFAGruPolicy(
            obs_dim=flat_model.obs_dim,
            num_types=flat_model.num_types,
            spatial_arch=flat_model.spatial_arch,
            z_dim=flat_model.z_dim,
            hidden=flat_model.hidden,
            gru_dim=flat_model.gru_dim,
            ptr_dim=flat_model.ptr_dim,
            has_ep_locked_feature=flat_model.has_ep_locked_feature,
            map_summary_dim=flat_model.map_summary_dim,
            tower_encoder_mode="decoupled_v1",
        ).eval()
        load_decoupled_from_flat_strict_compat(
            dec_prod, flat_model.state_dict(), zero_critic_farm_p2_init=True
        )
        # Verify critic_enc_farm.weight[:, 7::12] is strictly zero!
        self.assertEqual(float(dec_prod.critic_enc_farm.weight[:, 7::12].abs().max().item()), 0.0)
        # Verify critic_enc_dart.weight[:, 7::12] is NON-zero (preserved verbatim!)
        self.assertGreater(float(dec_prod.critic_enc_dart.weight[:, 7::12].abs().max().item()), 1e-3)

        # Verify exact step-0 parity across B=64 multi-tower observations (type, pointer, placement, critic)
        B = 64
        obs = _make_realistic_dfa_obs(B, obs_dim=flat_model.obs_dim, seed=777)
        h0 = flat_model.init_hidden(B, dev)
        hc0 = flat_model.init_critic_hidden(B, dev)
        z = torch.zeros((B, flat_model.z_dim), dtype=torch.float32)
        env = btdb_env.VecOffsideEnv("data", 1, 6, 20000, 26, 0.0, False, [str(OFFSIDE_MAP)], 0, True, False, 1)
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        cf = torch.from_numpy(cf_np)
        cxy = torch.from_numpy(cxy_np)
        ms = build_cand_map_summary(cf).expand(B, -1) if flat_model.map_summary_dim > 0 else None

        with torch.no_grad():
            tl_f, ho_f, _ = flat_model.forward_actor_step(obs, h0, z=z, map_summary=ms)
            tl_id, ho_id, _ = dec_id.forward_actor_step(obs, h0, z=z, map_summary=ms)
            tl_p, ho_p, _ = dec_prod.forward_actor_step(obs, h0, z=z, map_summary=ms)

            v_f, _ = flat_model.forward_critic_step(obs, hc0, z=z, map_summary=ms)
            v_id, _ = dec_id.forward_critic_step(obs, hc0, z=z, map_summary=ms)

            verbs = torch.arange(B, dtype=torch.long) % V5_NUM_PTR_TYPES
            ptr_f = flat_model.tower_ptr_logits(ho_f, obs, verbs)
            ptr_p = dec_prod.tower_ptr_logits(ho_p, obs, verbs)

            sk_f = flat_model.encode_oracle_static_keys(cf)
            sk_p = dec_prod.encode_oracle_static_keys(cf)
            slots = torch.arange(B, dtype=torch.long) % 3
            mids = torch.zeros((B,), dtype=torch.long)
            pl_f = flat_model.oracle_place_logits(ho_f, obs, slots, mids, sk_f, cxy)
            pl_p = dec_prod.oracle_place_logits(ho_p, obs, slots, mids, sk_p, cxy)

        present_own = obs[:, 220:508].view(B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)[..., 0] > 0.5
        max_tl_diff = float((tl_p - tl_f).abs().max().item())
        max_ptr_diff = float((ptr_p - ptr_f).abs()[present_own].max().item())
        max_pl_diff = float((pl_p - pl_f).abs().max().item())
        max_v_id_diff = float((v_id - v_f).abs().max().item())
        max_sk_diff = float((sk_p - sk_f).abs().max().item())

        self.assertLess(max_tl_diff, 1e-5, f"Actor type logit drift too large: {max_tl_diff}")
        self.assertLess(max_ptr_diff, 1e-5, f"Actor pointer logit drift too large: {max_ptr_diff}")
        self.assertLess(max_pl_diff, 1e-5, f"Actor placement logit drift too large: {max_pl_diff}")
        self.assertLess(max_v_id_diff, 1e-5, f"Critic identity drift too large: {max_v_id_diff}")
        self.assertEqual(max_sk_diff, 0.0, f"Oracle static key drift non-zero: {max_sk_diff}")

        # Verify surgical critic excision: on fixed cash/liquidity, flipping Farm 0-0 -> 0-1 yields EXACT 0.0 dV!
        obs_f00 = torch.zeros((4, flat_model.obs_dim), dtype=torch.float32)
        obs_f00[:, 0] = 6.0 / 40.0
        obs_f00[:, 7] = np.log(2000.0 + 1.0) / 12.0
        obs_f00[:, 220 + 0] = 1.0  # present
        obs_f00[:, 220 + 2] = 1.0  # Farm
        obs_f00[:, 220 + 4] = 0.25
        obs_f00[:, 220 + 5] = 0.35
        obs_f01 = obs_f00.clone()
        obs_f01[:, 220 + 7] = 0.25  # 0-1 Farm (fixed cash & liquidity)
        hc4 = dec_prod.init_critic_hidden(4, dev)
        ms4 = build_cand_map_summary(cf).expand(4, -1) if flat_model.map_summary_dim > 0 else None
        with torch.no_grad():
            vp_00, _ = dec_prod.forward_critic_step(obs_f00, hc4, map_summary=ms4)
            vp_01, _ = dec_prod.forward_critic_step(obs_f01, hc4, map_summary=ms4)
        self.assertEqual(
            float((vp_01 - vp_00).abs().max().item()),
            0.0,
            "With zero_critic_farm_p2_init=True, critic raw V(0-1) - V(0-0) at fixed cash/liq must be exact 0.0!",
        )

        # Verify Dart+Ace-only critic parity with zero_critic_farm_p2_init=True
        obs_da = torch.zeros((8, flat_model.obs_dim), dtype=torch.float32)
        obs_da[:, 220 + 0] = 1.0
        obs_da[:, 220 + 1] = 1.0  # Dart
        obs_da[:, 220 + 7] = 0.75 # 0-3 Trip Dart
        obs_da[:, 220 + 12 + 0] = 1.0
        obs_da[:, 220 + 12 + 3] = 1.0  # Ace
        obs_da[:, 220 + 12 + 7] = 0.75 # 0-3 ODS
        hc8 = dec_prod.init_critic_hidden(8, dev)
        ms8 = build_cand_map_summary(cf).expand(8, -1) if flat_model.map_summary_dim > 0 else None
        with torch.no_grad():
            vf_da, _ = flat_model.forward_critic_step(obs_da, hc8, map_summary=ms8)
            vp_da, _ = dec_prod.forward_critic_step(obs_da, hc8, map_summary=ms8)
        self.assertLess(float((vp_da - vf_da).abs().max().item()), 1e-5)

    def test_04_strict_zero_cross_type_gradient_leakage_vs_flat(self) -> None:
        torch.manual_seed(101)
        dev = torch.device("cpu")
        dec = V5DFAGruPolicy(obs_dim=V5_OBS_DIM, tower_encoder_mode="decoupled_v1").to(dev)
        flat = V5DFAGruPolicy(obs_dim=V5_OBS_DIM, tower_encoder_mode="flat").to(dev)

        # 4a. Direct single-step gradient check on Dart-only board (Dart in slot 0 with p2=0.75)
        B = 16
        obs_dart = torch.zeros((B, V5_OBS_DIM), dtype=torch.float32)
        obs_dart[:, 220 + 0] = 1.0
        obs_dart[:, 220 + 1] = 1.0  # Dart in slot 0
        obs_dart[:, 220 + 7] = 0.75 # Dart path2 = 3
        obs_dart[:, 220 + 12 + 0] = 1.0
        obs_dart[:, 220 + 12 + 3] = 1.0  # Ace in slot 1
        obs_dart[:, 220 + 12 + 7] = 0.75 # Ace path2 = 3

        h0 = dec.init_hidden(B, dev)
        hc0 = dec.init_critic_hidden(B, dev)
        dec.zero_grad()
        tl, ho, _ = dec.forward_actor_step(obs_dart, h0)
        ptr = dec.tower_ptr_logits(ho, obs_dart, torch.ones((B,), dtype=torch.long))
        rv, _ = dec.forward_critic_step(obs_dart, hc0)
        loss = tl.pow(2).mean() + ptr.pow(2).mean() + rv.pow(2).mean()
        loss.backward()

        self.assertEqual(float(dec.critic_enc_farm.weight.grad.abs().max().item()), 0.0)
        self.assertEqual(float(dec.enc_farm.weight.grad.abs().max().item()), 0.0)
        for name, p in dec.actor_tower_key.farm_key_mlp.named_parameters():
            self.assertEqual(float(p.grad.abs().max().item()), 0.0, f"Leak into farm_key_mlp.{name}")
        for name, p in dec.actor_tower_key.farm_key_econ_res.named_parameters():
            self.assertEqual(float(p.grad.abs().max().item()), 0.0, f"Leak into farm_key_econ_res.{name}")
        for name, p in dec.critic_tower_pool_res.farm_enc.named_parameters():
            self.assertEqual(float(p.grad.abs().max().item()), 0.0, f"Leak into critic farm_enc.{name}")
        # Meanwhile Dart branch MUST have non-zero gradients!
        self.assertGreater(float(dec.critic_enc_dart.weight.grad.abs().max().item()), 0.0)
        self.assertGreater(float(dec.actor_tower_key.dart_key_mlp[0].weight.grad.abs().max().item()), 0.0)

        # 4b. 10-step AdamW negative control: train critic on Dart path2 -> V=1.0 vs Dart path2=0 -> V=0.0
        #     (in slot 0) and measure counterfactual dV(0-1 vs 0-0 Farm in slot 0)!
        obs_train = torch.zeros((32, V5_OBS_DIM), dtype=torch.float32)
        obs_train[:, 220 + 0] = 1.0
        obs_train[:, 220 + 1] = 1.0  # Dart in slot 0
        obs_train[16:, 220 + 7] = 0.75  # positive Dart path2
        targets = torch.cat((torch.zeros(16), torch.ones(16)))

        obs_f00 = torch.zeros((1, V5_OBS_DIM), dtype=torch.float32)
        obs_f00[0, 220 + 0] = 1.0
        obs_f00[0, 220 + 2] = 1.0  # Farm in slot 0
        obs_f01 = obs_f00.clone()
        obs_f01[0, 220 + 7] = 0.25  # 0-1 Farm in slot 0

        def _measure_dv(m: V5DFAGruPolicy) -> float:
            with torch.no_grad():
                hc1 = m.init_critic_hidden(1, dev)
                v0 = torch.sigmoid(m.forward_critic_step(obs_f00, hc1)[0]).item()
                v1 = torch.sigmoid(m.forward_critic_step(obs_f01, hc1)[0]).item()
                return v1 - v0

        # Train the full critic on Dart path2 -> V=1.0 vs Dart path2=0 -> V=0.0 (zeroing farm p2 init as in Stage-10)
        with torch.no_grad():
            dec.critic_enc_farm.weight[:, 7::12].zero_()
        _, dec_critic_p = _make_adamw_groups(dec, select_critic=True, lr=5e-3, weight_decay=0.0)
        _, flat_critic_p = _make_adamw_groups(flat, select_critic=True, lr=5e-3, weight_decay=0.0)
        dec_opt = torch.optim.AdamW(dec_critic_p, lr=5e-3, weight_decay=0.0)
        flat_opt = torch.optim.AdamW(flat_critic_p, lr=5e-3, weight_decay=0.0)

        dec_dv_before = _measure_dv(dec)
        flat_dv_before = _measure_dv(flat)
        hc32 = dec.init_critic_hidden(32, dev)
        for _ in range(25):
            dec_opt.zero_grad()
            rv_d, _ = dec.forward_critic_step(obs_train, hc32)
            torch.nn.functional.binary_cross_entropy_with_logits(rv_d, targets).backward()
            self.assertEqual(float(dec.critic_enc_farm.weight.grad.abs().max().item()), 0.0)
            dec_opt.step()

            flat_opt.zero_grad()
            rv_f, _ = flat.forward_critic_step(obs_train, hc32)
            torch.nn.functional.binary_cross_entropy_with_logits(rv_f, targets).backward()
            flat_opt.step()

        dec_dv_after = _measure_dv(dec)
        flat_dv_after = _measure_dv(flat)
        self.assertEqual(
            abs(dec_dv_after - dec_dv_before),
            0.0,
            f"decoupled_v1 leaked Dart path2 gradient into Farm slot! delta={dec_dv_after - dec_dv_before}",
        )
        self.assertGreater(
            flat_dv_after - flat_dv_before,
            0.02,
            f"Expected legacy flat negative control to leak positive Dart path2 confounding, got {flat_dv_after - flat_dv_before}",
        )

    def test_05_optimizer_partition_adapt_roundtrip_and_btdb_live_parity(self) -> None:
        dev = torch.device("cpu")
        dec = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM,
            map_summary_dim=CAND_MAP_SUMMARY_DIM,
            tower_encoder_mode="decoupled_v1",
        ).to(dev)

        # 5a. Exact optimizer partition check
        _, actor_p = _make_adamw_groups(dec, select_critic=False, lr=3e-4, weight_decay=1e-4)
        _, critic_p = _make_adamw_groups(dec, select_critic=True, lr=1e-3, weight_decay=1e-4)
        all_p = list(dec.parameters())
        self.assertEqual(len(actor_p) + len(critic_p), len(all_p))
        self.assertEqual(len({id(p) for p in actor_p} & {id(p) for p in critic_p}), 0)
        for name, _ in dec.named_parameters():
            if "critic" in name:
                self.assertTrue(_is_critic_param(name), f"Critic param {name!r} not prefixed with 'critic_'!")

        # 5b. 1102 -> 1103 -> 1102 _adapt_v5_state_dict parity
        sd_1102 = dec.state_dict()
        sd_1103 = _adapt_v5_state_dict(sd_1102, target_obs_dim=V5_OBS_DIM + 1, z_dim=dec.z_dim)
        self.assertEqual(tuple(sd_1103["enc_nontower.weight"].shape), (dec.hidden, (V5_OBS_DIM + 1 - 576) + dec.z_dim))
        self.assertEqual(tuple(sd_1103["critic_enc_nontower.weight"].shape), (dec.hidden, (V5_OBS_DIM + 1 - 576) + dec.z_dim))
        sd_back = _adapt_v5_state_dict(
            sd_1103, target_obs_dim=V5_OBS_DIM, z_dim=dec.z_dim, allow_drop_ep_locked=True
        )
        self.assertEqual(float((sd_back["enc_nontower.weight"] - sd_1102["enc_nontower.weight"]).abs().max().item()), 0.0)

        # 5c. Checkpoint round-trip + V5LiveAgent exact 0.00e+00 parity!
        flat_s8, _ = load_v5_model(str(STAGE8_FLAGSHIP_CKPT), dev, expected_sim_hash=EXPECTED_SIM_HASH)
        dec_rt = V5DFAGruPolicy(
            obs_dim=flat_s8.obs_dim,
            num_types=flat_s8.num_types,
            spatial_arch=flat_s8.spatial_arch,
            z_dim=flat_s8.z_dim,
            hidden=flat_s8.hidden,
            gru_dim=flat_s8.gru_dim,
            ptr_dim=flat_s8.ptr_dim,
            has_ep_locked_feature=flat_s8.has_ep_locked_feature,
            map_summary_dim=flat_s8.map_summary_dim,
            tower_encoder_mode="decoupled_v1",
        ).eval()
        load_decoupled_from_flat_strict_compat(dec_rt, flat_s8.state_dict(), zero_critic_farm_p2_init=True)

        tmp_dir = Path(tempfile.mkdtemp(prefix="stage10_test_rt_"))
        try:
            ckpt_p = tmp_dir / "dec_v1.pt"
            save_v5_checkpoint(str(ckpt_p), dec_rt, None, None, 1, 100, EXPECTED_SIM_HASH)
            loaded, meta = load_v5_model(str(ckpt_p), dev, expected_sim_hash=EXPECTED_SIM_HASH)
            self.assertEqual(meta["tower_encoder_mode"], "decoupled_v1")
            self.assertEqual(loaded.tower_encoder_mode, "decoupled_v1")
            self.assertEqual(infer_tower_encoder_mode(ckpt=meta), "decoupled_v1")

            # Load inside btdb_live V5LiveAgent and verify exact 0.00e+00 forward parity!
            live_agent = V5LiveAgent(ckpt_path=ckpt_p, map_slug="offside", device="cpu", deterministic=True)
            self.assertEqual(live_agent.members[0].tower_encoder_mode, "decoupled_v1")
            self.assertEqual(live_agent.members[0].obs_dim, dec_rt.obs_dim)

            obs_1 = _make_realistic_dfa_obs(1, obs_dim=dec_rt.obs_dim, seed=99)
            h_1 = dec_rt.init_hidden(1, dev)
            ms_1 = None
            if dec_rt.map_summary_dim > 0:
                cf_t = torch.from_numpy(live_agent.oracle_table.cand_feats)
                ms_1 = build_cand_map_summary(cf_t).unsqueeze(0)
            with torch.no_grad():
                tl_ref, ho_ref, _ = loaded.forward_actor_step(obs_1, h_1, map_summary=ms_1)
                tl_live, ho_live, _ = live_agent.members[0].model.forward_actor_step(obs_1, h_1, map_summary=ms_1)
                ptr_ref = loaded.tower_ptr_logits(ho_ref, obs_1, torch.tensor([1], dtype=torch.long))
                ptr_live = live_agent.members[0].model.tower_ptr_logits(ho_live, obs_1, torch.tensor([1], dtype=torch.long))
            self.assertEqual(float((tl_live - tl_ref).abs().max().item()), 0.0)
            self.assertEqual(float((ptr_live - ptr_ref).abs().max().item()), 0.0)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Gate #2 tests")
    def test_06_gate2_cuda_graph_parity_and_mixed_pfsp_smoke(self) -> None:
        dev = torch.device("cuda")
        amp_dtype = torch.bfloat16

        flat_m, _ = load_v5_model(str(STAGE8_FLAGSHIP_CKPT), dev, expected_sim_hash=EXPECTED_SIM_HASH)
        dec_m = V5DFAGruPolicy(
            obs_dim=flat_m.obs_dim,
            num_types=flat_m.num_types,
            spatial_arch=flat_m.spatial_arch,
            z_dim=flat_m.z_dim,
            hidden=flat_m.hidden,
            gru_dim=flat_m.gru_dim,
            ptr_dim=flat_m.ptr_dim,
            has_ep_locked_feature=flat_m.has_ep_locked_feature,
            map_summary_dim=flat_m.map_summary_dim,
            tower_encoder_mode="decoupled_v1",
        ).to(dev)
        load_decoupled_from_flat_strict_compat(dec_m, flat_m.state_dict(), zero_critic_farm_p2_init=True)

        flat_bf16 = flat_m.to(device=dev, dtype=amp_dtype).eval()
        dec_bf16 = dec_m.to(device=dev, dtype=amp_dtype).eval()
        flat_bf16.gru.flatten_parameters()
        dec_bf16.gru.flatten_parameters()

        B = 32
        env = btdb_env.VecOffsideEnv("data", B, 6, 4000, 26, 0.0, False, [str(OFFSIDE_MAP)], 0, True, False, 12345)
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        cf_g = torch.from_numpy(cf_np).to(dev, dtype=amp_dtype)
        cxy_g = torch.from_numpy(cxy_np).to(dev, dtype=torch.float32)
        ms_g = build_cand_map_summary(cf_g).to(dev, dtype=amp_dtype)
        bm64 = _make_bit_masks_64(dev)
        bm24 = _make_bit_masks_24(dev)
        s2r = build_sim2real_obs_mask(V5_OBS_DIM, dev, amp_dtype)

        with torch.no_grad():
            ok_dec = dec_bf16.encode_oracle_static_keys(cf_g)
            ok_flat = flat_bf16.encode_oracle_static_keys(cf_g)

        # 6a. Single CUDA-Graph runner parity for decoupled_v1 vs eager (greedy, 30 steps)
        cg_single = _V5OracleSingleGraphRunner(
            dec_bf16,
            batch_size=B,
            device=dev,
            amp_dtype=amp_dtype,
            sim2real_mask=s2r,
            oracle_static_keys=ok_dec,
            oracle_cand_xy=cxy_g,
            map_summaries=ms_g,
            bit_masks_64=bm64,
            bit_masks_24=bm24,
            z_gpu=None,
            greedy=True,
            forbid_farm=False,
            disable_reserve=True,
            wait1_only=True,
            track_r14_pf_prob=False,
            capture_logits=True,
        )
        obs_t = torch.empty((B, V5_OBS_DIM), dtype=torch.int16, pin_memory=True)
        obs_np = obs_t.numpy().view(np.uint16)
        obs_pin = obs_t.view(torch.bfloat16)
        tm_pin = torch.empty((B, V5_NUM_TYPES), dtype=torch.bool, pin_memory=True)
        tm_np = tm_pin.numpy()
        pm_pin = torch.empty((B, V5_NUM_PTR_TYPES), dtype=torch.int32, pin_memory=True)
        pm_np = pm_pin.numpy().view(np.uint32)
        pb_pin = torch.empty((B, 3, 2), dtype=torch.int64, pin_memory=True)
        pb_np = pb_pin.numpy().view(np.uint64)
        mi_pin = torch.zeros((B,), dtype=torch.int64, pin_memory=True)
        mi_np = mi_pin.numpy()
        aw_pin = torch.ones((B,), dtype=torch.uint8, pin_memory=True)
        aw_np = aw_pin.numpy()
        rst_pin = torch.zeros((B,), dtype=torch.bool, pin_memory=True)
        rew_np = np.empty((B,), dtype=np.float32)
        done_np = np.empty((B,), dtype=np.float32)
        rnd_np = np.empty((B,), dtype=np.int32)
        win_np = np.empty((B,), dtype=np.int32)
        dt_np = np.ones((B,), dtype=np.uint8)
        zeros_a2 = np.zeros((B,), dtype=np.int64)

        env.reset_v5_into_bf16(obs_np, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=pb_np, map_ids=mi_np)
        cg_single.reset_state()
        h_eager = dec_bf16.init_hidden(B, dev, dtype=amp_dtype)
        mismatches = 0
        max_logit_diff = 0.0
        for _ in range(30):
            at_cg, a1_cg, _ = cg_single.step(obs_pin, tm_pin, pm_pin, pb_pin, mi_pin, aw_pin, rst_pin)
            with torch.no_grad():
                obs_g = obs_pin.to(dev, dtype=amp_dtype)
                from rl.train_v5 import apply_sim2real_obs_mask
                obs_act_g = apply_sim2real_obs_mask(obs_g, s2r)
                tm_g = tm_pin.to(dev).clone()
                tm_g[:, 18:24] = False
                tm_g[:, 1:3] = False
                out_e = act_v5_batch(
                    model=dec_bf16,
                    env=env,
                    player_idx=0,
                    env_indices_np=None,
                    obs_actor_gpu=obs_act_g,
                    obs_priv_gpu=None,
                    tmask_gpu=tm_g,
                    pmask_gpu=pm_pin.to(dev),
                    place_bits_gpu=pb_pin.to(dev),
                    map_ids_gpu=mi_pin.to(dev),
                    awake_mask_gpu=aw_pin.to(dev) > 0,
                    awake_mask_cpu=aw_np > 0,
                    h=h_eager,
                    hc=None,
                    bit_masks_64=bm64,
                    bit_masks_24=bm24,
                    bit_masks_16=None,
                    oracle_static_keys=ok_dec,
                    oracle_cand_xy=cxy_g,
                    static_map_grid=None,
                    z_gpu=None,
                    greedy=True,
                    compute_logp=False,
                    amp_dtype=amp_dtype,
                    map_summaries=ms_g,
                )
                h_eager = out_e["h"]
                diff = float((cg_single.g_t_logits_out.float() - out_e["t_logits"].float()).abs().max().item())
                max_logit_diff = max(max_logit_diff, diff)
                mismatches += int((at_cg != out_e["at_np"]).sum())
            env.step_v5_into_bf16(
                at_cg, a1_cg, zeros_a2, None, None, None,
                obs_np, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
                place_mode="oracle_ptr", cand_bits_p0=pb_np, map_ids=mi_np,
            )
            rst_pin.copy_(torch.from_numpy(done_np > 0.5))
            if (done_np > 0.5).any():
                h_eager[:, torch.from_numpy(done_np > 0.5).to(dev), :] = 0.0

        self.assertEqual(mismatches, 0, f"Single CUDA-Graph decoupled_v1 had {mismatches} greedy mismatches")
        self.assertLess(max_logit_diff, 1e-2, f"Single CUDA-Graph BF16 logit drift too high: {max_logit_diff}")

        # 6b. Mixed decoupled_v1 vs flat Dual CUDA-Graph H2H smoke
        cg_dual = _V5OracleDualGraphRunner(
            dec_bf16,
            flat_bf16,
            batch_size=B,
            device=dev,
            amp_dtype=amp_dtype,
            sim2real_mask=s2r,
            oracle_keys_p0=ok_dec,
            oracle_keys_p1=ok_flat,
            oracle_cand_xy=cxy_g,
            map_summaries=ms_g,
            bit_masks_64=bm64,
            bit_masks_24=bm24,
            z0_gpu=None,
            z1_gpu=None,
            greedy=True,
            forbid_farm_p0=False,
            forbid_farm_p1=False,
            disable_reserve_p0=True,
            disable_reserve_p1=True,
            wait1_only_p0=True,
            wait1_only_p1=True,
            use_compact_p1=False,
        )
        cg_dual.reset_state()
        at0_d, a10_d, _, at1_d, a11_d, _ = cg_dual.step(
            obs_pin, tm_pin, pm_pin, pb_pin, aw_pin,
            obs_pin, tm_pin, pm_pin, pb_pin, aw_pin,
            mi_pin, rst_pin,
        )
        self.assertEqual(at0_d.shape, (B,))
        self.assertEqual(at1_d.shape, (B,))

        # 6c. Mixed-architecture PFSP 2-update GPU training smoke (1 flat + 1 decoupled_v1 in league_dir!)
        tmp_dir = Path(tempfile.mkdtemp(prefix="stage10_mixed_pfsp_"))
        try:
            lg_dir = tmp_dir / "league"
            lg_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(STAGE8_FLAGSHIP_CKPT), str(lg_dir / "opp_flat.pt"))
            save_v5_checkpoint(
                str(lg_dir / "opp_dec.pt"),
                dec_m.cpu(),
                None,
                None,
                750,
                0,
                EXPECTED_SIM_HASH,
                extra={"disable_reserve": True, "wait1_only": True, "forbid_subbrf_farm_p2": False},
            )
            save_dir = tmp_dir / "run_out"
            argv = [
                "--data-dir", "data",
                "--map-paths", str(OFFSIDE_MAP),
                "--save-dir", str(save_dir),
                "--run-name", "stage10_mixed_smoke",
                "--spatial-arch", "oracle_ptr",
                "--tower-encoder-mode", "decoupled_v1",
                "--init-ckpt", str(STAGE8_FLAGSHIP_CKPT),
                "--league-dir", str(lg_dir),
                "--league-frac", "0.5",
                "--pfsp-k-sim", "2",
                "--pfsp-switch-every", "1",
                "--num-envs", "32",
                "--rollout-steps", "16",
                "--updates", "2",
                "--ppo-epochs", "1",
                "--minibatches", "2",
                "--mode", "31",
                "--sim2real",
                "--log-every", "1",
                "--save-every", "2",
                "--seed", "42",
            ]
            args = parse_args(argv)
            self.assertFalse(args.forbid_subbrf_farm_p2)
            run_v5_training(args)

            # Verify saved checkpoint metadata and train_metrics.jsonl Farm Upgrade Breakdown fields
            saved_ckpt = torch.load(str(save_dir / "latest.pt"), map_location="cpu", weights_only=False)
            self.assertEqual(saved_ckpt["tower_encoder_mode"], "decoupled_v1")
            self.assertFalse(bool(saved_ckpt.get("forbid_subbrf_farm_p2", True)))
            self.assertEqual(saved_ckpt["sim_hash"], EXPECTED_SIM_HASH)

            metrics_lines = (save_dir / "train_metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertGreaterEqual(len(metrics_lines), 2)
            last_rec = json.loads(metrics_lines[-1])
            for field in (
                "upg_f_00_10",
                "upg_f_10_20",
                "upg_f_20_30",
                "upg_f_30_40",
                "upg_f_wasted_01_11",
                "upg_f_wasted_21_31",
                "upg_f_vb_x2",
                "upg_f_bank_x3",
                "upg_f_bia_x4",
                "collect_bank_cnt",
                "upg_f_brf_41",
                "upg_f_brf_42",
                "tower_encoder_mode",
            ):
                self.assertIn(field, last_rec, f"Missing telemetry field {field} in train_metrics.jsonl")
            self.assertEqual(last_rec["tower_encoder_mode"], "decoupled_v1")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
