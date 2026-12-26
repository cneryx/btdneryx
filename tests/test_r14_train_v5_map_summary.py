"""Unit and GPU smoke tests for R14 D_map=48 single-linear map-summary residual in rl/train_v5.py."""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import btdb_env
from rl.cand_map_summary import (
    CAND_MAP_SUMMARY_DIM,
    build_cand_map_summary,
    load_cand_map_summary_state_strict_compat,
)
from rl.train_v5 import (
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    V5DFAGruPolicy,
    _is_critic_param,
    _load_sd_inplace,
    _make_adamw_groups,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    _v5_oracle_step_static,
    act_v5_batch,
    load_v5_model,
    parse_args,
    run_v5_training,
    save_v5_checkpoint,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
R13_GEN_CKPT = REPO_ROOT / "checkpoints_r13_orthogonal" / "r13_s1_gen" / "latest.pt"
DATA_DIR = str(REPO_ROOT / "data")
OFFSIDE_TOML = str(REPO_ROOT / "data" / "maps" / "offside.toml")
ROADBLOCK_TOML = str(REPO_ROOT / "data" / "maps" / "roadblock.toml")


def _build_real_map_summaries(map_paths: list[str], device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    env = btdb_env.VecOffsideEnv(
        DATA_DIR, 2, 6, 2000, 28, 0.0, False, map_paths, 0, True, False, 123
    )
    cf_np, _ = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    return build_cand_map_summary(torch.from_numpy(cf_np)).to(device=device, dtype=dtype)


class TestR14TrainV5MapSummaryCPU(unittest.TestCase):
    """CPU unit tests for V5DFAGruPolicy D_map=48 contract, warm-start, mixed-PFSP, and zero-leakage."""

    def test_single_linear_spec_and_optimizer_routing(self) -> None:
        m0 = V5DFAGruPolicy(obs_dim=V5_OBS_DIM, map_summary_dim=0)
        self.assertEqual(m0.map_summary_dim, 0)
        self.assertIsNone(m0.actor_map_res)
        self.assertIsNone(m0.critic_map_res)

        m48 = V5DFAGruPolicy(obs_dim=V5_OBS_DIM, hidden=512, map_summary_dim=CAND_MAP_SUMMARY_DIM)
        self.assertEqual(m48.map_summary_dim, 48)
        self.assertIsNotNone(m48.actor_map_res)
        self.assertIsNotNone(m48.critic_map_res)
        assert m48.actor_map_res is not None and m48.critic_map_res is not None

        # Single-linear zero-init spec mode: zero LayerNorm, no fc1 bottleneck, exact 48*512+512 params/trunk
        for res in (m48.actor_map_res, m48.critic_map_res):
            self.assertEqual(res.bottleneck_dim, 0)
            self.assertFalse(res.use_layernorm)
            self.assertIsNone(res.fc1)
            self.assertEqual(sum(p.numel() for p in res.parameters()), 48 * 512 + 512)
            self.assertEqual(float(res.fc2.weight.abs().max().item()), 0.0)
            self.assertEqual(float(res.fc2.bias.abs().max().item()), 0.0)

        # Optimizer routing: actor_map_res -> opt_actor, critic_map_res -> opt_critic
        self.assertFalse(_is_critic_param("actor_map_res.fc2.weight"))
        self.assertFalse(_is_critic_param("actor_map_res.fc2.bias"))
        self.assertTrue(_is_critic_param("critic_map_res.fc2.weight"))
        self.assertTrue(_is_critic_param("critic_map_res.fc2.bias"))

        _, actor_params = _make_adamw_groups(m48, select_critic=False, lr=1e-4, weight_decay=1e-4)
        _, critic_params = _make_adamw_groups(m48, select_critic=True, lr=5e-4, weight_decay=1e-4)
        actor_ids = {id(p) for p in actor_params}
        critic_ids = {id(p) for p in critic_params}
        self.assertIn(id(m48.actor_map_res.fc2.weight), actor_ids)
        self.assertIn(id(m48.actor_map_res.fc2.bias), actor_ids)
        self.assertIn(id(m48.critic_map_res.fc2.weight), critic_ids)
        self.assertIn(id(m48.critic_map_res.fc2.bias), critic_ids)
        self.assertTrue(actor_ids.isdisjoint(critic_ids))

    def test_warm_start_r13_s1_gen_exact_zero_drift_and_step1_grads(self) -> None:
        self.assertTrue(R13_GEN_CKPT.is_file(), f"Missing baseline checkpoint: {R13_GEN_CKPT}")
        dev = torch.device("cpu")
        base_m, base_ck = load_v5_model(str(R13_GEN_CKPT), dev, allow_hash_mismatch=True)
        self.assertEqual(base_m.map_summary_dim, 0)
        base_m.eval()

        ws_m = V5DFAGruPolicy(
            obs_dim=base_m.obs_dim,
            num_types=base_m.num_types,
            spatial_arch=base_m.spatial_arch,
            z_dim=base_m.z_dim,
            hidden=base_m.hidden,
            gru_dim=base_m.gru_dim,
            ptr_dim=base_m.ptr_dim,
            oracle_feat_dim=base_m.oracle_feat_dim,
            spatial_feat_dim=base_m.spatial_feat_dim,
            has_ep_locked_feature=base_m.has_ep_locked_feature,
            map_summary_dim=CAND_MAP_SUMMARY_DIM,
        ).to(dev)
        report = load_cand_map_summary_state_strict_compat(ws_m, base_m.state_dict())
        self.assertEqual(report.mode, "warm_start_legacy")
        self.assertEqual(set(report.zero_initialized_modules), {"actor_map_res", "critic_map_res"})
        ws_m.eval()

        torch.manual_seed(7)
        B = 6
        obs = torch.randn(B, base_m.obs_dim)
        obs_priv = torch.randn(B, base_m.obs_dim)
        h = torch.randn(1, B, base_m.gru_dim)
        hc = torch.randn(1, B, base_m.gru_dim)
        z = torch.randn(B, base_m.z_dim)
        ms = _build_real_map_summaries([OFFSIDE_TOML, ROADBLOCK_TOML], dev)
        ms_batch = ms[torch.arange(B) % ms.shape[0]]

        with torch.no_grad():
            tl0, ho0, hn0 = base_m.forward_actor_step(obs, h, z=z)
            tl48, ho48, hn48 = ws_m.forward_actor_step(obs, h, z=z, map_summary=ms_batch)
            rv0, hcn0 = base_m.forward_critic_step(obs_priv, hc, z=z)
            rv48, hcn48 = ws_m.forward_critic_step(obs_priv, hc, z=z, map_summary=ms_batch)

            self.assertEqual(float((tl48 - tl0).abs().max().item()), 0.0)
            self.assertEqual(float((ho48 - ho0).abs().max().item()), 0.0)
            self.assertEqual(float((hn48 - hn0).abs().max().item()), 0.0)
            self.assertEqual(float((rv48 - rv0).abs().max().item()), 0.0)
            self.assertEqual(float((hcn48 - hcn0).abs().max().item()), 0.0)

            # Packed sequence exact 0.00e+00 drift
            T = 3
            bs_cpu = torch.tensor([B, B, B], dtype=torch.int64)
            obs_pk = torch.randn(T * B, base_m.obs_dim)
            obs_priv_pk = torch.randn(T * B, base_m.obs_dim)
            z_pk = torch.randn(T * B, base_m.z_dim)
            ms_pk = ms[torch.arange(T * B) % ms.shape[0]]

            ptl0, pho0 = base_m.forward_actor_packed(obs_pk, bs_cpu, h, z_packed=z_pk, use_bf16=False)
            ptl48, pho48 = ws_m.forward_actor_packed(
                obs_pk, bs_cpu, h, z_packed=z_pk, use_bf16=False, map_summary=ms_pk
            )
            prv0 = base_m.forward_critic_packed(obs_priv_pk, bs_cpu, hc, z_packed=z_pk, use_bf16=False)
            prv48 = ws_m.forward_critic_packed(
                obs_priv_pk, bs_cpu, hc, z_packed=z_pk, use_bf16=False, map_summary=ms_pk
            )

            self.assertEqual(float((ptl48 - ptl0).abs().max().item()), 0.0)
            self.assertEqual(float((pho48 - pho0).abs().max().item()), 0.0)
            self.assertEqual(float((prv48 - prv0).abs().max().item()), 0.0)

        # Verify 100% step-1 gradients flow into actor_map_res.fc2 & critic_map_res.fc2
        ws_m.train()
        ws_m.zero_grad(set_to_none=True)
        ptl_g, _ = ws_m.forward_actor_packed(obs_pk, bs_cpu, h, z_packed=z_pk, use_bf16=False, map_summary=ms_pk)
        prv_g = ws_m.forward_critic_packed(obs_priv_pk, bs_cpu, hc, z_packed=z_pk, use_bf16=False, map_summary=ms_pk)
        loss = ptl_g.pow(2).mean() + prv_g.pow(2).mean()
        loss.backward()
        assert ws_m.actor_map_res is not None and ws_m.critic_map_res is not None
        self.assertGreater(float(ws_m.actor_map_res.fc2.weight.grad.norm().item()), 0.0)
        self.assertGreater(float(ws_m.actor_map_res.fc2.bias.grad.norm().item()), 0.0)
        self.assertGreater(float(ws_m.critic_map_res.fc2.weight.grad.norm().item()), 0.0)
        self.assertGreater(float(ws_m.critic_map_res.fc2.bias.grad.norm().item()), 0.0)

        # Pure BF16 shape/dtype compatibility (including 3D (T, B, 48) on residual module)
        ws_bf16 = V5DFAGruPolicy(obs_dim=V5_OBS_DIM, map_summary_dim=48).to(dtype=torch.bfloat16).eval()
        with torch.no_grad():
            ms_3d = torch.randn(3, 4, 48, dtype=torch.bfloat16)
            assert ws_bf16.actor_map_res is not None
            d3 = ws_bf16.actor_map_res(ms_3d)
            self.assertEqual(tuple(d3.shape), (3, 4, ws_bf16.hidden))
            self.assertEqual(d3.dtype, torch.bfloat16)
            tl_bf, _, _ = ws_bf16.forward_actor_step(
                torch.randn(4, V5_OBS_DIM, dtype=torch.bfloat16),
                ws_bf16.init_hidden(4, dev, dtype=torch.bfloat16),
                map_summary=torch.randn(4, 48, dtype=torch.float32),
            )
            self.assertEqual(tl_bf.dtype, torch.bfloat16)
            self.assertTrue(torch.isfinite(tl_bf).all())

    def test_fail_fast_value_error_when_map_summary_none(self) -> None:
        dev = torch.device("cpu")
        m = V5DFAGruPolicy(obs_dim=V5_OBS_DIM, map_summary_dim=CAND_MAP_SUMMARY_DIM).to(dev).eval()
        B = 4
        obs = torch.randn(B, V5_OBS_DIM)
        h = m.init_hidden(B, dev)
        hc = m.init_critic_hidden(B, dev)
        bs_cpu = torch.tensor([B], dtype=torch.int64)

        with self.assertRaisesRegex(ValueError, "map_summary is required when map_summary_dim > 0"):
            m.forward_actor_step(obs, h, map_summary=None)
        with self.assertRaisesRegex(ValueError, "map_summary is required when map_summary_dim > 0"):
            m.forward_critic_step(obs, hc, map_summary=None)
        with self.assertRaisesRegex(ValueError, "map_summary is required when map_summary_dim > 0"):
            m.forward_actor_packed(obs, bs_cpu, h, map_summary=None)
        with self.assertRaisesRegex(ValueError, "map_summary is required when map_summary_dim > 0"):
            m.forward_critic_packed(obs, bs_cpu, hc, map_summary=None)

        tmask = torch.ones((B, V5_NUM_TYPES), dtype=torch.bool)
        pmask = torch.zeros((B, V5_NUM_PTR_TYPES), dtype=torch.int32)
        pbits = torch.ones((B, 3, 2), dtype=torch.int64)
        mids = torch.zeros((B,), dtype=torch.int64)
        aw = torch.ones((B,), dtype=torch.bool)
        b64 = _make_bit_masks_64(dev)
        b24 = _make_bit_masks_24(dev)
        b16 = _make_bit_masks_16(dev)
        dummy_keys = torch.zeros((1, 3, 128, m.ptr_dim), dtype=torch.float32)
        dummy_xy = torch.zeros((1, 3, 128, 2), dtype=torch.float32)

        with self.assertRaisesRegex(ValueError, "map_summary is required when map_summary_dim > 0"):
            act_v5_batch(
                model=m,
                env=None,  # type: ignore[arg-type]
                player_idx=0,
                env_indices_np=None,
                obs_actor_gpu=obs,
                obs_priv_gpu=obs,
                tmask_gpu=tmask,
                pmask_gpu=pmask,
                place_bits_gpu=pbits,
                map_ids_gpu=mids,
                awake_mask_gpu=aw,
                h=h,
                hc=hc,
                bit_masks_64=b64,
                bit_masks_24=b24,
                bit_masks_16=b16,
                oracle_static_keys=dummy_keys,
                oracle_cand_xy=dummy_xy,
                map_summaries=None,
            )

        with self.assertRaisesRegex(ValueError, "map_summary is required when map_summary_dim > 0"):
            _v5_oracle_step_static(
                model=m,
                obs_act=obs,
                obs_priv=obs,
                tmask=tmask,
                pmask=pmask,
                place_bits=pbits,
                map_ids=mids,
                awake_mask=aw,
                h=h.clone(),
                hc=hc.clone(),
                z=None,
                oracle_static_keys=dummy_keys,
                oracle_cand_xy=dummy_xy,
                bit_masks_64=b64,
                bit_masks_24=b24,
                compute_logp=True,
                amp_dtype=torch.float32,
                map_summaries=None,
            )

    def test_mixed_pfsp_load_sd_inplace_rotation_zeroes_stale_weights(self) -> None:
        self.assertTrue(R13_GEN_CKPT.is_file(), f"Missing baseline checkpoint: {R13_GEN_CKPT}")
        dev = torch.device("cpu")
        legacy_m, _ = load_v5_model(str(R13_GEN_CKPT), dev, allow_hash_mismatch=True)
        legacy_m.eval()
        legacy_sd = {k: v.clone() for k, v in legacy_m.state_dict().items()}

        # Build a 48-dim opponent slot and load NON-ZERO 48-dim weights first
        opp_slot = V5DFAGruPolicy(
            obs_dim=legacy_m.obs_dim,
            num_types=legacy_m.num_types,
            spatial_arch=legacy_m.spatial_arch,
            z_dim=legacy_m.z_dim,
            hidden=legacy_m.hidden,
            gru_dim=legacy_m.gru_dim,
            ptr_dim=legacy_m.ptr_dim,
            has_ep_locked_feature=legacy_m.has_ep_locked_feature,
            map_summary_dim=CAND_MAP_SUMMARY_DIM,
        ).to(dev).eval()
        r14_sd = {k: v.clone() for k, v in opp_slot.state_dict().items()}
        for k in legacy_sd:
            r14_sd[k] = legacy_sd[k].clone()
        torch.manual_seed(99)
        r14_sd["actor_map_res.fc2.weight"] = torch.randn_like(r14_sd["actor_map_res.fc2.weight"]) * 0.25
        r14_sd["actor_map_res.fc2.bias"] = torch.randn_like(r14_sd["actor_map_res.fc2.bias"]) * 0.25
        r14_sd["critic_map_res.fc2.weight"] = torch.randn_like(r14_sd["critic_map_res.fc2.weight"]) * 0.25
        r14_sd["critic_map_res.fc2.bias"] = torch.randn_like(r14_sd["critic_map_res.fc2.bias"]) * 0.25

        _load_sd_inplace(opp_slot, r14_sd)
        assert opp_slot.actor_map_res is not None and opp_slot.critic_map_res is not None
        self.assertGreater(float(opp_slot.actor_map_res.fc2.weight.abs().max().item()), 0.1)

        obs = torch.randn(4, legacy_m.obs_dim)
        h = torch.randn(1, 4, legacy_m.gru_dim)
        hc = torch.randn(1, 4, legacy_m.gru_dim)
        ms = torch.randn(4, CAND_MAP_SUMMARY_DIM)
        with torch.no_grad():
            tl_r14, _, _ = opp_slot.forward_actor_step(obs, h, map_summary=ms)
            tl_leg, _, _ = legacy_m.forward_actor_step(obs, h)
            self.assertGreater(float((tl_r14 - tl_leg).abs().max().item()), 1e-3)

        # Rotate in-place to legacy 0-dim r13_s1_gen state_dict
        _load_sd_inplace(opp_slot, legacy_sd)
        self.assertEqual(float(opp_slot.actor_map_res.fc2.weight.abs().max().item()), 0.0)
        self.assertEqual(float(opp_slot.actor_map_res.fc2.bias.abs().max().item()), 0.0)
        self.assertEqual(float(opp_slot.critic_map_res.fc2.weight.abs().max().item()), 0.0)
        self.assertEqual(float(opp_slot.critic_map_res.fc2.bias.abs().max().item()), 0.0)

        with torch.no_grad():
            tl_rot, ho_rot, hn_rot = opp_slot.forward_actor_step(obs, h, map_summary=ms)
            rv_rot, hcn_rot = opp_slot.forward_critic_step(obs, hc, map_summary=ms)
            tl_base, ho_base, hn_base = legacy_m.forward_actor_step(obs, h)
            rv_base, hcn_base = legacy_m.forward_critic_step(obs, hc)

            self.assertEqual(float((tl_rot - tl_base).abs().max().item()), 0.0)
            self.assertEqual(float((ho_rot - ho_base).abs().max().item()), 0.0)
            self.assertEqual(float((hn_rot - hn_base).abs().max().item()), 0.0)
            self.assertEqual(float((rv_rot - rv_base).abs().max().item()), 0.0)
            self.assertEqual(float((hcn_rot - hcn_base).abs().max().item()), 0.0)

    def test_zero_leakage_blocks_ood25_maps_unless_allow_held_out_set(self) -> None:
        for held_out_map in ("data/maps/bloon_circles.toml", "data/maps/battle_park.toml"):
            args = parse_args(["--map-paths", "data/maps/offside.toml", held_out_map, "--updates", "1"])
            self.assertFalse(args.allow_held_out_maps)
            with self.assertRaisesRegex(ValueError, "Zero-leakage violation"):
                run_v5_training(args)

        # With --allow-held-out-maps, leakage check passes (mock VecOffsideEnv to stop right after check)
        args_override = parse_args(
            ["--map-paths", "data/maps/offside.toml", "data/maps/bloon_circles.toml", "--allow-held-out-maps"]
        )
        self.assertTrue(args_override.allow_held_out_maps)
        sentinel = RuntimeError("passed_zero_leakage_guard")
        with mock.patch("rl.train_v5.btdb_env.VecOffsideEnv", side_effect=sentinel):
            with self.assertRaisesRegex(RuntimeError, "passed_zero_leakage_guard"):
                run_v5_training(args_override)

    def test_save_and_load_v5_checkpoint_roundtrip_and_fallback_inference(self) -> None:
        dev = torch.device("cpu")
        torch.manual_seed(1234)
        m = V5DFAGruPolicy(obs_dim=V5_OBS_DIM, map_summary_dim=CAND_MAP_SUMMARY_DIM).to(dev)
        assert m.actor_map_res is not None and m.critic_map_res is not None
        with torch.no_grad():
            m.actor_map_res.fc2.weight.normal_(0.0, 0.05)
            m.actor_map_res.fc2.bias.normal_(0.0, 0.02)
            m.critic_map_res.fc2.weight.normal_(0.0, 0.05)
            m.critic_map_res.fc2.bias.normal_(0.0, 0.02)
        m.eval()

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "r14_roundtrip.pt")
            save_v5_checkpoint(ckpt_path, m, None, None, update=7, total_steps=700, sim_hash="deadbeef")

            raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.assertEqual(raw["map_summary_dim"], 48)
            self.assertEqual(raw["map_summary_bottleneck"], 0)
            self.assertIs(raw["map_summary_layernorm"], False)

            loaded, ck = load_v5_model(ckpt_path, dev, expected_sim_hash="deadbeef")
            loaded.eval()
            self.assertEqual(loaded.map_summary_dim, 48)
            self.assertEqual(ck["map_summary_dim"], 48)

            obs = torch.randn(3, V5_OBS_DIM)
            h = torch.randn(1, 3, m.gru_dim)
            hc = torch.randn(1, 3, m.gru_dim)
            ms = torch.randn(3, 48)
            with torch.no_grad():
                tl1, ho1, _ = m.forward_actor_step(obs, h, map_summary=ms)
                tl2, ho2, _ = loaded.forward_actor_step(obs, h, map_summary=ms)
                rv1, _ = m.forward_critic_step(obs, hc, map_summary=ms)
                rv2, _ = loaded.forward_critic_step(obs, hc, map_summary=ms)
                self.assertEqual(float((tl1 - tl2).abs().max().item()), 0.0)
                self.assertEqual(float((ho1 - ho2).abs().max().item()), 0.0)
                self.assertEqual(float((rv1 - rv2).abs().max().item()), 0.0)

            # Fallback inference when "map_summary_dim" key is absent from checkpoint metadata
            del raw["map_summary_dim"]
            ckpt_nokey = os.path.join(tmpdir, "r14_nokey.pt")
            torch.save(raw, ckpt_nokey)
            loaded_fb, _ = load_v5_model(ckpt_nokey, dev, expected_sim_hash="deadbeef")
            loaded_fb.eval()
            self.assertEqual(loaded_fb.map_summary_dim, 48)
            with torch.no_grad():
                tl3, _, _ = loaded_fb.forward_actor_step(obs, h, map_summary=ms)
                self.assertEqual(float((tl1 - tl3).abs().max().item()), 0.0)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required for RTX 5070 smoke test")
class TestR14TrainV5MapSummaryGPUSmoke(unittest.TestCase):
    """Fast 3-update GPU smoke test proving CUDA-Graph capture, mixed 0-dim PFSP, non-zero grads, and zero NaNs."""

    def test_gpu_3_update_smoke_cuda_graph_mixed_pfsp_and_nonzero_map_res_update(self) -> None:
        self.assertTrue(R13_GEN_CKPT.is_file(), f"Missing baseline checkpoint: {R13_GEN_CKPT}")
        tmpdir = tempfile.mkdtemp(prefix="r14_train_v5_smoke_")
        runs_dir = REPO_ROOT / "logs" / "runs"
        before_runs = set(runs_dir.glob("r14_map_summary_smoke_*.json")) if runs_dir.is_dir() else set()
        try:
            save_dir = Path(tmpdir) / "run_r14"
            league_dir = Path(tmpdir) / "league_0dim"
            league_dir.mkdir(parents=True, exist_ok=True)
            # Seed a legacy 0-dim PFSP league opponent alongside the 48-dim learner!
            shutil.copy2(R13_GEN_CKPT, league_dir / "r13_s1_gen.pt")

            grad_norms: list[float] = []
            orig_clip = torch.nn.utils.clip_grad_norm_

            def _record_map_res_grad_norm(parameters, max_norm, *a, **kw):
                params_list = list(parameters)
                for p in params_list:
                    if p.shape == (512, 48) and p.grad is not None:
                        grad_norms.append(float(p.grad.detach().float().norm().item()))
                return orig_clip(params_list, max_norm, *a, **kw)

            args = parse_args(
                [
                    "--data-dir",
                    DATA_DIR,
                    "--map-paths",
                    OFFSIDE_TOML,
                    ROADBLOCK_TOML,
                    "--save-dir",
                    str(save_dir),
                    "--run-name",
                    "r14_map_summary_smoke",
                    "--init-ckpt",
                    str(R13_GEN_CKPT),
                    "--league-dir",
                    str(league_dir),
                    "--league-frac",
                    "0.5",
                    "--map-summary-dim",
                    "48",
                    "--num-envs",
                    "64",
                    "--rollout-steps",
                    "32",
                    "--minibatches",
                    "4",
                    "--ppo-epochs",
                    "2",
                    "--updates",
                    "3",
                    "--mode",
                    "28",
                    "--no-dual-selfplay",
                    "--sim2real",
                    "--log-every",
                    "1",
                    "--save-every",
                    "3",
                    "--allow-hash-mismatch",
                    "--seed",
                    "1400",
                ]
            )
            with mock.patch("torch.nn.utils.clip_grad_norm_", side_effect=_record_map_res_grad_norm):
                run_v5_training(args)

            latest_pt = save_dir / "latest.pt"
            self.assertTrue(latest_pt.is_file(), "Expected latest.pt checkpoint after 3 updates")
            ckpt = torch.load(str(latest_pt), map_location="cpu", weights_only=False)
            self.assertEqual(ckpt["map_summary_dim"], 48)
            self.assertEqual(ckpt["map_summary_bottleneck"], 0)
            self.assertIs(ckpt["map_summary_layernorm"], False)
            self.assertEqual(ckpt["update"], 3)

            sd = ckpt["model"]
            # Zero NaNs/Infs across all parameters
            for k, v in sd.items():
                self.assertTrue(torch.isfinite(v).all().item(), f"Non-finite values in parameter {k}")

            # Verify non-zero actor_map_res.fc2.weight gradient norm AND updated parameter norm after 3 updates
            self.assertGreater(len(grad_norms), 0, "Expected recorded map_res grad norms during PPO updates")
            self.assertTrue(all(np.isfinite(g) for g in grad_norms), f"Non-finite grad norms: {grad_norms}")
            self.assertGreater(max(grad_norms), 0.0, "Expected non-zero map_res grad norm during 3 updates")
            actor_w_norm = float(sd["actor_map_res.fc2.weight"].float().norm().item())
            critic_w_norm = float(sd["critic_map_res.fc2.weight"].float().norm().item())
            self.assertGreater(actor_w_norm, 0.0, "actor_map_res.fc2.weight remained zero after 3 PPO updates!")
            self.assertGreater(critic_w_norm, 0.0, "critic_map_res.fc2.weight remained zero after 3 PPO updates!")

            # Verify auto-promote (map_summary_dim=0 CLI + 48-dim --init-ckpt + --resume) succeeds cleanly
            resume_dir = Path(tmpdir) / "run_r14_resume"
            args_resume = parse_args(
                [
                    "--data-dir",
                    DATA_DIR,
                    "--map-paths",
                    OFFSIDE_TOML,
                    ROADBLOCK_TOML,
                    "--save-dir",
                    str(resume_dir),
                    "--run-name",
                    "r14_map_summary_smoke",
                    "--init-ckpt",
                    str(latest_pt),
                    "--resume",
                    "--map-summary-dim",
                    "0",
                    "--num-envs",
                    "16",
                    "--rollout-steps",
                    "16",
                    "--minibatches",
                    "2",
                    "--ppo-epochs",
                    "1",
                    "--updates",
                    "1",
                    "--mode",
                    "28",
                    "--no-dual-selfplay",
                    "--sim2real",
                    "--log-every",
                    "1",
                    "--save-every",
                    "1",
                    "--allow-hash-mismatch",
                    "--seed",
                    "1401",
                ]
            )
            run_v5_training(args_resume)
            resumed_ckpt = torch.load(str(resume_dir / "latest.pt"), map_location="cpu", weights_only=False)
            self.assertEqual(resumed_ckpt["map_summary_dim"], 48)
            self.assertEqual(resumed_ckpt["update"], 4)

            # Verify saved 48-dim checkpoint reloads cleanly and runs CUDA autocast forward pass with zero NaNs
            loaded, _ = load_v5_model(str(latest_pt), torch.device("cuda"), allow_hash_mismatch=True)
            loaded.eval()
            self.assertEqual(loaded.map_summary_dim, 48)
            ms_gpu = _build_real_map_summaries([OFFSIDE_TOML, ROADBLOCK_TOML], torch.device("cuda"), torch.bfloat16)
            obs_gpu = torch.randn(4, loaded.obs_dim, device="cuda", dtype=torch.bfloat16)
            h_gpu = loaded.init_hidden(4, torch.device("cuda"), dtype=torch.bfloat16)
            hc_gpu = loaded.init_critic_hidden(4, torch.device("cuda"), dtype=torch.bfloat16)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                tl_g, _, _ = loaded.forward_actor_step(obs_gpu, h_gpu, map_summary=ms_gpu[[0, 1, 0, 1]])
                rv_g, _ = loaded.forward_critic_step(obs_gpu, hc_gpu, map_summary=ms_gpu[[0, 1, 0, 1]])
            self.assertTrue(torch.isfinite(tl_g).all().item())
            self.assertTrue(torch.isfinite(rv_g).all().item())
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
            if runs_dir.is_dir():
                for fp in set(runs_dir.glob("r14_map_summary_smoke_*.json")) - before_runs:
                    try:
                        fp.unlink()
                    except OSError:
                        pass


if __name__ == "__main__":
    unittest.main()
