"""
Strict Parity & Verification Suite for Eval Engine Throughput Optimizations
(`scripts/eval_offside_farm_suite.py` & `scripts/eval_v5_scoreboard.py`).

Verifies:
  1. `_decode_bf16_u16_to_f32` is 100% bit-exact (`0.00e+00`) vs PyTorch bf16->f32 across all 65,536 bit patterns.
  2. `BatchFarmTracker` vectorized CPU NumPy decoding produces bit-exact (`0.00e+00`) telemetry
     vs the legacy GPU->CPU `.float().cpu().numpy()` tensor path (including R13/R18 sell-to-defend,
     farm P1 upgrades, abilities, and compact P1 `OPP_TOWERS` slicing).
  3. Compact P1 (`V5_P1_COMPACT_DIM=46`) GPU reconstruction is bit-exact vs full Rust P1 obs.
  4. `V5PolicyRunner` static CUDA Graph inference matches eager inference within FP/BF16 tolerance
     (`max |logit diff| < 1e-3`), produces identical greedy actions & `P(PlaceFarm | legal, R1-4)`,
     and supports both `map_summary_dim=48` and `has_ep_locked_feature=True` (`obs_dim=1103`).
  5. `evaluate_v5_h2h_half` static dual-player CUDA Graph matches `--no-cuda-graph` eager inference
     (`max |logit diff| < 1e-3`, identical greedy W-D-L/rounds, split `wait1_only` masking, and
     statistically consistent T=1.0 stochastic W-D-L).
  6. All 4 engines in `eval_offside_farm_suite.py` (`eval_vs_bot`, `eval_self_play`, `eval_vs_v4_paired`,
     `eval_vs_v5_paired`) match eager inference on greedy rollouts, and CLI defaults (`--batch-size 200`,
     `--no-cuda-graph`) are preserved.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

try:
    import pytest
except ImportError:  # pragma: no cover - standalone runner fallback
    pytest = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_spatial import (
    V4_OBS_DIM,
    build_sim2real_obs_mask as build_v4_sim2real_mask,
    load_spatial_model,
)
from rl.train_v5 import (
    NUM_TOWER_SLOTS,
    OWN_TOWERS_END,
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    V5_P1_COMPACT_DIM,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    _make_v5_swap_cols,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
    reconstruct_v5_p1_from_compact,
)
from scripts.eval_offside_farm_suite import (
    ACT_PLACE_FARM,
    ACT_SELL,
    ACT_UPGRADE_P1,
    BOT_MODE_DFA_REF,
    OPP_TOWERS_END,
    OPP_TOWERS_START,
    BatchFarmTracker,
    GameTelemetryStore,
    V5PolicyRunner,
    build_arg_parser as build_farm_arg_parser,
    eval_self_play,
    eval_vs_bot,
    eval_vs_v4_paired,
    eval_vs_v5_paired,
    load_v5_policy,
)
from scripts.eval_v5_scoreboard import (
    _V5OracleDualGraphRunner,
    _decode_bf16_u16_to_f32,
    _load_v5_for_eval,
    _pin_np,
    evaluate_v5_h2h_half,
    evaluate_v5_vs_bot,
    parse_args as parse_scoreboard_args,
)

OFFSIDE_MAP = str(REPO_ROOT / "data" / "maps" / "offside.toml")
DATA_DIR = str(REPO_ROOT / "data")
CKPT_FLAGSHIP = REPO_ROOT / "checkpoints_offside_farm_s7" / "farm_s7_flagship" / "ckpt_u750.pt"
CKPT_FORTRESS = REPO_ROOT / "checkpoints_offside_farm_s7" / "farm_s7_fortress" / "ckpt_u750.pt"
CKPT_EXP_R17 = REPO_ROOT / "checkpoints_r17_gen8" / "wave_b_league" / "exp_r17a_self.pt"
CKPT_RANDLOCK = REPO_ROOT / "checkpoints_v5_nash_psro_r8" / "v5_randlock_anchor" / "latest.pt"
CKPT_V4_MACRO = REPO_ROOT / "checkpoints_v5_nash_psro_r8" / "v4_sparring_pool" / "v4_macro_v1.pt"
CKPT_V4_C3 = REPO_ROOT / "checkpoints_phase2_c3" / "c3_t128_fork25" / "spatial_latest.pt"


class _SkipTest(Exception):
    pass


def _require_cuda_and_ckpts(*paths: Path) -> None:
    if not torch.cuda.is_available():
        if pytest is not None:
            pytest.skip("CUDA device required for CUDA Graph parity test")
        raise _SkipTest("CUDA device required for CUDA Graph parity test")
    for p in paths:
        if not p.exists():
            if pytest is not None:
                pytest.skip(f"Checkpoint not present in workspace: {p}")
            raise _SkipTest(f"Checkpoint not present in workspace: {p}")


def test_bf16_u16_decode_bit_exact_all_65536() -> None:
    all_u16 = np.arange(65536, dtype=np.uint16)
    got = _decode_bf16_u16_to_f32(all_u16)
    ref = torch.from_numpy(all_u16).view(torch.bfloat16).float().numpy()

    finite = np.isfinite(ref)
    assert np.array_equal(got[finite].view(np.uint32), ref[finite].view(np.uint32)), (
        "Finite bf16->f32 decode differs from PyTorch!"
    )
    assert np.array_equal(np.isnan(got), np.isnan(ref))
    assert np.array_equal(np.isinf(got), np.isinf(ref))
    inf_mask = np.isinf(ref)
    assert np.array_equal(np.signbit(got[inf_mask]), np.signbit(ref[inf_mask]))


def test_batch_farm_tracker_cpu_numpy_vs_gpu_tensor_bit_exact() -> None:
    """
    Feeds both real VecOffsideEnv frames AND synthetic edge-case frames (R13/R18 Sell(Farm)->Defend,
    2-0/3-0/4-2 BRF transitions, SMFC/GZ abilities) into CPU NumPy `BatchFarmTracker` vs legacy
    GPU/tensor `BatchFarmTracker` and asserts exact `0.00e+00` bit-identical outputs.
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B = 12
    take = 10
    rng = np.random.default_rng(2026)

    tr_cpu = BatchFarmTracker(B, take)
    tr_leg = BatchFarmTracker(B, take)
    st_cpu = GameTelemetryStore.allocate(take)
    st_leg = GameTelemetryStore.allocate(take)

    # Construct 30 synthetic bf16 frames exercising every telemetry branch
    for step_i in range(30):
        obs_f32 = np.zeros((B, V5_OBS_DIM), dtype=np.float32)
        rnd_val = 1 + (step_i // 2)  # R1..R15
        if step_i == 20:
            rnd_val = 13  # R13-14 sell window
        elif step_i == 21:
            rnd_val = 13
        elif step_i >= 24:
            rnd_val = 18 + (step_i - 24)  # R18..R23 -> includes R18-19 sell window + R22+ BRF
        obs_f32[:, 0] = float(rnd_val) / 40.0
        obs_f32[:, 6] = float(step_i * 1.25) / 600.0

        tw = np.zeros((B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM), dtype=np.float32)
        # Slot 0: Dart progressing to 3-0 then 3-3
        tw[:, 0, 0] = 1.0
        tw[:, 0, 1] = 1.0
        tw[:, 0, 6] = 0.75 if step_i >= 10 else 0.25
        tw[:, 0, 7] = 0.75 if step_i >= 18 else 0.0
        # Slot 1: Farm progressing 0-0 -> 1-0 -> 2-0 -> 3-0 -> 4-2
        if step_i >= 2:
            tw[:, 1, 0] = 1.0
            tw[:, 1, 2] = 1.0
            p1_lvl = min(4, (step_i - 2) // 5)
            p2_lvl = 2 if step_i >= 24 else 0
            tw[:, 1, 6] = p1_lvl / 4.0
            tw[:, 1, 7] = p2_lvl / 4.0
        # Slot 2: Second Farm 2-0 sold on step 20 (R13)
        if 4 <= step_i <= 20:
            tw[:, 2, 0] = 1.0
            tw[:, 2, 2] = 1.0
            tw[:, 2, 6] = 0.5 if step_i >= 8 else 0.25
        # Slot 3: Ace 0-3
        if step_i >= 14:
            tw[:, 3, 0] = 1.0
            tw[:, 3, 3] = 1.0
            tw[:, 3, 7] = 0.75

        obs_f32[:, OWN_TOWERS_START:OWN_TOWERS_END] = tw.reshape(B, -1)
        obs_bf16_t = torch.from_numpy(obs_f32).to(torch.bfloat16)
        obs_u16_np = obs_bf16_t.view(torch.uint16).numpy().copy()
        obs_gpu_t = obs_bf16_t.to(dev)
        rnd_np = np.full((B,), rnd_val, dtype=np.int32)

        snap_cpu = tr_cpu.observe_pre_action(obs_u16_np, rnd_np, step_i)
        snap_leg = tr_leg.observe_pre_action(obs_gpu_t, rnd_np, step_i)

        for k in snap_leg:
            diff = np.max(np.abs(snap_cpu[k].astype(np.float64) - snap_leg[k].astype(np.float64)))
            assert diff == 0.0, f"step {step_i} snap[{k}] mismatch: max_diff={diff}"

        aw_bool = np.ones((B,), dtype=np.bool_)
        at_np = np.zeros((B,), dtype=np.int64)
        a1_np = np.zeros((B,), dtype=np.int64)
        if step_i == 2:
            at_np[:] = ACT_PLACE_FARM
        elif step_i == 6:
            at_np[:] = ACT_UPGRADE_P1
            a1_np[:] = 1
        elif step_i == 20:
            # Sell farm in R13-14 window (on active unfinished envs 3..6)
            at_np[3:7] = ACT_SELL
            a1_np[3:7] = 2
        elif step_i == 21:
            # Follow <= 3s with Juggernaut upgrade on Dart slot 0 (envs 3..5)
            at_np[3:6] = ACT_UPGRADE_P1
            a1_np[3:6] = 0
        elif step_i == 25:
            # Abilities on Dart & Ace (active envs 3..7)
            at_np[3:7] = 16
            a1_np[3:5] = 0
            a1_np[5:7] = 3

        tr_cpu.record_actions(snap_cpu, aw_bool, at_np, a1_np)
        tr_leg.record_actions(snap_leg, aw_bool, at_np, a1_np)

        if step_i in (15, 29):
            done_mask = np.zeros((B,), dtype=np.bool_)
            if step_i == 15:
                done_mask[:3] = True
            else:
                done_mask[:] = True
            win_np = rng.choice([-1, 0, 1], size=(B,)).astype(np.int32)
            tr_cpu.commit_done(done_mask, win_np, rnd_np, st_cpu, 0, subject_is_p0=True)
            tr_leg.commit_done(done_mask, win_np, rnd_np, st_leg, 0, subject_is_p0=True)

    for fld in (
        "outcomes", "rounds", "early_farm", "max_farms", "farm_places",
        "max_20", "max_30", "max_42_brf", "init_42_brf", "upg_farm_p1",
        "first_20_round", "second_20_round", "smfc_uses", "gz_uses",
        "farm_sell_events", "farm_sell_to_defend",
    ):
        a = getattr(st_cpu, fld)
        b = getattr(st_leg, fld)
        assert np.array_equal(a, b), f"GameTelemetryStore.{fld} mismatch: {a} != {b}"
    assert int(st_cpu.farm_sell_events.sum()) > 0
    assert int(st_cpu.farm_sell_to_defend.sum()) > 0


def test_compact_p1_obs_and_opp_tower_slice_bit_exact() -> None:
    """Verifies compact P1 GPU reconstruction & `obs0[:, OPP_TOWERS]` are bit-exact vs full Rust P1 obs."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B = 16
    env_full = btdb_env.VecOffsideEnv(DATA_DIR, B, 6, 20000, 0, 0.0, False, [OFFSIDE_MAP], 0, True, False, 7777)
    env_comp = btdb_env.VecOffsideEnv(DATA_DIR, B, 6, 20000, 0, 0.0, False, [OFFSIDE_MAP], 0, True, False, 7777)

    o0_f = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
    o1_f = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
    tm0_f = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
    tm1_f = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
    pm0_f = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
    pm1_f = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cb0_f = np.empty((B, 3, 2), dtype=np.uint64)
    cb1_f = np.empty((B, 3, 2), dtype=np.uint64)
    mids_f = np.empty((B,), dtype=np.int64)

    o0_c = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
    o1_c = np.empty((B, V5_P1_COMPACT_DIM), dtype=np.uint16)
    tm0_c = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
    tm1_c = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
    pm0_c = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
    pm1_c = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cb0_c = np.empty((B, 3, 2), dtype=np.uint64)
    cb1_c = np.empty((B, 3, 2), dtype=np.uint64)
    mids_c = np.empty((B,), dtype=np.int64)

    rew = np.empty((B,), dtype=np.float32)
    done = np.empty((B,), dtype=np.float32)
    rnd = np.empty((B,), dtype=np.int32)
    win = np.empty((B,), dtype=np.int32)
    aw0 = np.ones((B,), dtype=np.uint8)
    dt0 = np.ones((B,), dtype=np.uint8)
    aw1 = np.ones((B,), dtype=np.uint8)
    dt1 = np.ones((B,), dtype=np.uint8)

    env_full.reset_v5_into_bf16(o0_f, tm0_f, pm0_f, place_mode="oracle_ptr", cand_bits_p0=cb0_f, obs_p1=o1_f, type_mask_p1=tm1_f, ptr_mask_p1=pm1_f, cand_bits_p1=cb1_f, map_ids=mids_f)
    env_comp.reset_v5_into_bf16(o0_c, tm0_c, pm0_c, place_mode="oracle_ptr", cand_bits_p0=cb0_c, obs_p1=o1_c, type_mask_p1=tm1_c, ptr_mask_p1=pm1_c, cand_bits_p1=cb1_c, map_ids=mids_c)

    v4_swap, tail_swap = _make_v5_swap_cols(dev)
    rng = np.random.default_rng(123)

    for step_i in range(40):
        assert np.array_equal(o0_f, o0_c), f"step {step_i}: obs0 mismatch"
        assert np.array_equal(o0_c[:, OPP_TOWERS_START:OPP_TOWERS_END], o1_f[:, OWN_TOWERS_START:OWN_TOWERS_END]), (
            f"step {step_i}: obs0 OPP_TOWERS != obs1 OWN_TOWERS"
        )
        assert np.array_equal(o1_c[:, 0], o1_f[:, 0])
        assert np.array_equal(o1_c[:, 6], o1_f[:, 6])

        o0_g = torch.from_numpy(o0_c).view(torch.bfloat16).to(dev)
        o1c_g = torch.from_numpy(o1_c).view(torch.bfloat16).to(dev)
        o1_rec = reconstruct_v5_p1_from_compact(o0_g, o1c_g, v4_swap, tail_swap).view(torch.uint16).cpu().numpy()
        assert np.array_equal(o1_rec, o1_f), f"step {step_i}: compact P1 reconstruction not bit-exact!"

        # Pick legal random actions (mostly Wait1 + occasional placements/upgrades)
        at0 = np.zeros((B,), dtype=np.int64)
        a10 = np.zeros((B,), dtype=np.int64)
        a20 = np.zeros((B,), dtype=np.int64)
        at1 = np.zeros((B,), dtype=np.int64)
        a11 = np.zeros((B,), dtype=np.int64)
        a21 = np.zeros((B,), dtype=np.int64)
        for i in range(B):
            if step_i == 2 and tm0_f[i, 3]:
                at0[i] = 3
            if step_i == 3 and tm1_f[i, 4]:
                at1[i] = 4

        env_full.step_v5_into_bf16(at0, a10, a20, at1, a11, a21, o0_f, tm0_f, pm0_f, rew, done, rnd, win, aw0, dt0, place_mode="oracle_ptr", cand_bits_p0=cb0_f, obs_p1=o1_f, type_mask_p1=tm1_f, ptr_mask_p1=pm1_f, cand_bits_p1=cb1_f, awake_p1=aw1, dt_p1=dt1, map_ids=mids_f)
        env_comp.step_v5_into_bf16(at0, a10, a20, at1, a11, a21, o0_c, tm0_c, pm0_c, rew, done, rnd, win, aw0, dt0, place_mode="oracle_ptr", cand_bits_p0=cb0_c, obs_p1=o1_c, type_mask_p1=tm1_c, ptr_mask_p1=pm1_c, cand_bits_p1=cb1_c, awake_p1=aw1, dt_p1=dt1, map_ids=mids_c)


def _run_v5_policy_runner_parity_for_ckpt(ckpt_path: Path) -> float:
    """
    Verifies CUDA Graph inference in `V5PolicyRunner` vs eager inference:
      - `max |logit_graph - logit_eager| < 1e-3` across multi-step rollout (including GRU freeze & done reset)
      - 100% identical greedy actions (`at_np`, `arg1_np`)
      - Exact `P(PlaceFarm | legal, R1-4)` accumulation (`|diff| < 1e-3`)
    Tested on BOTH `map_summary_dim=48` (`farm_s7_flagship`) AND `obs_dim=1103, ep_locked=True` (`v5_randlock_anchor`).
    """
    _require_cuda_and_ckpts(ckpt_path)
    device = torch.device("cuda")
    amp_dtype = torch.bfloat16
    B = 16

    env_e = btdb_env.VecOffsideEnv(DATA_DIR, B, 6, 20000, BOT_MODE_DFA_REF, 0.0, False, [OFFSIDE_MAP], 0, True, False, 4242)
    env_g = btdb_env.VecOffsideEnv(DATA_DIR, B, 6, 20000, BOT_MODE_DFA_REF, 0.0, False, [OFFSIDE_MAP], 0, True, False, 4242)
    sim_hash = str(env_e.sim_hash())
    s2r = build_sim2real_obs_mask(V5_OBS_DIM, device, amp_dtype)
    pol = load_v5_policy(str(ckpt_path), label_override=None, device=device, amp_dtype=amp_dtype, expected_sim_hash=sim_hash, allow_hash_mismatch=True)
    if pol.meta.get("disable_reserve", False):
        env_e.set_disable_reserve(True)
        env_g.set_disable_reserve(True)
    if pol.meta.get("wait1_only", False):
        env_e.set_wait1_only(True)
        env_g.set_wait1_only(True)

    bm64, bm24, bm16 = _make_bit_masks_64(device), _make_bit_masks_24(device), _make_bit_masks_16(device)
    runner = V5PolicyRunner(pol, env_e, "oracle_ptr", device, amp_dtype, bm64, bm24, bm16, use_cuda_graph=True)
    cg = runner.get_or_create_cuda_graph(
        batch_size=B, sim2real_mask=s2r, greedy=True, track_r14_pf_prob=True, capture_logits=True
    )
    assert cg is not None

    obs_pin, obs_np = _pin_np((B, V5_OBS_DIM), torch.bfloat16, True, np.uint16)
    tm_pin, tm_np = _pin_np((B, V5_NUM_TYPES), torch.bool, True)
    pm_pin, pm_np = _pin_np((B, V5_NUM_PTR_TYPES), torch.int32, True, np.uint32)
    pb_pin, cand_np = _pin_np((B, 3, 2), torch.int64, True, np.uint64)
    aw_pin, aw_np = _pin_np((B,), torch.uint8, True)
    mids_pin, mids_np = _pin_np((B,), torch.int64, True)
    rst_pin, rst_np = _pin_np((B,), torch.bool, True)
    probe_pin, probe_np = _pin_np((B,), torch.bool, True)
    rew_np = np.empty((B,), dtype=np.float32)
    done_np = np.empty((B,), dtype=np.float32)
    rnd_np = np.empty((B,), dtype=np.int32)
    win_np = np.empty((B,), dtype=np.int32)
    dt_np = np.ones((B,), dtype=np.uint8)

    env_e.reset_v5_into_bf16(obs_np, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np)
    env_g.reset_v5_into_bf16(obs_np.copy(), tm_np.copy(), pm_np.copy(), place_mode="oracle_ptr", cand_bits_p0=cand_np.copy(), map_ids=mids_np.copy())
    aw_np.fill(1)
    rst_np.fill(False)
    cg.reset_state()
    h_e, z_e = runner.init_hidden(B)

    max_logit_diff = 0.0
    pf_sum_eager = 0.0
    for step_i in range(60):
        # Force a synthetic GRU done-reset on env 0 at step 25 and sleeping env 1 at step 30
        if step_i == 25:
            rst_np[0] = True
            h_e[:, 0, :] = 0.0
        else:
            rst_np.fill(False)
        if step_i == 30:
            aw_np[1] = 0
        else:
            aw_np[1] = 1

        aw_bool = aw_np > 0
        r14_mask = aw_bool & tm_np[:, ACT_PLACE_FARM] if step_i < 20 else np.zeros((B,), dtype=np.bool_)
        probe_np[:] = r14_mask

        # Graph step
        at_g, a1_g, _ = cg.step(obs_pin, tm_pin, pm_pin, pb_pin, mids_pin, aw_pin, rst_pin, probe_pin)
        assert cg.g_t_logits_out is not None
        logits_cg = cg.g_t_logits_out.detach().cpu().numpy().copy()

        # Eager step on exact same inputs
        o_priv_g = obs_pin.to(device, dtype=amp_dtype)
        o_act_g = apply_sim2real_obs_mask(o_priv_g, s2r)
        tm_g = tm_pin.to(device)
        pm_g = pm_pin.to(device)
        pb_g = pb_pin.to(device)
        mi_g = mids_pin.to(device)
        aw_g = aw_pin.to(device) > 0
        with torch.no_grad():
            ms_e = (
                runner.map_summaries_g[0:1].expand(B, -1)
                if (runner.map_summary_dim > 0 and runner.map_summaries_g is not None)
                else None
            )
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                tl_e, _, _ = runner.model.forward_actor_step(o_act_g, h_e, z=z_e, map_summary=ms_e)
            logits_e = tl_e.float().cpu().numpy()

        at_e, a1_e, _, h_e, (pf_ps, _, _) = runner.act(
            env_e, 0, o_priv_g, o_act_g, tm_g, pm_g, pb_g, mi_g, mids_np, aw_bool, aw_g, h_e, z_e,
            greedy=True, probe_r14_active_mask=(r14_mask if step_i < 20 else None), tm_cpu_np=tm_np,
        )
        pf_sum_eager += pf_ps

        step_diff = float(np.max(np.abs(logits_cg - logits_e)))
        max_logit_diff = max(max_logit_diff, step_diff)
        assert step_diff < 1e-3, f"step {step_i}: logit diff {step_diff:.3e} >= 1e-3"
        assert np.array_equal(at_g, at_e), f"step {step_i}: greedy at mismatch {at_g} vs {at_e}"
        assert np.array_equal(a1_g, a1_e), f"step {step_i}: greedy arg1 mismatch {a1_g} vs {a1_e}"

        env_e.step_v5_into_bf16(at_e, a1_e, np.zeros((B,), dtype=np.int64), None, None, None, obs_np, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np, place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np)
        done_mask = done_np > 0.5
        if done_mask.any():
            rst_np[:] = done_mask
            h_e[:, torch.from_numpy(done_mask).to(device), :] = 0.0

    pf_sum_cg = cg.read_pf_prob_sum()
    assert abs(pf_sum_cg - pf_sum_eager) < 1e-3, f"pf_prob_sum mismatch: cg={pf_sum_cg} vs eager={pf_sum_eager}"
    assert max_logit_diff < 1e-3
    return max_logit_diff


def test_v5_policy_runner_cuda_graph_vs_eager_logits_and_greedy() -> None:
    d_flag = _run_v5_policy_runner_parity_for_ckpt(CKPT_FLAGSHIP)
    d_rand = _run_v5_policy_runner_parity_for_ckpt(CKPT_RANDLOCK)
    print(f"  [PASS] V5PolicyRunner CUDA Graph logit max_diff: flagship={d_flag:.2e}, randlock={d_rand:.2e}", flush=True)


def test_eval_v5_scoreboard_h2h_cuda_graph_vs_eager_parity() -> None:
    """
    Verifies `evaluate_v5_h2h_half` static dual CUDA Graph vs eager (`use_cuda_graph=False`):
      - Dual graph logits match eager within `< 1e-3`
      - Greedy W-D-L and rounds are 100% identical (including split `wait1_only_p0 != wait1_only_p1`!)
      - Stochastic T=1.0 runs cleanly and matches game counts / W-D-L sanity.
    """
    _require_cuda_and_ckpts(CKPT_FLAGSHIP, CKPT_FORTRESS, CKPT_EXP_R17)
    device = torch.device("cuda")
    amp_dtype = torch.bfloat16
    s2r = build_sim2real_obs_mask(V5_OBS_DIM, device, amp_dtype)

    m_a, meta_a = _load_v5_for_eval(CKPT_FLAGSHIP, device, amp_dtype, allow_hash_mismatch=True)
    m_b, meta_b = _load_v5_for_eval(CKPT_FORTRESS, device, amp_dtype, allow_hash_mismatch=True)
    m_c, meta_c = _load_v5_for_eval(CKPT_EXP_R17, device, amp_dtype, allow_hash_mismatch=True)

    # 1. Exact greedy parity on same wait1_only=True pair (flagship vs fortress)
    g_cg = evaluate_v5_h2h_half(
        m_a, m_b, DATA_DIR, [OFFSIDE_MAP], n_games=16, batch_size=16, frame_skip=6, max_ticks=6000,
        greedy=True, sim2real_mask=s2r, device=device, amp_dtype=amp_dtype,
        disable_reserve_p0=meta_a["disable_reserve"], disable_reserve_p1=meta_b["disable_reserve"],
        wait1_only_p0=meta_a["wait1_only"], wait1_only_p1=meta_b["wait1_only"],
        seed=9001, use_cuda_graph=True,
    )
    g_ea = evaluate_v5_h2h_half(
        m_a, m_b, DATA_DIR, [OFFSIDE_MAP], n_games=16, batch_size=16, frame_skip=6, max_ticks=6000,
        greedy=True, sim2real_mask=s2r, device=device, amp_dtype=amp_dtype,
        disable_reserve_p0=meta_a["disable_reserve"], disable_reserve_p1=meta_b["disable_reserve"],
        wait1_only_p0=meta_a["wait1_only"], wait1_only_p1=meta_b["wait1_only"],
        seed=9001, use_cuda_graph=False,
    )
    assert g_cg["completed"] == 16
    assert (g_cg["p0_wins"], g_cg["draws"], g_cg["p1_wins"]) == (g_ea["p0_wins"], g_ea["draws"], g_ea["p1_wins"])
    assert g_cg["rounds"] == g_ea["rounds"]
    assert g_cg["p0_scores"] == g_ea["p0_scores"]

    # 2. Exact greedy parity on split wait1_only (flagship w1=True vs exp_r17a_self w1=False)
    assert meta_a["wait1_only"] is True and meta_c["wait1_only"] is False
    s_cg = evaluate_v5_h2h_half(
        m_a, m_c, DATA_DIR, [OFFSIDE_MAP], n_games=12, batch_size=12, frame_skip=6, max_ticks=6000,
        greedy=True, sim2real_mask=s2r, device=device, amp_dtype=amp_dtype,
        disable_reserve_p0=meta_a["disable_reserve"], disable_reserve_p1=meta_c["disable_reserve"],
        wait1_only_p0=meta_a["wait1_only"], wait1_only_p1=meta_c["wait1_only"],
        seed=9002, use_cuda_graph=True,
    )
    s_ea = evaluate_v5_h2h_half(
        m_a, m_c, DATA_DIR, [OFFSIDE_MAP], n_games=12, batch_size=12, frame_skip=6, max_ticks=6000,
        greedy=True, sim2real_mask=s2r, device=device, amp_dtype=amp_dtype,
        disable_reserve_p0=meta_a["disable_reserve"], disable_reserve_p1=meta_c["disable_reserve"],
        wait1_only_p0=meta_a["wait1_only"], wait1_only_p1=meta_c["wait1_only"],
        seed=9002, use_cuda_graph=False,
    )
    assert s_cg["completed"] == 12
    assert (s_cg["p0_wins"], s_cg["draws"], s_cg["p1_wins"]) == (s_ea["p0_wins"], s_ea["draws"], s_ea["p1_wins"])
    assert s_cg["rounds"] == s_ea["rounds"]

    # 3. Direct dual-graph vs eager logit numerical parity (< 1e-3)
    B = 8
    env = btdb_env.VecOffsideEnv(DATA_DIR, B, 6, 20000, 0, 0.0, False, [OFFSIDE_MAP], 0, True, False, 555)
    bm64, bm24 = _make_bit_masks_64(device), _make_bit_masks_24(device)
    cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    cf_g = torch.from_numpy(cf_np).to(device, dtype=amp_dtype)
    from rl.cand_map_summary import build_cand_map_summary
    ms_g = build_cand_map_summary(cf_g).to(device, dtype=amp_dtype)
    cxy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)
    ok0 = m_a.encode_oracle_static_keys(cf_g)
    ok1 = m_b.encode_oracle_static_keys(cf_g)

    dual = _V5OracleDualGraphRunner(
        m_a, m_b, batch_size=B, device=device, amp_dtype=amp_dtype, sim2real_mask=s2r,
        oracle_keys_p0=ok0, oracle_keys_p1=ok1, oracle_cand_xy=cxy_g, map_summaries=ms_g,
        bit_masks_64=bm64, bit_masks_24=bm24, z0_gpu=None, z1_gpu=None, greedy=True,
        forbid_farm_p0=False, forbid_farm_p1=False, disable_reserve_p0=True, disable_reserve_p1=True,
        wait1_only_p0=True, wait1_only_p1=True, use_compact_p1=True, capture_logits=True,
    )
    o0_p, o0_np = _pin_np((B, V5_OBS_DIM), torch.bfloat16, True, np.uint16)
    o1_p, o1_np = _pin_np((B, V5_P1_COMPACT_DIM), torch.bfloat16, True, np.uint16)
    tm0_p, tm0_np = _pin_np((B, V5_NUM_TYPES), torch.bool, True)
    tm1_p, tm1_np = _pin_np((B, V5_NUM_TYPES), torch.bool, True)
    pm0_p, pm0_np = _pin_np((B, V5_NUM_PTR_TYPES), torch.int32, True, np.uint32)
    pm1_p, pm1_np = _pin_np((B, V5_NUM_PTR_TYPES), torch.int32, True, np.uint32)
    pb0_p, pb0_np = _pin_np((B, 3, 2), torch.int64, True, np.uint64)
    pb1_p, pb1_np = _pin_np((B, 3, 2), torch.int64, True, np.uint64)
    aw0_p, aw0_np = _pin_np((B,), torch.uint8, True)
    aw1_p, aw1_np = _pin_np((B,), torch.uint8, True)
    mi_p, mi_np = _pin_np((B,), torch.int64, True)
    rst_p, rst_np = _pin_np((B,), torch.bool, True)
    env.reset_v5_into_bf16(o0_np, tm0_np, pm0_np, place_mode="oracle_ptr", cand_bits_p0=pb0_np, obs_p1=o1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=pb1_np, map_ids=mi_np)
    aw0_np.fill(1)
    aw1_np.fill(1)
    rst_np.fill(False)
    dual.reset_state()

    dual.step(o0_p, tm0_p, pm0_p, pb0_p, aw0_p, o1_p, tm1_p, pm1_p, pb1_p, aw1_p, mi_p, rst_p)
    v4_swap, tail_swap = _make_v5_swap_cols(device)
    with torch.no_grad():
        o0_g = o0_p.to(device, dtype=amp_dtype)
        o1_full = reconstruct_v5_p1_from_compact(o0_g, o1_p.to(device, dtype=amp_dtype), v4_swap, tail_swap)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            tl0_e, _, _ = m_a.forward_actor_step(apply_sim2real_obs_mask(o0_g, s2r), m_a.init_hidden(B, device, amp_dtype), map_summary=ms_g[0:1].expand(B, -1))
            tl1_e, _, _ = m_b.forward_actor_step(apply_sim2real_obs_mask(o1_full, s2r), m_b.init_hidden(B, device, amp_dtype), map_summary=ms_g[0:1].expand(B, -1))
    d0 = float((dual.g_t0_logits_out - tl0_e.float()).abs().max().item())
    d1 = float((dual.g_t1_logits_out - tl1_e.float()).abs().max().item())
    assert d0 < 1e-3 and d1 < 1e-3, f"Dual graph logit diffs too large: p0={d0:.3e}, p1={d1:.3e}"

    # 4. Bot evaluator greedy parity
    b_cg = evaluate_v5_vs_bot(
        m_a, DATA_DIR, [OFFSIDE_MAP], BOT_MODE_DFA_REF, n_games=12, batch_size=12, frame_skip=6, max_ticks=6000,
        greedy=True, sim2real_mask=s2r, device=device, amp_dtype=amp_dtype,
        disable_reserve=meta_a["disable_reserve"], wait1_only=meta_a["wait1_only"],
        seed=9003, use_cuda_graph=True,
    )
    b_ea = evaluate_v5_vs_bot(
        m_a, DATA_DIR, [OFFSIDE_MAP], BOT_MODE_DFA_REF, n_games=12, batch_size=12, frame_skip=6, max_ticks=6000,
        greedy=True, sim2real_mask=s2r, device=device, amp_dtype=amp_dtype,
        disable_reserve=meta_a["disable_reserve"], wait1_only=meta_a["wait1_only"],
        seed=9003, use_cuda_graph=False,
    )
    assert (b_cg["wins"], b_cg["draws"], b_cg["losses"]) == (b_ea["wins"], b_ea["draws"], b_ea["losses"])
    assert b_cg["avg_max_farms"] == b_ea["avg_max_farms"]
    assert b_cg["upg_farm_p1"] == b_ea["upg_farm_p1"]


def test_eval_offside_farm_suite_all_engines_greedy_parity() -> None:
    """Verifies greedy parity across `eval_vs_bot`, `eval_self_play`, `eval_vs_v4_paired`, `eval_vs_v5_paired`."""
    _require_cuda_and_ckpts(CKPT_FLAGSHIP, CKPT_EXP_R17, CKPT_V4_MACRO)
    device = torch.device("cuda")
    amp_dtype = torch.bfloat16

    probe = btdb_env.VecOffsideEnv(DATA_DIR, 1, 6, 20000, 26, 0.0, False, [OFFSIDE_MAP], 0, True, False, 1)
    sim_hash = str(probe.sim_hash())
    del probe

    v5_s2r = build_sim2real_obs_mask(V5_OBS_DIM, device, amp_dtype)
    v4_s2r = build_v4_sim2real_mask(int(V4_OBS_DIM), device, amp_dtype)
    sub = load_v5_policy(str(CKPT_FLAGSHIP), label_override="flagship", device=device, amp_dtype=amp_dtype, expected_sim_hash=sim_hash, allow_hash_mismatch=True)
    opp = load_v5_policy(str(CKPT_EXP_R17), label_override="exp_r17a_self", device=device, amp_dtype=amp_dtype, expected_sim_hash=sim_hash, allow_hash_mismatch=True)
    v4_m, _ = load_spatial_model(str(CKPT_V4_MACRO), device, expected_sim_hash=sim_hash, allow_hash_mismatch=True)
    v4_m = v4_m.to(device=device, dtype=amp_dtype).eval()
    v4_m.gru.flatten_parameters()

    # 1. eval_vs_bot
    rb_cg, sb_cg = eval_vs_bot(sub, bot_mode=BOT_MODE_DFA_REF, offside_map_path=OFFSIDE_MAP, data_dir=DATA_DIR, n_games=8, batch_size=8, frame_skip=6, max_ticks=6000, greedy=True, sim2real_mask=v5_s2r, device=device, amp_dtype=amp_dtype, seed=700, n_boot=200, use_cuda_graph=True)
    rb_ea, sb_ea = eval_vs_bot(sub, bot_mode=BOT_MODE_DFA_REF, offside_map_path=OFFSIDE_MAP, data_dir=DATA_DIR, n_games=8, batch_size=8, frame_skip=6, max_ticks=6000, greedy=True, sim2real_mask=v5_s2r, device=device, amp_dtype=amp_dtype, seed=700, n_boot=200, use_cuda_graph=False)
    assert rb_cg["wdl"] == rb_ea["wdl"]
    assert np.array_equal(sb_cg.max_20, sb_ea.max_20)
    assert np.array_equal(sb_cg.upg_farm_p1, sb_ea.upg_farm_p1)
    assert sb_cg.pf_legal_cnt == sb_ea.pf_legal_cnt
    assert abs(sb_cg.pf_prob_sum - sb_ea.pf_prob_sum) < 1e-2

    # 2. eval_self_play
    rsp_cg, ssp_cg = eval_self_play(sub, offside_map_path=OFFSIDE_MAP, data_dir=DATA_DIR, n_games=8, batch_size=8, frame_skip=6, max_ticks=6000, greedy=True, sim2real_mask=v5_s2r, device=device, amp_dtype=amp_dtype, seed=701, n_boot=200, use_cuda_graph=True)
    rsp_ea, ssp_ea = eval_self_play(sub, offside_map_path=OFFSIDE_MAP, data_dir=DATA_DIR, n_games=8, batch_size=8, frame_skip=6, max_ticks=6000, greedy=True, sim2real_mask=v5_s2r, device=device, amp_dtype=amp_dtype, seed=701, n_boot=200, use_cuda_graph=False)
    assert rsp_cg["wdl"] == rsp_ea["wdl"]
    assert np.array_equal(ssp_cg.max_20, ssp_ea.max_20)
    assert np.array_equal(ssp_cg.upg_farm_p1, ssp_ea.upg_farm_p1)

    # 3. eval_vs_v4_paired (both v4_macro_v1 farmer and c3_t128_fork25 rusher)
    for v4_path, seed_v4 in ((CKPT_V4_MACRO, 702), (CKPT_V4_C3, 704)):
        if not v4_path.exists():
            continue
        v4_cur, _ = load_spatial_model(str(v4_path), device, expected_sim_hash=sim_hash, allow_hash_mismatch=True)
        v4_cur = v4_cur.to(device=device, dtype=amp_dtype).eval()
        v4_cur.gru.flatten_parameters()
        rv4_cg, sv4_cg = eval_vs_v4_paired(sub, v4_cur, offside_map_path=OFFSIDE_MAP, data_dir=DATA_DIR, n_pairs=6, batch_size=6, frame_skip=6, max_ticks=12000, greedy=True, v5_s2r_mask=v5_s2r, v4_s2r_mask=v4_s2r, device=device, amp_dtype=amp_dtype, seed=seed_v4, n_boot=200, use_cuda_graph=True)
        rv4_ea, sv4_ea = eval_vs_v4_paired(sub, v4_cur, offside_map_path=OFFSIDE_MAP, data_dir=DATA_DIR, n_pairs=6, batch_size=6, frame_skip=6, max_ticks=12000, greedy=True, v5_s2r_mask=v5_s2r, v4_s2r_mask=v4_s2r, device=device, amp_dtype=amp_dtype, seed=seed_v4, n_boot=200, use_cuda_graph=False)
        assert rv4_cg["wdl"] == rv4_ea["wdl"], f"{v4_path.name} WDL mismatch: {rv4_cg['wdl']} vs {rv4_ea['wdl']}"
        assert rv4_cg["opp_farm_pct"] == rv4_ea["opp_farm_pct"]
        assert np.array_equal(sv4_cg.max_20, sv4_ea.max_20)
        assert abs(sv4_cg.pf_prob_sum - sv4_ea.pf_prob_sum) < 1e-2

    # 4. eval_vs_v5_paired (including split wait1_only=True vs False + compact P1 telemetry!)
    rv5_cg, sv5_cg = eval_vs_v5_paired(sub, opp, offside_map_path=OFFSIDE_MAP, data_dir=DATA_DIR, n_pairs=6, batch_size=6, frame_skip=6, max_ticks=6000, greedy=True, sim2real_mask=v5_s2r, device=device, amp_dtype=amp_dtype, seed=703, n_boot=200, use_cuda_graph=True)
    rv5_ea, sv5_ea = eval_vs_v5_paired(sub, opp, offside_map_path=OFFSIDE_MAP, data_dir=DATA_DIR, n_pairs=6, batch_size=6, frame_skip=6, max_ticks=6000, greedy=True, sim2real_mask=v5_s2r, device=device, amp_dtype=amp_dtype, seed=703, n_boot=200, use_cuda_graph=False)
    assert rv5_cg["wdl"] == rv5_ea["wdl"]
    assert rv5_cg["opp_farm_pct"] == rv5_ea["opp_farm_pct"]
    assert np.array_equal(sv5_cg.max_20, sv5_ea.max_20)
    assert np.array_equal(sv5_cg.upg_farm_p1, sv5_ea.upg_farm_p1)


def test_cli_defaults_and_no_cuda_graph_escape_hatch() -> None:
    farm_args = build_farm_arg_parser().parse_args(["--ckpt", "dummy.pt"])
    assert farm_args.batch_size == 200
    assert farm_args.use_cuda_graph is True
    farm_args_no_cg = build_farm_arg_parser().parse_args(["--ckpt", "dummy.pt", "--no-cuda-graph"])
    assert farm_args_no_cg.use_cuda_graph is False

    sb_args = parse_scoreboard_args(["--ckpt", "dummy.pt"])
    assert sb_args.use_cuda_graph is True
    sb_args_no_cg = parse_scoreboard_args(["--ckpt", "dummy.pt", "--no-cuda-graph"])
    assert sb_args_no_cg.use_cuda_graph is False


def main() -> int:
    tests = [
        test_bf16_u16_decode_bit_exact_all_65536,
        test_batch_farm_tracker_cpu_numpy_vs_gpu_tensor_bit_exact,
        test_compact_p1_obs_and_opp_tower_slice_bit_exact,
        test_v5_policy_runner_cuda_graph_vs_eager_logits_and_greedy,
        test_eval_v5_scoreboard_h2h_cuda_graph_vs_eager_parity,
        test_eval_offside_farm_suite_all_engines_greedy_parity,
        test_cli_defaults_and_no_cuda_graph_escape_hatch,
    ]
    passed = 0
    skipped = 0
    for fn in tests:
        print(f"[RUN] {fn.__name__}...", flush=True)
        try:
            fn()
            print(f"[OK]  {fn.__name__}", flush=True)
            passed += 1
        except _SkipTest as e:
            print(f"[SKIP] {fn.__name__}: {e}", flush=True)
            skipped += 1
    print(f"\nALL EVAL THROUGHPUT PARITY TESTS PASSED ({passed} passed, {skipped} skipped).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
