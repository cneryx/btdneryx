"""
Stage-6.0A Rust & PyO3 Verification Suite (`tests/test_offside_farm_stage6_rust.py`).

Tests:
  1. Bit-exact Offside `sim_hash` invariance (`1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`).
  2. `DfaReferenceBot` (`mode=26`) audit:
       - 20g `DfaRef` vs `DfaRef`: ZERO `4-1`/`4-2` Juggernauts, ZERO `3-1`/`3-2` Spike-o-pults,
         ZERO sub-BRF Farm P2 (`<4-0` with `p2 > 0`).
       - 40g `exp_farm5_cross/latest.pt` vs `DfaRef`: ZERO `4-1`/`4-2` Juggernauts, ZERO `3-1`/`3-2`
         Spike-o-pults, ZERO sub-BRF Farm P2 on `DfaRef`, AND `DfaRef` WR >= 55%.
  3. `VecOffsideEnv.set_wait1_only_split(True, False)`:
       - Exact mask check at R1 initial awake state (`tm0[:, 1:3]` all False, `tm1[:, 1:3]` all True)
         plus Wait12 sleep/wake stepping with P0=Wait1 and P1=Wait12.
       - Real 20g CPU rollout of `farm_s5_wB` (`ckpt_u750.pt`, `wait1_only=True`) vs
         `r16_s6_counter_b.pt` (`wait1_only=False`) comparing buggy `set_wait1_only(True)` vs
         fixed `set_wait1_only_split(True, False)` (`farm_s5_wB` WR < 45% under fixed split).

Run on CPU with `CUDA_VISIBLE_DEVICES=""` and `RAYON_NUM_THREADS=4`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("RAYON_NUM_THREADS", "4")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_v5 import (
    NUM_TOWER_SLOTS,
    OWN_TOWERS_END,
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask as build_v5_sim2real_mask,
)
from scripts.eval_offside_farm_suite import (
    BOT_MODE_DFA_REF,
    V5PolicyRunner,
    load_v5_policy,
)

EXPECTED_OFFSIDE_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"
DATA_DIR = str(REPO_ROOT / "data")
OFFSIDE_MAP = str(REPO_ROOT / "data" / "maps" / "offside.toml")
OPP_TOWERS_START = OWN_TOWERS_END  # 508
OPP_TOWERS_END = OPP_TOWERS_START + NUM_TOWER_SLOTS * TOWER_FEAT_DIM  # 796

FRAME_SKIP = 6
MAX_TICKS = 36000


def _scan_towers_slice(
    obs_bf16_u16: np.ndarray,
    active_mask: np.ndarray,
    start_col: int,
    end_col: int,
) -> Dict[str, int]:
    """Scans a `(B, 24, 12)` tower block in raw bf16 obs for forbidden crosspaths & sanity counts."""
    if not active_mask.any():
        return {
            "jugg_p2": 0,
            "spike_p2": 0,
            "sub_brf_farm_p2": 0,
            "jugg_40": 0,
            "brf_p2": 0,
        }
    sub = obs_bf16_u16[active_mask, start_col:end_col]
    tw = (
        torch.from_numpy(sub)
        .view(torch.bfloat16)
        .float()
        .view(-1, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
        .numpy()
    )
    present = tw[..., 0] > 0.5
    is_dart = present & (tw[..., 1] > 0.5)
    is_farm = present & (tw[..., 2] > 0.5)
    p1 = np.rint(tw[..., 6] * 4.0).astype(np.int32)
    p2 = np.rint(tw[..., 7] * 4.0).astype(np.int32)

    return {
        "jugg_p2": int(np.sum(is_dart & (p1 >= 4) & (p2 > 0))),
        "spike_p2": int(np.sum(is_dart & (p1 == 3) & (p2 > 0))),
        "sub_brf_farm_p2": int(np.sum(is_farm & (p1 < 4) & (p2 > 0))),
        "jugg_40": int(np.sum(is_dart & (p1 >= 4) & (p2 == 0))),
        "brf_p2": int(np.sum(is_farm & (p1 >= 4) & (p2 > 0))),
    }


def _accum(dst: Dict[str, int], src: Dict[str, int]) -> None:
    for k, v in src.items():
        dst[k] = dst.get(k, 0) + int(v)


# =============================================================================
# Test 1: Bit-exact Offside sim_hash
# =============================================================================


def test_offside_sim_hash_bit_exact() -> None:
    h_fn = str(btdb_env.sim_hash(DATA_DIR, [OFFSIDE_MAP]))
    env = btdb_env.VecOffsideEnv(
        DATA_DIR, 2, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [OFFSIDE_MAP], 0, True, False, 12345
    )
    h_env = str(env.sim_hash())
    print(f"[Test 1] sim_hash fn={h_fn} env={h_env}")
    assert h_fn == EXPECTED_OFFSIDE_SIM_HASH, f"sim_hash() mismatch: {h_fn} != {EXPECTED_OFFSIDE_SIM_HASH}"
    assert h_env == EXPECTED_OFFSIDE_SIM_HASH, f"env.sim_hash() mismatch: {h_env} != {EXPECTED_OFFSIDE_SIM_HASH}"


# =============================================================================
# Test 2: DfaRef audit (20g DfaRef vs DfaRef + 40g DfaRef vs exp_farm5_cross)
# =============================================================================


def _run_dfa_ref_vs_dfa_ref(n_games: int = 20, seed: int = 6001) -> Tuple[Dict[str, int], int, int, int]:
    """20g DfaRef (P0 via expert_dfa_ref_v5_labels_into) vs DfaRef (P1 native mode=26)."""
    env = btdb_env.VecOffsideEnv(
        DATA_DIR, n_games, FRAME_SKIP, MAX_TICKS, BOT_MODE_DFA_REF, 0.0, False, [OFFSIDE_MAP], 0, True, False, seed
    )
    env.set_disable_reserve(True)
    env.set_wait1_only(True)

    obs_np = np.empty((n_games, V5_OBS_DIM), dtype=np.uint16)
    tm_np = np.empty((n_games, V5_NUM_TYPES), dtype=np.bool_)
    pm_np = np.empty((n_games, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand_np = np.empty((n_games, 3, 2), dtype=np.uint64)
    rew_np = np.empty((n_games,), dtype=np.float32)
    done_np = np.empty((n_games,), dtype=np.float32)
    rnd_np = np.empty((n_games,), dtype=np.int32)
    win_np = np.empty((n_games,), dtype=np.int32)
    aw_np = np.ones((n_games,), dtype=np.uint8)
    dt_np = np.ones((n_games,), dtype=np.uint8)
    mids_np = np.zeros((n_games,), dtype=np.int64)

    at_np = np.zeros((n_games,), dtype=np.int64)
    a1_np = np.zeros((n_games,), dtype=np.int64)
    a2_np = np.zeros((n_games,), dtype=np.int64)

    env.reset_v5_into_bf16(
        obs_np, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np
    )

    finished = np.zeros((n_games,), dtype=np.bool_)
    outcomes = np.zeros((n_games,), dtype=np.int32)
    totals: Dict[str, int] = {"jugg_p2": 0, "spike_p2": 0, "sub_brf_farm_p2": 0, "jugg_40": 0, "brf_p2": 0}

    max_steps = (MAX_TICKS // FRAME_SKIP) + 16
    for _ in range(max_steps):
        if finished.all():
            break
        active = ~finished
        _accum(totals, _scan_towers_slice(obs_np, active, OWN_TOWERS_START, OWN_TOWERS_END))
        _accum(totals, _scan_towers_slice(obs_np, active, OPP_TOWERS_START, OPP_TOWERS_END))

        env.expert_dfa_ref_v5_labels_into(0, at_np, a1_np)
        a2_np.fill(0)

        env.step_v5_into_bf16(
            at_np, a1_np, a2_np, None, None, None,
            obs_np, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
            place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np,
        )
        just_done = (done_np > 0.5) & (~finished)
        if just_done.any():
            outcomes[just_done] = win_np[just_done]
            finished[just_done] = True

    assert finished.all(), f"Not all DfaRef vs DfaRef games finished ({int(finished.sum())}/{n_games})"
    w = int((outcomes > 0).sum())
    d = int((outcomes == 0).sum())
    l = int((outcomes < 0).sum())
    return totals, w, d, l


@torch.no_grad()
def _run_v5_vs_dfa_ref(
    ckpt_path: str,
    n_games: int = 40,
    batch_size: int = 20,
    seed: int = 6020,
) -> Tuple[Dict[str, int], int, int, int, float]:
    """Runs `ckpt_path` (P0) vs `DfaRef` (`mode=26`, P1) on CPU and audits P1 DfaRef towers."""
    device = torch.device("cpu")
    amp_dtype = torch.float32
    torch.manual_seed(seed)

    pol = load_v5_policy(
        ckpt_path,
        label_override="exp_farm5_cross",
        device=device,
        amp_dtype=amp_dtype,
        expected_sim_hash=EXPECTED_OFFSIDE_SIM_HASH,
        allow_hash_mismatch=False,
    )
    sim2real_mask = build_v5_sim2real_mask(V5_OBS_DIM, device, amp_dtype) if pol.meta.get("sim2real", True) else None
    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)

    eff_batch = min(batch_size, n_games)
    env = btdb_env.VecOffsideEnv(
        DATA_DIR, eff_batch, FRAME_SKIP, MAX_TICKS, BOT_MODE_DFA_REF, 0.0, False, [OFFSIDE_MAP], 0, True, False, seed
    )
    if pol.meta.get("disable_reserve", False):
        env.set_disable_reserve(True)
    if pol.meta.get("wait1_only", False):
        env.set_wait1_only(True)

    runner = V5PolicyRunner(pol, env, "oracle_ptr", device, amp_dtype, bm64, bm24, bm16)

    obs_np = np.empty((eff_batch, V5_OBS_DIM), dtype=np.uint16)
    tm_np = np.empty((eff_batch, V5_NUM_TYPES), dtype=np.bool_)
    pm_np = np.empty((eff_batch, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand_np = np.empty((eff_batch, 3, 2), dtype=np.uint64)
    rew_np = np.empty((eff_batch,), dtype=np.float32)
    done_np = np.empty((eff_batch,), dtype=np.float32)
    rnd_np = np.empty((eff_batch,), dtype=np.int32)
    win_np = np.empty((eff_batch,), dtype=np.int32)
    aw_np = np.ones((eff_batch,), dtype=np.uint8)
    dt_np = np.ones((eff_batch,), dtype=np.uint8)
    mids_np = np.zeros((eff_batch,), dtype=np.int64)

    dfa_totals: Dict[str, int] = {"jugg_p2": 0, "spike_p2": 0, "sub_brf_farm_p2": 0, "jugg_40": 0, "brf_p2": 0}
    dfa_outcomes = np.zeros((n_games,), dtype=np.int32)  # +1 = DfaRef win, 0 = draw, -1 = DfaRef loss

    max_steps = (MAX_TICKS // FRAME_SKIP) + 16
    cursor = 0
    while cursor < n_games:
        take = min(eff_batch, n_games - cursor)
        env.reset_v5_into_bf16(
            obs_np, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np
        )
        aw_np.fill(1)
        rnd_np.fill(1)
        h, z_gpu = runner.init_hidden(eff_batch)
        finished = np.zeros((eff_batch,), dtype=np.bool_)
        if take < eff_batch:
            finished[take:] = True

        for _ in range(max_steps):
            if finished.all():
                break
            active = ~finished
            # P1 is native Rust DfaRef -> opponent towers live in obs[:, 508:796]
            _accum(dfa_totals, _scan_towers_slice(obs_np, active, OPP_TOWERS_START, OPP_TOWERS_END))

            obs_priv_g = torch.from_numpy(obs_np).view(torch.bfloat16).to(device, dtype=amp_dtype)
            obs_act_g = apply_sim2real_obs_mask(obs_priv_g, sim2real_mask)
            tm_g = torch.from_numpy(tm_np).to(device)
            pm_g = torch.from_numpy(pm_np.view(np.int32)).to(device)
            pb_g = torch.from_numpy(cand_np.view(np.int64)).to(device)
            mi_g = torch.from_numpy(mids_np).to(device)
            aw_bool = aw_np > 0
            aw_g = torch.from_numpy(aw_bool).to(device)

            at_np, a1_np, a2_np, h, _ = runner.act(
                env, 0, obs_priv_g, obs_act_g, tm_g, pm_g, pb_g, mi_g, mids_np, aw_bool, aw_g, h, z_gpu, greedy=False
            )

            env.step_v5_into_bf16(
                at_np, a1_np, a2_np, None, None, None,
                obs_np, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
                place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np,
            )

            just_done = (done_np > 0.5) & (~finished)
            if just_done.any():
                for i in np.flatnonzero(just_done):
                    dfa_outcomes[cursor + int(i)] = -int(win_np[i])  # P1 = DfaRef
                    finished[i] = True
                h[:, torch.from_numpy(done_np > 0.5).to(device), :] = 0.0

        assert finished.all(), f"Not all exp_farm5_cross vs DfaRef games finished in batch!"
        cursor += take

    dfa_w = int((dfa_outcomes > 0).sum())
    dfa_d = int((dfa_outcomes == 0).sum())
    dfa_l = int((dfa_outcomes < 0).sum())
    dfa_wr = 100.0 * (dfa_w + 0.5 * dfa_d) / n_games
    return dfa_totals, dfa_w, dfa_d, dfa_l, dfa_wr


def test_dfa_ref_no_wasted_jugg_spike_or_sub_brf_p2_and_beats_exp_farm5_cross() -> None:
    tot_mirror, w_m, d_m, l_m = _run_dfa_ref_vs_dfa_ref(n_games=20, seed=6001)
    print(f"[Test 2a] 20g DfaRef vs DfaRef: P0 W-D-L={w_m}-{d_m}-{l_m} | tower_audit={tot_mirror}")
    assert tot_mirror["jugg_p2"] == 0, f"DfaRef vs DfaRef had 4-1/4-2 Jugg: {tot_mirror}"
    assert tot_mirror["spike_p2"] == 0, f"DfaRef vs DfaRef had 3-1/3-2 Spike-o-pult: {tot_mirror}"
    assert tot_mirror["sub_brf_farm_p2"] == 0, f"DfaRef vs DfaRef had sub-BRF Farm P2: {tot_mirror}"
    assert tot_mirror["jugg_40"] > 0, f"Expected DfaRef vs DfaRef to build 4-0 Juggs: {tot_mirror}"

    ckpt_cross = str(REPO_ROOT / "checkpoints_offside_farm_s5" / "exp_farm5_cross" / "latest.pt")
    tot_cross, dfa_w, dfa_d, dfa_l, dfa_wr = _run_v5_vs_dfa_ref(ckpt_cross, n_games=40, batch_size=20, seed=6020)
    print(
        f"[Test 2b] 40g DfaRef vs exp_farm5_cross: DfaRef W-D-L={dfa_w}-{dfa_d}-{dfa_l} "
        f"(WR={dfa_wr:.1f}%) | DfaRef tower_audit={tot_cross}"
    )
    assert tot_cross["jugg_p2"] == 0, f"DfaRef vs exp_farm5_cross had 4-1/4-2 Jugg: {tot_cross}"
    assert tot_cross["spike_p2"] == 0, f"DfaRef vs exp_farm5_cross had 3-1/3-2 Spike-o-pult: {tot_cross}"
    assert tot_cross["sub_brf_farm_p2"] == 0, f"DfaRef vs exp_farm5_cross had sub-BRF Farm P2: {tot_cross}"
    assert dfa_wr >= 55.0, f"Expected DfaRef WR >= 55% vs exp_farm5_cross, got {dfa_wr:.1f}% ({dfa_w}-{dfa_d}-{dfa_l})"


# =============================================================================
# Test 3: set_wait1_only_split(True, False) masks + authentic r16_s6_counter_b
# =============================================================================


@torch.no_grad()
def _run_v5_vs_v5_cpu(
    p0_ckpt: str,
    p1_ckpt: str,
    *,
    use_split: bool,
    n_games: int = 20,
    seed: int = 6100,
) -> Tuple[int, int, int, float, int]:
    """
    Runs 20g CPU rollout of `p0_ckpt` (`wait1_only=True`) vs `p1_ckpt` (`wait1_only=False`).
    When `use_split=False`: calls legacy global `env.set_wait1_only(True)` (buggy lobotomy).
    When `use_split=True`: calls fixed `env.set_wait1_only_split(True, False)`.
    Returns `(p0_w, p0_d, p0_l, p0_wr_pct, p1_wait4_12_count)`.
    """
    device = torch.device("cpu")
    amp_dtype = torch.float32
    torch.manual_seed(seed)

    pol0 = load_v5_policy(
        p0_ckpt,
        label_override="farm_s5_wB",
        device=device,
        amp_dtype=amp_dtype,
        expected_sim_hash=EXPECTED_OFFSIDE_SIM_HASH,
        allow_hash_mismatch=False,
    )
    pol1 = load_v5_policy(
        p1_ckpt,
        label_override="r16_s6_counter_b",
        device=device,
        amp_dtype=amp_dtype,
        expected_sim_hash=EXPECTED_OFFSIDE_SIM_HASH,
        allow_hash_mismatch=True,
    )
    assert pol0.meta["wait1_only"] is True
    assert pol1.meta["wait1_only"] is False

    sim2real_mask0 = build_v5_sim2real_mask(V5_OBS_DIM, device, amp_dtype) if pol0.meta.get("sim2real", True) else None
    sim2real_mask1 = build_v5_sim2real_mask(V5_OBS_DIM, device, amp_dtype) if pol1.meta.get("sim2real", True) else None
    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)

    env = btdb_env.VecOffsideEnv(
        DATA_DIR, n_games, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [OFFSIDE_MAP], 0, True, False, seed
    )
    env.set_disable_reserve(True)
    if use_split:
        env.set_wait1_only_split(True, False)
    else:
        env.set_wait1_only(True)

    r0 = V5PolicyRunner(pol0, env, "oracle_ptr", device, amp_dtype, bm64, bm24, bm16)
    r1 = V5PolicyRunner(pol1, env, "oracle_ptr", device, amp_dtype, bm64, bm24, bm16)

    obs0_np = np.empty((n_games, V5_OBS_DIM), dtype=np.uint16)
    tm0_np = np.empty((n_games, V5_NUM_TYPES), dtype=np.bool_)
    pm0_np = np.empty((n_games, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand0_np = np.empty((n_games, 3, 2), dtype=np.uint64)

    obs1_np = np.empty((n_games, V5_OBS_DIM), dtype=np.uint16)
    tm1_np = np.empty((n_games, V5_NUM_TYPES), dtype=np.bool_)
    pm1_np = np.empty((n_games, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand1_np = np.empty((n_games, 3, 2), dtype=np.uint64)

    rew_np = np.empty((n_games,), dtype=np.float32)
    done_np = np.empty((n_games,), dtype=np.float32)
    rnd_np = np.empty((n_games,), dtype=np.int32)
    win_np = np.empty((n_games,), dtype=np.int32)
    aw0_np = np.ones((n_games,), dtype=np.uint8)
    dt0_np = np.ones((n_games,), dtype=np.uint8)
    aw1_np = np.ones((n_games,), dtype=np.uint8)
    dt1_np = np.ones((n_games,), dtype=np.uint8)
    mids_np = np.zeros((n_games,), dtype=np.int64)

    env.reset_v5_into_bf16(
        obs0_np, tm0_np, pm0_np, place_mode="oracle_ptr", cand_bits_p0=cand0_np,
        obs_p1=obs1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=cand1_np,
        map_ids=mids_np,
    )
    h0, z0 = r0.init_hidden(n_games)
    h1, z1 = r1.init_hidden(n_games)

    finished = np.zeros((n_games,), dtype=np.bool_)
    outcomes = np.zeros((n_games,), dtype=np.int32)
    p1_wait4_12_count = 0

    max_steps = (MAX_TICKS // FRAME_SKIP) + 16
    for _ in range(max_steps):
        if finished.all():
            break
        o0_priv = torch.from_numpy(obs0_np).view(torch.bfloat16).to(device, dtype=amp_dtype)
        o1_priv = torch.from_numpy(obs1_np).view(torch.bfloat16).to(device, dtype=amp_dtype)
        o0_act = apply_sim2real_obs_mask(o0_priv, sim2real_mask0)
        o1_act = apply_sim2real_obs_mask(o1_priv, sim2real_mask1)
        tm0_g = torch.from_numpy(tm0_np).to(device)
        tm1_g = torch.from_numpy(tm1_np).to(device)
        pm0_g = torch.from_numpy(pm0_np.view(np.int32)).to(device)
        pm1_g = torch.from_numpy(pm1_np.view(np.int32)).to(device)
        pb0_g = torch.from_numpy(cand0_np.view(np.int64)).to(device)
        pb1_g = torch.from_numpy(cand1_np.view(np.int64)).to(device)
        mi_g = torch.from_numpy(mids_np).to(device)
        aw0_bool = aw0_np > 0
        aw1_bool = aw1_np > 0
        aw0_g = torch.from_numpy(aw0_bool).to(device)
        aw1_g = torch.from_numpy(aw1_bool).to(device)

        at0, a10, a20, h0, _ = r0.act(
            env, 0, o0_priv, o0_act, tm0_g, pm0_g, pb0_g, mi_g, mids_np, aw0_bool, aw0_g, h0, z0, greedy=False
        )
        at1, a11, a21, h1, _ = r1.act(
            env, 1, o1_priv, o1_act, tm1_g, pm1_g, pb1_g, mi_g, mids_np, aw1_bool, aw1_g, h1, z1, greedy=False
        )
        active_aw1 = (~finished) & aw1_bool
        p1_wait4_12_count += int(np.sum(active_aw1 & ((at1 == 1) | (at1 == 2))))

        env.step_v5_into_bf16(
            at0, a10, a20, at1, a11, a21,
            obs0_np, tm0_np, pm0_np, rew_np, done_np, rnd_np, win_np, aw0_np, dt0_np,
            place_mode="oracle_ptr", cand_bits_p0=cand0_np,
            obs_p1=obs1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=cand1_np,
            awake_p1=aw1_np, dt_p1=dt1_np, map_ids=mids_np,
        )

        just_done = (done_np > 0.5) & (~finished)
        if just_done.any():
            outcomes[just_done] = win_np[just_done]
            finished[just_done] = True
        d_mask = done_np > 0.5
        if d_mask.any():
            d_g = torch.from_numpy(d_mask).to(device)
            h0[:, d_g, :] = 0.0
            h1[:, d_g, :] = 0.0

    assert finished.all(), f"Not all V5 vs V5 games finished ({int(finished.sum())}/{n_games})"
    w = int((outcomes > 0).sum())
    d = int((outcomes == 0).sum())
    l = int((outcomes < 0).sum())
    wr = 100.0 * (w + 0.5 * d) / n_games
    return w, d, l, wr, p1_wait4_12_count


def test_wait1_only_split_masks_and_authentic_r16_s6_counter_b() -> None:
    # 3a. Exact R1 mask verification + Wait12 sleep/wake stepping under split=(True, False)
    n = 4
    env = btdb_env.VecOffsideEnv(
        DATA_DIR, n, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [OFFSIDE_MAP], 0, True, False, 777
    )
    obs0 = np.empty((n, V5_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((n, V5_NUM_TYPES), dtype=np.bool_)
    pm0 = np.empty((n, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand0 = np.empty((n, 3, 2), dtype=np.uint64)
    obs1 = np.empty((n, V5_OBS_DIM), dtype=np.uint16)
    tm1 = np.empty((n, V5_NUM_TYPES), dtype=np.bool_)
    pm1 = np.empty((n, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand1 = np.empty((n, 3, 2), dtype=np.uint64)
    rew = np.empty((n,), dtype=np.float32)
    done = np.empty((n,), dtype=np.float32)
    rnd = np.empty((n,), dtype=np.int32)
    win = np.empty((n,), dtype=np.int32)
    aw0 = np.ones((n,), dtype=np.uint8)
    dt0 = np.ones((n,), dtype=np.uint8)
    aw1 = np.ones((n,), dtype=np.uint8)
    dt1 = np.ones((n,), dtype=np.uint8)
    mids = np.zeros((n,), dtype=np.int64)

    # Split: P0=True (Wait1-only), P1=False (Wait4/Wait12 legal)
    env.set_wait1_only_split(True, False)
    assert env.wait1_only_p0 is True
    assert env.wait1_only_p1 is False
    assert env.wait1_only is False

    env.reset_v5_into_bf16(
        obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0,
        obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1,
        map_ids=mids,
    )
    assert bool(tm0[:, 0].all()), "P0 Wait1 must be legal"
    assert not bool(tm0[:, 1:3].any()), f"P0 Wait4/Wait12 must be masked out! tm0[:, 1:3]={tm0[:, 1:3]}"
    assert bool(tm1[:, 0].all()), "P1 Wait1 must be legal"
    assert bool(tm1[:, 1:3].all()), f"P1 Wait4/Wait12 must be legal at R1! tm1[:, 1:3]={tm1[:, 1:3]}"

    # Step: P0 takes Wait1 (0), P1 takes Wait12 (2) -> P1 must sleep (aw1==0) while P0 stays awake (aw0==1)!
    z = np.zeros((n,), dtype=np.int64)
    w12 = np.full((n,), 2, dtype=np.int64)
    env.step_v5_into_bf16(
        z, z, z, w12, z, z,
        obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
        place_mode="oracle_ptr", cand_bits_p0=cand0,
        obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1,
        awake_p1=aw1, dt_p1=dt1, map_ids=mids,
    )
    assert bool((aw0 == 1).all()), f"P0 (Wait1) must stay awake! aw0={aw0}"
    assert bool((aw1 == 0).all()), f"P1 (Wait12) must enter sleep! aw1={aw1}"
    assert not bool(tm0[:, 1:3].any()), "P0 Wait4/Wait12 must stay masked out after step"

    # Continue stepping with Wait1 until P1 wakes up cleanly (within <= 12 macro-frames)
    woke_step = -1
    for s in range(1, 16):
        env.step_v5_into_bf16(
            z, z, z, z, z, z,
            obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
            place_mode="oracle_ptr", cand_bits_p0=cand0,
            obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1,
            awake_p1=aw1, dt_p1=dt1, map_ids=mids,
        )
        assert bool((aw0 == 1).all())
        if bool((aw1 == 1).all()):
            woke_step = s + 1
            break
    assert 2 <= woke_step <= 12, f"P1 Wait12 did not wake cleanly within 12 steps (woke_step={woke_step})"
    assert bool(tm1[:, 1:3].all()), f"P1 Wait4/Wait12 must be legal again on wake! tm1[:, 1:3]={tm1[:, 1:3]}"
    assert not bool(tm0[:, 1:3].any()), "P0 Wait4/Wait12 must remain False on wake"

    # Backwards-compatibility check: global set_wait1_only(True) masks BOTH players
    env.set_wait1_only(True)
    assert env.wait1_only is True and env.wait1_only_p0 is True and env.wait1_only_p1 is True
    env.reset_v5_into_bf16(
        obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0,
        obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1,
        map_ids=mids,
    )
    assert not bool(tm0[:, 1:3].any()) and not bool(tm1[:, 1:3].any())
    print(f"[Test 3a] set_wait1_only_split(True, False) mask & Wait12 sleep/wake OK (P1 woke at step {woke_step})")

    # 3b. Real 20g CPU rollout: farm_s5_wB (wait1_only=True) vs r16_s6_counter_b (wait1_only=False)
    p0_ckpt = str(REPO_ROOT / "checkpoints_offside_farm_s5" / "farm_s5_wB" / "ckpt_u750.pt")
    p1_ckpt = str(REPO_ROOT / "checkpoints_r17_gen8" / "wave_b_league" / "r16_s6_counter_b.pt")

    w_bug, d_bug, l_bug, wr_bug, w412_bug = _run_v5_vs_v5_cpu(
        p0_ckpt, p1_ckpt, use_split=False, n_games=20, seed=6100
    )
    w_fix, d_fix, l_fix, wr_fix, w412_fix = _run_v5_vs_v5_cpu(
        p0_ckpt, p1_ckpt, use_split=True, n_games=20, seed=6100
    )
    print(
        f"[Test 3b] 20g farm_s5_wB vs r16_s6_counter_b:\n"
        f"  BUGGY set_wait1_only(True)        : farm_s5_wB W-D-L={w_bug}-{d_bug}-{l_bug} "
        f"(WR={wr_bug:.1f}%) | P1 Wait4/12={w412_bug}\n"
        f"  FIXED set_wait1_only_split(T, F)  : farm_s5_wB W-D-L={w_fix}-{d_fix}-{l_fix} "
        f"(WR={wr_fix:.1f}%) | P1 Wait4/12={w412_fix}"
    )
    assert w412_bug == 0, f"Buggy global wait1_only=True must mask all P1 Wait4/12, got {w412_bug}"
    assert w412_fix > 0, f"Fixed split=(True, False) must let r16_s6_counter_b use Wait4/12, got {w412_fix}"
    assert wr_fix < 45.0, (
        f"Expected authentic r16_s6_counter_b to beat farm_s5_wB (farm_s5_wB WR < 45%), "
        f"got {wr_fix:.1f}% ({w_fix}-{d_fix}-{l_fix}) [buggy was {wr_bug:.1f}% ({w_bug}-{d_bug}-{l_bug})]"
    )
    assert wr_fix < wr_bug, f"Expected fixed WR ({wr_fix:.1f}%) < buggy WR ({wr_bug:.1f}%)"


if __name__ == "__main__":
    test_offside_sim_hash_bit_exact()
    test_dfa_ref_no_wasted_jugg_spike_or_sub_brf_p2_and_beats_exp_farm5_cross()
    test_wait1_only_split_masks_and_authentic_r16_s6_counter_b()
    print("ALL STAGE-6.0A RUST & PYO3 TESTS PASSED!")
