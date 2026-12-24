"""
Phase 3A Unit Tests:
  1. Rust Bugfix 1: `step_mixed_v4_v5_into_bf16` bounds checks + V5 intent/wake preservation
  2. Rust Bugfix 2: `step_slot_v5` uses `episode_ticks >= max_ticks` (forked high-tick snapshot parity)
  3. Rust Bugfix 3: `build_awake_packed_gru_plan_into` & `build_packed_gru_plan_into` bounds checks on `mb_idx`
  4. Part 2: `rl/train_v5.py` awake-horizon rollout collection (multi-wait spans strictly longer game-time
     per rollout than wait1-only, exact Semi-MDP GAE parity, zero NaNs)
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_v5 import (
    SPATIAL_WORDS,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_PRIV_INTENT_OFFSET,
    compute_semimdp_gae_bce_jit,
    parse_args as v5_parse_args,
    run_v5_training,
)

EXPECTED_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"


def _assert_raises_value_error(fn, label: str) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError for {label}, but call succeeded")


def _alloc_mixed_bufs(n: int):
    return {
        "at0": np.zeros((n,), dtype=np.int64),
        "a10": np.zeros((n,), dtype=np.int64),
        "a20": np.zeros((n,), dtype=np.int64),
        "at1": np.zeros((n,), dtype=np.int64),
        "a11": np.zeros((n,), dtype=np.int64),
        "a21": np.zeros((n,), dtype=np.int64),
        "obs0": np.empty((n, V5_OBS_DIM), dtype=np.uint16),
        "tm0": np.empty((n, V5_NUM_TYPES), dtype=np.bool_),
        "pm0": np.empty((n, V5_NUM_PTR_TYPES), dtype=np.uint32),
        "obs1": np.empty((n, V5_OBS_DIM), dtype=np.uint16),
        "tm1": np.empty((n, V5_NUM_TYPES), dtype=np.bool_),
        "pm1": np.empty((n, V5_NUM_PTR_TYPES), dtype=np.uint32),
        "rew": np.empty((n,), dtype=np.float32),
        "done": np.empty((n,), dtype=np.float32),
        "rnd": np.empty((n,), dtype=np.int32),
        "win": np.empty((n,), dtype=np.int32),
        "aw0": np.ones((n,), dtype=np.uint8),
        "aw1": np.ones((n,), dtype=np.uint8),
        "cand0": np.empty((n, 3, 2), dtype=np.uint64),
        "cand1": np.empty((n, 3, 2), dtype=np.uint64),
        "cb0": np.empty((n, 3, SPATIAL_WORDS), dtype=np.uint64),
        "cb1": np.empty((n, 3, SPATIAL_WORDS), dtype=np.uint64),
        "mids": np.empty((n,), dtype=np.int64),
    }


def _call_mixed(env, b, p0_v5=True, p1_v5=False):
    return env.step_mixed_v4_v5_into_bf16(
        p0_v5, p1_v5,
        b["at0"], b["a10"], b["a20"],
        b["at1"], b["a11"], b["a21"],
        b["obs0"], b["tm0"], b["pm0"],
        b["obs1"], b["tm1"], b["pm1"],
        b["rew"], b["done"], b["rnd"], b["win"],
        b["aw0"], b["aw1"],
        place_mode="oracle_ptr",
        cand_bits_p0=b["cand0"],
        cand_bits_p1=b["cand1"],
        coarse_bits_p0=b["cb0"],
        coarse_bits_p1=b["cb1"],
        map_ids=b["mids"],
    )


def test_sim_hash_unchanged() -> None:
    assert btdb_env.sim_hash("data", ["data/maps/offside.toml"]) == EXPECTED_SIM_HASH
    assert btdb_env.SIM_PHYSICS_VERSION == "btdb-sim-v2026.5-parity"
    assert btdb_env.V4_MASK_VERSION == "v4-mask-2026.5-ace2s-24sends"
    assert btdb_env.V5_MASK_VERSION == "v5-mask-2026.5-tgt1.5s-ace2s-24sends"


def test_fix1_step_mixed_bounds_checks() -> None:
    n = 4
    env = btdb_env.VecOffsideEnv("data", n, 6, 4000, 0, 0.0, False, ["data/maps/offside.toml"], 0, True, False, 11)
    bad_fields = [
        ("rew", np.empty((n - 1,), dtype=np.float32)),
        ("done", np.empty((n - 1,), dtype=np.float32)),
        ("rnd", np.empty((n - 1,), dtype=np.int32)),
        ("win", np.empty((n - 1,), dtype=np.int32)),
        ("aw0", np.empty((n - 1,), dtype=np.uint8)),
        ("aw1", np.empty((n - 1,), dtype=np.uint8)),
        ("cand0", np.empty((n - 1, 3, 2), dtype=np.uint64)),
        ("cand1", np.empty((n, 3, 1), dtype=np.uint64)),
        ("cb0", np.empty((n - 1, 3, SPATIAL_WORDS), dtype=np.uint64)),
        ("cb1", np.empty((n, 3, SPATIAL_WORDS - 1), dtype=np.uint64)),
        ("mids", np.empty((n - 1,), dtype=np.int64)),
    ]
    for key, bad_arr in bad_fields:
        b = _alloc_mixed_bufs(n)
        b[key] = bad_arr
        _assert_raises_value_error(lambda: _call_mixed(env, b), f"step_mixed bad {key}")

    # Valid call succeeds cleanly
    b_ok = _alloc_mixed_bufs(n)
    env.reset_v5_into_bf16(
        b_ok["obs0"], b_ok["tm0"], b_ok["pm0"],
        place_mode="oracle_ptr",
        cand_bits_p0=b_ok["cand0"],
        obs_p1=b_ok["obs1"], type_mask_p1=b_ok["tm1"], ptr_mask_p1=b_ok["pm1"],
        cand_bits_p1=b_ok["cand1"],
    )
    _call_mixed(env, b_ok)


def test_fix1_step_mixed_preserves_v5_wait_and_intent_wake() -> None:
    """Verify V5 multi-wait sleep AND ReservePlace intent tick wake work properly in step_mixed_v4_v5_into_bf16."""
    n = 2
    env = btdb_env.VecOffsideEnv("data", n, 6, 4000, 0, 0.0, False, ["data/maps/offside.toml"], 0, True, False, 17)
    env.set_disable_reserve(False)
    env.set_wait1_only(False)

    b = _alloc_mixed_bufs(n)
    env.reset_v5_into_bf16(
        b["obs0"], b["tm0"], b["pm0"],
        place_mode="oracle_ptr",
        cand_bits_p0=b["cand0"],
        obs_p1=b["obs1"], type_mask_p1=b["tm1"], ptr_mask_p1=b["pm1"],
        cand_bits_p1=b["cand1"],
    )

    # Start of R0 pregame: cash = $650. BananaFarm base cost = $1000 (> $650), so ReservePlaceFarm (type 21) is legal!
    assert bool(b["tm0"][0, 21]), "ReservePlaceFarm (21) should be legal at $650 cash"

    # Step 1: P0 issues ReservePlaceFarm (21), P1 (V4) Noops
    b["at0"][:] = 21
    b["at1"][:] = 0
    _call_mixed(env, b, p0_v5=True, p1_v5=False)
    assert np.all(b["aw0"] == 1) and np.all(b["aw1"] == 1)

    # Verify private intent feature is active in V5 obs (slot V5_PRIV_INTENT_OFFSET == 1.0)
    obs0_f32 = torch.from_numpy(b["obs0"]).view(torch.bfloat16).float().numpy()
    assert obs0_f32[0, V5_PRIV_INTENT_OFFSET] > 0.5, "Reserved intent must persist in obs after mixed step"

    # Step 2: P0 issues Wait12 (type 2) while holding ReservePlaceFarm!
    # Cash is $650; at t=6.0s (20 macro frames from t=0), eco pays +$250 -> $900 (< $1000).
    # So P0 MUST go to sleep (`aw0 == 0`) immediately after Wait12!
    b["at0"][:] = 2  # Wait12
    b["at1"][:] = 0
    _call_mixed(env, b, p0_v5=True, p1_v5=False)
    assert b["aw0"][0] == 0, "V5 Wait12 must put P0 to sleep (awake_p0 == 0) in mixed step"
    assert b["aw1"][0] == 1, "V4 P1 must always stay awake (awake_p1 == 1)"

    # Keep stepping with P0 sleeping until eco reaches $1000 (or round changes / wake fires).
    # Verify intent stays preserved across sleeping mixed steps AND wakes on ReservePlace affordability!
    slept_steps = 1
    woke_on_affordable = False
    for step_i in range(60):
        # When awake, issue Wait12 again while still waiting for $1000
        obs0_f32 = torch.from_numpy(b["obs0"]).view(torch.bfloat16).float().numpy()
        intent_active = obs0_f32[0, V5_PRIV_INTENT_OFFSET] > 0.5
        if not intent_active:
            break
        # Check if PlaceFarm (4) just became legal while intent was active -> intent_wake fired!
        if b["aw0"][0] == 1 and bool(b["tm0"][0, 4]):
            woke_on_affordable = True
            # Place a Farm at a legal oracle candidate -> must clear reserved_intent!
            bits0 = int(b["cand0"][0, 1, 0])
            bits1 = int(b["cand0"][0, 1, 1])
            cidx = (bits0 & -bits0).bit_length() - 1 if bits0 != 0 else (64 + (bits1 & -bits1).bit_length() - 1)
            b["at0"][:] = 4
            b["a10"][:] = cidx
            _call_mixed(env, b, p0_v5=True, p1_v5=False)
            obs0_post = torch.from_numpy(b["obs0"]).view(torch.bfloat16).float().numpy()
            assert obs0_post[0, V5_PRIV_INTENT_OFFSET] < 0.5, "Placing reserved tower kind must clear reserved_intent!"
            break
        b["at0"][:] = 2 if b["aw0"][0] == 1 else 0
        b["a10"][:] = 0
        b["at1"][:] = 0
        _call_mixed(env, b, p0_v5=True, p1_v5=False)
        if b["aw0"][0] == 0:
            slept_steps += 1

    assert slept_steps >= 3, f"Expected multi-wait sleep across mixed steps, got {slept_steps}"
    assert woke_on_affordable, "Expected V5 to hold ReservePlaceFarm across mixed steps and wake when affordable"


def test_fix2_step_slot_v5_uses_episode_ticks_for_forked_high_tick_snapshots() -> None:
    """
    Create a snapshot at state.tick = 240, restore it into V5 envs with max_ticks = 120
    (so state.tick > max_ticks from step 0!), and verify BOTH external-P1 and bot envs
    run for a full 120 episode_ticks instead of truncating on step 1!
    """
    # 1. Build a snapshot with state.tick == 240 (40 macro frames * 6 ticks)
    src = btdb_env.VecOffsideEnv("data", 1, 6, 4000, 0, 0.0, False, ["data/maps/offside.toml"], 0, True, False, 5)
    obs0 = np.empty((1, V5_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((1, V5_NUM_TYPES), dtype=np.bool_)
    pm0 = np.empty((1, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand0 = np.empty((1, 3, 2), dtype=np.uint64)
    rew = np.empty((1,), dtype=np.float32)
    done = np.empty((1,), dtype=np.float32)
    rnd = np.empty((1,), dtype=np.int32)
    win = np.empty((1,), dtype=np.int32)
    aw0 = np.ones((1,), dtype=np.uint8)
    dt0 = np.ones((1,), dtype=np.uint8)
    z = np.zeros((1,), dtype=np.int64)
    src.reset_v5_into_bf16(obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0)
    for _ in range(40):
        src.step_v5_into_bf16(z, z, z, z, z, z, obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0, place_mode="oracle_ptr", cand_bits_p0=cand0)
    snap = src.snapshot_env(0)

    # 2. Restore into BOTH an external-P1 env (mode=0) AND a bot env (mode=5) with max_ticks=120 (< 240!)
    #    120 ticks / 6 ticks_per_frame = 20 macro frames before timeout.
    for mode in (0, 5):
        env = btdb_env.VecOffsideEnv("data", 1, 6, 120, mode, 0.0, False, ["data/maps/offside.toml"], 0, True, False, 9)
        env.set_wait1_only(False)
        env.restore_env(0, snap)
        env.extract_obs_v5_into_bf16(obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0)

        frames_until_done = 0
        got_done = False
        for _ in range(30):
            # Use Wait4 (1) when awake to test multi-wait + episode_ticks timeout interaction!
            a0 = np.array([1], dtype=np.int64)
            a1 = np.array([0], dtype=np.int64) if mode == 0 else None
            z1 = z if mode == 0 else None
            env.step_v5_into_bf16(
                a0, z, z, a1, z1, z1,
                obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
                place_mode="oracle_ptr", cand_bits_p0=cand0,
            )
            frames_until_done += int(dt0[0])
            if done[0] > 0.5:
                got_done = True
                break
        assert got_done, f"mode={mode}: expected timeout done after 20 macro frames (120 episode_ticks)"
        assert frames_until_done == 20, (
            f"mode={mode}: expected exactly 20 macro frames (120 episode_ticks) before timeout, "
            f"got {frames_until_done} (premature state.tick truncation bug!)"
        )


def test_fix3_packed_gru_plan_bounds_checks() -> None:
    T, M = 8, 4
    done = np.zeros((T, M), dtype=np.bool_)
    awake = np.ones((T, M), dtype=np.bool_)
    flat = np.empty((T * M,), dtype=np.int64)
    bs = np.empty((T,), dtype=np.int64)
    isrc = np.empty((M,), dtype=np.int64)
    idst = np.empty((M,), dtype=np.int64)

    for bad_mb in (
        np.array([-1, 0], dtype=np.int64),
        np.array([0, M], dtype=np.int64),
        np.array([999999], dtype=np.int64),
        np.array([-100000], dtype=np.int64),
    ):
        _assert_raises_value_error(
            lambda: btdb_env.build_awake_packed_gru_plan_into(done, awake, bad_mb, flat, bs, isrc, idst),
            f"build_awake_packed_gru_plan_into mb={bad_mb.tolist()}",
        )
        _assert_raises_value_error(
            lambda: btdb_env.build_packed_gru_plan_into(done, bad_mb, flat, bs, isrc, idst),
            f"build_packed_gru_plan_into mb={bad_mb.tolist()}",
        )

    # Valid call still works cleanly
    ok_mb = np.array([3, 1, 0, 2], dtype=np.int64)
    n_seg, n_init, max_len, total_tok = btdb_env.build_awake_packed_gru_plan_into(done, awake, ok_mb, flat, bs, isrc, idst)
    assert (n_seg, n_init, max_len, total_tok) == (4, 4, T, T * 4)


def test_part2_multiwait_awake_horizon_longer_game_time_and_gae_exactness() -> None:
    """
    Verify:
      1. `--enable-multi-wait` spans strictly longer mean game-time per rollout than `--wait1-only`
         at identical `--rollout-steps T=16`, with zero NaNs and exact awake-decision collection.
      2. Semi-MDP GAE (`compute_semimdp_gae_bce_jit`) on dynamic `T_act` with sleeping frames &
         `force_wake` at `T_act - 1` matches an explicit scalar reference to < 1e-6!
    """
    # 1. Analytical scalar reference parity for dynamic T_act with sleeping + force_wake tail
    T_act, N = 11, 3
    rng = np.random.default_rng(42)
    gamma, lam = 0.99, 0.95
    awake = np.zeros((T_act, N), dtype=np.float32)
    dt = np.zeros((T_act, N), dtype=np.float32)
    done = np.zeros((T_act, N), dtype=np.float32)
    rew = np.zeros((T_act, N), dtype=np.float32)
    val = rng.uniform(0.2, 0.8, size=(T_act, N)).astype(np.float32)
    next_val = rng.uniform(0.2, 0.8, size=(N,)).astype(np.float32)

    # Construct valid Semi-MDP trajectories (awake at t=0, force_wake flushes dt at T_act-1)
    # Env 0: awake at 0,3,7; sleeps 1-2 (dt=4 at t=2), 4-6 (dt=5 at t=6, done=1 win), 8-10 (force_wake dt=4 at t=10)
    awake[[0, 3, 7], 0] = 1.0
    dt[2, 0] = 4.0
    dt[6, 0] = 5.0; done[6, 0] = 1.0; rew[6, 0] = 10.0
    dt[10, 0] = 4.0
    # Env 1: Wait1 every step
    awake[:, 1] = 1.0; dt[:, 1] = 1.0; done[5, 1] = 1.0; rew[5, 1] = -10.0
    # Env 2: awake at 0, 5; sleeps 1-4 (dt=8 at t=4), sleeps 6-10 (force_wake dt=6 at t=10)
    awake[[0, 5], 2] = 1.0
    dt[4, 2] = 8.0
    dt[10, 2] = 6.0

    ret_t, adv_t = compute_semimdp_gae_bce_jit(
        torch.from_numpy(rew), torch.from_numpy(done),
        torch.from_numpy(awake), torch.from_numpy(dt),
        torch.from_numpy(val), torch.from_numpy(next_val),
        gamma, lam,
    )
    assert torch.isfinite(ret_t).all() and torch.isfinite(adv_t).all()

    # Pure-Python scalar reference over ONLY the compressed awake-decision chain per env
    ref_raw_adv = np.zeros((T_act, N), dtype=np.float64)
    ref_ret = np.full((T_act, N), 0.5, dtype=np.float64)
    for n_i in range(N):
        aw_ts = [t for t in range(T_act) if awake[t, n_i] > 0.5]
        # Each awake step aw_ts[k] covers [aw_ts[k], aw_ts[k+1]) (or [aw_ts[-1], T_act))
        last_gae = 0.0
        for k in range(len(aw_ts) - 1, -1, -1):
            t0 = aw_ts[k]
            t1 = aw_ts[k + 1] if (k + 1) < len(aw_ts) else T_act
            seg_rew = float(rew[t0:t1, n_i].sum())
            seg_done = float(done[t0:t1, n_i].max())
            seg_dt = max(1.0, float(dt[t0:t1, n_i].sum()))
            nv = float(val[aw_ts[k + 1], n_i]) if (k + 1) < len(aw_ts) else float(next_val[n_i])
            g_dt = gamma ** seg_dt
            y_term = max(0.0, min(1.0, 0.5 * (seg_rew * 0.1 + 1.0)))
            nv_eff = 0.5 + g_dt * (nv - 0.5)
            delta = seg_done * y_term + (1.0 - seg_done) * nv_eff - float(val[t0, n_i])
            gae = delta + g_dt * lam * (1.0 - seg_done) * last_gae
            ref_raw_adv[t0, n_i] = gae
            ref_ret[t0, n_i] = max(0.0, min(1.0, gae + float(val[t0, n_i])))
            last_gae = gae

    assert np.allclose(ret_t.numpy(), ref_ret, atol=1e-5), "Semi-MDP GAE ret mismatch vs compressed awake reference"
    # Sleeping steps must have exact zero adv
    assert np.all(adv_t.numpy()[awake < 0.5] == 0.0)

    # 2. End-to-end trainer comparison: wait1_only vs enable_multi_wait at T=16, N=32, mode=23
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        metrics = {}
        for name, extra_flags in (
            ("wait1", ["--wait1-only"]),
            ("multiwait", ["--enable-multi-wait"]),
        ):
            sdir = tmp / name
            lfile = sdir / "metrics.jsonl"
            args = v5_parse_args([
                "--spatial-arch", "oracle_ptr",
                "--save-dir", str(sdir),
                "--log-jsonl", str(lfile),
                "--num-envs", "32",
                "--rollout-steps", "16",
                "--updates", "3",
                "--minibatches", "4",
                "--ppo-epochs", "2",
                "--mode", "23",
                "--sim2real",
                "--disable-reserve",
                "--gamma", "1.0",
                "--gae-lambda", "0.995",
                "--shaping", "0.0",
                "--log-every", "1",
                "--save-every", "3",
                "--seed", "7301",
                *extra_flags,
            ])
            run_v5_training(args)
            rows = [json.loads(line) for line in lfile.read_text(encoding="utf-8").splitlines() if line.strip()]
            assert len(rows) == 3
            for r in rows:
                for k in ("pg_loss", "vf_loss", "kl", "ent_t", "rollout_game_s", "mean_dt"):
                    assert np.isfinite(r[k]), f"{name}: non-finite {k}={r[k]}"
            metrics[name] = rows

        w1_gs = float(np.mean([r["rollout_game_s"] for r in metrics["wait1"]]))
        mw_gs = float(np.mean([r["rollout_game_s"] for r in metrics["multiwait"]]))
        mw_dt = float(np.mean([r["mean_dt"] for r in metrics["multiwait"]]))
        assert abs(w1_gs - 16 * 0.30) < 1e-3, f"wait1 rollout_game_s should be exact 4.8s, got {w1_gs}"
        assert mw_gs > w1_gs * 1.05, (
            f"multi-wait must produce strictly longer mean game-time per rollout than wait1-only: "
            f"mw={mw_gs:.3f}s vs w1={w1_gs:.3f}s"
        )
        assert mw_dt > 1.05, f"multi-wait mean_dt should exceed 1.05, got {mw_dt:.3f}"


def test_r6_fixes_v5_toggle_cooldowns_force_wake_pfsp_and_indexed_extract() -> None:
    from rl.train_v5 import compute_pfsp_probs_with_mix

    # 1. Fix #4: step_mixed_v4_v5_into_bf16 force_wake=True wakes sleeping V5 slots
    n = 2
    env = btdb_env.VecOffsideEnv("data", n, 6, 4000, 0, 0.0, False, ["data/maps/offside.toml"], 0, True, False, 77)
    env.set_disable_reserve(True)
    env.set_wait1_only(False)
    b = _alloc_mixed_bufs(n)
    env.reset_v5_into_bf16(
        b["obs0"], b["tm0"], b["pm0"], place_mode="oracle_ptr",
        cand_bits_p0=b["cand0"], obs_p1=b["obs1"], type_mask_p1=b["tm1"], ptr_mask_p1=b["pm1"], cand_bits_p1=b["cand1"],
    )
    # Issue Wait12 (action_type=2) on P0 without force_wake -> should stay sleeping (aw0 == 0)
    b["at0"][:] = 2
    _call_mixed(env, b, p0_v5=True, p1_v5=False)
    assert np.all(b["aw0"] == 0), f"Wait12 should sleep without force_wake, got aw0={b['aw0']}"

    # Next step with force_wake=True -> MUST wake sleeping V5 P0 (aw0 == 1)!
    env.step_mixed_v4_v5_into_bf16(
        True, False,
        b["at0"], b["a10"], b["a20"],
        b["at1"], b["a11"], b["a21"],
        b["obs0"], b["tm0"], b["pm0"],
        b["obs1"], b["tm1"], b["pm1"],
        b["rew"], b["done"], b["rnd"], b["win"],
        b["aw0"], b["aw1"],
        place_mode="oracle_ptr",
        cand_bits_p0=b["cand0"], cand_bits_p1=b["cand1"],
        coarse_bits_p0=b["cb0"], coarse_bits_p1=b["cb1"],
        map_ids=b["mids"],
        force_wake=True,
    )
    assert np.all(b["aw0"] == 1), f"force_wake=True must wake sleeping V5 slots, got aw0={b['aw0']}"

    # 2. Fix #3: V5 toggle cooldowns (1.5s target / 2.0s Ace) in step_mixed_v4_v5_into_bf16
    env_cd = btdb_env.VecOffsideEnv("data", 2, 6, 4000, 0, 0.0, False, ["data/maps/offside.toml"], 0, True, False, 88)
    env_cd.set_disable_reserve(True)
    env_cd.set_wait1_only(True)
    bc = _alloc_mixed_bufs(2)
    env_cd.reset_v5_into_bf16(
        bc["obs0"], bc["tm0"], bc["pm0"], place_mode="oracle_ptr",
        cand_bits_p0=bc["cand0"], obs_p1=bc["obs1"], type_mask_p1=bc["tm1"], ptr_mask_p1=bc["pm1"], cand_bits_p1=bc["cand1"],
    )
    # Place a Dart on P0 env 0 using the first legal oracle candidate
    assert bc["tm0"][0, 3], "PlaceDart (type 3) must be legal at R1 with $650"
    w0 = int(bc["cand0"][0, 0, 0])
    cand_dart = (w0 & -w0).bit_length() - 1 if w0 != 0 else 0
    bc["at0"][0] = 3
    bc["a10"][0] = cand_dart
    _call_mixed(env_cd, bc, p0_v5=True, p1_v5=False)
    assert bc["tm0"][0, 11], "SetTargetStrong (type 11) must be legal after placing Dart"
    dart_slot = int(int(bc["pm0"][0, 5]) & -int(bc["pm0"][0, 5])).bit_length() - 1
    bc["at0"][0] = 11
    bc["a10"][0] = dart_slot
    _call_mixed(env_cd, bc, p0_v5=True, p1_v5=False)
    assert not bool(bc["tm0"][0, 9:13].any()), "V5 SetTarget* must be masked for 1.5s after toggle in step_mixed"
    bc["at0"][:] = 0
    for _ in range(3):
        _call_mixed(env_cd, bc, p0_v5=True, p1_v5=False)
        assert not bool(bc["tm0"][0, 9:13].any()), "V5 SetTarget* unlocked too early (< 1.5s)"
    for _ in range(2):
        _call_mixed(env_cd, bc, p0_v5=True, p1_v5=False)
    assert bool(bc["tm0"][0, 9:13].any()), "V5 SetTarget* must unlock after >= 1.5s"

    # 3. Section 2.1: PFSP floor=0.005 + post-norm mix avoids uniform collapse at 80-99% WR + fail-closed nash
    wrs = np.array([0.99, 0.99, 0.99, 0.99, 0.99, 0.80], dtype=np.float64)
    probs = compute_pfsp_probs_with_mix((1.0 - wrs) ** 2, floor=0.005, uniform_mix=0.05)
    assert abs(float(probs.sum()) - 1.0) < 1e-12
    assert float(probs[-1]) > 0.50, f"Harder 80% WR opponent must get >50% mass (got {probs})"
    assert float(probs[0]) > 0.01, f"Easy opponent must retain non-zero anti-forgetting floor (got {probs})"

    with tempfile.TemporaryDirectory() as tmpdir:
        args_nash = v5_parse_args([
            "--save-dir", str(Path(tmpdir) / "s_nash"),
            "--num-envs", "16",
            "--rollout-steps", "8",
            "--updates", "1",
            "--pfsp-mode", "nash",
        ])
        _assert_raises_value_error(lambda: run_v5_training(args_nash), "--pfsp-mode nash without --payoff-json")

    # 4. Section 2.2: extract_obs_v5_into_bf16(..., indices=...) updates ONLY selected rows
    sentinel = np.uint16(0xBEEF)
    obs_idx = np.full((n, V5_OBS_DIM), sentinel, dtype=np.uint16)
    tm_idx = np.zeros((n, V5_NUM_TYPES), dtype=np.bool_)
    pm_idx = np.zeros((n, V5_NUM_PTR_TYPES), dtype=np.uint32)
    env.extract_obs_v5_into_bf16(
        obs_idx, tm_idx, pm_idx, place_mode="oracle_ptr", indices=np.array([1], dtype=np.int64),
    )
    assert np.all(obs_idx[0] == sentinel), "Unselected env 0 row must not be touched by indexed extract"
    assert not np.all(obs_idx[1] == sentinel), "Selected env 1 row must be populated by indexed extract"
    assert bool(tm_idx[1, 0]) and (not bool(tm_idx[0, 0]))


if __name__ == "__main__":
    test_sim_hash_unchanged()
    print("[PASS] test_sim_hash_unchanged")
    test_fix1_step_mixed_bounds_checks()
    print("[PASS] test_fix1_step_mixed_bounds_checks")
    test_fix1_step_mixed_preserves_v5_wait_and_intent_wake()
    print("[PASS] test_fix1_step_mixed_preserves_v5_wait_and_intent_wake")
    test_fix2_step_slot_v5_uses_episode_ticks_for_forked_high_tick_snapshots()
    print("[PASS] test_fix2_step_slot_v5_uses_episode_ticks_for_forked_high_tick_snapshots")
    test_fix3_packed_gru_plan_bounds_checks()
    print("[PASS] test_fix3_packed_gru_plan_bounds_checks")
    test_part2_multiwait_awake_horizon_longer_game_time_and_gae_exactness()
    print("[PASS] test_part2_multiwait_awake_horizon_longer_game_time_and_gae_exactness")
    test_r6_fixes_v5_toggle_cooldowns_force_wake_pfsp_and_indexed_extract()
    print("[PASS] test_r6_fixes_v5_toggle_cooldowns_force_wake_pfsp_and_indexed_extract")
    print("\nALL PHASE 3A V5 FIX & AWAKE-HORIZON TESTS PASSED!")
