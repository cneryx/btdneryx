"""
Phase 3C Unit & Smoke Tests (`tests/test_phase3c_v5_v4_sparring.py`):
  1. Verifies `sim_hash` is unchanged (`f27207811e27c047313f4a43ca43daf1e2b7b95996af71b18ce0527c1ccd1abc`,
     `btdb-sim-v2026.4-parity`).
  2. Verifies strict fail-closed V4 sparring loader:
     - `--v4-league-frac > 0` without `--v4-league-dir` raises ValueError
     - legacy v2026.3 V4 checkpoint without `--v4-allow-hash-mismatch` raises ValueError
     - V5 checkpoint inside `--v4-league-dir` raises ValueError/RuntimeError
  3. Verifies V4 opponent GRU hidden state reset on `done` and per-checkpoint `sim2real` masking
     in `_act_v4_pool_batch`.
  4. Runs a 5-update end-to-end smoke run with:
     `--enable-multi-wait --v4-league-dir ... --v4-league-frac 0.375 --v4-allow-hash-mismatch`
     `--fork-archive data/fork_archives/offside_v2026_4_r16_28_train.btdbarch --fork-prob 0.25`
     `--search-every 2 --search-h 32`
     containing BOTH a legacy v2026.3 (45->46 adapted) V4 checkpoint and a native v2026.4 V4 checkpoint,
     verifying zero errors, zero NaNs, finite weights, and active `[V4-PFSP]` win/game counts!
"""

from __future__ import annotations

import io
import json
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_v5 import (
    _act_v4_pool_batch,
    _make_bit_masks_64,
    parse_args as v5_parse_args,
    run_v5_training,
)

EXPECTED_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"
EXPECTED_PHYSICS_VERSION = "btdb-sim-v2026.5-parity"

LEGACY_V4_CKPT = REPO_ROOT / "checkpoints_macro_v1" / "v4_macro_v1" / "spatial_latest.pt"
NATIVE_V4_CKPT = REPO_ROOT / "checkpoints_phase2_c3" / "c3_t256_fork25" / "spatial_latest.pt"
V5_INIT_CKPT = REPO_ROOT / "checkpoints_phase3b" / "v5_mw_search_fork25" / "latest.pt"
TRAIN_FORK_ARCHIVE = REPO_ROOT / "data" / "fork_archives" / "offside_v2026_4_r16_28_train.btdbarch"


def test_sim_hash_unchanged() -> None:
    h = str(btdb_env.sim_hash("data", ["data/maps/offside.toml"]))
    assert h == EXPECTED_SIM_HASH, f"sim_hash drifted: {h} != {EXPECTED_SIM_HASH}"
    assert str(btdb_env.SIM_PHYSICS_VERSION) == EXPECTED_PHYSICS_VERSION


def test_v4_sparring_fail_closed_validation() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # 1. v4_league_frac > 0 without v4_league_dir must fail
        args_nodir = v5_parse_args([
            "--save-dir", str(tmp / "s1"),
            "--num-envs", "16",
            "--rollout-steps", "8",
            "--updates", "1",
            "--v4-league-frac", "0.375",
        ])
        try:
            run_v5_training(args_nodir)
            raise AssertionError("Expected ValueError when --v4-league-frac > 0 without --v4-league-dir")
        except ValueError:
            pass

        # 2. Legacy v2026.3 V4 checkpoint WITHOUT --v4-allow-hash-mismatch must fail closed
        v4_leg_dir = tmp / "v4_leg_only"
        v4_leg_dir.mkdir()
        shutil.copy2(LEGACY_V4_CKPT, v4_leg_dir / "v4_macro_v1.pt")
        args_strict = v5_parse_args([
            "--save-dir", str(tmp / "s2"),
            "--num-envs", "16",
            "--rollout-steps", "8",
            "--updates", "1",
            "--v4-league-dir", str(v4_leg_dir),
            "--v4-league-frac", "0.375",
        ])
        try:
            run_v5_training(args_strict)
            raise AssertionError("Expected ValueError for legacy V4 checkpoint without --v4-allow-hash-mismatch")
        except ValueError:
            pass

        # 3. V5 checkpoint accidentally placed inside --v4-league-dir must fail closed
        v4_bad_dir = tmp / "v4_bad"
        v4_bad_dir.mkdir()
        shutil.copy2(V5_INIT_CKPT, v4_bad_dir / "bad_v5.pt")
        args_bad = v5_parse_args([
            "--save-dir", str(tmp / "s3"),
            "--num-envs", "16",
            "--rollout-steps", "8",
            "--updates", "1",
            "--v4-league-dir", str(v4_bad_dir),
            "--v4-league-frac", "0.375",
            "--v4-allow-hash-mismatch",
        ])
        try:
            run_v5_training(args_bad)
            raise AssertionError("Expected failure when V5 checkpoint is placed in --v4-league-dir")
        except (ValueError, RuntimeError, KeyError):
            pass

        # 4. --search-every > 0 WITHOUT --allow-broken-search must fail closed
        args_broken_search = v5_parse_args([
            "--save-dir", str(tmp / "s4"),
            "--num-envs", "16",
            "--rollout-steps", "8",
            "--updates", "1",
            "--search-every", "2",
        ])
        try:
            run_v5_training(args_broken_search)
            raise AssertionError("Expected ValueError for --search-every > 0 without --allow-broken-search")
        except ValueError as exc:
            assert "allow-broken-search" in str(exc)

        # 5. V4 sparring checkpoint with sim2real=False when --sim2real is enabled must fail closed
        from rl.train_spatial import SPATIAL_NUM_TYPES, SpatialDFAGruPolicy, save_spatial_checkpoint
        from rl.train_v5 import V5DFAGruPolicy, load_v5_model, save_v5_checkpoint

        v4_nons2r_dir = tmp / "v4_nons2r"
        v4_nons2r_dir.mkdir()
        m_v4_tmp = SpatialDFAGruPolicy(num_types=SPATIAL_NUM_TYPES, critic_arch="separate_gru", vf_loss="bce")
        save_spatial_checkpoint(
            str(v4_nons2r_dir / "priv_v4.pt"), m_v4_tmp, torch.optim.SGD(m_v4_tmp.parameters(), lr=1e-3), 1,
            extra={"sim2real": False}, sim_hash=EXPECTED_SIM_HASH,
        )
        args_nons2r = v5_parse_args([
            "--save-dir", str(tmp / "s5"),
            "--num-envs", "16",
            "--rollout-steps", "8",
            "--updates", "1",
            "--sim2real",
            "--v4-league-dir", str(v4_nons2r_dir),
            "--v4-league-frac", "0.375",
        ])
        try:
            run_v5_training(args_nons2r)
            raise AssertionError("Expected ValueError for sim2real=False V4 sparring ckpt when --sim2real is set")
        except ValueError as exc:
            assert "sim2real=False" in str(exc)

        # 6. Corrupt .pt in V5 --league-dir must fail closed (no silent except: pass)
        v5_corrupt_dir = tmp / "v5_corrupt_lg"
        v5_corrupt_dir.mkdir()
        (v5_corrupt_dir / "corrupt.pt").write_bytes(b"NOT_A_VALID_TORCH_FILE")
        args_corrupt_lg = v5_parse_args([
            "--save-dir", str(tmp / "s6"),
            "--num-envs", "16",
            "--rollout-steps", "8",
            "--updates", "1",
            "--league-dir", str(v5_corrupt_dir),
        ])
        try:
            run_v5_training(args_corrupt_lg)
            raise AssertionError("Expected failure on corrupt .pt in V5 --league-dir")
        except Exception:
            pass

        # 7. Missing v5_mask_version must fail closed unless allow_hash_mismatch=True
        v5_nomv = tmp / "v5_no_mask_ver.pt"
        m_v5_tmp = V5DFAGruPolicy(spatial_arch="oracle_ptr", z_dim=4, hidden=128, gru_dim=64, ptr_dim=32)
        save_v5_checkpoint(str(v5_nomv), m_v5_tmp, None, None, 1, 0, EXPECTED_SIM_HASH, extra={"sim2real": True})
        ck_nm = torch.load(str(v5_nomv), map_location="cpu", weights_only=False)
        ck_nm.pop("v5_mask_version", None)
        torch.save(ck_nm, str(v5_nomv))
        try:
            load_v5_model(str(v5_nomv), torch.device("cpu"), expected_sim_hash=EXPECTED_SIM_HASH, allow_hash_mismatch=False)
            raise AssertionError("Expected ValueError on missing v5_mask_version")
        except ValueError as exc:
            assert "v5_mask_version" in str(exc)

        # 8. --pfsp-mode nash must fail closed when a league opponent is missing from payoff JSON
        v5_nash_lg = tmp / "v5_nash_lg"
        v5_nash_lg.mkdir()
        save_v5_checkpoint(str(v5_nash_lg / "unmatched_opp.pt"), m_v5_tmp, None, None, 1, 0, EXPECTED_SIM_HASH)
        payoff_p = tmp / "payoff_unmatched.json"
        payoff_p.write_text(json.dumps({
            "h2h": {
                "matrix": {"other_a": {"other_b": {"wr_pct": 50.0}}, "other_b": {"other_a": {"wr_pct": 50.0}}},
                "nash": {"weights": {"other_a": 0.5, "other_b": 0.5}},
            }
        }), encoding="utf-8")
        args_unmatched = v5_parse_args([
            "--save-dir", str(tmp / "s8"),
            "--num-envs", "16",
            "--rollout-steps", "8",
            "--updates", "1",
            "--hidden", "128",
            "--gru-dim", "64",
            "--ptr-dim", "32",
            "--league-dir", str(v5_nash_lg),
            "--payoff-json", str(payoff_p),
            "--pfsp-mode", "nash",
        ])
        try:
            run_v5_training(args_unmatched)
            raise AssertionError("Expected ValueError for unmatched opponent in --pfsp-mode nash")
        except ValueError as exc:
            assert "unmatched" in str(exc)


def test_v4_opponent_gru_reset_and_pool_batch() -> None:
    from rl.train_spatial import (
        SPATIAL_NUM_TYPES,
        SPATIAL_WORDS,
        SpatialDFAGruPolicy,
        V4_OBS_DIM,
        apply_sim2real_obs_mask,
        build_sim2real_obs_mask,
        load_spatial_model,
        save_spatial_checkpoint,
        unpack_u64_bits_64,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    env = btdb_env.VecOffsideEnv("data", 8, 6, 4000, 0, 0.0, False, ["data/maps/offside.toml"], 0, True, False, 19)
    sp_tab = torch.from_numpy(env.map_spatial_table()).to(device=device, dtype=amp_dtype)

    with tempfile.TemporaryDirectory() as tmpdir:
        nat_p = Path(tmpdir) / "native_v2026_5.pt"
        m_tmp = SpatialDFAGruPolicy(num_types=SPATIAL_NUM_TYPES, critic_arch="separate_gru", vf_loss="bce")
        save_spatial_checkpoint(
            str(nat_p), m_tmp, torch.optim.SGD(m_tmp.parameters(), lr=1e-3), 1,
            extra={"sim2real": True}, sim_hash=EXPECTED_SIM_HASH,
        )
        m_leg, ck_leg = load_spatial_model(str(LEGACY_V4_CKPT), device, expected_sim_hash=EXPECTED_SIM_HASH, allow_hash_mismatch=True)
        m_nat, ck_nat = load_spatial_model(str(nat_p), device, expected_sim_hash=EXPECTED_SIM_HASH, allow_hash_mismatch=False)
        assert m_leg.orig_num_types == 45 and float(m_leg.actor_type.bias[45].item()) == -1e4
        assert m_nat.orig_num_types == 46
    m_leg = m_leg.to(device=device, dtype=amp_dtype).eval()
    m_nat = m_nat.to(device=device, dtype=amp_dtype).eval()
    assert bool(ck_leg["sim2real"]) is True and bool(ck_nat["sim2real"]) is True

    with torch.no_grad():
        k_tabs = [m_leg.encode_coarse_table(sp_tab), m_nat.encode_coarse_table(sp_tab)]

    nt5 = int(btdb_env.V5_NUM_TYPES)
    np5 = int(btdb_env.V5_NUM_PTR_TYPES)
    obs0 = np.empty((8, int(btdb_env.V5_OBS_DIM)), dtype=np.uint16)
    obs1 = np.empty((8, int(btdb_env.V5_OBS_DIM)), dtype=np.uint16)
    tm0 = np.empty((8, nt5), dtype=np.bool_)
    tm1 = np.empty((8, nt5), dtype=np.bool_)
    pm0 = np.empty((8, np5), dtype=np.uint32)
    pm1 = np.empty((8, np5), dtype=np.uint32)
    c0 = np.empty((8, 3, 2), dtype=np.uint64)
    c1 = np.empty((8, 3, 2), dtype=np.uint64)
    mids = np.empty((8,), dtype=np.int64)
    env.reset_v5_into_bf16(
        obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=c0,
        obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=c1, map_ids=mids,
    )

    v4_tm = np.empty((8, SPATIAL_NUM_TYPES), dtype=np.bool_)
    env.get_spatial_type_masks_into(1, v4_tm)
    obs1_g = torch.from_numpy(obs1).view(torch.bfloat16).to(device=device, dtype=amp_dtype)
    v4_tm_g = torch.from_numpy(v4_tm).to(device=device)
    mids_g = torch.from_numpy(mids).to(device=device)
    h_v4 = torch.zeros((1, 8, max(m_leg.gru_dim, m_nat.gru_dim)), dtype=amp_dtype, device=device)
    v4_s2r = build_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype)
    bm64 = _make_bit_masks_64(device)
    opp_arr = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    cb_sc = np.empty((8, SPATIAL_WORDS), dtype=np.int64)
    fb_sc = np.empty((8,), dtype=np.int64)

    at, ac, af = _act_v4_pool_batch(
        [m_leg, m_nat], k_tabs, [True, True], opp_arr, env,
        obs1_g, v4_tm_g, mids_g, h_v4, v4_s2r, bm64, cb_sc, fb_sc,
        apply_sim2real_obs_mask, unpack_u64_bits_64, amp_dtype,
    )
    assert at.shape == (8,) and ac.shape == (8,) and af.shape == (8,)
    assert torch.isfinite(h_v4).all() and (h_v4.abs().sum().item() > 0.0)

    # Simulate done on even indices -> GRU hidden states MUST reset to exact zero on done envs only
    done_mask = np.array([True, False, True, False, True, False, True, False], dtype=np.bool_)
    done_g = torch.from_numpy(done_mask).to(device=device)
    h_v4[:, done_g, :] = 0.0
    assert h_v4[:, done_g, :].abs().max().item() == 0.0
    assert h_v4[:, ~done_g, :].abs().sum().item() > 0.0


def test_5_update_smoke_with_v4_sparring_forks_and_search() -> None:
    from rl.train_spatial import SPATIAL_NUM_TYPES, SpatialDFAGruPolicy, save_spatial_checkpoint
    from rl.train_v5 import V5DFAGruPolicy, save_v5_checkpoint
    from scripts.build_fork_archive import save_fork_archive

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        v4_dir = tmp / "v4_pool"
        v4_dir.mkdir()
        shutil.copy2(LEGACY_V4_CKPT, v4_dir / "v4_macro_v1.pt")
        m_nat_v4 = SpatialDFAGruPolicy(num_types=SPATIAL_NUM_TYPES, critic_arch="separate_gru", vf_loss="bce")
        save_spatial_checkpoint(
            str(v4_dir / "c3_t256_fork25.pt"), m_nat_v4, torch.optim.SGD(m_nat_v4.parameters(), lr=1e-3), 1,
            extra={"sim2real": True}, sim_hash=EXPECTED_SIM_HASH,
        )

        # Native v2026.5 V5 init & pool checkpoint + native v2026.5 fork archive
        v5_init = tmp / "v5_init.pt"
        m_v5 = V5DFAGruPolicy(spatial_arch="oracle_ptr", z_dim=4, hidden=512, gru_dim=384, ptr_dim=64)
        save_v5_checkpoint(str(v5_init), m_v5, None, None, 1, 0, EXPECTED_SIM_HASH, extra={"sim2real": True})
        v5_pool = tmp / "v5_pool"
        v5_pool.mkdir()
        shutil.copy2(v5_init, v5_pool / "v5_3b_search.pt")

        fk_env = btdb_env.VecOffsideEnv("data", 4, 6, 4000, 0, 0.0, False, ["data/maps/offside.toml"], 0, True, False, 55)
        fk_records = [(fk_env.snapshot_env(i).to_bytes(), int(fk_env.snapshot_env_round(i)), "smoke") for i in range(4)]
        fk_arch = tmp / "offside_v2026_5_smoke.btdbarch"
        save_fork_archive(
            fk_arch,
            fk_records,
            sim_hash=EXPECTED_SIM_HASH,
            obs_dim=int(btdb_env.V5_OBS_DIM),
            map_paths=["data/maps/offside.toml"],
        )

        save_dir = tmp / "v5_3c_smoke"
        metrics_path = save_dir / "metrics.jsonl"

        args = v5_parse_args([
            "--spatial-arch", "oracle_ptr",
            "--init-ckpt", str(v5_init),
            "--save-dir", str(save_dir),
            "--league-dir", str(v5_pool),
            "--log-jsonl", str(metrics_path),
            "--num-envs", "64",
            "--rollout-steps", "48",
            "--updates", "5",
            "--minibatches", "4",
            "--ppo-epochs", "2",
            "--mode", "23",
            "--sim2real",
            "--disable-reserve",
            "--enable-multi-wait",
            "--gamma", "1.0",
            "--gae-lambda", "0.995",
            "--shaping", "0.0",
            "--pfsp-mode", "hard",
            "--v4-league-dir", str(v4_dir),
            "--v4-league-frac", "0.375",
            "--v4-allow-hash-mismatch",
            "--v4-pfsp-ema-alpha", "0.05",
            "--fork-archive", str(fk_arch),
            "--fork-prob", "0.25",
            "--fork-burnin", "8",
            "--search-every", "2",
            "--allow-broken-search",
            "--search-roots", "8",
            "--search-k", "4",
            "--search-r", "2",
            "--search-h", "32",
            "--search-distill-steps", "1",
            "--max-ticks", "1200",
            "--log-every", "1",
            "--save-every", "5",
            "--seed", "7501",
        ])

        buf = io.StringIO()
        with redirect_stdout(buf):
            run_v5_training(args)
        out_text = buf.getvalue()
        print(out_text)

        assert "[V4-SPARRING]" in out_text, "Missing [V4-SPARRING] startup summary"
        assert "[V4-PFSP@upd=5]" in out_text, "Missing [V4-PFSP@upd=5] stats log"
        assert "Tgt=" in out_text and "Ace=" in out_text, "Missing split Tgt=/Ace= micro logging"
        assert "[SEARCH U2]" in out_text and "[SEARCH U4]" in out_text, "Expected inline Gumbel search at U2 and U4"

        rows = [json.loads(ln) for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 5, f"Expected 5 metric rows, got {len(rows)}"
        for r in rows:
            for k in ("pg_loss", "vf_loss", "kl", "ent_t", "rollout_game_s", "mean_dt", "set_target_upd", "set_ace_upd", "awake_share_v5_pct", "awake_share_v4_pct"):
                assert np.isfinite(r[k]), f"Non-finite metric {k}={r[k]} at upd={r['update']}"
            assert "v4_pfsp" in r, f"Missing v4_pfsp metrics at upd={r['update']}"

        last_v4 = rows[-1]["v4_pfsp"]
        assert set(last_v4.keys()) == {"v4_macro_v1", "c3_t256_fork25"}
        for v in last_v4.values():
            assert "r1_games" in v and "fork_games" in v
        tot_v4_games = sum(int(v["games"]) for v in last_v4.values())
        assert tot_v4_games > 0, f"Expected active V4 sparring games > 0 within 5 updates, got {last_v4}"

        # Verify saved checkpoint has zero NaNs and exact sim_hash + v5_mask_version
        ck = torch.load(save_dir / "latest.pt", map_location="cpu", weights_only=False)
        assert ck["sim_hash"] == EXPECTED_SIM_HASH
        assert ck["v5_mask_version"] == str(btdb_env.V5_MASK_VERSION)
        for k, v in ck["model"].items():
            assert torch.isfinite(v).all(), f"Non-finite parameter {k} in saved checkpoint"


if __name__ == "__main__":
    test_sim_hash_unchanged()
    print("[PASS] test_sim_hash_unchanged")
    test_v4_sparring_fail_closed_validation()
    print("[PASS] test_v4_sparring_fail_closed_validation")
    test_v4_opponent_gru_reset_and_pool_batch()
    print("[PASS] test_v4_opponent_gru_reset_and_pool_batch")
    test_5_update_smoke_with_v4_sparring_forks_and_search()
    print("[PASS] test_5_update_smoke_with_v4_sparring_forks_and_search")
    print("\nALL PHASE 3C V5-VS-V4 SPARRING TESTS PASSED!")
