"""
Unit & Integration Tests for Step 1: Hygiene, Eval & Repaired-PFSP Fixes.

Verifies:
  1. Fail-closed loading in `rl/train_spatial.py` (missing `--init-ckpt`, missing `--league-dir`,
     corrupt league `.pt`, arch-mismatched league `.pt`, and `sim_hash` mismatch vs override).
  2. Repaired PFSP (`--pfsp-ema-alpha`, `--pfsp-newest-frac`, `--pfsp-newest-prefix`):
     legacy default parity, EMA responsiveness, newest-exploiter probability reservation,
     and end-to-end smoke run in `run_ppo_training`.
  3. Retired leaked archive guard in `scripts/eval_r4_metrics.py` (`offside_dfa_brf_r14_35_v4.btdbarch`).
  4. Eval & reporting fixes in `scripts/eval_spatial_scoreboard.py` (truthful `sim2real` header,
     `W-D-L`, `(W+0.5*D)/N`, decisive WR `W/(W+L)`) and `scripts/eval_r20_crossover.py` (`ticks_per_s = 20.0`).
  5. Simulator `sim_hash` invariance (`c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228`).
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_spatial import (
    SPATIAL_NUM_TYPES,
    SpatialDFAGruPolicy,
    V4_MASK_VERSION,
    _adapt_spatial_state_dict,
    _load_state_dict_inplace,
    compute_pfsp_probs,
    compute_pfsp_probs_with_mix,
    load_league_snapshots,
    load_spatial_model,
    parse_args as spatial_parse_args,
    run_ppo_training,
    save_spatial_checkpoint,
)
from scripts.build_fork_archive import check_fork_archive_not_retired, load_fork_archive
from scripts.eval_r4_metrics import check_lategame_archive_not_retired
from scripts.eval_spatial_scoreboard import (
    _aggregate_bot_results,
    _outcome_summary_fields,
    _summarize_bot_telemetry,
    main as scoreboard_main,
    render_markdown,
)

EXPECTED_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_1_sim_hash_unchanged() -> None:
    actual = str(btdb_env.sim_hash("data", ["data/maps/offside.toml"]))
    assert actual == EXPECTED_SIM_HASH, f"sim_hash drifted: {actual} != {EXPECTED_SIM_HASH}"
    print("[PASS] test_1_sim_hash_unchanged")


def test_2_fail_closed_init_and_league_loading() -> None:
    dev = _device()
    amp_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    model = SpatialDFAGruPolicy().to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # 2a. Missing --init-ckpt MUST raise FileNotFoundError (no silent fresh-init fallback)
        missing_ckpt = tmp / "does_not_exist.pt"
        args_missing_init = spatial_parse_args([
            "--init-ckpt", str(missing_ckpt),
            "--save-dir", str(tmp / "save_missing"),
            "--updates", "1",
            "--num-envs", "16",
            "--rollout-steps", "8",
            "--eval-games", "0",
            "--no-cuda-graph",
        ])
        raised_missing = False
        try:
            run_ppo_training(args_missing_init)
        except FileNotFoundError:
            raised_missing = True
        assert raised_missing, "Missing --init-ckpt must raise FileNotFoundError"

        # 2b. Missing --league-dir (with cycle_updates == 0) MUST raise FileNotFoundError
        args_missing_lg = spatial_parse_args([
            "--league-dir", str(tmp / "no_such_league"),
            "--save-dir", str(tmp / "save_missing_lg"),
            "--updates", "1",
            "--num-envs", "16",
            "--rollout-steps", "8",
            "--eval-games", "0",
            "--no-cuda-graph",
        ])
        raised_missing_lg = False
        try:
            run_ppo_training(args_missing_lg)
        except FileNotFoundError:
            raised_missing_lg = True
        assert raised_missing_lg, "Missing --league-dir with cycle_updates=0 must raise FileNotFoundError"

        # 2c. Corrupt .pt in --league-dir MUST raise loudly (both direct helper & run_ppo_training)
        corrupt_dir = tmp / "corrupt_league"
        corrupt_dir.mkdir()
        save_spatial_checkpoint(str(corrupt_dir / "good.pt"), model, opt, 1, sim_hash=EXPECTED_SIM_HASH)
        (corrupt_dir / "corrupt.pt").write_bytes(b"NOT_A_VALID_TORCH_ARCHIVE")

        raised_corrupt_helper = False
        try:
            load_league_snapshots(str(corrupt_dir), model, amp_dtype, sim_hash_val=EXPECTED_SIM_HASH)
        except RuntimeError:
            raised_corrupt_helper = True
        assert raised_corrupt_helper, "Corrupt league checkpoint must raise RuntimeError"

        args_corrupt_lg = spatial_parse_args([
            "--league-dir", str(corrupt_dir),
            "--save-dir", str(tmp / "save_corrupt_lg"),
            "--updates", "1",
            "--num-envs", "16",
            "--rollout-steps", "8",
            "--mode", "22",
            "--eval-games", "0",
            "--no-cuda-graph",
        ])
        raised_corrupt_train = False
        try:
            run_ppo_training(args_corrupt_lg)
        except RuntimeError:
            raised_corrupt_train = True
        assert raised_corrupt_train, "run_ppo_training must fail loudly on corrupt league ckpt"

        # 2d. Arch-mismatched .pt in --league-dir MUST raise ValueError (not silently skip)
        arch_dir = tmp / "arch_mismatch_league"
        arch_dir.mkdir()
        small_model = SpatialDFAGruPolicy(hidden=128, gru_dim=64, ptr_dim=32).to(dev)
        save_spatial_checkpoint(
            str(arch_dir / "wrong_arch.pt"),
            small_model,
            torch.optim.SGD(small_model.parameters(), lr=1e-3),
            1,
            sim_hash=EXPECTED_SIM_HASH,
        )
        raised_arch = False
        try:
            load_league_snapshots(str(arch_dir), model, amp_dtype, sim_hash_val=EXPECTED_SIM_HASH)
        except ValueError as exc:
            assert "Architecture mismatch" in str(exc)
            raised_arch = True
        assert raised_arch, "Arch-mismatched league checkpoint must raise ValueError"

        # 2e. sim_hash mismatch in --league-dir raises by default, passes with allow_league_hash_mismatch=True
        hash_dir = tmp / "hash_mismatch_league"
        hash_dir.mkdir()
        save_spatial_checkpoint(str(hash_dir / "old_sim.pt"), model, opt, 1, sim_hash="0" * 64)
        raised_hash = False
        try:
            load_league_snapshots(str(hash_dir), model, amp_dtype, sim_hash_val=EXPECTED_SIM_HASH, allow_league_hash_mismatch=False)
        except ValueError as exc:
            assert "sim_hash mismatch" in str(exc)
            raised_hash = True
        assert raised_hash, "sim_hash-mismatched league ckpt must raise ValueError without override"

        sds, names, _ = load_league_snapshots(
            str(hash_dir), model, amp_dtype, sim_hash_val=EXPECTED_SIM_HASH, allow_league_hash_mismatch=True
        )
        assert len(sds) == 1 and names == ["old_sim"]

    print("[PASS] test_2_fail_closed_init_and_league_loading")


def test_3_repaired_pfsp_weights_and_smoke() -> None:
    # 3a. Default behavior uses compute_pfsp_probs_with_mix(floor=0.005, uniform_mix=0.05)
    names = ["champ_a", "champ_b", "newest_exp1", "exp_g2"]
    wins = np.array([90.0, 20.0, 50.0, 3.0], dtype=np.float64)
    games = np.array([100.0, 100.0, 100.0, 5.0], dtype=np.float64)  # idx 3 under-tested (<10)
    probs_default = compute_pfsp_probs(names, wins, games)
    exp_raw = np.array([
        (1.0 - 0.90) ** 2,  # 0.01 (> 0.005 floor, no premature 0.05 collapse!)
        (1.0 - 0.20) ** 2,  # 0.64
        (1.0 - 0.50) ** 2,  # 0.25
        1.0,                # <10 games -> 1.0
    ])
    exp_default = compute_pfsp_probs_with_mix(exp_raw, floor=0.005, uniform_mix=0.05)
    assert np.allclose(probs_default, exp_default, atol=1e-12), f"{probs_default} vs {exp_default}"

    # 3b. EMA PFSP reacts quickly when an opponent is solved or regresses
    # Opponent 0: lost 200 early, then won 150 recently -> cum WR = 150/350 = 0.429, EMA ~ 0.95 (solved!)
    # Opponent 1: won 200 early, then lost 150 recently -> cum WR = 200/350 = 0.571, EMA ~ 0.05 (regressed!)
    alpha = 0.02
    ema = np.array([0.5, 0.5], dtype=np.float64)
    for _ in range(200):
        ema[0] = (1.0 - alpha) * ema[0] + alpha * 0.0
        ema[1] = (1.0 - alpha) * ema[1] + alpha * 1.0
    for _ in range(150):
        ema[0] = (1.0 - alpha) * ema[0] + alpha * 1.0
        ema[1] = (1.0 - alpha) * ema[1] + alpha * 0.0
    assert ema[0] > 0.90 and ema[1] < 0.10, f"Unexpected EMA values: {ema}"

    cum_wins = np.array([150.0, 200.0], dtype=np.float64)
    cum_games = np.array([350.0, 350.0], dtype=np.float64)
    p_cum = compute_pfsp_probs(["opp0", "opp1"], cum_wins, cum_games, league_wr_ema=ema, pfsp_ema_alpha=0.0)
    p_ema = compute_pfsp_probs(["opp0", "opp1"], cum_wins, cum_games, league_wr_ema=ema, pfsp_ema_alpha=alpha)
    # Legacy cumulative mistakenly puts MORE weight on solved opp0 than regressed opp1!
    assert p_cum[0] > p_cum[1]
    # EMA PFSP strongly flips weight onto regressed opp1 (> 90%)!
    assert p_ema[1] > 0.90 and p_ema[0] < 0.10, f"EMA PFSP failed to flip weight: {p_ema}"

    # 3c. --pfsp-newest-frac reserves exact probability mass while newest group is NOT solved
    names_mix = ["hof_v1", "hof_v2", "newest_exp_a", "exp_b"]
    w_mix = np.array([80.0, 20.0, 90.0, 10.0], dtype=np.float64)
    g_mix = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)
    p_new = compute_pfsp_probs(
        names_mix, w_mix, g_mix,
        pfsp_newest_frac=0.50,
        pfsp_newest_prefixes=("newest_", "exp_"),
    )
    assert abs(p_new.sum() - 1.0) < 1e-12
    assert abs((p_new[2] + p_new[3]) - 0.50) < 1e-12, f"Expected 0.50 mass on newest group, got {p_new[2]+p_new[3]}"
    assert abs((p_new[0] + p_new[1]) - 0.50) < 1e-12, f"Expected 0.50 mass on rest group, got {p_new[0]+p_new[1]}"
    expected_rest = 0.50 * compute_pfsp_probs_with_mix(np.array([(1.0 - 0.80) ** 2, (1.0 - 0.20) ** 2]), floor=0.005, uniform_mix=0.05)
    assert np.allclose(p_new[:2], expected_rest, atol=1e-12)
    expected_newest = 0.50 * compute_pfsp_probs_with_mix(np.array([(1.0 - 0.90) ** 2, (1.0 - 0.10) ** 2]), floor=0.005, uniform_mix=0.05)
    assert np.allclose(p_new[2:], expected_newest, atol=1e-12)

    # 3c-ii. Once ALL newest exploiters are solved (wr >= 0.85 and games >= 100), reserve drops cleanly!
    w_solved = np.array([30.0, 50.0, 108.0, 99.0], dtype=np.float64)  # 90% WR on both newest opps
    g_solved = np.array([150.0, 150.0, 120.0, 110.0], dtype=np.float64)
    p_released = compute_pfsp_probs(
        names_mix, w_solved, g_solved,
        pfsp_newest_frac=0.50,
        pfsp_newest_prefixes=("newest_", "exp_"),
    )
    p_full_pool = compute_pfsp_probs(names_mix, w_solved, g_solved, pfsp_newest_frac=0.0)
    assert np.allclose(p_released, p_full_pool, atol=1e-12), (
        f"Expected newest reserve to drop once all newest opps solved: {p_released} vs {p_full_pool}"
    )
    assert (p_released[2] + p_released[3]) < 0.10, (
        f"Solved newest exploiters must not starve harder rest-pool opponents: {p_released}"
    )

    # 3d. Fallback when no snapshot matches prefix -> standard full-pool PFSP
    p_fallback = compute_pfsp_probs(
        ["hof_v1", "hof_v2"],
        np.array([80.0, 20.0]),
        np.array([100.0, 100.0]),
        pfsp_newest_frac=0.50,
        pfsp_newest_prefixes=("newest_",),
    )
    p_std = compute_pfsp_probs(["hof_v1", "hof_v2"], np.array([80.0, 20.0]), np.array([100.0, 100.0]))
    assert np.allclose(p_fallback, p_std, atol=1e-12)

    # 3e. End-to-end tiny smoke run in train_spatial.py with EMA + newest_frac flags
    dev = _device()
    model = SpatialDFAGruPolicy().to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        lg = tmp / "lg"
        lg.mkdir()
        save_spatial_checkpoint(str(lg / "hof_base.pt"), model, opt, 1, extra={"sim2real": True}, sim_hash=EXPECTED_SIM_HASH)
        save_spatial_checkpoint(str(lg / "newest_exp1.pt"), model, opt, 2, extra={"sim2real": True}, sim_hash=EXPECTED_SIM_HASH)
        s_args = spatial_parse_args([
            "--save-dir", str(tmp / "save_pfsp"),
            "--league-dir", str(lg),
            "--league-frac", "0.5",
            "--pfsp-ema-alpha", "0.02",
            "--pfsp-newest-frac", "0.50",
            "--pfsp-newest-prefix", "newest_,exp_",
            "--updates", "2",
            "--num-envs", "16",
            "--rollout-steps", "8",
            "--max-ticks", "400",
            "--minibatches", "2",
            "--ppo-epochs", "1",
            "--mode", "22",
            "--eval-games", "0",
            "--no-cuda-graph",
            "--sim2real",
        ])
        run_ppo_training(s_args)
        assert (tmp / "save_pfsp" / "spatial_latest.pt").exists()

    print("[PASS] test_3_repaired_pfsp_weights_and_smoke")


def test_4_retired_archive_guard_and_eval_reporting() -> None:
    # 4a. Retired archive guard in scripts/eval_r4_metrics.py
    leaked = "data/fork_archives/offside_dfa_brf_r14_35_v4.btdbarch"
    raised = False
    try:
        check_lategame_archive_not_retired(leaked, allow_retired=False)
    except ValueError as exc:
        assert "twin-shuffle leakage" in str(exc)
        raised = True
    assert raised, "Retired leaked archive must raise ValueError unless allow_retired=True"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        msg = check_lategame_archive_not_retired(leaked, allow_retired=True)
        assert msg is not None and "RETIRED ARCHIVE" in msg
        assert len(caught) >= 1

    assert check_lategame_archive_not_retired("data/fork_archives/clean_ep_split_v5.btdbarch") is None

    # 4b. eval_spatial_scoreboard.py: truthful sim2real header + W-D-L + DecWR W/(W+L) + (W+0.5D)/N
    m = _outcome_summary_fields(wins=60, draws=20, losses=20)
    assert m["wdl"] == "60-20-20"
    assert abs(m["wr_pct"] - 70.0) < 1e-6       # (60 + 0.5*20) / 100 = 70.0%
    assert abs(m["decisive_wr_pct"] - 75.0) < 1e-6  # 60 / (60 + 20) = 75.0%

    m_draws_only = _outcome_summary_fields(wins=0, draws=10, losses=0)
    assert m_draws_only["wdl"] == "0-10-0"
    assert abs(m_draws_only["wr_pct"] - 50.0) < 1e-6
    assert m_draws_only["decisive_wr_pct"] is None

    # Smoke test full CLI with --per-ckpt-sim2real on two sim2real=True checkpoints
    dev = _device()
    sp_m = SpatialDFAGruPolicy().to(dev)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        a_pt = tmp / "ck_a.pt"
        b_pt = tmp / "ck_b.pt"
        save_spatial_checkpoint(str(a_pt), sp_m, torch.optim.SGD(sp_m.parameters(), lr=1e-3), 1, extra={"sim2real": True}, sim_hash=EXPECTED_SIM_HASH)
        save_spatial_checkpoint(str(b_pt), sp_m, torch.optim.SGD(sp_m.parameters(), lr=1e-3), 2, extra={"sim2real": True}, sim_hash=EXPECTED_SIM_HASH)
        out_json = tmp / "sb.json"
        out_md = tmp / "sb.md"
        rc = scoreboard_main([
            "--ckpts", str(a_pt), str(b_pt),
            "--bots", "ProFarm",
            "--games", "4",
            "--h2h", "--h2h-games", "4",
            "--batch-size", "4",
            "--max-ticks", "400",
            "--per-ckpt-sim2real",
            "--seed", "42",
            "--out-json", str(out_json),
            "--out-md", str(out_md),
        ])
        assert rc == 0
        rep = json.loads(out_json.read_text(encoding="utf-8"))
        md = out_md.read_text(encoding="utf-8")
        assert rep["config"]["effective_sim2real"] is True
        assert "sim2real=True (per_ckpt_sim2real=True)" in md, f"Header sim2real bug still present:\n{md[:500]}"
        assert "sim2real=False" not in md.splitlines()[4], f"Unexpected sim2real=False in header: {md.splitlines()[4]}"
        assert "W-D-L" in md and "DecWR% W/(W+L)" in md and "(W+0.5D)/N" in md
        bot_r = rep["checkpoints"][0]["bots"]["ProFarm"]
        assert "wdl" in bot_r and "decisive_wr_pct" in bot_r and "wr_pct" in bot_r
        h2h_r = rep["h2h"]["pairs"][0]
        assert "wdl" in h2h_r and "decisive_wr_pct" in h2h_r and "wr_pct" in h2h_r

    # 4c. eval_r20_crossover.py ticks_per_s == 20.0 (not 60.0) and no shared gen_opp
    r20_src = (REPO_ROOT / "scripts" / "eval_r20_crossover.py").read_text(encoding="utf-8")
    assert "ticks_per_s = 20.0" in r20_src
    assert "ticks_per_s = 60.0" not in r20_src
    assert "gen_opp = torch.Generator" not in r20_src

    print("[PASS] test_4_retired_archive_guard_and_eval_reporting")


def test_5_phase1_parity_and_harness_guards() -> None:
    dev = _device()
    amp_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32

    # 5a. Legacy 45 -> 46 actor_type compatibility (Fix #2: frozen -1e4 bias + mask_legacy_action_types; trainable -6.0)
    assert SPATIAL_NUM_TYPES == 46
    assert int(btdb_env.V4_OBS_DIM) == 1066 and int(btdb_env.V4_BASE_OBS_DIM) == 994
    assert V4_MASK_VERSION == "v4-mask-2026.5-ace2s-24sends"
    legacy_m = SpatialDFAGruPolicy(num_types=45).to(dev)
    legacy_sd = legacy_m.state_dict()
    adapted = _adapt_spatial_state_dict(legacy_sd, target_num_types=46)
    assert adapted["actor_type.weight"].shape == (46, legacy_m.gru_dim)
    assert adapted["actor_type.bias"].shape == (46,)
    assert torch.equal(adapted["actor_type.weight"][:45], legacy_sd["actor_type.weight"])
    assert torch.equal(adapted["actor_type.bias"][:45], legacy_sd["actor_type.bias"])
    assert torch.all(adapted["actor_type.weight"][45] == 0.0)
    assert float(adapted["actor_type.bias"][45].item()) == -1e4

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        leg_pt = tmp / "legacy_45.pt"
        save_spatial_checkpoint(
            str(leg_pt), legacy_m, torch.optim.SGD(legacy_m.parameters(), lr=1e-3), 1,
            extra={"sim2real": True}, sim_hash="0" * 64,
        )
        # Frozen load (default for_training=False): bias[45] == -1e4, orig_num_types == 45, exact 0.0 prob on action 45!
        loaded_m, loaded_ck = load_spatial_model(
            str(leg_pt), dev, expected_sim_hash=EXPECTED_SIM_HASH, allow_hash_mismatch=True,
        )
        loaded_m.eval()
        assert loaded_m.num_types == 46
        assert loaded_m.orig_num_types == 45
        assert loaded_m.actor_type.weight.shape[0] == 46
        assert torch.all(loaded_m.actor_type.weight[45] == 0.0)
        assert float(loaded_m.actor_type.bias[45].item()) == -1e4
        assert loaded_ck["v4_mask_version"] == V4_MASK_VERSION
        with torch.no_grad():
            dummy_obs = torch.zeros((4, loaded_m.obs_dim), dtype=torch.float32, device=dev)
            dummy_h = loaded_m.init_hidden(4, dev, dtype=torch.float32)
            t_logits, _, _, _ = loaded_m.forward_trunk_step(dummy_obs, dummy_h)
            t_mask_all = torch.ones((4, 46), dtype=torch.bool, device=dev)
            probs_unmasked = torch.softmax(t_logits.float(), dim=-1)
            assert float(probs_unmasked[:, 45].max().item()) < 1e-6, (
                f"Frozen 45->46 checkpoint must have < 1e-6 prob on action 45 even unmasked, got {probs_unmasked[:, 45].max().item()}"
            )
            t_mask_eff = loaded_m.mask_legacy_action_types(t_mask_all)
            assert not bool(t_mask_eff[:, 45].any().item()), "mask_legacy_action_types must set col 45 False for frozen legacy ckpt"
            assert bool(t_mask_eff[:, :45].all().item())

        # Trainable warm-start load (for_training=True): bias[45] == -6.0, orig_num_types == 46
        warm_m, _ = load_spatial_model(
            str(leg_pt), dev, expected_sim_hash=EXPECTED_SIM_HASH, allow_hash_mismatch=True, for_training=True,
        )
        assert warm_m.orig_num_types == 46
        assert abs(float(warm_m.actor_type.bias[45].item()) - (-6.0)) < 1e-6

        # v4_mask_version mismatch must fail closed when allow_hash_mismatch=False
        bad_mv_pt = tmp / "bad_mask_ver.pt"
        ck_bad = torch.load(str(leg_pt), map_location="cpu", weights_only=False)
        ck_bad["sim_hash"] = EXPECTED_SIM_HASH
        ck_bad["v4_mask_version"] = "v4-mask-2026.4-ace2s-24sends"
        torch.save(ck_bad, str(bad_mv_pt))
        mv_failed = False
        try:
            load_spatial_model(str(bad_mv_pt), dev, expected_sim_hash=EXPECTED_SIM_HASH, allow_hash_mismatch=False)
        except ValueError:
            mv_failed = True
        assert mv_failed, "load_spatial_model must fail closed on v4_mask_version mismatch"

        # Missing/empty v4_mask_version must also fail closed when allow_hash_mismatch=False
        missing_mv_pt = tmp / "missing_mask_ver.pt"
        ck_missing_mv = torch.load(str(leg_pt), map_location="cpu", weights_only=False)
        ck_missing_mv["sim_hash"] = EXPECTED_SIM_HASH
        ck_missing_mv.pop("v4_mask_version", None)
        torch.save(ck_missing_mv, str(missing_mv_pt))
        missing_mv_failed = False
        try:
            load_spatial_model(str(missing_mv_pt), dev, expected_sim_hash=EXPECTED_SIM_HASH, allow_hash_mismatch=False)
        except ValueError:
            missing_mv_failed = True
        assert missing_mv_failed, "load_spatial_model must fail closed on missing v4_mask_version"

        # Real legacy checkpoint compatibility check (if present on disk)
        macro_v1 = REPO_ROOT / "checkpoints_macro_v1" / "v4_macro_v1" / "spatial_latest.pt"
        if macro_v1.exists():
            m_real, _ = load_spatial_model(
                str(macro_v1), dev, expected_sim_hash=EXPECTED_SIM_HASH, allow_hash_mismatch=True
            )
            assert m_real.num_types == 46
            assert m_real.orig_num_types == 45
            assert torch.all(m_real.actor_type.weight[45] == 0.0)
            assert float(m_real.actor_type.bias[45].item()) == -1e4

        # 5b. _load_state_dict_inplace fails closed on missing / unexpected / shape-mismatched actor keys
        dst_m = SpatialDFAGruPolicy().to(dev, dtype=amp_dtype)
        valid_sd = {k: v.detach().to(dtype=amp_dtype) for k, v in dst_m.state_dict().items() if not k.startswith(("critic.", "critic_enc.", "critic_gru.", "critic_head."))}
        _load_state_dict_inplace(dst_m, valid_sd)

        missing_sd = dict(valid_sd)
        missing_sd.pop("actor_type.bias")
        for bad_sd, label in [
            (missing_sd, "missing key"),
            ({**valid_sd, "extra_bogus.weight": torch.zeros(1, dtype=amp_dtype, device=dev)}, "unexpected key"),
            ({**valid_sd, "actor_type.bias": torch.zeros(45, dtype=amp_dtype, device=dev)}, "shape mismatch"),
        ]:
            failed = False
            try:
                _load_state_dict_inplace(dst_m, bad_sd)
            except ValueError:
                failed = True
            assert failed, f"_load_state_dict_inplace must fail closed on {label}"

        # 5c. Empty --league-dir with league_frac > 0 & cycle_updates == 0 raises ValueError
        empty_lg = tmp / "empty_league"
        empty_lg.mkdir()
        args_empty = spatial_parse_args([
            "--league-dir", str(empty_lg),
            "--league-frac", "0.5",
            "--save-dir", str(tmp / "save_empty"),
            "--updates", "1",
            "--num-envs", "16",
            "--rollout-steps", "8",
            "--mode", "22",
            "--eval-games", "0",
            "--no-cuda-graph",
        ])
        raised_empty = False
        try:
            run_ppo_training(args_empty)
        except ValueError as exc:
            assert "0 .pt snapshots" in str(exc)
            raised_empty = True
        assert raised_empty, "Empty --league-dir must raise ValueError when league_frac > 0 and cycle_updates == 0"

        # 5d. Zero matches on --pfsp-newest-prefix when --pfsp-newest-frac > 0 raises ValueError
        no_match_lg = tmp / "nomatch_league"
        no_match_lg.mkdir()
        save_spatial_checkpoint(
            str(no_match_lg / "hof_only.pt"), dst_m.float(), torch.optim.SGD(dst_m.parameters(), lr=1e-3), 1,
            extra={"sim2real": True}, sim_hash=EXPECTED_SIM_HASH,
        )
        args_nomatch = spatial_parse_args([
            "--league-dir", str(no_match_lg),
            "--league-frac", "0.5",
            "--pfsp-newest-frac", "0.5",
            "--pfsp-newest-prefix", "newest_",
            "--save-dir", str(tmp / "save_nomatch"),
            "--updates", "1",
            "--num-envs", "16",
            "--rollout-steps", "8",
            "--mode", "22",
            "--eval-games", "0",
            "--no-cuda-graph",
        ])
        raised_nomatch = False
        try:
            run_ppo_training(args_nomatch)
        except ValueError as exc:
            assert "0 snapshots" in str(exc)
            raised_nomatch = True
        assert raised_nomatch, "Zero matches on --pfsp-newest-prefix must raise ValueError"

        # 5e. NaN / Inf guard in compute_pfsp_probs
        for bad_kwargs, label in [
            ({"league_wins": np.array([float("nan"), 10.0]), "league_games": np.array([20.0, 20.0])}, "NaN wins"),
            ({"league_wins": np.array([10.0, 10.0]), "league_games": np.array([float("nan"), 20.0])}, "NaN games"),
            ({"league_wins": np.array([10.0, 10.0]), "league_games": np.array([20.0, 20.0]), "league_wr_ema": np.array([float("nan"), 0.5]), "pfsp_ema_alpha": 0.01}, "NaN ema"),
            ({"league_wins": np.array([10.0, 10.0]), "league_games": np.array([20.0, 20.0]), "pfsp_ema_alpha": float("nan")}, "NaN alpha"),
        ]:
            raised_nan = False
            try:
                compute_pfsp_probs(["a", "b"], **bad_kwargs)
            except ValueError:
                raised_nan = True
            assert raised_nan, f"compute_pfsp_probs must reject {label}"

        # 5f. Unconditional [PFSP-STATS] printed even when cycle_updates == 0 (includes g=, st=, sw=)
        pfsp_lg = tmp / "pfsp_stats_lg"
        pfsp_lg.mkdir()
        save_spatial_checkpoint(
            str(pfsp_lg / "hof_a.pt"), dst_m.float(), torch.optim.SGD(dst_m.parameters(), lr=1e-3), 1,
            extra={"sim2real": True}, sim_hash=EXPECTED_SIM_HASH,
        )
        save_spatial_checkpoint(
            str(pfsp_lg / "newest_b.pt"), dst_m.float(), torch.optim.SGD(dst_m.parameters(), lr=1e-3), 2,
            extra={"sim2real": True}, sim_hash=EXPECTED_SIM_HASH,
        )
        args_stats = spatial_parse_args([
            "--league-dir", str(pfsp_lg),
            "--league-frac", "0.5",
            "--pfsp-ema-alpha", "0.005",
            "--pfsp-newest-frac", "0.5",
            "--cycle-updates", "0",
            "--save-dir", str(tmp / "save_stats"),
            "--updates", "2",
            "--num-envs", "16",
            "--rollout-steps", "8",
            "--max-ticks", "400",
            "--minibatches", "2",
            "--ppo-epochs", "1",
            "--mode", "22",
            "--eval-games", "0",
            "--no-cuda-graph",
            "--sim2real",
        ])
        cap = io.StringIO()
        with redirect_stdout(cap):
            run_ppo_training(args_stats)
        out_txt = cap.getvalue()
        assert "[PFSP-STATS@upd=2]" in out_txt, f"Expected unconditional [PFSP-STATS@upd=2], got:\n{out_txt}"
        assert "st=" in out_txt and "sw=" in out_txt and "g=" in out_txt

        # 5g. load_fork_archive enforces retired archive guard (by name AND by SHA-256)
        leaked_path = REPO_ROOT / "data" / "fork_archives" / "offside_dfa_brf_r14_35_v4.btdbarch"
        raised_leaked = False
        try:
            load_fork_archive(leaked_path)
        except ValueError as exc:
            assert "RETIRED ARCHIVE" in str(exc)
            raised_leaked = True
        assert raised_leaked, "load_fork_archive must reject retired leaked archive"
        if leaked_path.exists():
            # Renamed symlink/copy must ALSO be rejected by content SHA-256!
            renamed = tmp / "sneaky_copy.btdbarch"
            renamed.write_bytes(leaked_path.read_bytes())
            raised_sha = False
            try:
                check_fork_archive_not_retired(renamed)
            except ValueError as exc:
                assert "sha256=" in str(exc)
                raised_sha = True
            assert raised_sha, "check_fork_archive_not_retired must catch renamed retired archive by SHA-256"

        # 5h. V4 CycleAcePath 2.0s RL action mask cooldown via btdb_env
        ace_env = btdb_env.VecOffsideEnv("data", 2, 6, 4000, 0, 0.0, False, ["data/maps/offside.toml"], 0, True, False)
        obs0 = np.empty((2, int(btdb_env.V4_OBS_DIM)), dtype=np.uint16)
        tm0 = np.empty((2, SPATIAL_NUM_TYPES), dtype=np.bool_)
        cb0 = np.empty((2, 3, int(btdb_env.SPATIAL_WORDS)), dtype=np.uint64)
        rew = np.empty((2,), dtype=np.float32)
        done = np.empty((2,), dtype=np.float32)
        rnd = np.empty((2,), dtype=np.int32)
        win = np.empty((2,), dtype=np.int32)
        ace_env.reset_spatial_into_bf16(obs0, tm0, cb0)
        z = np.zeros(2, dtype=np.int64)
        # Step until we can place an Ace ($850 -> after first eco tick at 6s = 20 steps of 0.30s)
        placed_ace = False
        for _ in range(30):
            if tm0[0, 3]:
                words = cb0[0, 2]
                w = int(np.flatnonzero(words)[0])
                b = int(int(words[w]) & -int(words[w])).bit_length() - 1
                c_cell = w * 64 + b
                fb = int(ace_env.get_spatial_fine_bits(0, np.array([0], dtype=np.int64), np.array([2], dtype=np.int64), np.array([c_cell], dtype=np.int64))[0])
                f_sub = (fb & -fb).bit_length() - 1
                ace_env.step_spatial_into_bf16(
                    np.array([3, 0], dtype=np.int64), np.array([c_cell, 0], dtype=np.int64), np.array([f_sub, 0], dtype=np.int64),
                    z, z, z, obs0, tm0, cb0, rew, done, rnd, win,
                )
                placed_ace = True
                break
            ace_env.step_spatial_into_bf16(z, z, z, z, z, z, obs0, tm0, cb0, rew, done, rnd, win)
        assert placed_ace and tm0[0, 13], "CycleAcePath (13) must become legal once Ace is placed"
        # Execute CycleAcePath (13): must lock tm0[0, 13] == False for 6 steps (1.80s) and unlock at step 7 (2.10s)
        ace_env.step_spatial_into_bf16(
            np.array([13, 0], dtype=np.int64), z, z, z, z, z, obs0, tm0, cb0, rew, done, rnd, win,
        )
        assert not tm0[0, 13], "CycleAcePath must be masked immediately after execution (0.30s < 2.0s)"
        for stp in range(5):
            ace_env.step_spatial_into_bf16(z, z, z, z, z, z, obs0, tm0, cb0, rew, done, rnd, win)
            assert not tm0[0, 13], f"CycleAcePath unlocked too early at {(stp + 2) * 0.30:.2f}s"
        ace_env.step_spatial_into_bf16(z, z, z, z, z, z, obs0, tm0, cb0, rew, done, rnd, win)
        assert tm0[0, 13], "CycleAcePath must unlock after 2.10s >= 2.0s"

    print("[PASS] test_5_phase1_parity_and_harness_guards")


if __name__ == "__main__":
    test_1_sim_hash_unchanged()
    test_2_fail_closed_init_and_league_loading()
    test_3_repaired_pfsp_weights_and_smoke()
    test_4_retired_archive_guard_and_eval_reporting()
    test_5_phase1_parity_and_harness_guards()
    print("\nALL STEP 1 HYGIENE, EVAL & REPAIRED-PFSP TESTS PASSED!")
