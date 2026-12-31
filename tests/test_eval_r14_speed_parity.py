"""
Parity & correctness tests for the sped-up `scripts/eval_r14_multimap_suite.py`:
  1. Bit-for-bit equality of CPU `_decode_bf16_u16_to_f32` and `_decode_own_tower_telemetry_cpu`
     against PyTorch `view(torch.bfloat16).float()` on GPU/CPU.
  2. Exact greedy (`greedy=True`) bit-for-bit parity between legacy single-map eager
     (`--no-multimap-batch --no-cuda-graph`) and fast multi-map CUDA-graphed execution across
     4 diverse maps (`vortex`, `roadblock`, `in_ruins`, `a_game`, `games_per_map=8`) for all
     outcomes, rounds, and tower/BRF/Ace/GZ/SMFC telemetry fields.
  3. Stochastic (`greedy=False`) fast-path execution with full schema & finiteness checks.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.map_partitions import resolve_map_paths
from rl.train_v5 import (
    NUM_TOWER_SLOTS,
    OWN_TOWERS_END,
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_OBS_DIM,
    build_sim2real_obs_mask,
)
from scripts.eval_r14_multimap_suite import (
    OOD_BOTS,
    PolicyMember,
    PolicySubject,
    _build_map_entries,
    _decode_own_tower_telemetry_cpu,
    _vec_slot_seed,
    eval_subject_vs_bot_multimap_chunk,
    eval_subject_vs_bot_single_map,
    parse_args,
    run_suite_ood,
)
from scripts.eval_v5_scoreboard import _decode_bf16_u16_to_f32, _load_v5_for_eval


PARITY_MAP_SLUGS: Tuple[str, ...] = ("vortex", "roadblock", "in_ruins", "a_game")
CANDIDATE_CKPTS: Tuple[Path, ...] = (
    REPO_ROOT / "checkpoints_multimap_league" / "main_c1.pt",
    REPO_ROOT / "checkpoints_multimap_league" / "main_latest.pt",
    REPO_ROOT / "farm_s16_wB" / "ckpt_u700.pt",
)


def _find_test_ckpt() -> Optional[Path]:
    for p in CANDIDATE_CKPTS:
        if p.exists():
            return p
    return None


def _load_subject(ckpt_path: Path, device: torch.device, amp_dtype: torch.dtype) -> PolicySubject:
    model, meta = _load_v5_for_eval(
        ckpt_path,
        device,
        amp_dtype,
        strategy_z="",
        expected_sim_hash="",
        allow_hash_mismatch=True,
    )
    meta = dict(meta)
    meta["label"] = ckpt_path.stem
    return PolicySubject(
        label=ckpt_path.stem,
        is_ensemble=False,
        members=[PolicyMember(name=ckpt_path.stem, weight=1.0, model=model, meta=meta)],
        eff_support=1.0,
    )


class TestEvalR14SpeedParity(unittest.TestCase):
    def test_cli_debug_flags_default_and_override(self) -> None:
        args_default = parse_args(["--ckpts", "dummy.pt"])
        self.assertFalse(args_default.no_multimap_batch)
        self.assertFalse(args_default.no_cuda_graph)

        args_off = parse_args(["--ckpts", "dummy.pt", "--no-multimap-batch", "--no-cuda-graph"])
        self.assertTrue(args_off.no_multimap_batch)
        self.assertTrue(args_off.no_cuda_graph)

    def test_decode_bf16_u16_to_f32_bit_exact_all_65536_values(self) -> None:
        all_u16 = np.arange(65536, dtype=np.uint16)
        cpu_f32 = _decode_bf16_u16_to_f32(all_u16)

        t_bf16 = torch.from_numpy(all_u16.view(np.int16)).view(torch.bfloat16)
        torch_cpu_f32 = t_bf16.float().numpy()

        nan_cpu = np.isnan(cpu_f32)
        nan_torch = np.isnan(torch_cpu_f32)
        np.testing.assert_array_equal(nan_cpu, nan_torch)

        non_nan = ~nan_cpu
        np.testing.assert_array_equal(
            cpu_f32[non_nan].view(np.uint32),
            torch_cpu_f32[non_nan].view(np.uint32),
        )

        if torch.cuda.is_available():
            torch_gpu_f32 = t_bf16.to("cuda").float().cpu().numpy()
            np.testing.assert_array_equal(nan_cpu, np.isnan(torch_gpu_f32))
            np.testing.assert_array_equal(
                cpu_f32[non_nan].view(np.uint32),
                torch_gpu_f32[non_nan].view(np.uint32),
            )

    def test_decode_own_tower_telemetry_cpu_matches_gpu_exact(self) -> None:
        rng = np.random.default_rng(20260414)
        batch = 32
        obs_f32 = np.zeros((batch, V5_OBS_DIM), dtype=np.float32)
        tw = obs_f32[:, OWN_TOWERS_START:OWN_TOWERS_END].reshape(batch, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)

        # Populate realistic present/dart/farm/ace flags and tier values (0..4)/4 plus edge bf16 noise
        present = rng.random((batch, NUM_TOWER_SLOTS)) > 0.35
        kinds = rng.integers(0, 3, size=(batch, NUM_TOWER_SLOTS))
        tw[..., 0] = present.astype(np.float32)
        tw[..., 1] = (present & (kinds == 0)).astype(np.float32)
        tw[..., 2] = (present & (kinds == 1)).astype(np.float32)
        tw[..., 3] = (present & (kinds == 2)).astype(np.float32)
        tw[..., 6] = rng.integers(0, 5, size=(batch, NUM_TOWER_SLOTS)).astype(np.float32) * 0.25
        tw[..., 7] = rng.integers(0, 5, size=(batch, NUM_TOWER_SLOTS)).astype(np.float32) * 0.25

        t_bf16 = torch.from_numpy(obs_f32).to(torch.bfloat16)
        obs_u16 = t_bf16.view(torch.int16).numpy().view(np.uint16).copy()

        cpu_dart, cpu_farm, cpu_ace, cpu_p1, cpu_p2 = _decode_own_tower_telemetry_cpu(obs_u16)

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        obs_g = torch.from_numpy(obs_u16.view(np.int16)).view(torch.bfloat16).to(dev)
        tw_g = obs_g[:, OWN_TOWERS_START:OWN_TOWERS_END].view(batch, NUM_TOWER_SLOTS, TOWER_FEAT_DIM).float()
        ref_present = (tw_g[..., 0] > 0.5).cpu().numpy()
        ref_dart = ref_present & (tw_g[..., 1] > 0.5).cpu().numpy()
        ref_farm = ref_present & (tw_g[..., 2] > 0.5).cpu().numpy()
        ref_ace = ref_present & (tw_g[..., 3] > 0.5).cpu().numpy()
        ref_p1 = torch.round(tw_g[..., 6] * 4.0).to(torch.int32).cpu().numpy()
        ref_p2 = torch.round(tw_g[..., 7] * 4.0).to(torch.int32).cpu().numpy()

        np.testing.assert_array_equal(cpu_dart, ref_dart)
        np.testing.assert_array_equal(cpu_farm, ref_farm)
        np.testing.assert_array_equal(cpu_ace, ref_ace)
        np.testing.assert_array_equal(cpu_p1, ref_p1)
        np.testing.assert_array_equal(cpu_p2, ref_p2)

    def test_vec_slot_seed_edge_cases(self) -> None:
        self.assertEqual(_vec_slot_seed(0, 0), 1)
        self.assertEqual(_vec_slot_seed(0, 7), 8)
        s0 = _vec_slot_seed(123456789, 0)
        s1 = _vec_slot_seed(123456789, 1)
        self.assertNotEqual(s0, s1)
        self.assertTrue(0 <= s0 <= 0xFFFFFFFFFFFFFFFF)
        self.assertTrue(0 <= s1 <= 0xFFFFFFFFFFFFFFFF)

    def test_greedy_bit_exact_parity_4maps_fp32_multimap_vs_legacy(self) -> None:
        """
        Verifies 100% BIT-EXACT parity across all 4 diverse maps x 2 bots (64 games total)
        between legacy single-map eager (`use_multimap_batch=False, use_cuda_graph=False`)
        and fast multi-map CUDA-graphed (`use_multimap_batch=True, use_cuda_graph=True`).

        Uses strict `float32` (`allow_tf32=False`) so cuBLAS GEMM tile selection does not vary
        between `B=8` and `B=32`, isolating 100% exact verification of SplitMix64 `reseed_env_opponents`
        seed parity, multi-map `map_ids`/oracle/map-summary indexing, CPU bf16 obs decode, and
        CUDA Graph execution.
        """
        ckpt_path = _find_test_ckpt()
        if ckpt_path is None:
            self.skipTest("No test V5 checkpoint found (main_c1.pt / farm_s16_wB/ckpt_u700.pt).")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_dtype = torch.float32
        prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else None
        prev_tf32_cudnn = torch.backends.cudnn.allow_tf32 if device.type == "cuda" else None
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        try:
            subject = _load_subject(ckpt_path, device, amp_dtype)
            s2r_mask = build_sim2real_obs_mask(int(V5_OBS_DIM), device, amp_dtype)
            maps_spec = _build_map_entries(PARITY_MAP_SLUGS, "parity_test")
            games_per_map = 8
            base_seed = 202614
            data_dir = str(REPO_ROOT / "data")

            # 1. Direct per-game raw array comparison (outcomes, rounds, all tower/BRF/Ace/GZ/SMFC arrays)
            map_paths = [m["path"] for m in maps_spec]
            for b_idx, (bname, bmode) in enumerate(OOD_BOTS):
                seeds_m = [base_seed + 14000 + b_idx * 1000 + m_idx * 37 for m_idx in range(len(maps_spec))]
                legacy_list = [
                    eval_subject_vs_bot_single_map(
                        subject,
                        data_dir=data_dir,
                        map_path=mpath,
                        bot_mode=bmode,
                        n_games=games_per_map,
                        batch_size=128,
                        frame_skip=6,
                        max_ticks=20000,
                        greedy=True,
                        sim2real_mask=s2r_mask,
                        device=device,
                        amp_dtype=amp_dtype,
                        seed=s_m,
                        n_boot=200,
                        use_cuda_graph=False,
                    )
                    for mpath, s_m in zip(map_paths, seeds_m)
                ]
                fast_list = eval_subject_vs_bot_multimap_chunk(
                    subject,
                    data_dir=data_dir,
                    map_paths=map_paths,
                    seeds_per_map=seeds_m,
                    bot_mode=bmode,
                    games_per_map=games_per_map,
                    frame_skip=6,
                    max_ticks=20000,
                    greedy=True,
                    sim2real_mask=s2r_mask,
                    device=device,
                    amp_dtype=amp_dtype,
                    n_boot=200,
                    use_cuda_graph=True,
                )
                for slug, leg, fst in zip(PARITY_MAP_SLUGS, legacy_list, fast_list):
                    np.testing.assert_array_equal(
                        leg["_raw_outcomes"],
                        fst["_raw_outcomes"],
                        err_msg=f"Outcomes mismatch on {slug} vs {bname}",
                    )
                    np.testing.assert_array_equal(
                        leg["_raw_rounds"],
                        fst["_raw_rounds"],
                        err_msg=f"Rounds mismatch on {slug} vs {bname}",
                    )
                    for raw_key in (
                        "_raw_max_farms",
                        "_raw_max_20",
                        "_raw_peak_30_plus",
                        "_raw_peak_42_brf",
                        "_raw_brf_40_plus",
                        "_raw_has_ace",
                        "_raw_gz",
                        "_raw_smfc",
                        "_raw_upg_farm_p1",
                    ):
                        np.testing.assert_array_equal(
                            leg[raw_key],
                            fst[raw_key],
                            err_msg=f"{raw_key} mismatch on {slug} vs {bname}",
                        )
                    for scalar_key in (
                        "games",
                        "wins",
                        "draws",
                        "losses",
                        "wdl",
                        "wr_pct",
                        "wilson_ci95_pct",
                        "boot_ci95_pct",
                        "avg_round",
                        "r18_pct",
                        "r20_pct",
                        "r25_pct",
                        "farm_pct",
                        "max_farms",
                        "max_20",
                        "peak_30_plus",
                        "peak_42_brf",
                        "brf_40_plus",
                        "ace_pct",
                        "gz_per_game",
                        "smfc_per_game",
                        "upg_farm_p1",
                    ):
                        self.assertEqual(
                            leg[scalar_key],
                            fst[scalar_key],
                            f"Metric '{scalar_key}' mismatch on {slug} vs {bname}: {leg[scalar_key]} vs {fst[scalar_key]}",
                        )

            # 2. Full `run_suite_ood` comparison: legacy (--no-multimap-batch --no-cuda-graph) vs fast path
            res_legacy = run_suite_ood(
                subject,
                maps_spec=maps_spec,
                suite_name="parity4",
                data_dir=data_dir,
                games_per_map=games_per_map,
                batch_size=128,
                frame_skip=6,
                max_ticks=20000,
                greedy=True,
                sim2real_mask=s2r_mask,
                device=device,
                amp_dtype=amp_dtype,
                seed=base_seed,
                n_boot=200,
                use_cuda_graph=False,
                use_multimap_batch=False,
            )
            res_fast = run_suite_ood(
                subject,
                maps_spec=maps_spec,
                suite_name="parity4",
                data_dir=data_dir,
                games_per_map=games_per_map,
                batch_size=128,
                frame_skip=6,
                max_ticks=20000,
                greedy=True,
                sim2real_mask=s2r_mask,
                device=device,
                amp_dtype=amp_dtype,
                seed=base_seed,
                n_boot=200,
                use_cuda_graph=True,
                use_multimap_batch=True,
            )

            # Ignore wall-clock `elapsed_s`, compare every single metric & per-map entry identically!
            leg_cmp = {k: v for k, v in res_legacy.items() if k != "elapsed_s"}
            fst_cmp = {k: v for k, v in res_fast.items() if k != "elapsed_s"}
            self.assertEqual(leg_cmp, fst_cmp)
        finally:
            if device.type == "cuda" and prev_tf32_mm is not None and prev_tf32_cudnn is not None:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
                torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn

    def test_greedy_bit_exact_parity_bf16_cuda_graph_vs_eager(self) -> None:
        """
        Verifies 100% BIT-EXACT parity in production `bfloat16` (`allow_tf32=True`) between
        eager and CUDA-graphed execution for BOTH single-map and 4-map batched runs.
        """
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable; skipping bfloat16 CUDA Graph parity check.")
        ckpt_path = _find_test_ckpt()
        if ckpt_path is None:
            self.skipTest("No test V5 checkpoint found (main_c1.pt / farm_s16_wB/ckpt_u700.pt).")

        device = torch.device("cuda")
        amp_dtype = torch.bfloat16
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        subject = _load_subject(ckpt_path, device, amp_dtype)
        s2r_mask = build_sim2real_obs_mask(int(V5_OBS_DIM), device, amp_dtype)
        maps_spec = _build_map_entries(PARITY_MAP_SLUGS, "bf16_cg_test")
        data_dir = str(REPO_ROOT / "data")

        # Multi-map BF16: eager vs CUDA Graph
        res_m_eager = run_suite_ood(
            subject,
            maps_spec=maps_spec,
            suite_name="bf16_mm",
            data_dir=data_dir,
            games_per_map=8,
            batch_size=128,
            frame_skip=6,
            max_ticks=20000,
            greedy=True,
            sim2real_mask=s2r_mask,
            device=device,
            amp_dtype=amp_dtype,
            seed=202614,
            n_boot=200,
            use_cuda_graph=False,
            use_multimap_batch=True,
        )
        res_m_cg = run_suite_ood(
            subject,
            maps_spec=maps_spec,
            suite_name="bf16_mm",
            data_dir=data_dir,
            games_per_map=8,
            batch_size=128,
            frame_skip=6,
            max_ticks=20000,
            greedy=True,
            sim2real_mask=s2r_mask,
            device=device,
            amp_dtype=amp_dtype,
            seed=202614,
            n_boot=200,
            use_cuda_graph=True,
            use_multimap_batch=True,
        )
        self.assertEqual(
            {k: v for k, v in res_m_eager.items() if k != "elapsed_s"},
            {k: v for k, v in res_m_cg.items() if k != "elapsed_s"},
        )

        # Single-map BF16: eager vs CUDA Graph
        r_s_eager = eval_subject_vs_bot_single_map(
            subject,
            data_dir=data_dir,
            map_path=maps_spec[0]["path"],
            bot_mode=21,
            n_games=8,
            batch_size=128,
            frame_skip=6,
            max_ticks=20000,
            greedy=True,
            sim2real_mask=s2r_mask,
            device=device,
            amp_dtype=amp_dtype,
            seed=202614 + 14000,
            n_boot=200,
            use_cuda_graph=False,
        )
        r_s_cg = eval_subject_vs_bot_single_map(
            subject,
            data_dir=data_dir,
            map_path=maps_spec[0]["path"],
            bot_mode=21,
            n_games=8,
            batch_size=128,
            frame_skip=6,
            max_ticks=20000,
            greedy=True,
            sim2real_mask=s2r_mask,
            device=device,
            amp_dtype=amp_dtype,
            seed=202614 + 14000,
            n_boot=200,
            use_cuda_graph=True,
        )
        np.testing.assert_array_equal(r_s_eager["_raw_outcomes"], r_s_cg["_raw_outcomes"])
        np.testing.assert_array_equal(r_s_eager["_raw_rounds"], r_s_cg["_raw_rounds"])
        for k in ("peak_30_plus", "peak_42_brf", "brf_40_plus", "ace_pct", "gz_per_game", "smfc_per_game", "max_20"):
            self.assertEqual(r_s_eager[k], r_s_cg[k])

    def test_stochastic_fast_path_schema_and_finite(self) -> None:
        ckpt_path = _find_test_ckpt()
        if ckpt_path is None:
            self.skipTest("No test V5 checkpoint found (main_c1.pt / farm_s16_wB/ckpt_u700.pt).")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        subject = _load_subject(ckpt_path, device, amp_dtype)
        s2r_mask = build_sim2real_obs_mask(int(V5_OBS_DIM), device, amp_dtype)
        maps_spec = _build_map_entries(PARITY_MAP_SLUGS, "stoch_test")
        data_dir = str(REPO_ROOT / "data")

        res = run_suite_ood(
            subject,
            maps_spec=maps_spec,
            suite_name="stoch4",
            data_dir=data_dir,
            games_per_map=4,
            batch_size=128,
            frame_skip=6,
            max_ticks=20000,
            greedy=False,
            sim2real_mask=s2r_mask,
            device=device,
            amp_dtype=amp_dtype,
            seed=202614,
            n_boot=200,
            use_cuda_graph=True,
            use_multimap_batch=True,
        )

        expected_games = len(PARITY_MAP_SLUGS) * 4 * len(OOD_BOTS)
        self.assertEqual(res["total"]["games"], expected_games)
        self.assertEqual(set(res["per_map"].keys()), set(PARITY_MAP_SLUGS))
        for key in (
            "wr_pct",
            "avg_round",
            "peak_30_plus",
            "peak_42_brf",
            "brf_40_plus",
            "ace_pct",
            "gz_per_game",
            "smfc_per_game",
            "max_20",
        ):
            self.assertIn(key, res["total"])
            val = float(res["total"][key])
            self.assertTrue(math.isfinite(val), f"Non-finite total[{key}]={val}")
        for slug in PARITY_MAP_SLUGS:
            pm = res["per_map"][slug]
            for bot_key in ("gm", "pf"):
                rec = pm[bot_key]
                self.assertEqual(rec["games"], 4)
                for mkey in (
                    "wr_pct",
                    "avg_round",
                    "r18_pct",
                    "r20_pct",
                    "peak_30_plus",
                    "peak_42_brf",
                    "brf_40_plus",
                    "ace_pct",
                    "gz_per_game",
                    "smfc_per_game",
                    "max_20",
                ):
                    self.assertIn(mkey, rec)
                    self.assertTrue(math.isfinite(float(rec[mkey])), f"Non-finite {slug}.{bot_key}.{mkey}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
