"""
CPU-Only Verification Suite for R15 Stage 0 Fork Evaluation Exact Mirror-Balance Fix:
  - `select_stratified_fork_snaps` selects exact matched base (`swapped_twin=False`) +
    mirror (`swapped_twin=True`) pairs across all four R16-R28 round strata.
  - Restoring all 200 selected snapshots via `btdb_env` on CPU yields exact `0.000000`
    mean P0-vs-P1 starting difference in `lives`, `eco`, `cash`, and `farm_count`.
  - Edge cases (odd `n_snaps`, small `n_snaps`, unmirrored legacy archives) behave cleanly.
  - 16-snapshot (`32`g) CPU self-play fork check (`r14_s1_gen` vs `r14_s1_gen`) produces
    finite paired CI and unbiased `seat_skew_pp`.

Run (CPU-only):
    $env:CUDA_VISIBLE_DEVICES=""
    .venv/Scripts/python.exe -m unittest tests/test_r15_fork_symmetry.py -v
"""

from __future__ import annotations

import collections
import math
import os
import sys
import unittest
from pathlib import Path

# Enforce strict CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = ""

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
    build_sim2real_obs_mask as build_v5_sim2real_mask,
)
from scripts import eval_r14_multimap_suite as eval_suite
from scripts.eval_v5_scoreboard import _load_v5_for_eval


EVAL_ARCHIVE = REPO_ROOT / "data" / "fork_archives" / "offside_v2026_4_r16_28_eval.btdbarch"
LEGACY_UNMIRRORED_ARCHIVE = REPO_ROOT / "data" / "fork_archives" / "offside_dfa_r15_35_v3.btdbarch"
R14_S1_GEN_CANDIDATES = (
    REPO_ROOT / "checkpoints_r14_gen5" / "r14_s1_gen" / "latest.pt",
    REPO_ROOT / "checkpoints_r14_gen5" / "end_league" / "r14_s1_gen.pt",
    REPO_ROOT / "checkpoints_r14_gen5" / "post_main_league" / "r14_s1_gen.pt",
)


def _resolve_r14_s1_gen_ckpt() -> Path:
    for cand in R14_S1_GEN_CANDIDATES:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not locate r14_s1_gen checkpoint among {R14_S1_GEN_CANDIDATES}")


class TestR15ForkSymmetry(unittest.TestCase):
    def test_1_select_stratified_fork_snaps_exact_mirror_balance(self) -> None:
        self.assertTrue(EVAL_ARCHIVE.is_file(), f"Missing eval fork archive: {EVAL_ARCHIVE}")

        snaps, meta = eval_suite.select_stratified_fork_snaps(
            str(EVAL_ARCHIVE), n_snaps=200, seed=144001
        )
        self.assertEqual(len(snaps), 200)
        self.assertEqual(len(meta), 200)

        # Zero duplicate archive indices
        arch_idxs = [int(m["archive_idx"]) for m in meta]
        self.assertEqual(len(set(arch_idxs)), 200, "Duplicate archive indices selected")

        # Exact 100 base + 100 swapped_twin mirrors
        n_base = sum(1 for m in meta if not bool(m.get("swapped_twin", False)))
        n_twin = sum(1 for m in meta if bool(m.get("swapped_twin", False)))
        self.assertEqual(n_base, 100)
        self.assertEqual(n_twin, 100)

        # Every adjacent (2k, 2k+1) pair is an exact matched base + swapped_twin mirror
        for k in range(100):
            mb = meta[2 * k]
            mt = meta[2 * k + 1]
            self.assertFalse(bool(mb["swapped_twin"]))
            self.assertTrue(bool(mt["swapped_twin"]))
            self.assertEqual(mb["mirror_pair_id"], k)
            self.assertEqual(mt["mirror_pair_id"], k)
            self.assertEqual(mb["twin_archive_idx"], mt["archive_idx"])
            self.assertEqual(mt["twin_archive_idx"], mb["archive_idx"])
            self.assertEqual(mb["source_episode_id"], mt["source_episode_id"])
            self.assertIsNotNone(mb["source_episode_id"])
            self.assertEqual(mb["round"], mt["round"])
            self.assertEqual(mb["tick"], mt["tick"])
            self.assertEqual(mb["stratum"], mt["stratum"])
            self.assertEqual(int(snaps[2 * k].round), int(snaps[2 * k + 1].round))
            self.assertEqual(int(snaps[2 * k].tick), int(snaps[2 * k + 1].tick))

        # Exact round-stratum balance: 50 per stratum (25 base + 25 twin each)
        stratum_counts = collections.Counter(m["stratum"] for m in meta)
        self.assertEqual(
            dict(stratum_counts),
            {"R16-18": 50, "R19-21": 50, "R22-24": 50, "R25-28": 50},
        )
        for s_name in ("R16-18", "R19-21", "R22-24", "R25-28"):
            s_base = sum(1 for m in meta if m["stratum"] == s_name and not m["swapped_twin"])
            s_twin = sum(1 for m in meta if m["stratum"] == s_name and m["swapped_twin"])
            self.assertEqual(s_base, 25)
            self.assertEqual(s_twin, 25)

        # Deterministic repeatability with identical seed
        _, meta_repeat = eval_suite.select_stratified_fork_snaps(
            str(EVAL_ARCHIVE), n_snaps=200, seed=144001
        )
        self.assertEqual([m["archive_idx"] for m in meta_repeat], arch_idxs)

        # Default seed=None path is also exact 100 base + 100 twin with zero duplicates
        snaps_none, meta_none = eval_suite.select_stratified_fork_snaps(str(EVAL_ARCHIVE), n_snaps=200)
        self.assertEqual(len(snaps_none), 200)
        self.assertEqual(len({int(m["archive_idx"]) for m in meta_none}), 200)
        self.assertEqual(sum(1 for m in meta_none if m["swapped_twin"]), 100)
        self.assertEqual(
            dict(collections.Counter(m["stratum"] for m in meta_none)),
            {"R16-18": 50, "R19-21": 50, "R22-24": 50, "R25-28": 50},
        )

    def test_2_restored_snapshots_exact_zero_p0_p1_starting_imbalance(self) -> None:
        snaps, _ = eval_suite.select_stratified_fork_snaps(
            str(EVAL_ARCHIVE), n_snaps=200, seed=144001
        )
        self.assertEqual(len(snaps), 200)

        env = btdb_env.VecOffsideEnv(
            "data", 2, 6, 20000, 0, 0.0, False, [eval_suite.OFFSIDE_MAP], 0, True, False, 144001
        )
        obs0_np = np.empty((2, V5_OBS_DIM), dtype=np.uint16)
        obs1_np = np.empty((2, V5_OBS_DIM), dtype=np.uint16)
        tm0_np = np.empty((2, V5_NUM_TYPES), dtype=np.bool_)
        tm1_np = np.empty((2, V5_NUM_TYPES), dtype=np.bool_)
        pm0_np = np.empty((2, V5_NUM_PTR_TYPES), dtype=np.uint32)
        pm1_np = np.empty((2, V5_NUM_PTR_TYPES), dtype=np.uint32)
        c0_np = np.empty((2, 3, 2), dtype=np.uint64)
        c1_np = np.empty((2, 3, 2), dtype=np.uint64)
        mids_np = np.empty((2,), dtype=np.int64)
        env.reset_v5_into_bf16(
            obs0_np,
            tm0_np,
            pm0_np,
            place_mode="oracle_ptr",
            cand_bits_p0=c0_np,
            obs_p1=obs1_np,
            type_mask_p1=tm1_np,
            ptr_mask_p1=pm1_np,
            cand_bits_p1=c1_np,
            map_ids=mids_np,
        )

        lives_diff = np.zeros((200,), dtype=np.float64)
        eco_diff = np.zeros((200,), dtype=np.float64)
        cash_diff = np.zeros((200,), dtype=np.float64)
        farm_diff = np.zeros((200,), dtype=np.float64)

        for k in range(100):
            env.restore_env(0, snaps[2 * k])
            env.restore_env(1, snaps[2 * k + 1])
            env.extract_obs_v5_into_bf16(
                obs0_np,
                tm0_np,
                pm0_np,
                place_mode="oracle_ptr",
                cand_bits_p0=c0_np,
                obs_p1=obs1_np,
                type_mask_p1=tm1_np,
                ptr_mask_p1=pm1_np,
                cand_bits_p1=c1_np,
                map_ids=mids_np,
            )
            sum_b = env.get_env_summary(0)
            sum_t = env.get_env_summary(1)

            o0 = torch.from_numpy(obs0_np).view(torch.bfloat16).float().numpy()
            o1 = torch.from_numpy(obs1_np).view(torch.bfloat16).float().numpy()

            # Verify bit-identical P0/P1 obs symmetry between base and swapped twin
            self.assertEqual(float(np.max(np.abs(o0[0] - o1[1]))), 0.0)
            self.assertEqual(float(np.max(np.abs(o1[0] - o0[1]))), 0.0)

            for slot, summary in ((0, sum_b), (1, sum_t)):
                idx = 2 * k + slot
                tw0 = o0[slot, OWN_TOWERS_START:OWN_TOWERS_END].reshape(NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
                tw1 = o1[slot, OWN_TOWERS_START:OWN_TOWERS_END].reshape(NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
                farms_p0 = int(((tw0[:, 0] > 0.5) & (tw0[:, 2] > 0.5)).sum())
                farms_p1 = int(((tw1[:, 0] > 0.5) & (tw1[:, 2] > 0.5)).sum())
                lives_diff[idx] = float(summary["lives"][0]) - float(summary["lives"][1])
                eco_diff[idx] = float(summary["eco"][0]) - float(summary["eco"][1])
                cash_diff[idx] = float(summary["cash"][0]) - float(summary["cash"][1])
                farm_diff[idx] = float(farms_p0) - float(farms_p1)

            # Exact pairwise negation
            self.assertEqual(lives_diff[2 * k], -lives_diff[2 * k + 1])
            self.assertEqual(eco_diff[2 * k], -eco_diff[2 * k + 1])
            self.assertEqual(cash_diff[2 * k], -cash_diff[2 * k + 1])
            self.assertEqual(farm_diff[2 * k], -farm_diff[2 * k + 1])

        # Exact 0.000000 mean starting P0 vs P1 difference across all 200 snapshots
        self.assertEqual(float(np.mean(lives_diff)), 0.0)
        self.assertEqual(float(np.mean(eco_diff)), 0.0)
        self.assertEqual(float(np.mean(cash_diff)), 0.0)
        self.assertEqual(float(np.mean(farm_diff)), 0.0)

    def test_3_edge_cases_odd_small_and_unmirrored_archives(self) -> None:
        # Odd n_snaps on mirrored archive: 8 matched pairs (16) + 1 unused base = 17 unique snaps
        snaps_odd, meta_odd = eval_suite.select_stratified_fork_snaps(
            str(EVAL_ARCHIVE), n_snaps=17, seed=144001
        )
        self.assertEqual(len(snaps_odd), 17)
        self.assertEqual(len({int(m["archive_idx"]) for m in meta_odd}), 17)
        self.assertEqual(sum(1 for m in meta_odd if m["swapped_twin"]), 8)
        self.assertEqual(sum(1 for m in meta_odd if not m["swapped_twin"]), 9)

        # Small even n_snaps (< 2 * num_strata) still returns exact mirror pairs
        snaps_sm, meta_sm = eval_suite.select_stratified_fork_snaps(
            str(EVAL_ARCHIVE), n_snaps=6, seed=144001
        )
        self.assertEqual(len(snaps_sm), 6)
        self.assertEqual(len({int(m["archive_idx"]) for m in meta_sm}), 6)
        self.assertEqual(sum(1 for m in meta_sm if m["swapped_twin"]), 3)

        # Single snapshot fallback (n_snaps=1)
        snaps_one, meta_one = eval_suite.select_stratified_fork_snaps(
            str(EVAL_ARCHIVE), n_snaps=1, seed=144001
        )
        self.assertEqual(len(snaps_one), 1)
        self.assertEqual(len(meta_one), 1)

        # Unmirrored legacy archive graceful fallback
        if LEGACY_UNMIRRORED_ARCHIVE.is_file():
            snaps_leg, meta_leg = eval_suite.select_stratified_fork_snaps(
                str(LEGACY_UNMIRRORED_ARCHIVE), n_snaps=20, seed=144001
            )
            self.assertEqual(len(snaps_leg), 20)
            self.assertEqual(len({int(m["archive_idx"]) for m in meta_leg}), 20)
            self.assertEqual(
                dict(collections.Counter(m["stratum"] for m in meta_leg)),
                {"R16-18": 5, "R19-21": 5, "R22-24": 5, "R25-28": 5},
            )

    def test_4_cpu_selfplay_16snap_32g_fork_symmetry(self) -> None:
        ckpt_path = _resolve_r14_s1_gen_ckpt()
        device = torch.device("cpu")
        amp_dtype = torch.float32
        offside_sim_hash = str(btdb_env.sim_hash("data", [eval_suite.OFFSIDE_MAP]))
        v5_s2r_mask = build_v5_sim2real_mask(int(V5_OBS_DIM), device, amp_dtype)

        model, meta = _load_v5_for_eval(
            ckpt_path,
            device,
            amp_dtype,
            expected_sim_hash=offside_sim_hash,
            allow_hash_mismatch=True,
        )
        meta["label"] = "r14_s1_gen"
        subject = eval_suite.PolicySubject(
            label="r14_s1_gen",
            is_ensemble=False,
            members=[eval_suite.PolicyMember(name="r14_s1_gen", weight=1.0, model=model, meta=meta)],
        )

        snaps16, meta16 = eval_suite.select_stratified_fork_snaps(
            str(EVAL_ARCHIVE), n_snaps=16, seed=144001
        )
        self.assertEqual(len(snaps16), 16)
        self.assertEqual(sum(1 for m in meta16 if m["swapped_twin"]), 8)

        # Deterministic greedy self-play on 16 mirror-balanced snapshots (32 mirrored games):
        # Because both halves play the exact same 8 base + 8 exact swapped twins and both
        # seats run identical greedy policies, Half 0 and Half 1 are exact mirror images ->
        # exact 50.00% score and ~0.00pp seat_skew_pp (with finite paired CI)!
        torch.manual_seed(144001)
        np.random.seed(144001)
        res = eval_suite._eval_subject_vs_v5_forks_paired(
            subject,
            subject,
            snaps=snaps16,
            data_dir="data",
            batch_size=16,
            frame_skip=6,
            max_ticks=20000,
            greedy=True,
            sim2real_mask=v5_s2r_mask,
            device=device,
            amp_dtype=amp_dtype,
            seed=144001,
            n_boot=1000,
        )

        self.assertEqual(res["games"], 32)
        self.assertEqual(res["n_pairs"], 16)
        lo, hi = res["paired_ci95_pct"]
        self.assertTrue(math.isfinite(lo) and math.isfinite(hi))
        self.assertGreaterEqual(lo, 0.0)
        self.assertLessEqual(hi, 100.0)
        self.assertLessEqual(lo, hi)
        self.assertTrue(math.isfinite(res["score_pct"]))
        self.assertTrue(math.isfinite(res["seat_skew_pp"]))
        self.assertTrue(math.isfinite(res["seat_skew_z"]))
        # Mirror-balanced greedy self-play must be EXACTLY symmetric (0.00pp seat skew!)
        self.assertEqual(res["score_pct"], 50.0)
        self.assertEqual(res["as_p0_wr_pct"], 50.0)
        self.assertEqual(res["as_p1_wr_pct"], 50.0)
        self.assertEqual(res["seat_skew_pp"], 0.0)
        self.assertEqual(res["seat_skew_z"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
