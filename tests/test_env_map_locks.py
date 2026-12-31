"""
Unit Tests for Per-Env Map Locks (`VecOffsideEnv.set_env_map_locks`,
`clear_env_map_locks`, `env_map_locks`):
  1. Bit-exact canonical Offside `sim_hash` invariance (`1978f5d7...`).
  2. Locked slots (`env_indices = [0..7]`, `map_idx = 0` (`offside`), `forbid_fork = True`)
     stay 100% on `offside` at R1 across 200+ resets EVEN when
     `set_fork_archive(offside_snaps, 0.90, include_bots=True, match_map=True)` is active!
  3. Unlocked slots (`env_indices = [8..31]`) still rotate across all maps AND still fork
     normally at ~90% on matched maps!
  4. `clear_env_map_locks()` restores normal rotation and forking cleanly, and out-of-range
     `env_indices` / `map_idx` raise `ValueError` without mutating existing locks.
  5. Additional coverage: `forbid_fork=False` pins map while still allowing matched-map forks,
     non-zero `map_idx` locking immediately resets mismatched slots onto the locked map at R1,
     and `match_map=False` still respects `forbid_fork=True` & `fixed_map_idx`.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Dict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env  # noqa: E402
from scripts.build_fork_archive import load_fork_archive  # noqa: E402

CANONICAL_OFFSIDE_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"
DATA_DIR = str(REPO_ROOT / "data")
OFFSIDE_R18_28_ARCHIVE = (
    REPO_ROOT / "data" / "fork_archives" / "offside_v2026_5_r18_28_brf_gz_train.btdbarch"
)
FOUR_MAPS = [
    str(REPO_ROOT / "data" / "maps" / "offside.toml"),
    str(REPO_ROOT / "data" / "maps" / "vortex.toml"),
    str(REPO_ROOT / "data" / "maps" / "a_game.toml"),
    str(REPO_ROOT / "data" / "maps" / "in_ruins.toml"),
]
FOUR_SLUGS = ["offside", "vortex", "a_game", "in_ruins"]


def _alloc_v5_buffers(n_envs: int, *, external_p1: bool = True) -> Dict[str, np.ndarray]:
    bufs: Dict[str, np.ndarray] = {
        "obs0": np.zeros((n_envs, btdb_env.V5_OBS_DIM), dtype=np.uint16),
        "tm0": np.zeros((n_envs, btdb_env.V5_NUM_TYPES), dtype=np.bool_),
        "pm0": np.zeros((n_envs, btdb_env.V5_NUM_PTR_TYPES), dtype=np.uint32),
        "cand0": np.zeros((n_envs, 3, 2), dtype=np.uint64),
        "rew0": np.zeros((n_envs,), dtype=np.float32),
        "dones": np.zeros((n_envs,), dtype=np.float32),
        "rounds": np.zeros((n_envs,), dtype=np.int32),
        "winners": np.zeros((n_envs,), dtype=np.int32),
        "aw0": np.zeros((n_envs,), dtype=np.uint8),
        "dt0": np.zeros((n_envs,), dtype=np.uint8),
        "mids": np.zeros((n_envs,), dtype=np.int64),
        "is_forked": np.zeros((n_envs,), dtype=np.uint8),
        "t0": np.zeros((n_envs,), dtype=np.int64),
        "a10": np.zeros((n_envs,), dtype=np.int64),
        "a20": np.zeros((n_envs,), dtype=np.int64),
    }
    if external_p1:
        bufs.update(
            {
                "obs1": np.zeros((n_envs, btdb_env.V5_OBS_DIM), dtype=np.uint16),
                "tm1": np.zeros((n_envs, btdb_env.V5_NUM_TYPES), dtype=np.bool_),
                "pm1": np.zeros((n_envs, btdb_env.V5_NUM_PTR_TYPES), dtype=np.uint32),
                "cand1": np.zeros((n_envs, 3, 2), dtype=np.uint64),
                "aw1": np.zeros((n_envs,), dtype=np.uint8),
                "dt1": np.zeros((n_envs,), dtype=np.uint8),
                "t1": np.zeros((n_envs,), dtype=np.int64),
                "a11": np.zeros((n_envs,), dtype=np.int64),
                "a21": np.zeros((n_envs,), dtype=np.int64),
            }
        )
    return bufs


def _step_once(env: btdb_env.VecOffsideEnv, bufs: Dict[str, np.ndarray], *, external_p1: bool = True) -> int:
    if external_p1:
        return int(
            env.step_v5_into_bf16(
                bufs["t0"],
                bufs["a10"],
                bufs["a20"],
                bufs["t1"],
                bufs["a11"],
                bufs["a21"],
                bufs["obs0"],
                bufs["tm0"],
                bufs["pm0"],
                bufs["rew0"],
                bufs["dones"],
                bufs["rounds"],
                bufs["winners"],
                bufs["aw0"],
                bufs["dt0"],
                place_mode="oracle_ptr",
                cand_bits_p0=bufs["cand0"],
                obs_p1=bufs["obs1"],
                type_mask_p1=bufs["tm1"],
                ptr_mask_p1=bufs["pm1"],
                cand_bits_p1=bufs["cand1"],
                awake_p1=bufs["aw1"],
                dt_p1=bufs["dt1"],
                map_ids=bufs["mids"],
                is_forked_out=bufs["is_forked"],
            )
        )
    return int(
        env.step_v5_into_bf16(
            bufs["t0"],
            bufs["a10"],
            bufs["a20"],
            None,
            None,
            None,
            bufs["obs0"],
            bufs["tm0"],
            bufs["pm0"],
            bufs["rew0"],
            bufs["dones"],
            bufs["rounds"],
            bufs["winners"],
            bufs["aw0"],
            bufs["dt0"],
            place_mode="oracle_ptr",
            cand_bits_p0=bufs["cand0"],
            map_ids=bufs["mids"],
            is_forked_out=bufs["is_forked"],
        )
    )


class TestEnvMapLocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        assert OFFSIDE_R18_28_ARCHIVE.exists(), f"Missing archive {OFFSIDE_R18_28_ARCHIVE}"
        cls.offside_snaps, _ = load_fork_archive(
            str(OFFSIDE_R18_28_ARCHIVE),
            expected_sim_hash=CANONICAL_OFFSIDE_SIM_HASH,
        )
        assert len(cls.offside_snaps) > 100

    def test_canonical_offside_sim_hash_bit_exact(self) -> None:
        self.assertEqual(str(btdb_env.sim_hash(DATA_DIR)), CANONICAL_OFFSIDE_SIM_HASH)
        env = btdb_env.VecOffsideEnv(
            DATA_DIR,
            4,
            6,
            1000,
            0,
            0.0,
            False,
            [FOUR_MAPS[0]],
            0,
            True,
            False,
            42,
        )
        self.assertEqual(str(env.sim_hash()), CANONICAL_OFFSIDE_SIM_HASH)

    def test_locked_slots_pinned_offside_r1_and_unlocked_rotate_and_fork(self) -> None:
        n_envs = 32
        locked_ids = list(range(8))
        unlocked_ids = list(range(8, n_envs))

        # max_ticks=6, frame_skip=6 => every single macro step terminates every slot cleanly!
        env = btdb_env.VecOffsideEnv(
            DATA_DIR,
            n_envs,
            6,
            6,
            0,  # ExternalPolicy (all 32 slots external)
            0.0,
            False,
            FOUR_MAPS,
            0,
            True,
            False,
            202604,
        )
        self.assertEqual(list(env.map_slugs()), FOUR_SLUGS)
        self.assertEqual(list(env.env_map_locks()), [(-1, False)] * n_envs)

        # Immediately after construction, slots 0..7 were spread across all 4 maps (i % 4).
        pre_lock_slugs = [env.get_env_summary(i)["map_slug"] for i in locked_ids]
        self.assertGreater(len(set(pre_lock_slugs)), 1)

        # Lock slots 0..7 onto map_idx=0 (offside) with forbid_fork=True (default).
        env.set_env_map_locks(locked_ids, 0, forbid_fork=True)
        locks = list(env.env_map_locks())
        for i in locked_ids:
            self.assertEqual(locks[i], (0, True))
        for i in unlocked_ids:
            self.assertEqual(locks[i], (-1, False))

        # Immediate reset check: even before calling reset/step, all locked slots are now on offside R1!
        for i in locked_ids:
            summ = env.get_env_summary(i)
            self.assertEqual(summ["map_slug"], "offside")
            self.assertEqual(int(env.snapshot_env_round(i)), 1)

        # Enable aggressive 90% Offside fork archive with include_bots=True, match_map=True
        env.set_fork_archive(self.offside_snaps, 0.90, include_bots=True, match_map=True)

        bufs = _alloc_v5_buffers(n_envs, external_p1=True)
        env.reset_v5_into_bf16(
            bufs["obs0"],
            bufs["tm0"],
            bufs["pm0"],
            place_mode="oracle_ptr",
            cand_bits_p0=bufs["cand0"],
            obs_p1=bufs["obs1"],
            type_mask_p1=bufs["tm1"],
            ptr_mask_p1=bufs["pm1"],
            cand_bits_p1=bufs["cand1"],
            map_ids=bufs["mids"],
        )
        # After reset_v5_into_bf16, locked slots must remain on map_idx=0 (offside)
        for i in locked_ids:
            self.assertEqual(int(bufs["mids"][i]), 0)
            self.assertEqual(int(env.snapshot_env_round(i)), 1)

        # Run 35 steps => 35 * 8 = 280 locked resets (>= 200!) and 35 * 24 = 840 unlocked resets
        n_steps = 35
        locked_resets = 0
        unlocked_map_counts = np.zeros((4,), dtype=np.int64)
        unlocked_fork_counts = np.zeros((4,), dtype=np.int64)
        unlocked_offside_fork_rounds = []

        for step_i in range(n_steps):
            done_cnt = _step_once(env, bufs, external_p1=True)
            self.assertEqual(done_cnt, n_envs)

            # Locked slots: 100% offside, 100% R1, 0% forked
            for i in locked_ids:
                locked_resets += 1
                self.assertEqual(int(bufs["mids"][i]), 0, f"step {step_i} slot {i} drifted off offside!")
                self.assertEqual(int(bufs["is_forked"][i]), 0, f"step {step_i} slot {i} unexpectedly forked!")
                self.assertEqual(int(env.snapshot_env_round(i)), 1, f"step {step_i} slot {i} not at R1!")
                if step_i < 3 or step_i == n_steps - 1:
                    self.assertEqual(env.get_env_summary(i)["map_slug"], "offside")

            # Unlocked slots: rotate across all 4 maps & fork ~90% on offside only
            for i in unlocked_ids:
                mid = int(bufs["mids"][i])
                fk = int(bufs["is_forked"][i])
                rnd = int(env.snapshot_env_round(i))
                unlocked_map_counts[mid] += 1
                unlocked_fork_counts[mid] += fk
                if mid == 0:
                    if fk == 1:
                        unlocked_offside_fork_rounds.append(rnd)
                    else:
                        self.assertEqual(rnd, 1)
                else:
                    self.assertEqual(fk, 0, f"Unlocked non-offside slot {i} on map {mid} forked!")
                    self.assertEqual(rnd, 1, f"Unlocked non-offside slot {i} on map {mid} not at R1!")

        self.assertGreaterEqual(locked_resets, 200)

        # Unlocked slots must visit every map roughly uniformly (~25% each)
        unlocked_total = float(unlocked_map_counts.sum())
        for mid, slug in enumerate(FOUR_SLUGS):
            share = float(unlocked_map_counts[mid]) / unlocked_total
            self.assertGreater(
                share,
                0.17,
                f"Unlocked map {slug} share {share:.4f} too low (counts={unlocked_map_counts.tolist()})",
            )
            self.assertLess(
                share,
                0.33,
                f"Unlocked map {slug} share {share:.4f} too high (counts={unlocked_map_counts.tolist()})",
            )

        # Unlocked offside fork rate should be ~90%
        offside_fork_rate = float(unlocked_fork_counts[0]) / float(unlocked_map_counts[0])
        self.assertGreater(
            offside_fork_rate,
            0.80,
            f"Unlocked offside fork rate too low: {offside_fork_rate:.4f}",
        )
        self.assertLess(
            offside_fork_rate,
            0.98,
            f"Unlocked offside fork rate too high: {offside_fork_rate:.4f}",
        )
        self.assertTrue(
            all(18 <= r <= 28 for r in unlocked_offside_fork_rounds),
            f"Forked rounds out of R18-R28: {set(unlocked_offside_fork_rounds)}",
        )

        # Now clear locks and verify previously locked slots 0..7 resume multi-map rotation + forking!
        env.clear_env_map_locks()
        self.assertEqual(list(env.env_map_locks()), [(-1, False)] * n_envs)

        post_clear_maps = np.zeros((4,), dtype=np.int64)
        post_clear_offside_forks = 0
        for _ in range(30):
            done_cnt = _step_once(env, bufs, external_p1=True)
            self.assertEqual(done_cnt, n_envs)
            for i in locked_ids:
                mid = int(bufs["mids"][i])
                fk = int(bufs["is_forked"][i])
                post_clear_maps[mid] += 1
                if mid == 0 and fk == 1:
                    post_clear_offside_forks += 1

        # All 4 maps must now appear in previously locked slots 0..7, and offside must fork again!
        for mid, slug in enumerate(FOUR_SLUGS):
            self.assertGreater(
                int(post_clear_maps[mid]),
                20,
                f"After clear_env_map_locks, slots 0..7 did not rotate onto {slug}: {post_clear_maps.tolist()}",
            )
        self.assertGreater(
            post_clear_offside_forks,
            int(post_clear_maps[0] * 0.70),
            f"After clear_env_map_locks, offside forks did not resume: {post_clear_offside_forks}/{post_clear_maps[0]}",
        )

    def test_validation_errors_and_atomicity(self) -> None:
        n_envs = 8
        env = btdb_env.VecOffsideEnv(
            DATA_DIR,
            n_envs,
            6,
            6,
            0,
            0.0,
            False,
            FOUR_MAPS,
            0,
            True,
            False,
            1234,
        )
        # Seed a known lock on slot 0
        env.set_env_map_locks([0], 2, forbid_fork=True)
        self.assertEqual(env.get_env_summary(0)["map_slug"], "a_game")
        expected_before = list(env.env_map_locks())

        # Out-of-range env index must raise ValueError and leave state unchanged
        with self.assertRaises(ValueError):
            env.set_env_map_locks([1, n_envs], 0, forbid_fork=True)
        self.assertEqual(list(env.env_map_locks()), expected_before)

        # Out-of-range map_idx must raise ValueError and leave state unchanged
        with self.assertRaises(ValueError):
            env.set_env_map_locks([1, 2], len(FOUR_MAPS), forbid_fork=True)
        self.assertEqual(list(env.env_map_locks()), expected_before)

        with self.assertRaises(ValueError):
            env.set_env_map_locks([1], 999, forbid_fork=False)
        self.assertEqual(list(env.env_map_locks()), expected_before)

        # Passing map_idx=-1 unlocks specific slots cleanly without affecting others
        env.set_env_map_locks([0], -1, forbid_fork=False)
        self.assertEqual(list(env.env_map_locks()), [(-1, False)] * n_envs)

    def test_forbid_fork_false_allows_matched_forks_and_legacy_match_map_false_respects_lock(self) -> None:
        n_envs = 16
        env = btdb_env.VecOffsideEnv(
            DATA_DIR,
            n_envs,
            6,
            6,
            0,
            0.0,
            False,
            FOUR_MAPS,
            0,
            True,
            False,
            5555,
        )
        # Slots 0..3: locked to offside, forbid_fork=True (must NEVER fork even under match_map=False)
        # Slots 4..7: locked to offside, forbid_fork=False (must stay on offside AND fork ~90%)
        # Slots 8..11: locked to vortex (map_idx=1), forbid_fork=False (must stay on vortex R1 even under match_map=False!)
        env.set_env_map_locks(list(range(0, 4)), 0, forbid_fork=True)
        env.set_env_map_locks(list(range(4, 8)), 0, forbid_fork=False)
        env.set_env_map_locks(list(range(8, 12)), 1, forbid_fork=False)

        env.set_fork_archive(self.offside_snaps, 0.90, include_bots=True, match_map=False)
        bufs = _alloc_v5_buffers(n_envs, external_p1=True)
        env.reset_v5_into_bf16(
            bufs["obs0"],
            bufs["tm0"],
            bufs["pm0"],
            place_mode="oracle_ptr",
            cand_bits_p0=bufs["cand0"],
            obs_p1=bufs["obs1"],
            type_mask_p1=bufs["tm1"],
            ptr_mask_p1=bufs["pm1"],
            cand_bits_p1=bufs["cand1"],
            map_ids=bufs["mids"],
        )

        allow_fork_offside_forks = 0
        allow_fork_offside_total = 0
        for _ in range(25):
            done_cnt = _step_once(env, bufs, external_p1=True)
            self.assertEqual(done_cnt, n_envs)
            for i in range(0, 4):
                self.assertEqual(int(bufs["mids"][i]), 0)
                self.assertEqual(int(bufs["is_forked"][i]), 0)
                self.assertEqual(int(env.snapshot_env_round(i)), 1)
            for i in range(4, 8):
                self.assertEqual(int(bufs["mids"][i]), 0)
                allow_fork_offside_total += 1
                allow_fork_offside_forks += int(bufs["is_forked"][i])
            for i in range(8, 12):
                self.assertEqual(int(bufs["mids"][i]), 1)
                self.assertEqual(int(bufs["is_forked"][i]), 0)
                self.assertEqual(int(env.snapshot_env_round(i)), 1)

        fork_rate = allow_fork_offside_forks / float(allow_fork_offside_total)
        self.assertGreater(fork_rate, 0.78)
        self.assertLess(fork_rate, 0.99)


if __name__ == "__main__":
    unittest.main(verbosity=2)
