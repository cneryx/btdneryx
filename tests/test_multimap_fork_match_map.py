"""
Verification Suite for Phase 2A:
  1. Bit-exact canonical Offside `sim_hash` invariance (`1978f5d7...`).
  2. Multi-map `VecOffsideEnv.set_fork_archive(..., match_map=True)` strict `map_slug` matching,
     `drop_unmatched` safety, and zero silent wrong-map fallback across `set_fork_archive`,
     `restore_env`, `restore_all_from_snapshot`, and `restore_groups_from_snapshots`.
  3. 4-map (`offside`, `vortex`, `a_game`, `in_ruins`) + Offside-only R18-R28 fork archive
     (`offside_v2026_5_r18_28_brf_gz_train.btdbarch`) with `fork_prob=0.5, match_map=True`:
       - `offside` envs fork at ~50% onto R18-R28 Offside snaps;
       - `vortex`/`a_game`/`in_ruins` envs NEVER get hijacked onto `offside` (0% map-slug leakage;
         100% reset cleanly at R1 on their own map);
       - Overall `offside` map share stays ~25% (NOT 62.5%!).
     Plus backward-compatibility check for default `match_map=False`.
  4. Duplicate-weighted multi-map pool + mixed-map snapshots with `match_map=True`:
     each map only samples its own `map_slug` bucket with zero cross-map contamination.
  5. `rl/train_v5.py` `--fork-match-map` CLI flag and `_set_env_fork_archive_compat` /
     `_build_fork_snaps_by_slug` wiring.
  6. Phase 1B rebuilt `DfaReferenceBot` smoke test inside `btdb_env`:
       - Survives R6-R9 on `a_game` and `zen_garden` vs `NfmBot` (`mode=9`);
       - Does not freeze on `in_ruins` (places towers & advances rounds cleanly vs `NfmBot` & `DfaRef`).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env  # noqa: E402
from rl.train_v5 import (  # noqa: E402
    _build_fork_snaps_by_slug,
    _set_env_fork_archive_compat,
    parse_args,
)
from scripts.build_fork_archive import load_fork_archive  # noqa: E402

CANONICAL_OFFSIDE_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"
DATA_DIR = str(REPO_ROOT / "data")
OFFSIDE_R18_28_ARCHIVE = REPO_ROOT / "data" / "fork_archives" / "offside_v2026_5_r18_28_brf_gz_train.btdbarch"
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


def _make_snapshot_at_round(map_path: str, target_round: int, seed: int = 7) -> Any:
    env = btdb_env.VecOffsideEnv(
        DATA_DIR,
        1,
        6,
        24000,
        26,  # standalone DfaReferenceBot opponent
        0.0,
        False,
        [map_path],
        0,
        True,
        False,
        seed,
    )
    bufs = _alloc_v5_buffers(1, external_p1=False)
    env.reset_v5_into_bf16(
        bufs["obs0"],
        bufs["tm0"],
        bufs["pm0"],
        place_mode="oracle_ptr",
        cand_bits_p0=bufs["cand0"],
        map_ids=bufs["mids"],
    )
    at_p0 = np.zeros((1,), dtype=np.int64)
    a1_p0 = np.zeros((1,), dtype=np.int64)
    a2_p0 = np.zeros((1,), dtype=np.int64)
    for _ in range(1200):
        if int(env.snapshot_env_round(0)) >= target_round:
            return env.snapshot_env(0)
        env.expert_dfa_ref_v5_labels_into(0, at_p0, a1_p0)
        env.step_v5_into_bf16(
            at_p0,
            a1_p0,
            a2_p0,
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
        )
    raise RuntimeError(f"Failed to reach round {target_round} on {map_path}")


class TestSimHashInvariance(unittest.TestCase):
    def test_canonical_offside_sim_hash_bit_exact(self) -> None:
        h_fn = str(btdb_env.sim_hash(DATA_DIR))
        self.assertEqual(h_fn, CANONICAL_OFFSIDE_SIM_HASH)

        env = btdb_env.VecOffsideEnv(
            DATA_DIR,
            2,
            6,
            1000,
            0,
            0.0,
            False,
            [str(REPO_ROOT / "data" / "maps" / "offside.toml")],
            0,
            True,
            False,
            42,
        )
        self.assertEqual(str(env.sim_hash()), CANONICAL_OFFSIDE_SIM_HASH)
        self.assertEqual(list(env.map_slugs()), ["offside"])


class TestMultiMapForkMatchMap(unittest.TestCase):
    def test_strict_slug_matching_and_drop_unmatched(self) -> None:
        offside_snap = _make_snapshot_at_round(FOUR_MAPS[0], 3, seed=11)
        self.assertEqual(offside_snap.map_slug, "offside")

        # Pool without offside: vortex + a_game
        peer_env = btdb_env.VecOffsideEnv(
            DATA_DIR,
            4,
            6,
            6,
            0,
            0.0,
            False,
            [FOUR_MAPS[1], FOUR_MAPS[2]],
            0,
            True,
            False,
            101,
        )
        self.assertEqual(list(peer_env.map_slugs()), ["vortex", "a_game"])

        # 1. Default match_map=False must reject unmatched non-empty map_slug (NO silent fallback to idx 0!)
        with self.assertRaises(ValueError):
            peer_env.set_fork_archive([offside_snap], 0.5)

        # 2. match_map=True with explicit drop_unmatched=False must also reject unmatched map_slug
        with self.assertRaises(ValueError):
            peer_env.set_fork_archive([offside_snap], 0.5, match_map=True, drop_unmatched=False)

        # 3. Direct restore_env / restore_all / restore_groups must also reject wrong map_slug
        with self.assertRaises(ValueError):
            peer_env.restore_env(0, offside_snap)
        with self.assertRaises(ValueError):
            peer_env.restore_all_from_snapshot(offside_snap)
        with self.assertRaises(ValueError):
            peer_env.restore_groups_from_snapshots([offside_snap], 1)

        # 4. match_map=True (default drop_unmatched=True) cleanly drops unmatched snaps
        peer_env.set_fork_archive([offside_snap], 0.5, match_map=True)
        self.assertEqual(peer_env.fork_archive_len, 0)
        self.assertTrue(peer_env.fork_match_map)
        self.assertEqual(list(peer_env.fork_archive_map_counts()), [0, 0])

        # 5. clear_fork_archive resets state cleanly
        peer_env.clear_fork_archive()
        self.assertFalse(peer_env.fork_match_map)
        self.assertEqual(peer_env.fork_archive_len, 0)

    def test_four_map_offside_archive_match_map_true_zero_hijack(self) -> None:
        self.assertTrue(
            OFFSIDE_R18_28_ARCHIVE.exists(),
            f"Missing archive {OFFSIDE_R18_28_ARCHIVE}",
        )
        snaps, hdr = load_fork_archive(
            str(OFFSIDE_R18_28_ARCHIVE),
            expected_sim_hash=CANONICAL_OFFSIDE_SIM_HASH,
        )
        self.assertGreater(len(snaps), 100)
        # Sanity check all loaded snapshots are Offside R18-R28
        sample_rounds = [int(s.round) for s in snaps[:64]]
        self.assertTrue(all(18 <= r <= 28 for r in sample_rounds), f"Unexpected rounds: {set(sample_rounds)}")
        self.assertTrue(all(str(s.map_slug) == "offside" for s in snaps[:64]))

        n_envs = 256
        # max_ticks=6 with frame_skip=6 => every single macro step terminates every slot,
        # giving 256 exact post-reset transitions per step!
        env = btdb_env.VecOffsideEnv(
            DATA_DIR,
            n_envs,
            6,
            6,
            0,  # ExternalPolicy (neural self-play)
            0.0,
            False,
            FOUR_MAPS,
            0,
            True,
            False,
            2026,
        )
        self.assertEqual(list(env.map_slugs()), FOUR_SLUGS)
        env.set_fork_archive(snaps, 0.5, match_map=True)
        self.assertTrue(env.fork_match_map)
        self.assertEqual(env.fork_archive_len, len(snaps))
        self.assertEqual(list(env.fork_archive_map_counts()), [len(snaps), 0, 0, 0])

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

        n_steps = 16  # 256 * 16 = 4,096 resets
        map_counts = np.zeros((4,), dtype=np.int64)
        fork_counts = np.zeros((4,), dtype=np.int64)
        offside_fork_rounds: List[int] = []
        offside_r1_rounds: List[int] = []
        non_offside_non_r1 = 0
        slug_mismatch = 0

        for step_i in range(n_steps):
            done_cnt = env.step_v5_into_bf16(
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
            self.assertEqual(done_cnt, n_envs, f"Step {step_i}: expected all {n_envs} slots done")

            for i in range(n_envs):
                mid = int(bufs["mids"][i])
                fk = int(bufs["is_forked"][i])
                cur_rnd = int(env.snapshot_env_round(i))
                map_counts[mid] += 1
                fork_counts[mid] += fk

                # Spot-check full summary map_slug on all slots on first 2 steps + every 16th slot thereafter
                if step_i < 2 or (i & 15) == 0:
                    summ = env.get_env_summary(i)
                    if summ["map_slug"] != FOUR_SLUGS[mid]:
                        slug_mismatch += 1

                if mid == 0:
                    if fk == 1:
                        offside_fork_rounds.append(cur_rnd)
                    else:
                        offside_r1_rounds.append(cur_rnd)
                else:
                    if fk != 0 or cur_rnd != 1:
                        non_offside_non_r1 += 1

        total_resets = int(map_counts.sum())
        self.assertEqual(total_resets, n_envs * n_steps)
        self.assertEqual(slug_mismatch, 0, "Detected map_slug mismatch between map_ids and env state!")
        self.assertEqual(
            non_offside_non_r1,
            0,
            "vortex/a_game/in_ruins slots must NEVER fork or start above R1 when archive is Offside-only!",
        )
        self.assertEqual(int(fork_counts[1:].sum()), 0, "Zero forks allowed on maps without archive snaps")

        # Exact map-pool share preservation (~25% each, NOT 62.5% Offside!)
        shares = map_counts / float(total_resets)
        for mid, slug in enumerate(FOUR_SLUGS):
            self.assertGreater(
                shares[mid],
                0.21,
                f"Map {slug} share {shares[mid]:.4f} too low (counts={map_counts.tolist()})",
            )
            self.assertLess(
                shares[mid],
                0.29,
                f"Map {slug} share {shares[mid]:.4f} too high (counts={map_counts.tolist()})",
            )

        # Offside fork rate should be ~50% of Offside resets
        offside_fork_rate = float(fork_counts[0]) / float(map_counts[0])
        self.assertGreater(offside_fork_rate, 0.43, f"Offside fork rate too low: {offside_fork_rate:.4f}")
        self.assertLess(offside_fork_rate, 0.57, f"Offside fork rate too high: {offside_fork_rate:.4f}")
        self.assertTrue(
            all(18 <= r <= 28 for r in offside_fork_rounds),
            f"Offside forked rounds outside R18-R28: min={min(offside_fork_rounds)}, max={max(offside_fork_rounds)}",
        )
        self.assertTrue(
            all(r == 1 for r in offside_r1_rounds),
            "Non-forked Offside resets must start at R1",
        )

    def test_backward_compat_match_map_false_default(self) -> None:
        snaps, _ = load_fork_archive(
            str(OFFSIDE_R18_28_ARCHIVE),
            expected_sim_hash=CANONICAL_OFFSIDE_SIM_HASH,
        )
        n_envs = 128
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
            777,
        )
        # Legacy 2-arg call still works identically and defaults match_map=False
        env.set_fork_archive(snaps, 0.5)
        self.assertFalse(env.fork_match_map)
        self.assertEqual(env.fork_archive_len, len(snaps))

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

        offside_cnt = 0
        total_cnt = 0
        for _ in range(12):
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
            offside_cnt += int((bufs["mids"] == 0).sum())
            total_cnt += n_envs

        # Legacy mode inflates offside share to 0.5 + 0.5 * 0.25 = 0.625
        legacy_offside_share = offside_cnt / float(total_cnt)
        self.assertGreater(legacy_offside_share, 0.55)
        self.assertLess(legacy_offside_share, 0.70)

    def test_duplicate_weighted_pool_and_mixed_map_snapshots(self) -> None:
        # 2x offside + 1x vortex + 1x a_game, with R5 offside snap + R3 vortex snap + unmatched zen_garden snap
        snap_off = _make_snapshot_at_round(FOUR_MAPS[0], 5, seed=1)
        snap_vor = _make_snapshot_at_round(FOUR_MAPS[1], 3, seed=2)
        snap_zen = _make_snapshot_at_round(str(REPO_ROOT / "data" / "maps" / "zen_garden.toml"), 2, seed=3)
        off_rnd = int(snap_off.round)
        vor_rnd = int(snap_vor.round)
        self.assertGreaterEqual(off_rnd, 5)
        self.assertGreaterEqual(vor_rnd, 3)
        self.assertNotEqual(off_rnd, vor_rnd)

        pool = [FOUR_MAPS[0], FOUR_MAPS[0], FOUR_MAPS[1], FOUR_MAPS[2]]
        n_envs = 128
        env = btdb_env.VecOffsideEnv(
            DATA_DIR,
            n_envs,
            6,
            6,
            0,
            0.0,
            False,
            pool,
            0,
            True,
            False,
            909,
        )
        env.set_fork_archive([snap_off, snap_vor, snap_zen], 1.0, match_map=True)
        # zen_garden dropped; both offside slots get 1 snap, vortex gets 1 snap, a_game gets 0
        self.assertEqual(env.fork_archive_len, 2)
        self.assertEqual(list(env.fork_archive_map_counts()), [1, 1, 1, 0])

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

        slot_counts = np.zeros((4,), dtype=np.int64)
        for _ in range(8):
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
            for i in range(n_envs):
                mid = int(bufs["mids"][i])
                fk = int(bufs["is_forked"][i])
                rnd = int(env.snapshot_env_round(i))
                slot_counts[mid] += 1
                if mid in (0, 1):
                    self.assertEqual(fk, 1)
                    self.assertEqual(rnd, off_rnd, f"offside slots must only sample R{off_rnd} offside snap")
                elif mid == 2:
                    self.assertEqual(fk, 1)
                    self.assertEqual(rnd, vor_rnd, f"vortex slot must only sample R{vor_rnd} vortex snap")
                else:
                    self.assertEqual(fk, 0)
                    self.assertEqual(rnd, 1, "a_game slot must reset to R1")

        # Weighted pool: 50% offside (slots 0+1), 25% vortex (slot 2), 25% a_game (slot 3)
        tot = float(slot_counts.sum())
        off_share = float(slot_counts[0] + slot_counts[1]) / tot
        vor_share = float(slot_counts[2]) / tot
        ag_share = float(slot_counts[3]) / tot
        self.assertGreater(off_share, 0.44)
        self.assertLess(off_share, 0.56)
        self.assertGreater(vor_share, 0.19)
        self.assertLess(vor_share, 0.31)
        self.assertGreater(ag_share, 0.19)
        self.assertLess(ag_share, 0.31)


class TestTrainV5ForkMatchMapWiring(unittest.TestCase):
    def test_cli_flag_and_compat_helper(self) -> None:
        args_default = parse_args([])
        self.assertFalse(bool(args_default.fork_match_map))
        args_on = parse_args(["--fork-match-map"])
        self.assertTrue(bool(args_on.fork_match_map))

        calls: List[Tuple[Any, ...]] = []

        class _MockEnv:
            def set_fork_archive(
                self,
                snaps: Any,
                prob: float,
                *,
                include_bots: bool = False,
                match_map: bool = False,
                drop_unmatched: Any = None,
            ) -> None:
                calls.append((len(snaps), prob, include_bots, match_map, drop_unmatched))

            def clear_fork_archive(self) -> None:
                calls.append(("clear",))

        class _Snap:
            def __init__(self, slug: str) -> None:
                self.map_slug = slug

        snaps = [_Snap("offside"), _Snap("vortex"), _Snap("offside")]
        by_slug = _build_fork_snaps_by_slug(snaps)
        self.assertEqual(len(by_slug["offside"]), 2)
        self.assertEqual(len(by_slug["vortex"]), 1)

        mock_env = _MockEnv()
        _set_env_fork_archive_compat(mock_env, snaps, 0.4, include_bots=True, match_map=True)
        self.assertEqual(calls[-1], (3, 0.4, True, True, True))

        _set_env_fork_archive_compat(mock_env, snaps, 0.25, include_bots=False, match_map=False)
        self.assertEqual(calls[-1], (3, 0.25, False, False, None))


class TestPhase1BDfaRefRebuiltSmoke(unittest.TestCase):
    def _run_dfaref_vs_bot_smoke(
        self,
        map_slug: str,
        opp_mode: int,
        *,
        n_envs: int = 4,
        target_round: int = 10,
        max_macro_steps: int = 900,
    ) -> Tuple[int, int, int, int]:
        map_path = str(REPO_ROOT / "data" / "maps" / f"{map_slug}.toml")
        env = btdb_env.VecOffsideEnv(
            DATA_DIR,
            n_envs,
            6,
            24000,
            opp_mode,
            0.0,
            False,
            [map_path],
            0,
            True,
            False,
            31415,
        )
        bufs = _alloc_v5_buffers(n_envs, external_p1=False)
        env.reset_v5_into_bf16(
            bufs["obs0"],
            bufs["tm0"],
            bufs["pm0"],
            place_mode="oracle_ptr",
            cand_bits_p0=bufs["cand0"],
            map_ids=bufs["mids"],
        )

        at_p0 = np.zeros((n_envs,), dtype=np.int64)
        a1_p0 = np.zeros((n_envs,), dtype=np.int64)
        a2_p0 = np.zeros((n_envs,), dtype=np.int64)

        reached_target = [False] * n_envs
        early_deaths_r6_r9 = 0
        max_round_seen = [1] * n_envs
        max_towers_p0 = [0] * n_envs

        for _ in range(max_macro_steps):
            env.expert_dfa_ref_v5_labels_into(0, at_p0, a1_p0)
            env.step_v5_into_bf16(
                at_p0,
                a1_p0,
                a2_p0,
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
            )
            for i in range(n_envs):
                if reached_target[i]:
                    continue
                r_i = int(bufs["rounds"][i])
                if r_i > max_round_seen[i]:
                    max_round_seen[i] = r_i
                if bufs["dones"][i] > 0.5:
                    if int(bufs["winners"][i]) < 0 and 6 <= r_i <= 9:
                        early_deaths_r6_r9 += 1
                    reached_target[i] = True
                else:
                    summ = env.get_env_summary(i)
                    max_towers_p0[i] = max(max_towers_p0[i], int(summ["num_towers"][0]))
                    if r_i >= target_round:
                        reached_target[i] = True
            if all(reached_target):
                break

        survived = sum(1 for r in max_round_seen if r >= target_round)
        return survived, early_deaths_r6_r9, min(max_round_seen), min(max_towers_p0)

    def test_dfaref_survives_r6_r9_on_a_game_and_zen_garden_vs_nfm(self) -> None:
        # mode=9 is NinjaFarmMortar (NfmBot)
        for slug in ("a_game", "zen_garden"):
            survived, early_deaths, min_rnd, min_towers = self._run_dfaref_vs_bot_smoke(
                slug, opp_mode=9, n_envs=4, target_round=10
            )
            self.assertEqual(
                early_deaths,
                0,
                f"DfaReferenceBot died in R6-R9 on {slug} vs NfmBot (early_deaths={early_deaths}, min_rnd={min_rnd})",
            )
            self.assertEqual(
                survived,
                4,
                f"DfaReferenceBot failed to reach R10 on {slug} vs NfmBot (survived={survived}/4, min_rnd={min_rnd})",
            )
            self.assertGreaterEqual(min_towers, 2, f"DfaRef placed too few towers on {slug}: {min_towers}")

    def test_dfaref_does_not_freeze_on_in_ruins(self) -> None:
        # Check both vs NfmBot (mode=9) and vs standalone DfaReferenceBot (mode=26)
        for opp_mode, label in ((9, "NfmBot"), (26, "DfaRef")):
            survived, early_deaths, min_rnd, min_towers = self._run_dfaref_vs_bot_smoke(
                "in_ruins", opp_mode=opp_mode, n_envs=4, target_round=10
            )
            self.assertEqual(
                early_deaths,
                0,
                f"DfaReferenceBot died early on in_ruins vs {label} (early_deaths={early_deaths})",
            )
            self.assertEqual(
                survived,
                4,
                f"DfaReferenceBot stalled/failed to reach R10 on in_ruins vs {label} (survived={survived}/4, min_rnd={min_rnd})",
            )
            self.assertGreaterEqual(
                min_towers,
                2,
                f"DfaReferenceBot froze with {min_towers} towers on in_ruins vs {label}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
