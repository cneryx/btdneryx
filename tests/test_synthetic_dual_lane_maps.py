"""CPU-only verification suite for zero-leakage synthetic disjoint-2-AI-lane maps.

Validates:
  - `data/maps_synthetic/synth_split_horiz.toml` (disjoint horizontal AI bands + central Sent + modest water pond)
  - `data/maps_synthetic/synth_split_vert.toml`  (disjoint vertical AI bands + diagonal/central Sent + open land)

Checks:
  1. Both maps live strictly outside `data/maps/` (zero OOD25 leakage, 66-map registry untouched).
  2. Exact geometry invariants: `480x640`, `len(ai_paths) == 2`, `same_paths is False`,
     `ai_sep_min >= 145.0 px` (`>= 180 px` horiz, `>= 170 px` vert), and target `ai_rbs` ranges.
  3. V5 `oracle_ptr` candidate tables (`k=128`): exact `128` valid Dart candidates covering
     AI Lane 0, AI Lane 1, AND Sent lane; `>= 40` valid Farm spots; `>= 60` valid Ace spots;
     zero NaNs/Infs.
  4. `btdb_env.VecOffsideEnv` loads and runs both maps in `mode=0` (self-play) and `mode=5`
     (ProFarmBot) with `obs[798] == 0.50` (`num_ai_lanes == 2`), `obs[801] == 0.0`
     (`same_paths == False`), and `0` NaNs across 50 random legal V5 rollout steps.
  5. `rl.map_partitions.assert_zero_leakage` passes with synthetic paths alongside `TRAIN_R14`,
     and canonical Offside `sim_hash` is 100% unchanged (`1978f5d7...`).

Run (strictly CPU-only):
    $env:CUDA_VISIBLE_DEVICES=""; $env:RAYON_NUM_THREADS="4"; .\\.venv\\Scripts\\python.exe -m unittest tests/test_synthetic_dual_lane_maps.py -v
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

# Enforce strictly CPU-only execution before any native/ML imports.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("RAYON_NUM_THREADS", "4")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env  # noqa: E402
from rl.map_partitions import (  # noqa: E402
    HELD_OUT_ALL_SET,
    TRAIN_R14,
    assert_zero_leakage,
    classify_map_slug,
    resolve_map_paths,
)

CANONICAL_OFFSIDE_SIM_HASH = (
    "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"
)
DATA_DIR = str(REPO_ROOT / "data")
SYNTH_DIR = REPO_ROOT / "data" / "maps_synthetic"
SYNTH_HORIZ_PATH = SYNTH_DIR / "synth_split_horiz.toml"
SYNTH_VERT_PATH = SYNTH_DIR / "synth_split_vert.toml"
SYNTH_MAP_PATHS = [str(SYNTH_HORIZ_PATH), str(SYNTH_VERT_PATH)]
SYNTH_SLUGS = ["synth_split_horiz", "synth_split_vert"]

# V5 action type indices for pointer/placement masks (matches crates/btdb-sim/src/v5_mdp.rs)
V5_PLACE_TYPE_START = 3   # 3=PlaceDart, 4=PlaceFarm, 5=PlaceAce
V5_PTR_TYPE_START = 6     # 6..19 = 14 pointer verbs


def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    """Exact bit-cast decode of bfloat16 uint16 array to float32."""
    return (arr_u16.astype(np.uint32) << 16).view(np.float32)


def _sample_polyline(waypoints: np.ndarray, step_px: float = 2.0) -> np.ndarray:
    pts = np.asarray(waypoints, dtype=np.float64)
    out: List[np.ndarray] = []
    for i in range(len(pts) - 1):
        a = pts[i]
        b = pts[i + 1]
        seg_len = float(np.linalg.norm(b - a))
        n_steps = max(1, int(np.ceil(seg_len / step_px)))
        for k in range(n_steps):
            out.append(a + (b - a) * (k / n_steps))
    out.append(pts[-1])
    return np.asarray(out, dtype=np.float64)


def _min_dist_points_to_polyline(xy: np.ndarray, poly_pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(xy, dtype=np.float64)
    diff = pts[:, None, :] - poly_pts[None, :, :]
    return np.sqrt(np.min(np.sum(diff * diff, axis=-1), axis=-1))


def _ai_lane_min_separation(ai_paths: List[np.ndarray]) -> float:
    p0 = _sample_polyline(ai_paths[0], step_px=2.0)
    p1 = _sample_polyline(ai_paths[1], step_px=2.0)
    return float(np.min(_min_dist_points_to_polyline(p0, p1)))


def _alloc_v5_buffers(n_envs: int, *, external_p1: bool) -> Dict[str, np.ndarray]:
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


def _sample_legal_v5_actions(
    rng: np.random.Generator,
    tm: np.ndarray,
    pm: np.ndarray,
    cand_bits: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample strictly legal V5 `oracle_ptr` `(type, arg1, arg2)` tuples for every env."""
    n = tm.shape[0]
    t_out = np.zeros((n,), dtype=np.int64)
    a1_out = np.zeros((n,), dtype=np.int64)
    a2_out = np.zeros((n,), dtype=np.int64)
    n_ptr = pm.shape[1]

    for i in range(n):
        legal_types = np.flatnonzero(tm[i])
        if legal_types.size == 0:
            t_out[i] = 0
            continue
        chosen_t = int(rng.choice(legal_types))
        t_out[i] = chosen_t
        if V5_PLACE_TYPE_START <= chosen_t < V5_PLACE_TYPE_START + 3:
            slot = chosen_t - V5_PLACE_TYPE_START
            lo = int(cand_bits[i, slot, 0])
            hi = int(cand_bits[i, slot, 1])
            legal_cands = [b for b in range(64) if (lo >> b) & 1] + [
                64 + b for b in range(64) if (hi >> b) & 1
            ]
            if legal_cands:
                a1_out[i] = int(rng.choice(legal_cands))
            else:
                t_out[i] = 0
        elif V5_PTR_TYPE_START <= chosen_t < V5_PTR_TYPE_START + n_ptr:
            pmask = int(pm[i, chosen_t - V5_PTR_TYPE_START])
            legal_slots = [b for b in range(32) if (pmask >> b) & 1]
            if legal_slots:
                a1_out[i] = int(rng.choice(legal_slots))
            else:
                t_out[i] = 0
    return t_out, a1_out, a2_out


class TestSyntheticDualLaneMaps(unittest.TestCase):
    # =========================================================================
    # 1. File Location & Geometry Invariants
    # =========================================================================

    def test_files_outside_canonical_maps_dir_and_geometry_invariants(self) -> None:
        self.assertTrue(SYNTH_HORIZ_PATH.is_file(), f"Missing {SYNTH_HORIZ_PATH}")
        self.assertTrue(SYNTH_VERT_PATH.is_file(), f"Missing {SYNTH_VERT_PATH}")
        self.assertTrue(
            (SYNTH_DIR / "synth_split_horiz_terrain.png").is_file(),
            "Missing synth_split_horiz_terrain.png",
        )
        # Ensure neither synthetic map leaked into canonical data/maps/
        canon_maps_dir = REPO_ROOT / "data" / "maps"
        for slug in SYNTH_SLUGS:
            self.assertFalse((canon_maps_dir / f"{slug}.toml").exists())

        # Horizontal split map geometry
        zh = btdb_env.get_map_zones(str(SYNTH_HORIZ_PATH), DATA_DIR)
        self.assertEqual(zh["slug"], "synth_split_horiz")
        self.assertAlmostEqual(float(zh["width"]), 480.0, places=3)
        self.assertAlmostEqual(float(zh["height"]), 640.0, places=3)
        self.assertEqual(len(zh["ai_paths"]), 2)
        self.assertFalse(bool(zh["same_paths"]))
        self.assertTrue(bool(zh["has_empirical_terrain"]))
        self.assertGreater(float(zh["water_frac"]), 0.005)
        self.assertLess(float(zh["water_frac"]), 0.10)
        self.assertGreaterEqual(float(zh["ai_rbs"]), 9.0)
        self.assertLessEqual(float(zh["ai_rbs"]), 10.0)
        self.assertAlmostEqual(float(zh["map_scalars"][2]), 0.50, places=5)
        self.assertAlmostEqual(float(zh["map_scalars"][5]), 0.0, places=5)
        self.assertEqual(int(zh["max_farm_slots"]), 16)

        h_sep = _ai_lane_min_separation(zh["ai_paths"])
        self.assertGreaterEqual(h_sep, 180.0, f"horiz ai_sep_min={h_sep:.2f}px < 180px")
        self.assertGreaterEqual(h_sep, 145.0)
        # Top AI band y ~ 120..200, bottom AI band y ~ 440..520
        self.assertGreaterEqual(float(np.min(zh["ai_paths"][0][:, 1])), 115.0)
        self.assertLessEqual(float(np.max(zh["ai_paths"][0][:, 1])), 205.0)
        self.assertGreaterEqual(float(np.min(zh["ai_paths"][1][:, 1])), 435.0)
        self.assertLessEqual(float(np.max(zh["ai_paths"][1][:, 1])), 525.0)

        # Vertical split map geometry
        zv = btdb_env.get_map_zones(str(SYNTH_VERT_PATH), DATA_DIR)
        self.assertEqual(zv["slug"], "synth_split_vert")
        self.assertAlmostEqual(float(zv["width"]), 480.0, places=3)
        self.assertAlmostEqual(float(zv["height"]), 640.0, places=3)
        self.assertEqual(len(zv["ai_paths"]), 2)
        self.assertFalse(bool(zv["same_paths"]))
        self.assertAlmostEqual(float(zv["water_frac"]), 0.0, places=6)
        self.assertGreaterEqual(float(zv["ai_rbs"]), 9.5)
        self.assertLessEqual(float(zv["ai_rbs"]), 10.5)
        self.assertAlmostEqual(float(zv["map_scalars"][2]), 0.50, places=5)
        self.assertAlmostEqual(float(zv["map_scalars"][5]), 0.0, places=5)
        self.assertEqual(int(zv["max_farm_slots"]), 16)

        v_sep = _ai_lane_min_separation(zv["ai_paths"])
        self.assertGreaterEqual(v_sep, 170.0, f"vert ai_sep_min={v_sep:.2f}px < 170px")
        self.assertGreaterEqual(v_sep, 145.0)
        # Left AI band x ~ 85..150, right AI band x ~ 330..395
        self.assertGreaterEqual(float(np.min(zv["ai_paths"][0][:, 0])), 85.0)
        self.assertLessEqual(float(np.max(zv["ai_paths"][0][:, 0])), 150.0)
        self.assertGreaterEqual(float(np.min(zv["ai_paths"][1][:, 0])), 330.0)
        self.assertLessEqual(float(np.max(zv["ai_paths"][1][:, 0])), 395.0)

    # =========================================================================
    # 2. V5 Oracle Candidate Pool Verification (Dart=128, Farm>=40, Ace>=60)
    # =========================================================================

    def test_v5_oracle_candidates_cover_both_ai_lanes_and_sent(self) -> None:
        env = btdb_env.VecOffsideEnv(
            DATA_DIR,
            4,
            5,
            20000,
            0,
            0.0,
            False,
            SYNTH_MAP_PATHS,
            0,
            True,
            False,
            101,
        )
        feats, xy = env.v5_oracle_table(128)
        self.assertEqual(feats.shape, (2, 3, 128, 17))
        self.assertEqual(xy.shape, (2, 3, 128, 2))
        self.assertTrue(np.isfinite(feats).all(), "Oracle features contain NaN/Inf")
        self.assertTrue(np.isfinite(xy).all(), "Oracle coordinates contain NaN/Inf")

        for mi, mp in enumerate(SYNTH_MAP_PATHS):
            z = btdb_env.get_map_zones(mp, DATA_DIR)
            slug = z["slug"]
            v_dart = feats[mi, 0, :, 0] > 0.5
            v_farm = feats[mi, 1, :, 0] > 0.5
            v_ace = feats[mi, 2, :, 0] > 0.5

            n_dart = int(v_dart.sum())
            n_farm = int(v_farm.sum())
            n_ace = int(v_ace.sum())

            self.assertEqual(n_dart, 128, f"{slug}: expected 128 Dart cands, got {n_dart}")
            self.assertGreaterEqual(n_farm, 40, f"{slug}: expected >=40 Farm cands, got {n_farm}")
            self.assertGreaterEqual(n_ace, 60, f"{slug}: expected >=60 Ace cands, got {n_ace}")

            # Verify Dart candidates genuinely cover AI Lane 0, AI Lane 1, AND Sent lane!
            dart_xy = xy[mi, 0, v_dart]
            p_ai0 = _sample_polyline(z["ai_paths"][0])
            p_ai1 = _sample_polyline(z["ai_paths"][1])
            p_sent = _sample_polyline(z["sent_paths"][0])

            d_ai0 = _min_dist_points_to_polyline(dart_xy, p_ai0)
            d_ai1 = _min_dist_points_to_polyline(dart_xy, p_ai1)
            d_sent = _min_dist_points_to_polyline(dart_xy, p_sent)

            # Close coverage (<= 92 px) and base Dart range coverage (<= 129 px)
            self.assertGreaterEqual(int((d_ai0 <= 92.0).sum()), 20, f"{slug}: weak Lane 0 coverage")
            self.assertGreaterEqual(int((d_ai1 <= 92.0).sum()), 20, f"{slug}: weak Lane 1 coverage")
            self.assertGreaterEqual(int((d_sent <= 92.0).sum()), 20, f"{slug}: weak Sent coverage")
            self.assertGreaterEqual(int((d_ai0 <= 129.0).sum()), 30, f"{slug}: weak Lane 0 129px cov")
            self.assertGreaterEqual(int((d_ai1 <= 129.0).sum()), 30, f"{slug}: weak Lane 1 129px cov")
            self.assertGreaterEqual(int((d_sent <= 129.0).sum()), 30, f"{slug}: weak Sent 129px cov")

    # =========================================================================
    # 3. VecOffsideEnv Rollouts in mode=0 (Self-Play) and mode=5 (ProFarmBot)
    # =========================================================================

    def _run_50_step_rollout_check(self, mode: int, seed: int) -> None:
        n_envs = 4
        external_p1 = mode == 0
        env = btdb_env.VecOffsideEnv(
            DATA_DIR,
            n_envs,
            5,
            20000,
            mode,
            0.0,
            False,
            SYNTH_MAP_PATHS,
            0,
            True,
            False,
            seed,
        )
        # Ensure oracle table is ready for oracle_ptr mode
        env.v5_oracle_table(128)
        bufs = _alloc_v5_buffers(n_envs, external_p1=external_p1)

        if external_p1:
            env.reset_v5_into_bf16(
                bufs["obs0"],
                bufs["tm0"],
                bufs["pm0"],
                "oracle_ptr",
                bufs["cand0"],
                None,
                bufs["obs1"],
                bufs["tm1"],
                bufs["pm1"],
                bufs["cand1"],
                None,
                bufs["mids"],
            )
        else:
            env.reset_v5_into_bf16(
                bufs["obs0"],
                bufs["tm0"],
                bufs["pm0"],
                "oracle_ptr",
                bufs["cand0"],
                None,
                None,
                None,
                None,
                None,
                None,
                bufs["mids"],
            )

        # Verify both synthetic maps are represented across the 4 env slots
        self.assertEqual(set(bufs["mids"].tolist()), {0, 1})

        obs0_f32 = _bf16_u16_to_f32(bufs["obs0"])
        self.assertTrue(np.isfinite(obs0_f32).all(), f"mode={mode} reset obs0 has NaN/Inf")
        np.testing.assert_allclose(obs0_f32[:, 798], 0.50, atol=1e-4)
        np.testing.assert_allclose(obs0_f32[:, 801], 0.0, atol=1e-4)
        if external_p1:
            obs1_f32 = _bf16_u16_to_f32(bufs["obs1"])
            self.assertTrue(np.isfinite(obs1_f32).all(), f"mode={mode} reset obs1 has NaN/Inf")
            np.testing.assert_allclose(obs1_f32[:, 798], 0.50, atol=1e-4)
            np.testing.assert_allclose(obs1_f32[:, 801], 0.0, atol=1e-4)

        rng = np.random.default_rng(seed)
        for step_idx in range(50):
            bufs["t0"][:], bufs["a10"][:], bufs["a20"][:] = _sample_legal_v5_actions(
                rng, bufs["tm0"], bufs["pm0"], bufs["cand0"]
            )
            if external_p1:
                bufs["t1"][:], bufs["a11"][:], bufs["a21"][:] = _sample_legal_v5_actions(
                    rng, bufs["tm1"], bufs["pm1"], bufs["cand1"]
                )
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
            else:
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

            obs0_f32 = _bf16_u16_to_f32(bufs["obs0"])
            self.assertTrue(
                np.isfinite(obs0_f32).all(),
                f"mode={mode} step={step_idx}: NaN/Inf in obs0",
            )
            self.assertTrue(
                np.isfinite(bufs["rew0"]).all(),
                f"mode={mode} step={step_idx}: NaN/Inf in rew0",
            )
            self.assertTrue(
                np.isfinite(bufs["dones"]).all(),
                f"mode={mode} step={step_idx}: NaN/Inf in dones",
            )
            np.testing.assert_allclose(obs0_f32[:, 798], 0.50, atol=1e-4)
            np.testing.assert_allclose(obs0_f32[:, 801], 0.0, atol=1e-4)
            if external_p1:
                obs1_f32 = _bf16_u16_to_f32(bufs["obs1"])
                self.assertTrue(
                    np.isfinite(obs1_f32).all(),
                    f"mode={mode} step={step_idx}: NaN/Inf in obs1",
                )
                np.testing.assert_allclose(obs1_f32[:, 798], 0.50, atol=1e-4)

    def test_vec_env_mode0_selfplay_50_steps_zero_nans(self) -> None:
        self._run_50_step_rollout_check(mode=0, seed=2027)

    def test_vec_env_mode5_profarmbot_50_steps_zero_nans(self) -> None:
        self._run_50_step_rollout_check(mode=5, seed=2028)

    # =========================================================================
    # 4. Zero-Leakage Audit & Canonical Offside sim_hash Invariance
    # =========================================================================

    def test_zero_leakage_with_train_r14_and_canonical_sim_hash_unchanged(self) -> None:
        train_r14_paths = resolve_map_paths(TRAIN_R14)
        combined_posix = train_r14_paths + [
            "data/maps_synthetic/synth_split_horiz.toml",
            "data/maps_synthetic/synth_split_vert.toml",
        ]
        combined_win = [p.replace("/", "\\") for p in combined_posix]

        audit_posix = assert_zero_leakage(combined_posix)
        audit_win = assert_zero_leakage(combined_win)

        for audit in (audit_posix, audit_win):
            self.assertTrue(audit["ok"])
            self.assertEqual(audit["offending_slugs"], [])
            self.assertEqual(audit["unique_maps"], len(TRAIN_R14) + 2)
            self.assertEqual(sorted(audit["unknown_slugs"]), sorted(SYNTH_SLUGS))

        for slug in SYNTH_SLUGS:
            self.assertNotIn(slug, HELD_OUT_ALL_SET)
            self.assertEqual(classify_map_slug(slug), "UNKNOWN")

        # Verify canonical Offside sim_hash is 100% unchanged
        actual_hash = str(btdb_env.sim_hash(DATA_DIR, [str(REPO_ROOT / "data" / "maps" / "offside.toml")]))
        self.assertEqual(actual_hash, CANONICAL_OFFSIDE_SIM_HASH)


if __name__ == "__main__":
    unittest.main(verbosity=2)
