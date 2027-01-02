"""
Unit & Integration Tests for Megaswarm Track F — R12–R24 Long-4 Bridge Fork Harvester
(`tests/test_harvest_long4_bridge_forks.py`, STRICTLY CPU-ONLY).

Verifies:
  1. Bucket quota math (exact 30% / 35% / 35% across 2,000 snapshots = 500/map on Long-4).
  2. Farm tier metric extraction (`all / 2-0 / 2-2 / 3-0 / Bank / BIA / 4-0`, darts/SMFC, aces).
  3. R12–R24 bucket classifier (`r12_17`, `r18_20`, `r21_24`) and Bank/BIA richness ordering.
  4. Zero-leakage enforcement (`assert_zero_leakage` from `rl/map_partitions.py`).
  5. Full validation of `data/fork_archives/multimap_long4_r12_24_bridge_train.btdbarch`:
     - Exact 2,000 snapshots = 500 per map across `{vortex, mondrian, race_track, marsh}`.
     - 0 OOD25 maps, 0.0 seat skew globally and per map, per-episode cooldown >= 12 steps.
     - Clean CPU load into `btdb_env.VecOffsideEnv.set_fork_archive(..., match_map=True)`
       (both direct 4-map Long-4 env with live forked reset/step and 32-slot TRAIN_POOL_SLOTS).
"""

from __future__ import annotations

import os

# Strictly CPU-only guard before importing torch / btdb_env
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("RAYON_NUM_THREADS", "4")

import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.map_partitions import HELD_OUT_ALL, TRAIN_R14_SET, assert_zero_leakage
from scripts.harvest_long4_r12_24_bridge_forks import (
    BUCKET_R12_17,
    BUCKET_R18_20,
    BUCKET_R21_24,
    BUCKETS_ORDER,
    EXPECTED_OFFSIDE_SIM_HASH,
    FRAME_SKIP_DEFAULT,
    LONG4_MAPS,
    MIN_CAPTURE_COOLDOWN_STEPS,
    OUT_ARCHIVE_DEFAULT,
    audit_bridge_archive,
    classify_bridge_state,
    compute_map_bucket_targets,
    inspect_bridge_player_metrics,
    verify_live_bridge_match_map,
)


def _make_player(
    *,
    cash: float = 2500.0,
    lives: float = 150.0,
    towers: List[Dict[str, Any]] | None = None,
    bloons: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    return {
        "cash": cash,
        "lives": lives,
        "towers": towers if towers is not None else [],
        "bloons": bloons if bloons is not None else [],
    }


def _tower(kind: str, p1: int = 0, p2: int = 0, inv: float = 1500.0, bank_bal: float = 0.0) -> Dict[str, Any]:
    return {
        "kind": kind,
        "path1": p1,
        "path2": p2,
        "total_invested": inv,
        "bank_balance": bank_bal,
    }


class TestLong4BridgeHarvesterLogic(unittest.TestCase):
    def test_zero_leakage_long4_and_ood25_rejection(self) -> None:
        self.assertEqual(LONG4_MAPS, ("vortex", "mondrian", "race_track", "marsh"))
        for slug in LONG4_MAPS:
            self.assertIn(slug, TRAIN_R14_SET)
        audit = assert_zero_leakage(LONG4_MAPS, allow_held_out=False)
        self.assertTrue(audit["ok"])
        self.assertEqual(audit["offending_slugs"], [])

        with self.assertRaises(ValueError):
            assert_zero_leakage(list(LONG4_MAPS) + [HELD_OUT_ALL[0]], allow_held_out=False)

    def test_bucket_quota_math_exact_30_35_35(self) -> None:
        totals = {b: 0 for b in BUCKETS_ORDER}
        for idx in range(4):
            t = compute_map_bucket_targets(250, idx)
            self.assertEqual(sum(t.values()), 250)
            for b in BUCKETS_ORDER:
                totals[b] += t[b] * 2  # twin pairs -> snapshots
        self.assertEqual(sum(totals.values()), 2000)
        self.assertEqual(totals[BUCKET_R12_17], 600)
        self.assertEqual(totals[BUCKET_R18_20], 700)
        self.assertEqual(totals[BUCKET_R21_24], 700)

    def test_player_metrics_mutually_exclusive_farm_tiers(self) -> None:
        p = _make_player(
            cash=4200.0,
            lives=120.0,
            towers=[
                _tower("BananaFarm", 1, 0, 1400.0),   # early
                _tower("BananaFarm", 2, 0, 2900.0),   # 2-0
                _tower("BananaFarm", 2, 2, 6650.0),   # 2-0 + 2-2
                _tower("BananaFarm", 3, 0, 6100.0),   # 3-0
                _tower("BananaFarm", 2, 3, 9450.0, 2200.0),  # Bank
                _tower("BananaFarm", 2, 4, 15150.0, 6500.0), # BIA
                _tower("BananaFarm", 4, 2, 22350.0),  # 4-0 BRF
                _tower("DartMonkey", 2, 3, 1800.0),
                _tower("DartMonkey", 2, 4, 9800.0),   # SMFC
                _tower("MonkeyAce", 0, 3, 5500.0),    # ODS
                _tower("MonkeyAce", 0, 4, 19500.0),   # GZ
            ],
        )
        m = inspect_bridge_player_metrics(p)
        self.assertEqual(m["non_dfa"], 0.0)
        self.assertEqual(m["farms_all"], 7.0)
        self.assertEqual(m["farms_early"], 1.0)
        self.assertEqual(m["farms_20"], 2.0)
        self.assertEqual(m["farms_22"], 1.0)
        self.assertEqual(m["farms_30"], 1.0)
        self.assertEqual(m["farms_bank"], 1.0)
        self.assertEqual(m["farms_bia"], 1.0)
        self.assertEqual(m["farms_40"], 1.0)
        self.assertEqual(
            m["farms_early"] + m["farms_20"] + m["farms_30"] + m["farms_bank"] + m["farms_bia"] + m["farms_40"],
            m["farms_all"],
        )
        self.assertEqual(m["darts_all"], 2.0)
        self.assertEqual(m["smfc"], 1.0)
        self.assertEqual(m["aces_all"], 2.0)
        self.assertEqual(m["ace_ods"], 1.0)
        self.assertEqual(m["gz"], 1.0)

    def test_classify_bridge_buckets_and_richness(self) -> None:
        # Reject out-of-range rounds
        st_r11 = {
            "round": 11,
            "winner": None,
            "players": [
                _make_player(towers=[_tower("BananaFarm", 2, 0), _tower("BananaFarm", 2, 0)]),
                _make_player(towers=[_tower("BananaFarm", 2, 0), _tower("BananaFarm", 2, 0)]),
            ],
        }
        self.assertIsNone(classify_bridge_state(st_r11)[0])
        st_r25 = dict(st_r11, round=25)
        self.assertIsNone(classify_bridge_state(st_r25)[0])

        # Bucket 1 (R12–R17): requires lives >= 80 and >= 2 farms
        st_b1_low_lives = {
            "round": 15,
            "winner": None,
            "players": [
                _make_player(lives=79, towers=[_tower("BananaFarm", 2, 0), _tower("BananaFarm", 2, 0)]),
                _make_player(lives=150, towers=[_tower("BananaFarm", 2, 0), _tower("BananaFarm", 2, 0)]),
            ],
        }
        self.assertIsNone(classify_bridge_state(st_b1_low_lives)[0])
        st_b1_ok = {
            "round": 15,
            "winner": None,
            "players": [
                _make_player(lives=120, towers=[_tower("BananaFarm", 2, 0), _tower("BananaFarm", 3, 0)]),
                _make_player(lives=110, towers=[_tower("BananaFarm", 2, 0)]),
            ],
        }
        b1, _ = classify_bridge_state(st_b1_ok)
        self.assertEqual(b1, BUCKET_R12_17)

        # Bucket 2 (R18–R20): rejects panic-liquidated 0-farm states, accepts >= 1 upgraded farm w/ lives >= 50
        st_b2_zero_farms = {
            "round": 18,
            "winner": None,
            "players": [
                _make_player(lives=100, towers=[_tower("DartMonkey", 2, 3), _tower("DartMonkey", 2, 4)]),
                _make_player(lives=100, towers=[_tower("DartMonkey", 2, 3), _tower("DartMonkey", 2, 4)]),
            ],
        }
        self.assertIsNone(classify_bridge_state(st_b2_zero_farms)[0])
        st_b2_ok = {
            "round": 18,
            "winner": None,
            "players": [
                _make_player(lives=65, towers=[_tower("BananaFarm", 3, 0), _tower("DartMonkey", 2, 4)]),
                _make_player(lives=70, towers=[_tower("DartMonkey", 2, 3), _tower("DartMonkey", 2, 4)]),
            ],
        }
        b2, _ = classify_bridge_state(st_b2_ok)
        self.assertEqual(b2, BUCKET_R18_20)

        # Bucket 3 (R21–R24): requires >= 2 farms + >= 1 upgraded, Bank/BIA scores higher than plain 2-0
        st_b3_plain = {
            "round": 23,
            "winner": None,
            "players": [
                _make_player(lives=90, towers=[_tower("BananaFarm", 2, 0), _tower("BananaFarm", 2, 0)]),
                _make_player(lives=90, towers=[_tower("BananaFarm", 2, 0), _tower("DartMonkey", 2, 4)]),
            ],
        }
        st_b3_bank = {
            "round": 23,
            "winner": None,
            "players": [
                _make_player(lives=90, towers=[_tower("BananaFarm", 2, 3), _tower("BananaFarm", 2, 2)]),
                _make_player(lives=90, towers=[_tower("BananaFarm", 2, 0), _tower("DartMonkey", 2, 4)]),
            ],
        }
        b3_p, info_p = classify_bridge_state(st_b3_plain)
        b3_b, info_b = classify_bridge_state(st_b3_bank)
        self.assertEqual(b3_p, BUCKET_R21_24)
        self.assertEqual(b3_b, BUCKET_R21_24)
        self.assertGreater(info_b["richness"], info_p["richness"])


class TestLong4BridgeArchiveValidation(unittest.TestCase):
    """End-to-end CPU validation of `data/fork_archives/multimap_long4_r12_24_bridge_train.btdbarch`."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.archive_path = REPO_ROOT / OUT_ARCHIVE_DEFAULT
        if not cls.archive_path.is_file():
            raise AssertionError(
                f"Expected harvested archive not found at {cls.archive_path}. "
                "Run scripts/harvest_long4_r12_24_bridge_forks.py first."
            )
        cls.audit = audit_bridge_archive(
            cls.archive_path,
            expected_sim_hash=EXPECTED_OFFSIDE_SIM_HASH,
            expected_slugs=LONG4_MAPS,
            frame_skip=FRAME_SKIP_DEFAULT,
            min_cooldown_steps=MIN_CAPTURE_COOLDOWN_STEPS,
        )

    def test_exact_counts_maps_buckets_and_zero_leakage(self) -> None:
        a = self.audit
        self.assertEqual(a["num_records"], 2000)
        self.assertEqual(a["base_pairs"], 1000)
        self.assertTrue(a["consecutive_base_twin_pairs_verified"])
        self.assertEqual(a["unique_inner_states"], 2000)
        self.assertTrue(a["zero_leakage_audit"]["ok"])
        self.assertEqual(a["zero_leakage_audit"]["offending_slugs"], [])
        self.assertEqual(set(a["zero_leakage_audit"]["unique_slugs"]), set(LONG4_MAPS))

        # Exact 500 snapshots per map
        for slug in LONG4_MAPS:
            ms = a["per_map"][slug]
            self.assertEqual(ms["num_snapshots"], 500)
            self.assertEqual(ms["num_twin_pairs"], 250)
            self.assertLess(ms["max_abs_seat_skew"], 1e-9)

        # Exact 30% / 35% / 35% round bucket distribution (600 / 700 / 700)
        self.assertEqual(a["bucket_counts"][BUCKET_R12_17], 600)
        self.assertEqual(a["bucket_counts"][BUCKET_R18_20], 700)
        self.assertEqual(a["bucket_counts"][BUCKET_R21_24], 700)

        # Exact 0.0 seat skew globally
        self.assertLess(a["max_abs_seat_skew"], 1e-9)

        # Cooldown >= 12 macro steps * frame_skip 6 = 72 ticks
        if a["min_observed_ep_tick_gap"] is not None:
            self.assertGreaterEqual(
                a["min_observed_ep_tick_gap"],
                MIN_CAPTURE_COOLDOWN_STEPS * FRAME_SKIP_DEFAULT,
            )

        # Non-trivial cash, farms, and darts present
        self.assertGreater(a["cash_quantiles"]["mean"], 0.0)
        self.assertGreater(a["cash_quantiles"]["p90"], a["cash_quantiles"]["p50"])
        self.assertGreater(a["mean_per_player"]["farms_all"], 1.0)
        self.assertGreater(a["mean_per_player"]["darts_all"], 1.0)

    def test_live_vec_offside_env_set_fork_archive_match_map_cpu(self) -> None:
        expected_per_map = {slug: 500 for slug in LONG4_MAPS}
        verif = verify_live_bridge_match_map(
            str(REPO_ROOT / "data"),
            self.audit["_snaps"],
            expected_per_map,
        )
        self.assertTrue(verif["pass"])
        self.assertEqual(verif["long4_map_counts"], expected_per_map)
        self.assertEqual(verif["dropped_unmatched_snapshots"], 0)
        self.assertEqual(verif["ood25_leakage_count"], 0)
        for slug in LONG4_MAPS:
            self.assertTrue(verif["live_restore_twin_check"][slug]["pass"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
