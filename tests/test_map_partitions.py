"""Comprehensive CPU-only test suite for rl/map_partitions.py.

Compatible with `pytest`, `python -m unittest`, and direct script execution:
    .venv/Scripts/python.exe -m unittest tests/test_map_partitions.py -v
    .venv/Scripts/python.exe tests/test_map_partitions.py
"""

from __future__ import annotations

import os
import re
import sys
import unittest
from pathlib import Path

# Keep test execution strictly CPU-only (never touch active GPU processes).
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl import map_partitions as mp
from rl.map_partitions import (
    ALL_ACTIVE_MAPS,
    HELD_OUT_ALL,
    HELD_OUT_BP,
    HELD_OUT_EXTENDED,
    HELD_OUT_OOD7,
    HELD_OUT_OOD8,
    HELD_OUT_OOD9,
    HOME_MAP,
    OOD25,
    POOL_RESERVE,
    TRAIN_PRIOR,
    TRAIN_R12,
    TRAIN_R13,
    TRAIN_R14,
    assert_zero_leakage,
    build_weighted_train_pool,
    classify_map_slug,
    get_partition_summary,
    resolve_map_paths,
    slug_from_map_path,
)

MAPS_DIR = REPO_ROOT / "data" / "maps"
ORACLE_CACHE_DIR = REPO_ROOT / "data" / "oracle_cache"
ORACLE_V2_RE = re.compile(r"^(?P<slug>.+)_(?P<hash12>[0-9a-f]{12})_k128_f17_v2\.json$")


class TestMapPartitions(unittest.TestCase):
    # =========================================================================
    # 1. Cardinality, Immutability & Hierarchy Invariants
    # =========================================================================

    def test_canonical_cardinalities_and_immutability(self) -> None:
        tuples_expected = [
            (HELD_OUT_OOD9, 9),
            (HELD_OUT_OOD8, 8),
            (HELD_OUT_OOD7, 7),
            (HELD_OUT_BP, 1),
            (HELD_OUT_EXTENDED, 15),
            (HELD_OUT_ALL, 25),
            (OOD25, 25),
            (TRAIN_R12, 11),
            (TRAIN_R13, 15),
            (TRAIN_R14, 16),
            (TRAIN_PRIOR, 3),
            (POOL_RESERVE, 25),
            (ALL_ACTIVE_MAPS, 66),
        ]
        for tup, expected_len in tuples_expected:
            self.assertIsInstance(tup, tuple)
            self.assertEqual(len(tup), expected_len)
            self.assertEqual(len(set(tup)), expected_len)
            for slug in tup:
                self.assertIsInstance(slug, str)
                self.assertEqual(slug, slug.lower().strip())

    def test_split_hierarchy_and_exact_membership(self) -> None:
        self.assertEqual(HOME_MAP, "offside")
        self.assertEqual(HELD_OUT_BP, ("battle_park",))
        self.assertEqual(
            HELD_OUT_OOD9,
            (
                "indoor_pools",
                "off_piste",
                "zen_garden",
                "mountain_pass",
                "hydro_dam",
                "shipwreck",
                "yin_yang",
                "battle_river",
                "bloon_circles",
            ),
        )
        self.assertEqual(
            HELD_OUT_OOD8,
            tuple(s for s in HELD_OUT_OOD9 if s != "bloon_circles"),
        )
        self.assertEqual(
            HELD_OUT_OOD7,
            tuple(s for s in HELD_OUT_OOD8 if s != "battle_river"),
        )
        self.assertEqual(HELD_OUT_ALL, HELD_OUT_OOD9 + HELD_OUT_BP + HELD_OUT_EXTENDED)
        self.assertEqual(OOD25, HELD_OUT_ALL)

        self.assertEqual(TRAIN_R12[0], "offside")
        self.assertEqual(TRAIN_R13, TRAIN_R12 + ("marsh", "inlets", "in_ruins", "area_52"))
        self.assertEqual(TRAIN_R14, TRAIN_R13 + ("a_game",))
        self.assertEqual(set(TRAIN_PRIOR), {"interchange", "swamp", "swan_lake"})
        self.assertTrue(set(TRAIN_PRIOR).issubset(set(POOL_RESERVE)))
        self.assertTrue(set(TRAIN_PRIOR).isdisjoint(set(HELD_OUT_ALL)))

    # =========================================================================
    # 2. Pairwise Disjointness & Full 66-Map Coverage
    # =========================================================================

    def test_100_percent_pairwise_disjointness_and_complete_union(self) -> None:
        blocks = {
            "TRAIN_R14": set(TRAIN_R14),
            "POOL_RESERVE": set(POOL_RESERVE),
            "HELD_OUT_OOD9": set(HELD_OUT_OOD9),
            "HELD_OUT_BP": set(HELD_OUT_BP),
            "HELD_OUT_EXTENDED": set(HELD_OUT_EXTENDED),
        }
        names = list(blocks.keys())
        for i, na in enumerate(names):
            for nb in names[i + 1 :]:
                overlap = blocks[na].intersection(blocks[nb])
                self.assertEqual(
                    overlap,
                    set(),
                    f"Overlap between {na} and {nb}: {sorted(overlap)}",
                )

        union = set().union(*blocks.values())
        self.assertEqual(union, set(ALL_ACTIVE_MAPS))
        self.assertEqual(sum(len(b) for b in blocks.values()), 66)

        for name, slugs in blocks.items():
            for slug in slugs:
                self.assertEqual(classify_map_slug(slug), name)
        self.assertEqual(classify_map_slug("nonexistent_map_xyz"), "UNKNOWN")

    # =========================================================================
    # 3. Disk TOML & Oracle Cache Coverage Verification
    # =========================================================================

    def test_every_active_map_has_toml_and_v2_oracle_cache_on_disk(self) -> None:
        disk_tomls = sorted(p.stem for p in MAPS_DIR.glob("*.toml") if p.is_file())
        self.assertEqual(len(disk_tomls), 66)
        self.assertEqual(set(disk_tomls), set(ALL_ACTIVE_MAPS))

        for slug in ALL_ACTIVE_MAPS:
            toml_path = MAPS_DIR / f"{slug}.toml"
            self.assertTrue(toml_path.is_file(), f"Missing TOML on disk: {toml_path}")

        oracle_slugs_found: dict[str, list[str]] = {}
        for fp in sorted(ORACLE_CACHE_DIR.glob("*_k128_f17_v2.json")):
            m = ORACLE_V2_RE.match(fp.name)
            self.assertIsNotNone(m, f"Unexpected oracle filename format: {fp.name}")
            assert m is not None
            oracle_slugs_found.setdefault(m.group("slug"), []).append(fp.name)

        missing_oracles = sorted(set(ALL_ACTIVE_MAPS) - set(oracle_slugs_found.keys()))
        self.assertEqual(
            missing_oracles,
            [],
            f"Active maps missing *_k128_f17_v2.json cache: {missing_oracles}",
        )
        for slug in ALL_ACTIVE_MAPS:
            self.assertGreaterEqual(len(oracle_slugs_found[slug]), 1)

    def test_get_partition_summary_consistency(self) -> None:
        summary = get_partition_summary()
        counts = summary["counts"]
        self.assertEqual(counts["HELD_OUT_OOD9"], 9)
        self.assertEqual(counts["HELD_OUT_OOD8"], 8)
        self.assertEqual(counts["HELD_OUT_OOD7"], 7)
        self.assertEqual(counts["HELD_OUT_BP"], 1)
        self.assertEqual(counts["HELD_OUT_EXTENDED"], 15)
        self.assertEqual(counts["HELD_OUT_ALL"], 25)
        self.assertEqual(counts["TRAIN_R12"], 11)
        self.assertEqual(counts["TRAIN_R13"], 15)
        self.assertEqual(counts["TRAIN_R14"], 16)
        self.assertEqual(counts["POOL_RESERVE"], 25)
        self.assertEqual(counts["ALL_ACTIVE_MAPS"], 66)

        proof = summary["disjointness_proof"]
        self.assertTrue(proof["all_pairwise_disjoint"])
        self.assertTrue(proof["union_matches_all_active"])
        self.assertEqual(proof["sum_of_block_sizes"], 66)
        self.assertEqual(proof["train_r14_vs_held_out_all_overlap"], [])
        self.assertEqual(proof["pool_reserve_vs_held_out_all_overlap"], [])

        self.assertEqual(summary["maps_coverage"]["toml_count"], 66)
        self.assertTrue(summary["maps_coverage"]["all_tomls_present"])
        self.assertEqual(summary["maps_coverage"]["missing_tomls"], [])
        self.assertEqual(summary["maps_coverage"]["extra_tomls"], [])

        self.assertEqual(summary["oracle_coverage"]["oracle_covered_maps"], 66)
        self.assertTrue(summary["oracle_coverage"]["all_oracles_present"])
        self.assertEqual(summary["oracle_coverage"]["missing_oracles"], [])

    # =========================================================================
    # 4. Exact Parity with scripts/eval_r14_multimap_suite.py & Atlas Doc
    # =========================================================================

    def test_exact_parity_with_eval_r14_multimap_suite(self) -> None:
        import scripts.eval_r14_multimap_suite as eval_suite

        # 1. Exact OOD9 slug sequence and path parity
        suite_ood9_slugs = tuple(entry["slug"] for entry in eval_suite.OOD9_MAPS)
        self.assertEqual(suite_ood9_slugs, HELD_OUT_OOD9)
        suite_ood9_paths = [entry["path"] for entry in eval_suite.OOD9_MAPS]
        self.assertEqual(suite_ood9_paths, resolve_map_paths(HELD_OUT_OOD9))

        # 2. OFFSIDE_MAP matches HOME_MAP
        self.assertEqual(slug_from_map_path(eval_suite.OFFSIDE_MAP), HOME_MAP)

        # 3. DFA_REF_MAPS in-pool vs held-out parity
        dfa_in_pool = tuple(e["slug"] for e in eval_suite.DFA_REF_MAPS if e["in_pool"])
        dfa_held_out = tuple(e["slug"] for e in eval_suite.DFA_REF_MAPS if not e["in_pool"])
        self.assertEqual(dfa_held_out, HELD_OUT_BP)
        self.assertTrue(set(dfa_in_pool).issubset(set(TRAIN_R12)))
        self.assertTrue(set(dfa_in_pool).isdisjoint(set(HELD_OUT_ALL)))
        for entry in eval_suite.DFA_REF_MAPS:
            self.assertEqual(slug_from_map_path(entry["path"]), entry["slug"])
            self.assertIn(entry["slug"], mp.ALL_ACTIVE_MAPS_SET)

        # 4. Every map in legacy OOD_EXT_MAPS is a valid active map on disk
        for entry in eval_suite.OOD_EXT_MAPS:
            slug = entry["slug"]
            self.assertEqual(slug_from_map_path(entry["path"]), slug)
            self.assertIn(slug, mp.ALL_ACTIVE_MAPS_SET)

    def test_exact_parity_with_map_geometry_atlas_66_doc(self) -> None:
        atlas_text = (REPO_ROOT / "docs" / "map_geometry_atlas_66.md").read_text(encoding="utf-8")
        row_re = re.compile(
            r"^\|\s*\d+\s*\|\s*`([a-z0-9_]+)`\s*\|.*\|\s*`(HOME|HELD_OUT_OOD9|HELD_OUT_BP|HELD_OUT_EXTENDED|TRAIN_R13|TRAIN_PRIOR|POOL_RESERVE)`\s*\|$"
        )
        by_tag: dict[str, set[str]] = {}
        for line in atlas_text.splitlines():
            m = row_re.match(line.strip())
            if m:
                slug, tag = m.group(1), m.group(2)
                by_tag.setdefault(tag, set()).add(slug)

        self.assertEqual(by_tag["HOME"], {HOME_MAP})
        self.assertEqual(by_tag["HELD_OUT_OOD9"], set(HELD_OUT_OOD9))
        self.assertEqual(by_tag["HELD_OUT_BP"], set(HELD_OUT_BP))
        self.assertEqual(by_tag["HELD_OUT_EXTENDED"], set(HELD_OUT_EXTENDED))
        self.assertEqual(by_tag["HOME"] | by_tag["TRAIN_R13"], set(TRAIN_R13))
        self.assertEqual(by_tag["TRAIN_PRIOR"], set(TRAIN_PRIOR))
        self.assertEqual(
            (by_tag["POOL_RESERVE"] - {"a_game"}) | by_tag["TRAIN_PRIOR"],
            set(POOL_RESERVE),
        )
        self.assertIn("a_game", by_tag["POOL_RESERVE"])

    # =========================================================================
    # 5. Utility Functions & Zero-Leakage Enforcement Tests
    # =========================================================================

    def test_slug_from_map_path_variants(self) -> None:
        cases = [
            ("offside", "offside"),
            ("data/maps/offside.toml", "offside"),
            (r"data\maps\battle_park.toml", "battle_park"),
            (r"C:\Users\Chris\proj\data\maps\BLOON_CIRCLES.TOML", "bloon_circles"),
            ("  DATA//MAPS\\\\Indoor_Pools.ToMl  ", "indoor_pools"),
            ("data/maps/wizard_s_keep.toml.toml", "wizard_s_keep"),
            (Path("data/maps/a_game.toml"), "a_game"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(slug_from_map_path(raw), expected)

        for bad in ("", "   ", "/", "\\\\", ".toml", "data/maps/.toml"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    slug_from_map_path(bad)

    def test_resolve_map_paths_and_missing_error(self) -> None:
        paths = resolve_map_paths(["offside", "data/maps/a_game.toml", "OFFSIDE"])
        self.assertEqual(
            paths,
            [
                "data/maps/offside.toml",
                "data/maps/a_game.toml",
                "data/maps/offside.toml",
            ],
        )
        with self.assertRaisesRegex(FileNotFoundError, "definitely_not_a_real_map"):
            resolve_map_paths(["offside", "definitely_not_a_real_map"])

    def test_assert_zero_leakage_passes_for_all_valid_training_splits(self) -> None:
        for split_name, split_slugs in [
            ("TRAIN_R12", TRAIN_R12),
            ("TRAIN_R13", TRAIN_R13),
            ("TRAIN_R14", TRAIN_R14),
            ("POOL_RESERVE", POOL_RESERVE),
        ]:
            with self.subTest(split=split_name):
                posix_paths = resolve_map_paths(split_slugs)
                win_paths = [p.replace("/", "\\").upper() for p in posix_paths]
                res_posix = assert_zero_leakage(posix_paths)
                res_win = assert_zero_leakage(win_paths)
                self.assertTrue(res_posix["ok"])
                self.assertEqual(res_posix["offending_slugs"], [])
                self.assertEqual(res_posix["unique_maps"], len(split_slugs))
                self.assertEqual(res_posix["unknown_slugs"], [])
                self.assertTrue(res_win["ok"])
                self.assertEqual(res_win["unique_slugs"], sorted(split_slugs))

    def test_assert_zero_leakage_rejects_every_held_out_map_all_path_forms(self) -> None:
        base_train = list(resolve_map_paths(TRAIN_R14))
        for held_out_slug in HELD_OUT_ALL:
            mixed_case = "".join(
                ch.upper() if i % 2 == 0 else ch.lower()
                for i, ch in enumerate(held_out_slug)
            )
            variants = [
                f"data/maps/{held_out_slug}.toml",
                f"data\\maps\\{held_out_slug}.toml",
                f"DATA/MAPS/{held_out_slug.upper()}.TOML",
                f"C:\\repo\\data\\maps\\{mixed_case}.ToMl",
                mixed_case,
            ]
            for bad_path in variants:
                with self.subTest(held_out_slug=held_out_slug, bad_path=bad_path):
                    with self.assertRaisesRegex(ValueError, re.escape(held_out_slug)):
                        assert_zero_leakage(base_train + [bad_path])

            # Explicit override allowed only when allow_held_out=True
            audit = assert_zero_leakage(
                base_train + [f"data\\maps\\{held_out_slug.upper()}.TOML"],
                allow_held_out=True,
            )
            self.assertFalse(audit["ok"])
            self.assertTrue(audit["allow_held_out"])
            self.assertEqual(audit["offending_slugs"], [held_out_slug])

    def test_build_weighted_train_pool_r13_and_r14_and_leakage_guard(self) -> None:
        # R13 M=30 (14x offside + 16 peer slots = 30)
        r13_peers = [s for s in TRAIN_R13 if s != HOME_MAP] + ["vortex", "marsh"]
        pool_r13 = build_weighted_train_pool(offside_copies=14, peer_slugs=r13_peers)
        self.assertEqual(len(pool_r13), 30)
        self.assertEqual(pool_r13.count("data/maps/offside.toml"), 14)
        audit_r13 = assert_zero_leakage(pool_r13)
        self.assertTrue(audit_r13["ok"])
        self.assertEqual(audit_r13["total_slots"], 30)
        self.assertEqual(audit_r13["unique_maps"], 15)

        # R14 M=32 (~50% offside: 17x offside + 15 unique peers including a_game)
        r14_peers = [s for s in TRAIN_R14 if s != HOME_MAP]
        pool_r14 = build_weighted_train_pool(offside_copies=17, peer_slugs=r14_peers)
        self.assertEqual(len(pool_r14), 32)
        self.assertEqual(pool_r14.count("data/maps/offside.toml"), 17)
        self.assertIn("data/maps/a_game.toml", pool_r14)
        audit_r14 = assert_zero_leakage(pool_r14)
        self.assertTrue(audit_r14["ok"])
        self.assertEqual(audit_r14["unique_maps"], 16)
        self.assertAlmostEqual(audit_r14["offside_frac"], 17 / 32, places=9)

        # Rejects held-out leakage immediately across OOD9, BP, and EXTENDED
        with self.assertRaisesRegex(ValueError, "bloon_circles"):
            build_weighted_train_pool(offside_copies=16, peer_slugs=r14_peers + ["bloon_circles"])
        with self.assertRaisesRegex(ValueError, "battle_park"):
            build_weighted_train_pool(
                offside_copies=16,
                peer_slugs=r14_peers + [r"DATA\MAPS\BATTLE_PARK.TOML"],
            )
        with self.assertRaisesRegex(ValueError, "mine"):
            build_weighted_train_pool(offside_copies=16, peer_slugs=r14_peers + ["mine"])

        # Rejects invalid offside_copies or empty pool
        with self.assertRaises(ValueError):
            build_weighted_train_pool(offside_copies=-1, peer_slugs=r14_peers)
        with self.assertRaises(ValueError):
            build_weighted_train_pool(offside_copies=0, peer_slugs=[])
        with self.assertRaises(TypeError):
            build_weighted_train_pool(offside_copies=True, peer_slugs=r14_peers)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main(verbosity=2)
