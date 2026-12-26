"""Canonical 66-map zero-leakage partition registry for BTDB1 training, PSRO, and eval.

Single source of truth for map splits verified against ``data/maps/*.toml``,
``data/oracle_cache/*_k128_f17_v2.json``, ``docs/map_geometry_atlas_66.md``, and
``scripts/eval_r14_multimap_suite.py``.

Atomic 66-map partition (100% pairwise disjoint, union == ``ALL_ACTIVE_MAPS``):
  - ``TRAIN_R14`` (16): ``offside`` + 10 R12-retained peers + 4 R13 peers + ``a_game``
  - ``POOL_RESERVE`` (25): remaining non-held-out active maps (22 unseen reserve + 3 ``TRAIN_PRIOR``)
  - ``HELD_OUT_OOD9`` (9): Part A4 strictly held-out 9-map suite
  - ``HELD_OUT_BP`` (1): strictly held-out ``battle_park``
  - ``HELD_OUT_EXTENDED`` (15): 15 strictly unseen extended benchmark maps from the 66-map atlas

``HELD_OUT_ALL`` (``OOD25`` = ``HELD_OUT_OOD9 + HELD_OUT_BP + HELD_OUT_EXTENDED``, 25 maps)
MUST NEVER appear in any training map pool.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Sequence, Tuple, Union

REPO_ROOT = Path(__file__).resolve().parent.parent

PathLikeStr = Union[str, os.PathLike]

_ORACLE_V2_RE = re.compile(r"^(?P<slug>.+)_(?P<hash12>[0-9a-f]{12})_k128_f17_v2\.json$")

# =============================================================================
# Canonical Immutable Map Partition Tuples (66 Active Maps)
# =============================================================================

HOME_MAP: str = "offside"

# Strictly held-out Part A4 OOD9 (exact order matches scripts/eval_r14_multimap_suite.py)
HELD_OUT_OOD9: Tuple[str, ...] = (
    "indoor_pools",
    "off_piste",
    "zen_garden",
    "mountain_pass",
    "hydro_dam",
    "shipwreck",
    "yin_yang",
    "battle_river",
    "bloon_circles",
)

# OOD9 minus bloon_circles (8 maps)
HELD_OUT_OOD8: Tuple[str, ...] = tuple(
    slug for slug in HELD_OUT_OOD9 if slug != "bloon_circles"
)

# OOD8 minus battle_river (7 maps)
HELD_OUT_OOD7: Tuple[str, ...] = tuple(
    slug for slug in HELD_OUT_OOD8 if slug != "battle_river"
)

# Strictly held-out Battle Park (1 map)
HELD_OUT_BP: Tuple[str, ...] = ("battle_park",)

# 15 strictly unseen extended held-out maps from docs/map_geometry_atlas_66.md
HELD_OUT_EXTENDED: Tuple[str, ...] = (
    "ink_blot",
    "mine",
    "leaky_pipes",
    "temple",
    "space_station",
    "the_rift",
    "ice_flow",
    "wizard_s_keep",
    "celtic_knot",
    "snowy_castle",
    "wattle_resorts",
    "bottomless_pit",
    "dungeon",
    "treasure_hunt",
    "mayan_temple",
)

# Full 25-map strictly held-out benchmark (OOD25) — NEVER train on any of these!
HELD_OUT_ALL: Tuple[str, ...] = HELD_OUT_OOD9 + HELD_OUT_BP + HELD_OUT_EXTENDED
OOD25: Tuple[str, ...] = HELD_OUT_ALL

# Core R12 training maps retained into R13+ (11 maps: offside + 10 non-heldout peers)
TRAIN_R12: Tuple[str, ...] = (
    "offside",
    "battle_sands",
    "water_hazard",
    "roadblock",
    "concrete_alley",
    "lily_pads",
    "dreadbloon",
    "vortex",
    "mondrian",
    "race_track",
    "circuit_board",
)

# R13 training maps (15 maps: TRAIN_R12 + marsh, inlets, in_ruins, area_52)
TRAIN_R13: Tuple[str, ...] = TRAIN_R12 + (
    "marsh",
    "inlets",
    "in_ruins",
    "area_52",
)

# R14 training maps (16 maps: TRAIN_R13 + a_game, the sole zero-leakage multi-lane reserve map)
TRAIN_R14: Tuple[str, ...] = TRAIN_R13 + ("a_game",)

# Prior R11/R12 training maps excluded from HELD_OUT_ALL (subset of POOL_RESERVE)
TRAIN_PRIOR: Tuple[str, ...] = (
    "interchange",
    "swamp",
    "swan_lake",
)

# Remaining 25 active non-held-out maps outside TRAIN_R14 (22 unseen reserve + 3 TRAIN_PRIOR)
POOL_RESERVE: Tuple[str, ...] = (
    "baggage_claim",
    "blastapopoulos",
    "bloonarius",
    "cards",
    "farmyard",
    "frozen_river",
    "ghostly_coast",
    "glacier_melt",
    "hot_tub",
    "industrial_zone",
    "interchange",
    "moon_landing",
    "park",
    "patch",
    "pinball_wizard",
    "riverside",
    "shallow_river",
    "shapes",
    "shipyard",
    "snowfall",
    "sprinkler",
    "super_monkey_lane",
    "swamp",
    "swan_lake",
    "yellow_brick_road",
)

# All 66 active maps on disk (canonical sorted tuple)
ALL_ACTIVE_MAPS: Tuple[str, ...] = tuple(
    sorted(TRAIN_R14 + POOL_RESERVE + HELD_OUT_ALL)
)

# Fast-lookup frozen sets
HELD_OUT_OOD9_SET: FrozenSet[str] = frozenset(HELD_OUT_OOD9)
HELD_OUT_OOD8_SET: FrozenSet[str] = frozenset(HELD_OUT_OOD8)
HELD_OUT_OOD7_SET: FrozenSet[str] = frozenset(HELD_OUT_OOD7)
HELD_OUT_BP_SET: FrozenSet[str] = frozenset(HELD_OUT_BP)
HELD_OUT_EXTENDED_SET: FrozenSet[str] = frozenset(HELD_OUT_EXTENDED)
HELD_OUT_ALL_SET: FrozenSet[str] = frozenset(HELD_OUT_ALL)
TRAIN_R12_SET: FrozenSet[str] = frozenset(TRAIN_R12)
TRAIN_R13_SET: FrozenSet[str] = frozenset(TRAIN_R13)
TRAIN_R14_SET: FrozenSet[str] = frozenset(TRAIN_R14)
TRAIN_PRIOR_SET: FrozenSet[str] = frozenset(TRAIN_PRIOR)
POOL_RESERVE_SET: FrozenSet[str] = frozenset(POOL_RESERVE)
ALL_ACTIVE_MAPS_SET: FrozenSet[str] = frozenset(ALL_ACTIVE_MAPS)

_ATOMIC_PARTITION_BLOCKS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("TRAIN_R14", TRAIN_R14),
    ("POOL_RESERVE", POOL_RESERVE),
    ("HELD_OUT_OOD9", HELD_OUT_OOD9),
    ("HELD_OUT_BP", HELD_OUT_BP),
    ("HELD_OUT_EXTENDED", HELD_OUT_EXTENDED),
)


def _verify_static_invariants() -> None:
    """Fail fast on import if any static partition definition has duplicates or overlaps."""
    seen_union: set[str] = set()
    for name, block in _ATOMIC_PARTITION_BLOCKS:
        if len(block) != len(set(block)):
            raise RuntimeError(f"Duplicate map slug inside partition block {name}.")
        overlap = seen_union.intersection(block)
        if overlap:
            raise RuntimeError(
                f"Partition overlap detected in {name}: {sorted(overlap)}"
            )
        seen_union.update(block)
    if len(seen_union) != 66 or len(ALL_ACTIVE_MAPS) != 66:
        raise RuntimeError(
            f"Expected 66 active maps across atomic partitions, got {len(seen_union)}."
        )
    if not TRAIN_PRIOR_SET.issubset(POOL_RESERVE_SET):
        raise RuntimeError("TRAIN_PRIOR must be a subset of POOL_RESERVE.")


_verify_static_invariants()


# =============================================================================
# Path Resolution & Zero-Leakage Utilities
# =============================================================================

def _resolve_dir(raw_dir: PathLikeStr) -> Path:
    """Resolve ``raw_dir`` relative to CWD first, falling back to ``REPO_ROOT``."""
    p = Path(raw_dir)
    if p.is_absolute():
        return p
    if p.exists():
        return p
    repo_cand = REPO_ROOT / p
    if repo_cand.exists():
        return repo_cand
    return p


def slug_from_map_path(path: PathLikeStr) -> str:
    """Extract a canonical lowercase map slug from a POSIX/Windows path or bare slug.

    Handles:
      - Windows (``\\``) and POSIX (``/``) separators, including mixed/duplicate slashes
      - Optional ``.toml`` extension (any casing, including repeated ``.toml`` suffixes)
      - Leading/trailing whitespace and mixed/upper case normalization
    """
    raw = os.fspath(path)
    if not isinstance(raw, str):
        raise TypeError(f"Expected str or PathLike for map path, got {type(path).__name__}")
    cleaned = raw.strip().replace("\\", "/")
    cleaned = re.sub(r"/+", "/", cleaned).rstrip("/")
    if not cleaned:
        raise ValueError("Empty map path cannot be converted to a map slug.")
    leaf = cleaned.rsplit("/", 1)[-1].strip()
    if not leaf:
        raise ValueError(f"Invalid map path with empty filename: {raw!r}")
    slug = leaf.lower()
    while slug.endswith(".toml"):
        slug = slug[:-5]
    slug = slug.strip()
    if not slug:
        raise ValueError(f"Map path resolved to an empty slug: {raw!r}")
    return slug


def classify_map_slug(path_or_slug: PathLikeStr) -> str:
    """Return the atomic partition name for a map path or slug."""
    slug = slug_from_map_path(path_or_slug)
    if slug in TRAIN_R14_SET:
        return "TRAIN_R14"
    if slug in POOL_RESERVE_SET:
        return "POOL_RESERVE"
    if slug in HELD_OUT_OOD9_SET:
        return "HELD_OUT_OOD9"
    if slug in HELD_OUT_BP_SET:
        return "HELD_OUT_BP"
    if slug in HELD_OUT_EXTENDED_SET:
        return "HELD_OUT_EXTENDED"
    return "UNKNOWN"


def resolve_map_paths(
    slugs: Sequence[PathLikeStr],
    maps_dir: PathLikeStr = "data/maps",
) -> List[str]:
    """Resolve map slugs (or map paths) to verified ``<maps_dir>/<slug>.toml`` paths.

    Preserves input order and multiplicity (for weighted pools). Raises
    ``FileNotFoundError`` if any referenced ``.toml`` file does not exist on disk.
    """
    base_raw = os.fspath(maps_dir)
    base_disk = _resolve_dir(maps_dir)
    base_prefix = str(base_raw).replace("\\", "/").rstrip("/")

    resolved: List[str] = []
    missing: List[Tuple[str, str]] = []
    for entry in slugs:
        slug = slug_from_map_path(entry)
        disk_path = base_disk / f"{slug}.toml"
        out_path = f"{base_prefix}/{slug}.toml" if base_prefix else f"{slug}.toml"
        if not disk_path.is_file():
            missing.append((slug, str(disk_path)))
        resolved.append(out_path)

    if missing:
        detail = ", ".join(f"{slug} ({path})" for slug, path in missing)
        raise FileNotFoundError(
            f"Missing map TOML file(s) under {str(base_disk)!r}: {detail}"
        )
    return resolved


def assert_zero_leakage(
    train_map_paths: Sequence[PathLikeStr],
    allow_held_out: bool = False,
) -> Dict[str, Any]:
    """Verify that ``train_map_paths`` contains ZERO overlap with ``HELD_OUT_ALL`` (OOD25).

    Raises ``ValueError`` naming every offending map slug (and its held-out split)
    unless ``allow_held_out=True``. Returns a structured audit dict on success.
    """
    slugs = [slug_from_map_path(p) for p in train_map_paths]
    counts = Counter(slugs)
    unique_slugs = sorted(counts.keys())

    offending_ood9 = sorted(s for s in unique_slugs if s in HELD_OUT_OOD9_SET)
    offending_bp = sorted(s for s in unique_slugs if s in HELD_OUT_BP_SET)
    offending_extended = sorted(s for s in unique_slugs if s in HELD_OUT_EXTENDED_SET)
    offending_all = sorted(s for s in unique_slugs if s in HELD_OUT_ALL_SET)
    unknown_slugs = sorted(s for s in unique_slugs if s not in ALL_ACTIVE_MAPS_SET)

    if offending_all and not allow_held_out:
        parts: List[str] = []
        if offending_ood9:
            parts.append(f"HELD_OUT_OOD9={offending_ood9}")
        if offending_bp:
            parts.append(f"HELD_OUT_BP={offending_bp}")
        if offending_extended:
            parts.append(f"HELD_OUT_EXTENDED={offending_extended}")
        raise ValueError(
            "Zero-leakage violation: training map pool contains strictly held-out "
            f"OOD25 map(s) {offending_all} ({'; '.join(parts)}). "
            "Pass allow_held_out=True only for explicit diagnostic overrides."
        )

    total_slots = len(slugs)
    offside_slots = int(counts.get(HOME_MAP, 0))
    return {
        "ok": len(offending_all) == 0,
        "allow_held_out": bool(allow_held_out),
        "total_slots": total_slots,
        "unique_maps": len(unique_slugs),
        "offside_slots": offside_slots,
        "offside_frac": (offside_slots / total_slots) if total_slots > 0 else 0.0,
        "unique_slugs": unique_slugs,
        "slug_counts": dict(sorted(counts.items())),
        "offending_slugs": offending_all,
        "offending_by_split": {
            "HELD_OUT_OOD9": offending_ood9,
            "HELD_OUT_BP": offending_bp,
            "HELD_OUT_EXTENDED": offending_extended,
        },
        "unknown_slugs": unknown_slugs,
    }


def build_weighted_train_pool(
    offside_copies: int,
    peer_slugs: Sequence[PathLikeStr],
    maps_dir: PathLikeStr = "data/maps",
    *,
    allow_held_out: bool = False,
) -> List[str]:
    """Build a weighted multi-map training pool (e.g. M=30/M=32 with ~50% Offside).

    Validates every ``.toml`` exists on disk and enforces ``assert_zero_leakage``
    against all 25 ``HELD_OUT_ALL`` maps before returning.
    """
    if isinstance(offside_copies, bool) or not isinstance(offside_copies, int):
        raise TypeError(f"offside_copies must be an int, got {type(offside_copies).__name__}")
    if offside_copies < 0:
        raise ValueError(f"offside_copies must be >= 0, got {offside_copies}")

    normalized_peers = [slug_from_map_path(s) for s in peer_slugs]
    combined_slugs: List[str] = [HOME_MAP] * offside_copies + normalized_peers
    if not combined_slugs:
        raise ValueError("Weighted training pool cannot be empty.")

    assert_zero_leakage(combined_slugs, allow_held_out=allow_held_out)
    return resolve_map_paths(combined_slugs, maps_dir=maps_dir)


def get_partition_summary(
    maps_dir: PathLikeStr = "data/maps",
    oracle_cache_dir: PathLikeStr = "data/oracle_cache",
) -> Dict[str, Any]:
    """Return canonical split counts, pairwise disjointness proof, and disk/oracle coverage."""
    pairwise_overlaps: Dict[str, List[str]] = {}
    for i, (name_a, block_a) in enumerate(_ATOMIC_PARTITION_BLOCKS):
        set_a = set(block_a)
        for name_b, block_b in _ATOMIC_PARTITION_BLOCKS[i + 1 :]:
            overlap = sorted(set_a.intersection(block_b))
            pairwise_overlaps[f"{name_a}&{name_b}"] = overlap

    all_pairwise_disjoint = all(len(v) == 0 for v in pairwise_overlaps.values())
    block_union = set().union(*(set(b) for _, b in _ATOMIC_PARTITION_BLOCKS))
    sum_of_block_sizes = sum(len(b) for _, b in _ATOMIC_PARTITION_BLOCKS)
    union_matches_all_active = (
        block_union == ALL_ACTIVE_MAPS_SET
        and sum_of_block_sizes == len(ALL_ACTIVE_MAPS)
    )

    maps_disk = _resolve_dir(maps_dir)
    toml_slugs = (
        sorted(p.stem.lower() for p in maps_disk.glob("*.toml") if p.is_file())
        if maps_disk.is_dir()
        else []
    )
    toml_set = set(toml_slugs)
    missing_tomls = sorted(ALL_ACTIVE_MAPS_SET - toml_set)
    extra_tomls = sorted(toml_set - ALL_ACTIVE_MAPS_SET)

    oracle_disk = _resolve_dir(oracle_cache_dir)
    oracle_files_by_slug: Dict[str, List[str]] = {}
    oracle_file_count = 0
    if oracle_disk.is_dir():
        for fp in sorted(oracle_disk.glob("*_k128_f17_v2.json")):
            if not fp.is_file():
                continue
            oracle_file_count += 1
            m = _ORACLE_V2_RE.match(fp.name)
            if m is not None:
                slug = m.group("slug").lower()
                oracle_files_by_slug.setdefault(slug, []).append(fp.name)

    oracle_slug_set = set(oracle_files_by_slug.keys())
    missing_oracles = sorted(ALL_ACTIVE_MAPS_SET - oracle_slug_set)
    extra_oracle_slugs = sorted(oracle_slug_set - ALL_ACTIVE_MAPS_SET)

    return {
        "counts": {
            "HELD_OUT_OOD9": len(HELD_OUT_OOD9),
            "HELD_OUT_OOD8": len(HELD_OUT_OOD8),
            "HELD_OUT_OOD7": len(HELD_OUT_OOD7),
            "HELD_OUT_BP": len(HELD_OUT_BP),
            "HELD_OUT_EXTENDED": len(HELD_OUT_EXTENDED),
            "HELD_OUT_ALL": len(HELD_OUT_ALL),
            "TRAIN_R12": len(TRAIN_R12),
            "TRAIN_R13": len(TRAIN_R13),
            "TRAIN_R14": len(TRAIN_R14),
            "TRAIN_PRIOR": len(TRAIN_PRIOR),
            "POOL_RESERVE": len(POOL_RESERVE),
            "ALL_ACTIVE_MAPS": len(ALL_ACTIVE_MAPS),
        },
        "disjointness_proof": {
            "atomic_blocks": [name for name, _ in _ATOMIC_PARTITION_BLOCKS],
            "sum_of_block_sizes": sum_of_block_sizes,
            "all_pairwise_disjoint": all_pairwise_disjoint,
            "union_matches_all_active": union_matches_all_active,
            "pairwise_overlaps": pairwise_overlaps,
            "train_r14_vs_held_out_all_overlap": sorted(
                TRAIN_R14_SET.intersection(HELD_OUT_ALL_SET)
            ),
            "pool_reserve_vs_held_out_all_overlap": sorted(
                POOL_RESERVE_SET.intersection(HELD_OUT_ALL_SET)
            ),
        },
        "maps_coverage": {
            "maps_dir": str(maps_disk),
            "toml_count": len(toml_slugs),
            "missing_tomls": missing_tomls,
            "extra_tomls": extra_tomls,
            "all_tomls_present": len(missing_tomls) == 0 and len(extra_tomls) == 0,
        },
        "oracle_coverage": {
            "oracle_cache_dir": str(oracle_disk),
            "oracle_file_count": oracle_file_count,
            "oracle_covered_maps": len(ALL_ACTIVE_MAPS_SET.intersection(oracle_slug_set)),
            "missing_oracles": missing_oracles,
            "extra_oracle_slugs": extra_oracle_slugs,
            "all_oracles_present": len(missing_oracles) == 0,
            "multi_hash_maps": sorted(
                slug for slug, files in oracle_files_by_slug.items() if len(files) > 1
            ),
        },
    }


__all__ = [
    "ALL_ACTIVE_MAPS",
    "ALL_ACTIVE_MAPS_SET",
    "HELD_OUT_ALL",
    "HELD_OUT_ALL_SET",
    "HELD_OUT_BP",
    "HELD_OUT_BP_SET",
    "HELD_OUT_EXTENDED",
    "HELD_OUT_EXTENDED_SET",
    "HELD_OUT_OOD7",
    "HELD_OUT_OOD7_SET",
    "HELD_OUT_OOD8",
    "HELD_OUT_OOD8_SET",
    "HELD_OUT_OOD9",
    "HELD_OUT_OOD9_SET",
    "HOME_MAP",
    "OOD25",
    "POOL_RESERVE",
    "POOL_RESERVE_SET",
    "TRAIN_PRIOR",
    "TRAIN_PRIOR_SET",
    "TRAIN_R12",
    "TRAIN_R12_SET",
    "TRAIN_R13",
    "TRAIN_R13_SET",
    "TRAIN_R14",
    "TRAIN_R14_SET",
    "assert_zero_leakage",
    "build_weighted_train_pool",
    "classify_map_slug",
    "get_partition_summary",
    "resolve_map_paths",
    "slug_from_map_path",
]
