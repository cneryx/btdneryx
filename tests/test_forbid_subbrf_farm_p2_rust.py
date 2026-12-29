"""
Stage-9.0A Rust & PyO3 Verification Suite (`tests/test_forbid_subbrf_farm_p2_rust.py`).

Tests:
  1. Bit-exact Offside `sim_hash` invariance (`1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`)
     plus default & split getter/setter invariants for `forbid_subbrf_farm_p2`.
  2. Real `VecOffsideEnv` mask & stepping verification:
       - `0-0` BananaFarm + `0-0` DartMonkey (cash >= $400):
           * `set_forbid_subbrf_farm_p2(False)`: Farm bit SET in `pm0[:, 1]` (`UpgradeP2`).
           * `set_forbid_subbrf_farm_p2(True)`: Farm bit CLEARED in `pm0[:, 1]` & `pm0[:, 13]`
             (`ReserveUpgradeP2`), while Dart bit stays SET in `pm0[:, 1]` and `tm0[:, 7] == True`.
           * When cash < Farm P2 cost ($250) with `disable_reserve=False`: Farm bit in `pm0[:, 13]`
             is SET under `False` and CLEARED under `True`.
           * `set_forbid_subbrf_farm_p2_split(True, False)`: P0 has sub-BRF Farm P2 masked while
             P1 retains sub-BRF Farm P2 unmasked!
       - Isolated Farm progression `0-0 -> 1-0 -> 2-0 -> 3-0 -> 4-0 -> 4-1 -> 4-2` (via restored
         R18-28 BRF fork snapshot with all other towers sold):
           * At `0-0`, `1-0`, `2-0`, `3-0` (ONLY a sub-BRF Farm is P2-eligible): `tm0[:, 7]` flips
             from `True` (`forbid=False`) to `False` (`forbid=True`)!
           * At `4-0` BRF (`path1 == 4`): Farm slot bit REMAINS `1` in `pm0[:, 1]` and
             `tm0[:, 7] == True` even with `set_forbid_subbrf_farm_p2(True)`, and upgrades cleanly
             `4-0 -> 4-1 -> 4-2`!
  3. Real 20g CPU rollout of `checkpoints_offside_farm_s8/farm_s8_flagship/ckpt_u750.pt` vs
     `DfaRef` (`mode=26`) with `set_forbid_subbrf_farm_p2_split(True, False)`:
       - Assert `pre20_P2 == 0` (both action-level and state-level) and `sub_brf_farm_p2 == 0`
         (both action-level and state-level)!

Run on CPU with `CUDA_VISIBLE_DEVICES=""` and `RAYON_NUM_THREADS=4`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("RAYON_NUM_THREADS", "4")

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
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask as build_v5_sim2real_mask,
)
from scripts.build_fork_archive import load_fork_archive
from scripts.eval_offside_farm_suite import (
    BOT_MODE_DFA_REF,
    V5PolicyRunner,
    load_v5_policy,
)

EXPECTED_OFFSIDE_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"
DATA_DIR = str(REPO_ROOT / "data")
OFFSIDE_MAP = str(REPO_ROOT / "data" / "maps" / "offside.toml")
BRF_EVAL_ARCHIVE = REPO_ROOT / "data" / "fork_archives" / "offside_v2026_5_r18_28_brf_gz_eval.btdbarch"
FLAGSHIP_S8_CKPT = REPO_ROOT / "checkpoints_offside_farm_s8" / "farm_s8_flagship" / "ckpt_u750.pt"

FRAME_SKIP = 6
MAX_TICKS = 36000


def _decode_own_towers(obs_bf16_u16: np.ndarray) -> np.ndarray:
    """Decodes `(B, 24, 12)` float32 own-tower tensor from raw bf16 u16 V5 observations."""
    sub = obs_bf16_u16[:, OWN_TOWERS_START:OWN_TOWERS_END]
    return (
        torch.from_numpy(sub)
        .view(torch.bfloat16)
        .float()
        .view(-1, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
        .numpy()
    )


def _decode_own_cash(obs_bf16_u16: np.ndarray) -> np.ndarray:
    """Decodes approximate own cash in dollars from V5 obs col 7 (`ln(cash + 1) / 12.0`)."""
    g7 = torch.from_numpy(obs_bf16_u16[:, 7]).view(torch.bfloat16).float().numpy()
    return np.expm1(g7 * 12.0)


def _first_cand_idx(cand_row_2xu64: np.ndarray) -> int:
    """Returns the lowest set candidate index in `[0..127]` from a `(2,)` uint64 bitmask."""
    w0 = int(cand_row_2xu64[0])
    if w0 != 0:
        return (w0 & -w0).bit_length() - 1
    w1 = int(cand_row_2xu64[1])
    if w1 != 0:
        return 64 + ((w1 & -w1).bit_length() - 1)
    raise AssertionError("No valid oracle placement candidate available")


def _find_tower_slots(tw_row: np.ndarray) -> Dict[str, List[Tuple[int, int, int]]]:
    """Returns `{kind: [(slot, p1, p2), ...]}` for a single `(24, 12)` decoded own-tower array."""
    out: Dict[str, List[Tuple[int, int, int]]] = {"dart": [], "farm": [], "ace": []}
    for s in range(NUM_TOWER_SLOTS):
        if tw_row[s, 0] <= 0.5:
            continue
        p1 = int(round(float(tw_row[s, 6]) * 4.0))
        p2 = int(round(float(tw_row[s, 7]) * 4.0))
        if tw_row[s, 1] > 0.5:
            out["dart"].append((s, p1, p2))
        elif tw_row[s, 2] > 0.5:
            out["farm"].append((s, p1, p2))
        elif tw_row[s, 3] > 0.5:
            out["ace"].append((s, p1, p2))
    return out


# =============================================================================
# Test 1: Bit-exact Offside sim_hash + getter/setter contract
# =============================================================================


def test_offside_sim_hash_bit_exact() -> None:
    h_fn = str(btdb_env.sim_hash(DATA_DIR, [OFFSIDE_MAP]))
    env = btdb_env.VecOffsideEnv(
        DATA_DIR, 2, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [OFFSIDE_MAP], 0, True, False, 12345
    )
    h_env = str(env.sim_hash())
    print(f"[Test 1] sim_hash fn={h_fn} env={h_env}")
    assert h_fn == EXPECTED_OFFSIDE_SIM_HASH, f"sim_hash() mismatch: {h_fn} != {EXPECTED_OFFSIDE_SIM_HASH}"
    assert h_env == EXPECTED_OFFSIDE_SIM_HASH, f"env.sim_hash() mismatch: {h_env} != {EXPECTED_OFFSIDE_SIM_HASH}"

    # Default getters must be False
    assert env.forbid_subbrf_farm_p2 is False
    assert env.forbid_subbrf_farm_p2_p0 is False
    assert env.forbid_subbrf_farm_p2_p1 is False

    # Symmetrical toggle
    env.set_forbid_subbrf_farm_p2(True)
    assert env.forbid_subbrf_farm_p2 is True
    assert env.forbid_subbrf_farm_p2_p0 is True
    assert env.forbid_subbrf_farm_p2_p1 is True

    # Independent split toggles
    env.set_forbid_subbrf_farm_p2_split(True, False)
    assert env.forbid_subbrf_farm_p2 is False
    assert env.forbid_subbrf_farm_p2_p0 is True
    assert env.forbid_subbrf_farm_p2_p1 is False

    env.set_forbid_subbrf_farm_p2_split(False, True)
    assert env.forbid_subbrf_farm_p2 is False
    assert env.forbid_subbrf_farm_p2_p0 is False
    assert env.forbid_subbrf_farm_p2_p1 is True

    env.set_forbid_subbrf_farm_p2(False)
    assert env.forbid_subbrf_farm_p2 is False
    assert env.forbid_subbrf_farm_p2_p0 is False
    assert env.forbid_subbrf_farm_p2_p1 is False


# =============================================================================
# Test 2: Real VecOffsideEnv mask checks (0-0 Farm + 0-0 Dart, Reserve, Split,
#         0-0..3-0 Farm-only tm0[:, 7]==False, and 4-0 -> 4-1 -> 4-2 BRF legal)
# =============================================================================


def _alloc_v5_buffers(n: int):
    return {
        "obs0": np.empty((n, V5_OBS_DIM), dtype=np.uint16),
        "tm0": np.empty((n, V5_NUM_TYPES), dtype=np.bool_),
        "pm0": np.empty((n, V5_NUM_PTR_TYPES), dtype=np.uint32),
        "cand0": np.empty((n, 3, 2), dtype=np.uint64),
        "obs1": np.empty((n, V5_OBS_DIM), dtype=np.uint16),
        "tm1": np.empty((n, V5_NUM_TYPES), dtype=np.bool_),
        "pm1": np.empty((n, V5_NUM_PTR_TYPES), dtype=np.uint32),
        "cand1": np.empty((n, 3, 2), dtype=np.uint64),
        "rew": np.empty((n,), dtype=np.float32),
        "done": np.empty((n,), dtype=np.float32),
        "rnd": np.empty((n,), dtype=np.int32),
        "win": np.empty((n,), dtype=np.int32),
        "aw0": np.ones((n,), dtype=np.uint8),
        "dt0": np.ones((n,), dtype=np.uint8),
        "aw1": np.ones((n,), dtype=np.uint8),
        "dt1": np.ones((n,), dtype=np.uint8),
        "mids": np.zeros((n,), dtype=np.int64),
    }


def _extract_both(env, buf):
    env.extract_obs_v5_into_bf16(
        buf["obs0"], buf["tm0"], buf["pm0"],
        place_mode="oracle_ptr", cand_bits_p0=buf["cand0"],
        obs_p1=buf["obs1"], type_mask_p1=buf["tm1"], ptr_mask_p1=buf["pm1"],
        cand_bits_p1=buf["cand1"], map_ids=buf["mids"],
    )


def _step_both(env, buf, at0, a10, at1, a11):
    n = buf["obs0"].shape[0]
    a2z = np.zeros((n,), dtype=np.int64)
    env.step_v5_into_bf16(
        np.asarray(at0, dtype=np.int64),
        np.asarray(a10, dtype=np.int64),
        a2z,
        np.asarray(at1, dtype=np.int64),
        np.asarray(a11, dtype=np.int64),
        a2z,
        buf["obs0"], buf["tm0"], buf["pm0"],
        buf["rew"], buf["done"], buf["rnd"], buf["win"], buf["aw0"], buf["dt0"],
        place_mode="oracle_ptr", cand_bits_p0=buf["cand0"],
        obs_p1=buf["obs1"], type_mask_p1=buf["tm1"], ptr_mask_p1=buf["pm1"],
        cand_bits_p1=buf["cand1"], awake_p1=buf["aw1"], dt_p1=buf["dt1"],
        map_ids=buf["mids"],
    )


def test_forbid_subbrf_farm_p2_masks_split_and_brf_40_preserved() -> None:
    # -------------------------------------------------------------------------
    # Part 2A: Real R1 VecOffsideEnv placing 0-0 Dart + 0-0 Farm on P0 and P1
    # -------------------------------------------------------------------------
    n = 2
    env = btdb_env.VecOffsideEnv(
        DATA_DIR, n, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [OFFSIDE_MAP], 0, True, False, 9002
    )
    # Keep reserve enabled in Part 2A so we verify BOTH pm[:, 1] (UpgradeP2) AND pm[:, 13] (ReserveUpgradeP2)!
    env.set_disable_reserve(False)
    env.set_wait1_only(True)
    buf = _alloc_v5_buffers(n)
    env.reset_v5_into_bf16(
        buf["obs0"], buf["tm0"], buf["pm0"],
        place_mode="oracle_ptr", cand_bits_p0=buf["cand0"],
        obs_p1=buf["obs1"], type_mask_p1=buf["tm1"], ptr_mask_p1=buf["pm1"],
        cand_bits_p1=buf["cand1"], map_ids=buf["mids"],
    )

    # Step 1: Both P0 and P1 place a 0-0 DartMonkey ($200) so R1-R3 bloons are cleanly defended
    d0 = [_first_cand_idx(buf["cand0"][i, 0]) for i in range(n)]
    d1 = [_first_cand_idx(buf["cand1"][i, 0]) for i in range(n)]
    _step_both(env, buf, [3, 3], d0, [3, 3], d1)

    # Wait until both P0 & P1 can afford a 0-0 BananaFarm ($1100) with < $250 leftover
    # so we can immediately test ReserveUpgradeP2 (pm[:, 13]) on the Farm!
    placed_farm = False
    for _ in range(180):
        if bool(buf["tm0"][0, 4]) and bool(buf["tm1"][0, 4]):
            f0 = [_first_cand_idx(buf["cand0"][i, 1]) for i in range(n)]
            f1 = [_first_cand_idx(buf["cand1"][i, 1]) for i in range(n)]
            _step_both(env, buf, [4, 4], f0, [4, 4], f1)
            placed_farm = True
            break
        _step_both(env, buf, [0, 0], [0, 0], [0, 0], [0, 0])
    assert placed_farm, "Failed to reach $1100 and place 0-0 BananaFarm on P0 and P1"

    tw0 = _decode_own_towers(buf["obs0"])
    tw1 = _decode_own_towers(buf["obs1"])
    slots0 = _find_tower_slots(tw0[0])
    slots1 = _find_tower_slots(tw1[0])
    assert len(slots0["dart"]) == 1 and len(slots0["farm"]) == 1, f"Unexpected P0 board: {slots0}"
    assert len(slots1["dart"]) == 1 and len(slots1["farm"]) == 1, f"Unexpected P1 board: {slots1}"
    dart0_slot, _, _ = slots0["dart"][0]
    farm0_slot, fp1, fp2 = slots0["farm"][0]
    dart1_slot, _, _ = slots1["dart"][0]
    farm1_slot, _, _ = slots1["farm"][0]
    assert (fp1, fp2) == (0, 0), f"Expected 0-0 Farm, got {fp1}-{fp2}"
    dart0_bit = 1 << dart0_slot
    farm0_bit = 1 << farm0_slot
    dart1_bit = 1 << dart1_slot
    farm1_bit = 1 << farm1_slot

    # Immediately after placing Farm ($1100), cash is < $250 (Farm P2 cost) -> ReserveUpgradeP2 check!
    env.set_forbid_subbrf_farm_p2(False)
    _extract_both(env, buf)
    assert (int(buf["pm0"][0, 13]) & farm0_bit) != 0, (
        f"Expected 0-0 Farm bit in pm0[:, 13] (ReserveUpgradeP2) when forbid=False, pm0[13]={buf['pm0'][0, 13]:#x}"
    )
    assert bool(buf["tm0"][0, 19]) is True

    env.set_forbid_subbrf_farm_p2(True)
    _extract_both(env, buf)
    assert (int(buf["pm0"][0, 13]) & farm0_bit) == 0, (
        f"Expected 0-0 Farm bit CLEARED in pm0[:, 13] (ReserveUpgradeP2) when forbid=True, pm0[13]={buf['pm0'][0, 13]:#x}"
    )
    assert (int(buf["pm1"][0, 13]) & farm1_bit) == 0, (
        f"Expected P1 0-0 Farm bit CLEARED in pm1[:, 13] when forbid=True"
    )

    # Wait until cash >= $400 on both players (so BOTH Farm P2 $250 and Dart P2 $140 are affordable!)
    env.set_forbid_subbrf_farm_p2(False)
    reached_400 = False
    for _ in range(120):
        _extract_both(env, buf)
        c0 = float(_decode_own_cash(buf["obs0"])[0])
        c1 = float(_decode_own_cash(buf["obs1"])[0])
        if c0 >= 400.0 and c1 >= 400.0:
            reached_400 = True
            break
        _step_both(env, buf, [0, 0], [0, 0], [0, 0], [0, 0])
    assert reached_400, "Failed to reach cash >= $400 with 0-0 Farm + 0-0 Dart"

    # (i) forbid=False: BOTH Farm and Dart bits are set in pm0[:, 1] and pm1[:, 1]
    env.set_forbid_subbrf_farm_p2(False)
    _extract_both(env, buf)
    assert (int(buf["pm0"][0, 1]) & farm0_bit) != 0, "forbid=False must leave 0-0 Farm bit SET in pm0[:, 1]"
    assert (int(buf["pm0"][0, 1]) & dart0_bit) != 0, "forbid=False must leave 0-0 Dart bit SET in pm0[:, 1]"
    assert bool(buf["tm0"][0, 7]) is True
    assert (int(buf["pm1"][0, 1]) & farm1_bit) != 0, "forbid=False must leave P1 0-0 Farm bit SET in pm1[:, 1]"
    assert (int(buf["pm1"][0, 1]) & dart1_bit) != 0, "forbid=False must leave P1 0-0 Dart bit SET in pm1[:, 1]"
    assert bool(buf["tm1"][0, 7]) is True

    # (ii) forbid=True: Farm bit CLEARED in pm0[:, 1] & pm0[:, 13], Dart bit stays SET, tm0[:, 7] == True
    env.set_forbid_subbrf_farm_p2(True)
    _extract_both(env, buf)
    assert (int(buf["pm0"][0, 1]) & farm0_bit) == 0, "forbid=True must CLEAR 0-0 Farm bit in pm0[:, 1]"
    assert (int(buf["pm0"][0, 13]) & farm0_bit) == 0, "forbid=True must CLEAR 0-0 Farm bit in pm0[:, 13]"
    assert (int(buf["pm0"][0, 1]) & dart0_bit) != 0, "forbid=True must KEEP 0-0 Dart bit SET in pm0[:, 1]"
    assert bool(buf["tm0"][0, 7]) is True, "forbid=True must keep tm0[:, 7] == True when Dart is P2-eligible"
    assert (int(buf["pm1"][0, 1]) & farm1_bit) == 0, "forbid=True must CLEAR P1 0-0 Farm bit in pm1[:, 1]"
    assert (int(buf["pm1"][0, 1]) & dart1_bit) != 0, "forbid=True must KEEP P1 0-0 Dart bit SET in pm1[:, 1]"

    # (iii) split=(True, False): P0 masked, P1 unmasked!
    env.set_forbid_subbrf_farm_p2_split(True, False)
    _extract_both(env, buf)
    assert (int(buf["pm0"][0, 1]) & farm0_bit) == 0, "split(True, False): P0 Farm bit must be CLEARED"
    assert (int(buf["pm0"][0, 13]) & farm0_bit) == 0, "split(True, False): P0 Farm ReserveP2 bit must be CLEARED"
    assert (int(buf["pm0"][0, 1]) & dart0_bit) != 0, "split(True, False): P0 Dart bit must stay SET"
    assert (int(buf["pm1"][0, 1]) & farm1_bit) != 0, "split(True, False): P1 Farm bit must REMAIN SET"
    assert (int(buf["pm1"][0, 1]) & dart1_bit) != 0, "split(True, False): P1 Dart bit must REMAIN SET"

    # (iv) Sell P0's Dart so ONLY the 0-0 Farm remains -> tm0[:, 7] MUST become False when forbid=True!
    _step_both(env, buf, [8, 8], [dart0_slot, dart0_slot], [0, 0], [0, 0])
    env.set_forbid_subbrf_farm_p2(False)
    _extract_both(env, buf)
    assert (int(buf["pm0"][0, 1]) & farm0_bit) != 0 and bool(buf["tm0"][0, 7]) is True
    env.set_forbid_subbrf_farm_p2(True)
    _extract_both(env, buf)
    assert int(buf["pm0"][0, 1]) == 0 and bool(buf["tm0"][0, 7]) is False, (
        f"With ONLY 0-0 Farm on P0, tm0[:, 7] must be False! got tm0[7]={buf['tm0'][0, 7]}, pm0[1]={buf['pm0'][0, 1]:#x}"
    )
    print(
        f"[Test 2a] PASS: R1 0-0 Farm+Dart mask/ReserveP2/split(True,False)/Farm-only tm0[7]==False verified"
    )

    # -------------------------------------------------------------------------
    # Part 2B: Exact progression 0-0 -> 1-0 -> 2-0 -> 3-0 -> 4-0 -> 4-1 -> 4-2
    #          using an R18-28 BRF fork snapshot (sell existing P0 towers ->
    #          plenty of cash to upgrade one isolated Farm all the way to 4-2!)
    # -------------------------------------------------------------------------
    assert BRF_EVAL_ARCHIVE.is_file(), f"Missing BRF eval fork archive: {BRF_EVAL_ARCHIVE}"
    snaps, _hdr = load_fork_archive(BRF_EVAL_ARCHIVE, expected_sim_hash=EXPECTED_OFFSIDE_SIM_HASH)
    assert len(snaps) > 0

    env2 = btdb_env.VecOffsideEnv(
        DATA_DIR, 1, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [OFFSIDE_MAP], 0, True, False, 9003
    )
    env2.set_disable_reserve(False)
    env2.set_wait1_only(True)
    buf2 = _alloc_v5_buffers(1)

    # Pick a snapshot with rich P0 towers (total invested >= $25k) and also inspect existing BRFs if any
    chosen_snap = None
    saw_existing_brf_unmasked = False
    for snap in snaps[:40]:
        env2.restore_all_from_snapshot(snap)
        env2.set_forbid_subbrf_farm_p2(True)
        _extract_both(env2, buf2)
        tw = _decode_own_towers(buf2["obs0"])[0]
        slots = _find_tower_slots(tw)
        # Check if any existing 4-0 / 4-1 BRF is present and affordable for P2
        for fs, p1, p2 in slots["farm"]:
            if p1 == 4 and p2 < 2:
                env2.set_forbid_subbrf_farm_p2(False)
                _extract_both(env2, buf2)
                unmasked_bit = (int(buf2["pm0"][0, 1]) >> fs) & 1
                env2.set_forbid_subbrf_farm_p2(True)
                _extract_both(env2, buf2)
                masked_bit = (int(buf2["pm0"][0, 1]) >> fs) & 1
                assert masked_bit == unmasked_bit, (
                    f"Existing BRF {p1}-{p2} at slot {fs} must never be masked! unmasked={unmasked_bit}, masked={masked_bit}"
                )
                if unmasked_bit == 1:
                    saw_existing_brf_unmasked = True
        if len(slots["farm"]) >= 3 and chosen_snap is None:
            chosen_snap = snap
            if saw_existing_brf_unmasked:
                break

    assert chosen_snap is not None, "Could not find a multi-farm BRF snapshot in eval archive"
    env2.restore_all_from_snapshot(chosen_snap)
    env2.set_forbid_subbrf_farm_p2(True)
    _extract_both(env2, buf2)

    # Sell every existing P0 tower to free slots and accumulate >= $25,000 cash for a clean isolated Farm test
    for _ in range(24):
        tw = _decode_own_towers(buf2["obs0"])[0]
        present_slots = [s for s in range(NUM_TOWER_SLOTS) if tw[s, 0] > 0.5]
        if not present_slots:
            break
        _step_both(env2, buf2, [8], [present_slots[0]], [0], [0])
        assert buf2["done"][0] < 0.5, "Snapshot ended while selling towers"

    cash_after_sell = float(_decode_own_cash(buf2["obs0"])[0])
    assert cash_after_sell >= 24_000.0, (
        f"Expected >= $24,000 cash after selling BRF snapshot towers, got ${cash_after_sell:.0f}"
    )

    # Place ONE isolated 0-0 BananaFarm on P0
    fc = _first_cand_idx(buf2["cand0"][0, 1])
    _step_both(env2, buf2, [4], [fc], [0], [0])
    tw = _decode_own_towers(buf2["obs0"])[0]
    f_slots = _find_tower_slots(tw)["farm"]
    assert len(f_slots) == 1, f"Expected exactly 1 isolated Farm on P0, got {f_slots}"
    iso_slot = f_slots[0][0]
    iso_bit = 1 << iso_slot

    # Step through 0-0 -> 1-0 -> 2-0 -> 3-0 (ALL sub-BRF: MUST be masked out when forbid=True!)
    for expected_p1 in (0, 1, 2, 3):
        tw = _decode_own_towers(buf2["obs0"])[0]
        cur_p1 = int(round(float(tw[iso_slot, 6]) * 4.0))
        cur_p2 = int(round(float(tw[iso_slot, 7]) * 4.0))
        assert (cur_p1, cur_p2) == (expected_p1, 0), f"Expected Farm {expected_p1}-0, got {cur_p1}-{cur_p2}"

        env2.set_forbid_subbrf_farm_p2(False)
        _extract_both(env2, buf2)
        assert (int(buf2["pm0"][0, 1]) & iso_bit) != 0 and bool(buf2["tm0"][0, 7]) is True, (
            f"forbid=False must allow P2 on {expected_p1}-0 Farm"
        )

        env2.set_forbid_subbrf_farm_p2(True)
        _extract_both(env2, buf2)
        assert (int(buf2["pm0"][0, 1]) & iso_bit) == 0, f"forbid=True must CLEAR pm0[1] on {expected_p1}-0 Farm"
        assert (int(buf2["pm0"][0, 13]) & iso_bit) == 0, f"forbid=True must CLEAR pm0[13] on {expected_p1}-0 Farm"
        assert bool(buf2["tm0"][0, 7]) is False, (
            f"forbid=True with ONLY {expected_p1}-0 Farm must set tm0[:, 7] == False!"
        )

        # Upgrade Farm Path 1 (type=6) to next tier
        assert (int(buf2["pm0"][0, 0]) & iso_bit) != 0, f"UpgradeP1 must be legal on {expected_p1}-0 Farm"
        _step_both(env2, buf2, [6], [iso_slot], [0], [0])

    # Now Farm MUST be 4-0 BRF! Verify 4-0 -> 4-1 -> 4-2 stays 100% LEGAL under forbid=True!
    env2.set_forbid_subbrf_farm_p2(True)
    _extract_both(env2, buf2)
    tw = _decode_own_towers(buf2["obs0"])[0]
    assert (int(round(float(tw[iso_slot, 6]) * 4.0)), int(round(float(tw[iso_slot, 7]) * 4.0))) == (4, 0)
    assert (int(buf2["pm0"][0, 1]) & iso_bit) != 0 and bool(buf2["tm0"][0, 7]) is True, (
        f"4-0 BRF MUST remain P2-eligible under forbid=True! pm0[1]={buf2['pm0'][0, 1]:#x}, tm0[7]={buf2['tm0'][0, 7]}"
    )

    # Upgrade 4-0 -> 4-1 under forbid=True
    _step_both(env2, buf2, [7], [iso_slot], [0], [0])
    tw = _decode_own_towers(buf2["obs0"])[0]
    assert (int(round(float(tw[iso_slot, 6]) * 4.0)), int(round(float(tw[iso_slot, 7]) * 4.0))) == (4, 1)
    assert (int(buf2["pm0"][0, 1]) & iso_bit) != 0 and bool(buf2["tm0"][0, 7]) is True, (
        f"4-1 BRF MUST remain P2-eligible (for 4-2) under forbid=True! pm0[1]={buf2['pm0'][0, 1]:#x}, tm0[7]={buf2['tm0'][0, 7]}"
    )

    # Upgrade 4-1 -> 4-2 under forbid=True
    _step_both(env2, buf2, [7], [iso_slot], [0], [0])
    tw = _decode_own_towers(buf2["obs0"])[0]
    assert (int(round(float(tw[iso_slot, 6]) * 4.0)), int(round(float(tw[iso_slot, 7]) * 4.0))) == (4, 2)
    print(
        f"[Test 2b] PASS: Isolated Farm 0-0/1-0/2-0/3-0 all masked (tm0[7]==False), "
        f"4-0 -> 4-1 -> 4-2 BRF 100% legal under forbid=True (existing_brf_unmasked={saw_existing_brf_unmasked})"
    )


# =============================================================================
# Test 3: 20g rollout of farm_s8_flagship/ckpt_u750.pt vs DfaRef with
#         set_forbid_subbrf_farm_p2_split(True, False) -> pre20_P2 == 0 &
#         sub_brf_farm_p2 == 0
# =============================================================================


@torch.no_grad()
def test_farm_s8_flagship_vs_dfa_ref_20g_zero_pre20_and_subbrf_p2() -> None:
    assert FLAGSHIP_S8_CKPT.is_file(), f"Missing flagship checkpoint: {FLAGSHIP_S8_CKPT}"
    device = torch.device("cpu")
    amp_dtype = torch.float32
    seed = 9001
    n_games = 20
    torch.manual_seed(seed)

    pol = load_v5_policy(
        str(FLAGSHIP_S8_CKPT),
        label_override="farm_s8_flagship_u750",
        device=device,
        amp_dtype=amp_dtype,
        expected_sim_hash=EXPECTED_OFFSIDE_SIM_HASH,
        allow_hash_mismatch=False,
    )
    sim2real_mask = build_v5_sim2real_mask(V5_OBS_DIM, device, amp_dtype) if pol.meta.get("sim2real", True) else None
    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)

    env = btdb_env.VecOffsideEnv(
        DATA_DIR, n_games, FRAME_SKIP, MAX_TICKS, BOT_MODE_DFA_REF, 0.0, False, [OFFSIDE_MAP], 0, True, False, seed
    )
    if pol.meta.get("disable_reserve", False):
        env.set_disable_reserve(True)
    if pol.meta.get("wait1_only", False):
        env.set_wait1_only_split(True, False)
    env.set_forbid_subbrf_farm_p2_split(True, False)

    assert env.forbid_subbrf_farm_p2_p0 is True
    assert env.forbid_subbrf_farm_p2_p1 is False

    runner = V5PolicyRunner(pol, env, "oracle_ptr", device, amp_dtype, bm64, bm24, bm16)

    obs_np = np.empty((n_games, V5_OBS_DIM), dtype=np.uint16)
    tm_np = np.empty((n_games, V5_NUM_TYPES), dtype=np.bool_)
    pm_np = np.empty((n_games, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand_np = np.empty((n_games, 3, 2), dtype=np.uint64)
    rew_np = np.empty((n_games,), dtype=np.float32)
    done_np = np.empty((n_games,), dtype=np.float32)
    rnd_np = np.empty((n_games,), dtype=np.int32)
    win_np = np.empty((n_games,), dtype=np.int32)
    aw_np = np.ones((n_games,), dtype=np.uint8)
    dt_np = np.ones((n_games,), dtype=np.uint8)
    mids_np = np.zeros((n_games,), dtype=np.int64)

    env.reset_v5_into_bf16(
        obs_np, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np
    )
    h, z_gpu = runner.init_hidden(n_games)

    finished = np.zeros((n_games,), dtype=np.bool_)
    outcomes = np.zeros((n_games,), dtype=np.int32)
    end_rounds = np.zeros((n_games,), dtype=np.int32)

    pre20_p2_actions = 0
    sub_brf_p2_actions = 0
    reserve_sub_brf_p2_actions = 0
    pre20_p2_state_obs = 0
    sub_brf_p2_state_obs = 0
    brf_p2_actions = 0
    farm_slot_steps = 0

    max_steps = (MAX_TICKS // FRAME_SKIP) + 16
    for _ in range(max_steps):
        if finished.all():
            break
        active = ~finished
        tw_own = _decode_own_towers(obs_np)
        present = tw_own[..., 0] > 0.5
        is_farm = present & (tw_own[..., 2] > 0.5)
        p1 = np.rint(tw_own[..., 6] * 4.0).astype(np.int32)
        p2 = np.rint(tw_own[..., 7] * 4.0).astype(np.int32)

        # State-level audit on active P0 games
        act_mask = active[:, None]
        farm_slot_steps += int(np.sum(act_mask & is_farm))
        pre20_p2_state_obs += int(np.sum(act_mask & is_farm & (p1 < 2) & (p2 > 0)))
        sub_brf_p2_state_obs += int(np.sum(act_mask & is_farm & (p1 < 4) & (p2 > 0)))

        obs_priv_g = torch.from_numpy(obs_np).view(torch.bfloat16).to(device, dtype=amp_dtype)
        obs_act_g = apply_sim2real_obs_mask(obs_priv_g, sim2real_mask)
        tm_g = torch.from_numpy(tm_np).to(device)
        pm_g = torch.from_numpy(pm_np.view(np.int32)).to(device)
        pb_g = torch.from_numpy(cand_np.view(np.int64)).to(device)
        mi_g = torch.from_numpy(mids_np).to(device)
        aw_bool = aw_np > 0
        aw_g = torch.from_numpy(aw_bool).to(device)

        at_np, a1_np, a2_np, h, _ = runner.act(
            env, 0, obs_priv_g, obs_act_g, tm_g, pm_g, pb_g, mi_g, mids_np, aw_bool, aw_g, h, z_gpu, greedy=False
        )

        # Action-level audit on active awake P0 actions
        for i in np.flatnonzero(active & aw_bool):
            act_t = int(at_np[i])
            slot_i = int(a1_np[i])
            if act_t == 7 and 0 <= slot_i < NUM_TOWER_SLOTS and bool(is_farm[i, slot_i]):
                fp1 = int(p1[i, slot_i])
                if fp1 < 2:
                    pre20_p2_actions += 1
                if fp1 < 4:
                    sub_brf_p2_actions += 1
                else:
                    brf_p2_actions += 1
            elif act_t == 19 and 0 <= slot_i < NUM_TOWER_SLOTS and bool(is_farm[i, slot_i]):
                if int(p1[i, slot_i]) < 4:
                    reserve_sub_brf_p2_actions += 1

        env.step_v5_into_bf16(
            at_np, a1_np, a2_np, None, None, None,
            obs_np, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
            place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np,
        )

        just_done = (done_np > 0.5) & (~finished)
        if just_done.any():
            outcomes[just_done] = win_np[just_done]
            end_rounds[just_done] = rnd_np[just_done]
            finished[just_done] = True
        d_mask = done_np > 0.5
        if d_mask.any():
            h[:, torch.from_numpy(d_mask).to(device), :] = 0.0

    assert finished.all(), f"Not all 20 games finished ({int(finished.sum())}/{n_games})"
    w = int((outcomes > 0).sum())
    d = int((outcomes == 0).sum())
    l = int((outcomes < 0).sum())
    wr = 100.0 * (w + 0.5 * d) / n_games
    mean_r = float(end_rounds.mean())
    print(
        f"[Test 3] 20g farm_s8_flagship/ckpt_u750 vs DfaRef (forbid_subbrf_farm_p2_split=(True,False)): "
        f"W-D-L={w}-{d}-{l} (WR={wr:.1f}%, meanR={mean_r:.1f}) | "
        f"pre20_P2_act={pre20_p2_actions} pre20_P2_state={pre20_p2_state_obs} | "
        f"sub_brf_farm_p2_act={sub_brf_p2_actions} sub_brf_farm_p2_state={sub_brf_p2_state_obs} | "
        f"reserve_sub_brf_p2={reserve_sub_brf_p2_actions} | brf_p2_act={brf_p2_actions} | "
        f"farm_slot_steps={farm_slot_steps}"
    )
    assert farm_slot_steps > 0, "Expected farm_s8_flagship to place Farms during the 20g rollout"
    assert pre20_p2_actions == 0 and pre20_p2_state_obs == 0, (
        f"Expected pre20_P2 == 0, got act={pre20_p2_actions}, state={pre20_p2_state_obs}"
    )
    assert sub_brf_p2_actions == 0 and sub_brf_p2_state_obs == 0, (
        f"Expected sub_brf_farm_p2 == 0, got act={sub_brf_p2_actions}, state={sub_brf_p2_state_obs}"
    )
    assert reserve_sub_brf_p2_actions == 0, (
        f"Expected reserve_sub_brf_p2_actions == 0, got {reserve_sub_brf_p2_actions}"
    )


if __name__ == "__main__":
    test_offside_sim_hash_bit_exact()
    test_forbid_subbrf_farm_p2_masks_split_and_brf_40_preserved()
    test_farm_s8_flagship_vs_dfa_ref_20g_zero_pre20_and_subbrf_p2()
    print("ALL STAGE-9.0A RUST FORBID_SUBBRF_FARM_P2 TESTS PASSED!")
