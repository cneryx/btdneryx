"""
Priority #3 observation wiring verification suite (`V4_OBS_DIM = 1066`, `V5_OBS_DIM = 1102`):
  1. Verifies all exported `btdb_env` Priority #3 constants and exact `sim_hash` parity.
  2. Verifies bit-for-bit equality between GPU compact-P1 reconstructed obs and Rust full-P1 obs
     for BOTH V4 (`1066`, compact `36`) and V5 (`1102`, compact `46`) on live asymmetric games
     with Lead bloons (AI & Sent), Farm buys/sells, and bloon sends (plus `v5_obs_to_v4_obs` parity!).
  3. Verifies exact `0.00e+00` logit & value parity when zero-pad loading real legacy `994`-dim V4
     checkpoints (`v4_macro_v1`, `s2_stage2_unlocked`) and legacy `1030`-dim V5 checkpoint
     (`v5_3c_sparring`) with non-zero tail features (and non-zero V5 strategy latent `z`!).
  4. Verifies `build_sim2real_obs_mask` (V4) and `build_v5_sim2real_obs_mask` (V5) unmask all 72
     new screen-legal tail indices while keeping `opp.cash` (16), `opp.eco` (17), and privileged
     indices masked (`0.0`).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import btdb_env
from rl.train_spatial import (
    OBS_EXTRA_DIM,
    OBS_EXTRA_ECON_DIM,
    OBS_EXTRA_LEAD_FRAC_DIM,
    OBS_GLOBAL_DIM,
    SPATIAL_NUM_TYPES,
    V4_BASE_OBS_DIM,
    V4_EXTRA_ECON_START,
    V4_EXTRA_LEAD_FRAC_START,
    V4_OBS_DIM,
    V4_P1_COMPACT_DIM,
    SpatialDFAGruPolicy,
    _adapt_spatial_state_dict,
    _make_v4_swap_cols,
    apply_sim2real_obs_mask as apply_v4_sim2real,
    build_sim2real_obs_mask as build_v4_sim2real_mask,
    load_spatial_model,
    reconstruct_v4_p1_from_compact,
    resolve_v4_rush_lock_indices,
    save_spatial_checkpoint,
)
from rl.train_v5 import (
    V5_BASE_OBS_DIM,
    V5_EXTRA_ECON_START,
    V5_EXTRA_LEAD_FRAC_START,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_P1_COMPACT_DIM,
    V5DFAGruPolicy,
    _adapt_v5_state_dict,
    _make_v5_swap_cols,
    apply_sim2real_obs_mask as apply_v5_sim2real,
    build_sim2real_obs_mask as build_v5_sim2real_mask,
    load_v5_model,
    make_strategy_z_tensor,
    reconstruct_v5_p1_from_compact,
    v5_obs_to_v4_obs,
)

EXPECTED_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"
EXPECTED_PHYSICS_VER = "btdb-sim-v2026.5-parity"

LEGACY_V4_MACRO_V1 = ROOT / "checkpoints_macro_v1" / "v4_macro_v1" / "spatial_latest.pt"
LEGACY_V4_S2_UNLOCKED = (
    ROOT / "checkpoints_v4_rushlock" / "exploiter_targets" / "s2_stage2_unlocked" / "target_s2_stage2_unlocked.pt"
)
LEGACY_V5_3C_SPARRING = ROOT / "checkpoints_phase3c" / "v5_3c_sparring" / "latest.pt"


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    return (arr_u16.astype(np.uint32) << 16).view(np.float32)


def test_1_constants_and_sim_hash_parity() -> None:
    assert str(btdb_env.sim_hash()) == EXPECTED_SIM_HASH
    assert str(btdb_env.SIM_PHYSICS_VERSION) == EXPECTED_PHYSICS_VER

    assert int(btdb_env.V4_BASE_OBS_DIM) == 994 and V4_BASE_OBS_DIM == 994
    assert int(btdb_env.V4_OBS_DIM) == 1066 and V4_OBS_DIM == 1066
    assert int(btdb_env.V4_EXTRA_LEAD_FRAC_START) == 994 and V4_EXTRA_LEAD_FRAC_START == 994
    assert int(btdb_env.V4_EXTRA_ECON_START) == 1058 and V4_EXTRA_ECON_START == 1058
    assert int(btdb_env.V4_P1_COMPACT_DIM) == 36 and V4_P1_COMPACT_DIM == 36

    assert int(btdb_env.V5_BASE_OBS_DIM) == 1030 and V5_BASE_OBS_DIM == 1030
    assert int(btdb_env.V5_OBS_DIM) == 1102 and V5_OBS_DIM == 1102
    assert int(btdb_env.V5_EXTRA_LEAD_FRAC_START) == 1030 and V5_EXTRA_LEAD_FRAC_START == 1030
    assert int(btdb_env.V5_EXTRA_ECON_START) == 1094 and V5_EXTRA_ECON_START == 1094
    assert int(btdb_env.V5_P1_COMPACT_DIM) == 46 and V5_P1_COMPACT_DIM == 46

    assert int(btdb_env.OBS_EXTRA_LEAD_FRAC_DIM) == 64 and OBS_EXTRA_LEAD_FRAC_DIM == 64
    assert int(btdb_env.OBS_EXTRA_ECON_DIM) == 8 and OBS_EXTRA_ECON_DIM == 8
    assert int(btdb_env.OBS_EXTRA_DIM) == 72 and OBS_EXTRA_DIM == 72
    print("[PASS] test_1_constants_and_sim_hash_parity")


def test_2_gpu_compact_p1_bit_exact_v4_and_v5_with_leads_farms_sells_sends() -> None:
    """
    Plays live asymmetric R10+ games where:
      - P0 places Farms, upgrades Farms, sells a Farm, and sends SpacedLeads (action 28 in V4 / 33 in V5)
      - P1 places a different number of Farms, upgrades, sells on a different tick, and sends SpacedBlacks/Leads
      - Round 10 AI Lead bloons AND Sent Lead bloons populate per-bucket `lead_frac`
    Verifies BIT-FOR-BIT (`uint16` exact) equality between GPU compact-P1 reconstruction and
    Rust full-P1 extraction for BOTH V4 (`1066`, compact `36`) and V5 (`1102`, compact `46`),
    plus `v5_obs_to_v4_obs` bit-exact parity against Rust V4 obs!
    """
    dev = _device()
    N = 20
    maps = [str(ROOT / "data" / "maps" / "offside.toml")]
    data_dir = str(ROOT / "data")
    _, rush_pairs = resolve_v4_rush_lock_indices(data_dir)
    send_lead_v4 = dict(rush_pairs)["SendSpacedLeads"]

    # ---- V4 (1066 full vs 36 compact) with drill_mix=True (R1 + R11 + R17 + R21) ----
    env_v4 = btdb_env.VecOffsideEnv(data_dir, N, 6, 20000, 0, 0.0, True, maps, 0, True, False, 1337)
    o0 = np.empty((N, V4_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((N, SPATIAL_NUM_TYPES), dtype=np.bool_)
    o1_full = np.empty((N, V4_OBS_DIM), dtype=np.uint16)
    o1_comp = np.empty((N, V4_P1_COMPACT_DIM), dtype=np.uint16)
    tm1 = np.empty((N, SPATIAL_NUM_TYPES), dtype=np.bool_)
    cb0 = np.empty((N, 3, int(btdb_env.SPATIAL_WORDS)), dtype=np.uint64)
    cb1 = np.empty((N, 3, int(btdb_env.SPATIAL_WORDS)), dtype=np.uint64)
    rew = np.empty((N,), dtype=np.float32)
    done = np.empty((N,), dtype=np.float32)
    rnd = np.empty((N,), dtype=np.int32)
    win = np.empty((N,), dtype=np.int32)

    env_v4.reset_spatial_into_bf16(
        o0, tm0, cb0, obs_p1=o1_full, type_mask_p1=tm1, coarse_bits_p1=cb1
    )
    swap_v4 = _make_v4_swap_cols(dev)

    # V4 action types: 2=PlaceFarm, 6=UpgFarmP1, 10=SellFarm, 28=SendSpacedLeads (send_idx=10 -> 18+10=28), 25=SendGroupedGreens
    saw_v4_lead_frac = False
    saw_v4_farm_inc_liq = False
    saw_v4_farm_sell = False
    saw_v4_send_spend = False
    saw_v4_asym_econ = False

    def _first_legal_cell(cb_row: np.ndarray, slot: int) -> int:
        for w_i in range(cb_row.shape[1]):
            w = int(cb_row[slot, w_i])
            if w != 0:
                bit = (w & -w).bit_length() - 1
                return w_i * 64 + bit
        return 0

    for step in range(45):
        at0 = np.zeros(N, dtype=np.int64)
        ac0 = np.zeros(N, dtype=np.int64)
        af0 = np.zeros(N, dtype=np.int64)
        at1 = np.zeros(N, dtype=np.int64)
        ac1 = np.zeros(N, dtype=np.int64)
        af1 = np.zeros(N, dtype=np.int64)

        for i in range(N):
            # Asymmetric scripted actions: P0 places 2 farms, upgrades, sells 1 at step 18, spams SpacedLeads
            if step in (1, 4) and tm0[i, 2]:
                at0[i] = 2
                ac0[i] = _first_legal_cell(cb0[i], 1)
                fb = int(
                    env_v4.get_spatial_fine_bits(
                        0, np.array([i], dtype=np.int64), np.array([1], dtype=np.int64), np.array([ac0[i]], dtype=np.int64)
                    )[0]
                )
                af0[i] = (fb & -fb).bit_length() - 1 if fb else 0
            elif step == 7 and tm0[i, 6]:
                at0[i] = 6
            elif step == 18 and tm0[i, 10]:
                at0[i] = 10
            elif step >= 2 and (step % 3 == 0) and tm0[i, send_lead_v4]:
                at0[i] = send_lead_v4

            # P1 places 1 farm, sells at step 25, sends SpacedLeads / GroupedGreens
            if step == 2 and tm1[i, 2]:
                at1[i] = 2
                ac1[i] = _first_legal_cell(cb1[i], 1)
                fb = int(
                    env_v4.get_spatial_fine_bits(
                        1, np.array([i], dtype=np.int64), np.array([1], dtype=np.int64), np.array([ac1[i]], dtype=np.int64)
                    )[0]
                )
                af1[i] = (fb & -fb).bit_length() - 1 if fb else 0
            elif step == 25 and tm1[i, 10]:
                at1[i] = 10
            elif step >= 3 and (step % 4 == 1) and tm1[i, send_lead_v4]:
                at1[i] = send_lead_v4
            elif step >= 4 and (step % 5 == 0) and tm1[i, 25]:
                at1[i] = 25

        env_v4.step_spatial_into_bf16(
            at0, ac0, af0, at1, ac1, af1,
            o0, tm0, cb0, rew, done, rnd, win,
            obs_p1=o1_full, type_mask_p1=tm1, coarse_bits_p1=cb1,
        )
        env_v4.extract_obs_spatial_into_bf16(
            o0, tm0, None, obs_p1=o1_comp, type_mask_p1=tm1, coarse_bits_p1=None
        )

        o0_g = torch.from_numpy(o0).view(torch.bfloat16).to(dev)
        o1_c_g = torch.from_numpy(o1_comp).view(torch.bfloat16).to(dev)
        o1_rec = reconstruct_v4_p1_from_compact(o0_g, o1_c_g, swap_v4)
        o1_rec_u16 = o1_rec.view(torch.uint16).cpu().numpy()
        assert np.array_equal(o1_full, o1_rec_u16), f"V4 step {step}: compact->full P1 mismatch!"

        f0 = _bf16_u16_to_f32(o0)
        f1 = _bf16_u16_to_f32(o1_full)
        if np.any(f0[:, V4_EXTRA_LEAD_FRAC_START:V4_EXTRA_ECON_START] > 0.0):
            saw_v4_lead_frac = True
        econ0 = f0[:, V4_EXTRA_ECON_START:V4_OBS_DIM]
        econ1 = f1[:, V4_EXTRA_ECON_START:V4_OBS_DIM]
        if np.any(econ0[:, 0] > 0.0) and np.any(econ0[:, 1] > 0.0) and np.any(econ0[:, 6] > 0.0) and np.any(econ0[:, 7] > 0.0):
            saw_v4_farm_inc_liq = True
        if np.any(econ0[:, 2] > 0.0) or np.any(econ1[:, 2] > 0.0):
            saw_v4_farm_sell = True
        if np.any(econ0[:, 4] > 0.0) and np.any(econ1[:, 4] > 0.0):
            saw_v4_send_spend = True
        if np.any(np.abs(econ0 - econ1) > 1e-4):
            saw_v4_asym_econ = True

    assert saw_v4_lead_frac, "Expected non-zero lead_frac during R10+ V4 test"
    assert saw_v4_farm_inc_liq, "Expected non-zero farm income & sell liquidity scalars in V4 test"
    assert saw_v4_farm_sell, "Expected non-zero opp_farm_sold_last_3s in V4 test"
    assert saw_v4_send_spend, "Expected non-zero opp_visible_send_spend_last_6s in V4 test"
    assert saw_v4_asym_econ, "Expected asymmetric P0 vs P1 econ scalars in V4 test"

    # ---- V5 (1102 full vs 46 compact) + v5_obs_to_v4_obs parity ----
    env_v5 = btdb_env.VecOffsideEnv(data_dir, N, 6, 20000, 0, 0.0, True, maps, 0, True, False, 2026)
    v5_o0 = np.empty((N, V5_OBS_DIM), dtype=np.uint16)
    v5_tm0 = np.empty((N, V5_NUM_TYPES), dtype=np.bool_)
    v5_pm0 = np.empty((N, V5_NUM_PTR_TYPES), dtype=np.uint32)
    v5_c0 = np.empty((N, 3, 2), dtype=np.uint64)
    v5_o1_full = np.empty((N, V5_OBS_DIM), dtype=np.uint16)
    v5_o1_comp = np.empty((N, V5_P1_COMPACT_DIM), dtype=np.uint16)
    v5_tm1 = np.empty((N, V5_NUM_TYPES), dtype=np.bool_)
    v5_pm1 = np.empty((N, V5_NUM_PTR_TYPES), dtype=np.uint32)
    v5_c1 = np.empty((N, 3, 2), dtype=np.uint64)
    aw0 = np.ones((N,), dtype=np.uint8)
    dt0 = np.ones((N,), dtype=np.uint8)
    aw1 = np.ones((N,), dtype=np.uint8)
    dt1 = np.ones((N,), dtype=np.uint8)

    env_v5.reset_v5_into_bf16(
        v5_o0, v5_tm0, v5_pm0, place_mode="oracle_ptr", cand_bits_p0=v5_c0,
        obs_p1=v5_o1_full, type_mask_p1=v5_tm1, ptr_mask_p1=v5_pm1, cand_bits_p1=v5_c1,
    )
    v4_sw5, tail_sw5 = _make_v5_swap_cols(dev)
    send_lead_v5 = list(btdb_env.V5_ACTION_NAMES).index("SendSpacedLeads")
    sell_farm_v5 = list(btdb_env.V5_ACTION_NAMES).index("Sell")  # pointer verb
    place_farm_v5 = list(btdb_env.V5_ACTION_NAMES).index("PlaceFarm")
    upg_farm_v5 = list(btdb_env.V5_ACTION_NAMES).index("UpgradeP1")
    ptr_start = int(btdb_env.V5_PTR_TYPE_START)

    saw_v5_lead_frac = False
    saw_v5_farm_sell = False
    saw_v5_send_spend = False
    saw_v5_asym_econ = False

    def _first_bit_u32(mask: int) -> int:
        return (mask & -mask).bit_length() - 1 if mask else 0

    def _first_cand_u64x2(bits2: np.ndarray) -> int:
        w0 = int(bits2[0])
        if w0:
            return (w0 & -w0).bit_length() - 1
        w1 = int(bits2[1])
        if w1:
            return 64 + ((w1 & -w1).bit_length() - 1)
        return 0

    def _first_farm_slot(obs_row_f32: np.ndarray, ptr_mask: int) -> int:
        for s in range(24):
            if (ptr_mask & (1 << s)) and obs_row_f32[220 + s * 12 + 2] > 0.5:
                return s
        return -1

    for step in range(45):
        f0_cur = _bf16_u16_to_f32(v5_o0)
        f1_cur = _bf16_u16_to_f32(v5_o1_full)
        a0 = np.zeros(N, dtype=np.int64)
        x0 = np.zeros(N, dtype=np.int64)
        a1 = np.zeros(N, dtype=np.int64)
        x1 = np.zeros(N, dtype=np.int64)
        z = np.zeros(N, dtype=np.int64)

        for i in range(N):
            if step in (1, 4) and v5_tm0[i, place_farm_v5]:
                a0[i] = place_farm_v5
                x0[i] = _first_cand_u64x2(v5_c0[i, 1])
            elif step == 7 and v5_tm0[i, upg_farm_v5]:
                fs = _first_farm_slot(f0_cur[i], int(v5_pm0[i, upg_farm_v5 - ptr_start]))
                if fs >= 0:
                    a0[i] = upg_farm_v5
                    x0[i] = fs
            elif step == 18 and v5_tm0[i, sell_farm_v5]:
                fs = _first_farm_slot(f0_cur[i], int(v5_pm0[i, sell_farm_v5 - ptr_start]))
                if fs >= 0:
                    a0[i] = sell_farm_v5
                    x0[i] = fs
            elif step >= 2 and (step % 3 == 0) and v5_tm0[i, send_lead_v5]:
                a0[i] = send_lead_v5

            if step == 2 and v5_tm1[i, place_farm_v5]:
                a1[i] = place_farm_v5
                x1[i] = _first_cand_u64x2(v5_c1[i, 1])
            elif step == 25 and v5_tm1[i, sell_farm_v5]:
                fs = _first_farm_slot(f1_cur[i], int(v5_pm1[i, sell_farm_v5 - ptr_start]))
                if fs >= 0:
                    a1[i] = sell_farm_v5
                    x1[i] = fs
            elif step >= 3 and (step % 4 == 1) and v5_tm1[i, send_lead_v5]:
                a1[i] = send_lead_v5

        env_v5.step_v5_into_bf16(
            a0, x0, z, a1, x1, z,
            v5_o0, v5_tm0, v5_pm0, rew, done, rnd, win, aw0, dt0,
            place_mode="oracle_ptr", cand_bits_p0=v5_c0,
            obs_p1=v5_o1_full, type_mask_p1=v5_tm1, ptr_mask_p1=v5_pm1, cand_bits_p1=v5_c1,
            awake_p1=aw1, dt_p1=dt1,
        )
        env_v5.extract_obs_v5_into_bf16(
            v5_o0, v5_tm0, v5_pm0, place_mode="oracle_ptr", cand_bits_p0=v5_c0,
            obs_p1=v5_o1_comp, type_mask_p1=v5_tm1, ptr_mask_p1=v5_pm1, cand_bits_p1=v5_c1,
        )

        o0_g = torch.from_numpy(v5_o0).view(torch.bfloat16).to(dev)
        o1_c_g = torch.from_numpy(v5_o1_comp).view(torch.bfloat16).to(dev)
        o1_rec = reconstruct_v5_p1_from_compact(o0_g, o1_c_g, v4_sw5, tail_sw5)
        o1_rec_u16 = o1_rec.view(torch.uint16).cpu().numpy()
        assert np.array_equal(v5_o1_full, o1_rec_u16), f"V5 step {step}: compact->full P1 mismatch!"

        # Also verify `v5_obs_to_v4_obs` (both numpy and torch) matches Rust V4 extraction BIT-FOR-BIT!
        if step in (10, 20, 35):
            v4_ref0 = np.empty((N, V4_OBS_DIM), dtype=np.uint16)
            v4_ref1 = np.empty((N, V4_OBS_DIM), dtype=np.uint16)
            v4_tm0 = np.empty((N, SPATIAL_NUM_TYPES), dtype=np.bool_)
            v4_tm1 = np.empty((N, SPATIAL_NUM_TYPES), dtype=np.bool_)
            env_v5.extract_obs_spatial_into_bf16(v4_ref0, v4_tm0, None, obs_p1=v4_ref1, type_mask_p1=v4_tm1)
            assert np.array_equal(v5_obs_to_v4_obs(v5_o0), v4_ref0), f"step {step}: v5_obs_to_v4_obs P0 np mismatch!"
            assert np.array_equal(v5_obs_to_v4_obs(v5_o1_full), v4_ref1), f"step {step}: v5_obs_to_v4_obs P1 np mismatch!"
            t_v4 = v5_obs_to_v4_obs(o0_g).view(torch.uint16).cpu().numpy()
            assert np.array_equal(t_v4, v4_ref0), f"step {step}: v5_obs_to_v4_obs P0 torch mismatch!"

        f0 = _bf16_u16_to_f32(v5_o0)
        f1 = _bf16_u16_to_f32(v5_o1_full)
        if np.any(f0[:, V5_EXTRA_LEAD_FRAC_START:V5_EXTRA_ECON_START] > 0.0):
            saw_v5_lead_frac = True
        econ0 = f0[:, V5_EXTRA_ECON_START:V5_OBS_DIM]
        econ1 = f1[:, V5_EXTRA_ECON_START:V5_OBS_DIM]
        if np.any(econ0[:, 2] > 0.0) or np.any(econ1[:, 2] > 0.0):
            saw_v5_farm_sell = True
        if np.any(econ0[:, 4] > 0.0) and np.any(econ1[:, 4] > 0.0):
            saw_v5_send_spend = True
        if np.any(np.abs(econ0 - econ1) > 1e-4):
            saw_v5_asym_econ = True

    assert saw_v5_lead_frac, "Expected non-zero lead_frac during R10+ V5 test"
    assert saw_v5_farm_sell, "Expected non-zero opp_farm_sold_last_3s in V5 test"
    assert saw_v5_send_spend, "Expected non-zero opp_visible_send_spend_last_6s in V5 test"
    assert saw_v5_asym_econ, "Expected asymmetric P0 vs P1 econ scalars in V5 test"
    print("[PASS] test_2_gpu_compact_p1_bit_exact_v4_and_v5_with_leads_farms_sells_sends")


@torch.no_grad()
def test_3_zero_pad_legacy_checkpoint_exact_logit_parity() -> None:
    """
    Verifies EXACT `0.00e+00` logit & value parity when zero-pad loading:
      - Real legacy 994-dim V4 checkpoints (`v4_macro_v1`, `s2_stage2_unlocked`) into 1066-dim
      - Synthetic legacy 802-dim V4 checkpoint into 1066-dim
      - Real legacy 1030-dim V5 checkpoint (`v5_3c_sparring`) into 1102-dim (both `z=None` and `z!=0`!)
    """
    dev = torch.device("cpu")  # fp32 on CPU gives deterministic exact 0.00e+00 arithmetic
    torch.manual_seed(2026)

    # 3a. Real legacy 994-dim V4 checkpoints -> 1066-dim
    v4_ckpts = [p for p in (LEGACY_V4_MACRO_V1, LEGACY_V4_S2_UNLOCKED) if p.exists()]
    assert len(v4_ckpts) >= 1, f"Expected at least one legacy V4 checkpoint at {LEGACY_V4_MACRO_V1} or {LEGACY_V4_S2_UNLOCKED}"
    for ck_path in v4_ckpts:
        raw_ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
        old_obs = int(raw_ck.get("obs_dim", 994))
        assert old_obs == 994, f"Expected legacy 994-dim V4 ckpt at {ck_path}, got {old_obs}"

        m_old, _ = load_spatial_model(
            str(ck_path), dev, target_obs_dim=old_obs, expected_sim_hash="", allow_hash_mismatch=True
        )
        m_new, _ = load_spatial_model(
            str(ck_path), dev, target_obs_dim=V4_OBS_DIM, expected_sim_hash="", allow_hash_mismatch=True
        )
        m_old.eval()
        m_new.eval()
        assert m_old.obs_dim == 994 and m_new.obs_dim == 1066

        B = 8
        obs_old = torch.randn(B, old_obs, dtype=torch.float32)
        # Put large non-zero values in the 72 new tail columns to prove weights are exact 0.0!
        obs_new = torch.cat((obs_old, torch.randn(B, V4_OBS_DIM - old_obs) * 10.0), dim=1)
        h0 = torch.randn(1, B, m_old.gru_dim, dtype=torch.float32)

        tl_old, ho_old, hn_old = m_old.forward_trunk_step_actor_only(obs_old, h0)
        tl_new, ho_new, hn_new = m_new.forward_trunk_step_actor_only(obs_new, h0)
        logit_diff = (tl_new - tl_old).abs().max().item()
        h_diff = (hn_new - hn_old).abs().max().item()
        assert logit_diff == 0.0, f"V4 {ck_path.name} actor logit drift: {logit_diff:.3e}"
        assert h_diff == 0.0, f"V4 {ck_path.name} actor GRU drift: {h_diff:.3e}"

        if m_old.has_separate_critic:
            hc0 = torch.randn(1, B, m_old.gru_dim, dtype=torch.float32)
            v_old, hcn_old = m_old.forward_critic_step(obs_old, hc0)
            v_new, hcn_new = m_new.forward_critic_step(obs_new, hc0)
            v_diff = (v_new - v_old).abs().max().item()
            assert v_diff == 0.0, f"V4 {ck_path.name} critic drift: {v_diff:.3e}"
        print(f"  [V4 994->1066] {ck_path.parent.name}/{ck_path.name}: logit_diff={logit_diff:.2e}")

    # 3b. Synthetic 802-dim V4 checkpoint -> 1066-dim
    m_802 = SpatialDFAGruPolicy(obs_dim=802, critic_arch="separate_gru", vf_loss="bce").to(dev).eval()
    with tempfile.TemporaryDirectory() as tmpdir:
        p802 = Path(tmpdir) / "legacy_802.pt"
        save_spatial_checkpoint(
            str(p802), m_802, torch.optim.SGD(m_802.parameters(), lr=1e-3), 1,
            extra={"sim2real": True}, sim_hash=EXPECTED_SIM_HASH,
        )
        m_1066, _ = load_spatial_model(str(p802), dev, target_obs_dim=V4_OBS_DIM)
        m_1066.eval()
        assert m_1066.obs_dim == 1066
        obs_802 = torch.randn(4, 802)
        obs_1066 = torch.cat((obs_802, torch.randn(4, 1066 - 802) * 5.0), dim=1)
        h0 = torch.randn(1, 4, m_802.gru_dim)
        hc0 = torch.randn(1, 4, m_802.gru_dim)
        tl_802, _, _ = m_802.forward_trunk_step_actor_only(obs_802, h0)
        tl_1066, _, _ = m_1066.forward_trunk_step_actor_only(obs_1066, h0)
        v_802, _ = m_802.forward_critic_step(obs_802, hc0)
        v_1066, _ = m_1066.forward_critic_step(obs_1066, hc0)
        assert (tl_1066 - tl_802).abs().max().item() == 0.0
        assert (v_1066 - v_802).abs().max().item() == 0.0

    # 3c. Real legacy 1030-dim V5 checkpoint (`v5_3c_sparring`) -> 1102-dim (with z=None AND z!=0!)
    assert LEGACY_V5_3C_SPARRING.exists(), f"Missing legacy V5 ckpt: {LEGACY_V5_3C_SPARRING}"
    raw_v5 = torch.load(str(LEGACY_V5_3C_SPARRING), map_location="cpu", weights_only=False)
    old_v5_obs = int(raw_v5.get("obs_dim", 1030))
    assert old_v5_obs == 1030, f"Expected legacy 1030-dim V5 ckpt, got {old_v5_obs}"

    m5_old, _ = load_v5_model(
        str(LEGACY_V5_3C_SPARRING), dev, target_obs_dim=old_v5_obs, expected_sim_hash="", allow_hash_mismatch=True
    )
    m5_new, _ = load_v5_model(
        str(LEGACY_V5_3C_SPARRING), dev, target_obs_dim=V5_OBS_DIM, expected_sim_hash="", allow_hash_mismatch=True
    )
    m5_old.eval()
    m5_new.eval()
    assert m5_old.obs_dim == 1030 and m5_new.obs_dim == 1102

    B = 8
    obs5_old = torch.randn(B, old_v5_obs, dtype=torch.float32)
    obs5_new = torch.cat((obs5_old, torch.randn(B, V5_OBS_DIM - old_v5_obs) * 10.0), dim=1)
    h5 = torch.randn(1, B, m5_old.gru_dim, dtype=torch.float32)
    hc5 = torch.randn(1, B, m5_old.gru_dim, dtype=torch.float32)

    for role in ("", "uncond", "rush", "farm", "macro"):
        z_t = make_strategy_z_tensor(role, B, m5_old.z_dim, dev, torch.float32) if role else None
        tl_o, ho_o, hn_o = m5_old.forward_actor_step(obs5_old, h5, z=z_t)
        tl_n, ho_n, hn_n = m5_new.forward_actor_step(obs5_new, h5, z=z_t)
        v_o, hcn_o = m5_old.forward_critic_step(obs5_old, hc5, z=z_t)
        v_n, hcn_n = m5_new.forward_critic_step(obs5_new, hc5, z=z_t)
        assert (tl_n - tl_o).abs().max().item() == 0.0, f"V5 z={role!r} actor logit drift!"
        assert (hn_n - hn_o).abs().max().item() == 0.0, f"V5 z={role!r} actor GRU drift!"
        assert (v_n - v_o).abs().max().item() == 0.0, f"V5 z={role!r} critic drift!"
        assert (hcn_n - hcn_o).abs().max().item() == 0.0, f"V5 z={role!r} critic GRU drift!"
    print("  [V5 1030->1102] v5_3c_sparring/latest.pt: logit_diff=0.00e+00 across z in (None, uncond, rush, farm, macro)")
    print("[PASS] test_3_zero_pad_legacy_checkpoint_exact_logit_parity")


def test_4_sim2real_masks_unmask_priority3_tail_and_keep_privileged_masked() -> None:
    dev = _device()

    # V4 mask (1066)
    m4 = build_v4_sim2real_mask(V4_OBS_DIM, dev, torch.float32)
    assert m4.shape == (1066,)
    for idx in (3, 4, 16, 17, 27):
        assert m4[idx].item() == 0.0, f"V4 sim2real must mask idx {idx}"
    for s in range(24):
        base = 508 + s * 12
        for off in (8, 10, 11):
            assert m4[base + off].item() == 0.0, f"V4 sim2real must mask opp tower slot {s}+{off}"
    # ALL 72 new V4 screen-legal tail dims [994..1066) MUST be unmasked (1.0)!
    assert torch.all(m4[V4_EXTRA_LEAD_FRAC_START:V4_OBS_DIM] == 1.0), (
        f"V4 sim2real accidentally masked Priority #3 tail indices: "
        f"{torch.nonzero(m4[V4_EXTRA_LEAD_FRAC_START:V4_OBS_DIM] != 1.0).flatten().tolist()}"
    )
    # Verify Ace plane_y preservation on V4 apply_sim2real
    obs4 = torch.ones((2, V4_OBS_DIM), dtype=torch.float32, device=dev)
    obs4[0, 508 + 3] = 1.0  # slot 0 is Ace
    obs4[0, 508 + 10] = 0.75
    obs4[1, 508 + 3] = 0.0  # slot 0 is Farm
    obs4[1, 508 + 10] = 0.75
    out4 = apply_v4_sim2real(obs4, m4)
    assert out4[0, 508 + 10].item() == 0.75 and out4[1, 508 + 10].item() == 0.0
    assert out4[0, 16].item() == 0.0 and out4[0, 17].item() == 0.0
    assert torch.all(out4[:, V4_EXTRA_LEAD_FRAC_START:V4_OBS_DIM] == 1.0)

    # V5 mask (1102)
    m5 = build_v5_sim2real_mask(V5_OBS_DIM, dev, torch.float32)
    assert m5.shape == (1102,)
    priv_tail = tuple(int(x) for x in btdb_env.V5_SIM2REAL_PRIVILEGED_TAIL_INDICES)
    assert priv_tail == (1004, 1005, 1006, 1007, 1008, 1025)
    for idx in (3, 4, 16, 17, 27) + priv_tail:
        assert m5[idx].item() == 0.0, f"V5 sim2real must mask idx {idx}"
    for s in range(24):
        base = 508 + s * 12
        for off in (8, 10, 11):
            assert m5[base + off].item() == 0.0
    # Own private intent [994..1004) stays unmasked
    assert torch.all(m5[994:1004] == 1.0)
    # ALL 72 new V5 screen-legal tail dims [1030..1102) MUST be unmasked (1.0)!
    assert torch.all(m5[V5_EXTRA_LEAD_FRAC_START:V5_OBS_DIM] == 1.0), (
        f"V5 sim2real accidentally masked Priority #3 tail indices: "
        f"{torch.nonzero(m5[V5_EXTRA_LEAD_FRAC_START:V5_OBS_DIM] != 1.0).flatten().tolist()}"
    )
    obs5 = torch.ones((2, V5_OBS_DIM), dtype=torch.float32, device=dev)
    out5 = apply_v5_sim2real(obs5, m5)
    assert out5[0, 16].item() == 0.0 and out5[0, 17].item() == 0.0
    for idx in priv_tail:
        assert out5[0, idx].item() == 0.0
    assert torch.all(out5[:, V5_EXTRA_LEAD_FRAC_START:V5_OBS_DIM] == 1.0)
    print("[PASS] test_4_sim2real_masks_unmask_priority3_tail_and_keep_privileged_masked")


def main() -> None:
    test_1_constants_and_sim_hash_parity()
    test_2_gpu_compact_p1_bit_exact_v4_and_v5_with_leads_farms_sells_sends()
    test_3_zero_pad_legacy_checkpoint_exact_logit_parity()
    test_4_sim2real_masks_unmask_priority3_tail_and_keep_privileged_masked()
    print("[ALL PASS] test_priority3_obs_wiring.py")


if __name__ == "__main__":
    main()
