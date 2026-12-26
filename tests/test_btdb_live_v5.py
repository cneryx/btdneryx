"""
CPU-only verification suite for `btdb_live/` V5 `1102`-dim `oracle_ptr` + `deploy_minimax` adapter.

Verifies:
  1. Exact `1102`-dim obs layout parity against `btdb_env.V5_OBS_DIM`, `V5_NUM_TYPES == 52`,
     and `rl.train_v5.build_sim2real_obs_mask` (zero NaNs, finite bounds, exact `ai`/`sent`
     split histograms, `64`-dim `lead_frac`, `8`-dim screen-legal econ summary with
     `opp_farm_sold_last_3s/10s` & `opp_visible_send_spend_last_6s`, exact `GroupedRainbows`
     send #24 legality at R13, `1.5s` target / `2.0s` Ace cooldowns, `--disable-reserve`
     masking `18..23`, and backwards-compatible legacy V2/V3 796-dim / 63-action tracker).
  2. Real CPU inference on BOTH:
       - `checkpoints_r12_qre_psro/psro/v5_psro_g1_s2/latest.pt` (`1102`-dim `r12_s2`)
       - `checkpoints_v5_nash_psro_r8/v5_randlock_anchor/latest.pt` (`1103`-dim `has_ep_locked_feature=True`)
     running 20 live-tick inference steps on `offside` AND OOD maps (`battle_park` and `marsh`),
     verifying valid decoded actions, GRU state continuity, and `Wait1/4/12` Semi-MDP cadence.
  3. `deploy_minimax` multi-checkpoint ensemble mode loading
     `logs/r12_qre_psro/psro/payoff_gen1_post_main_deploy_minimax.json` into `V5LiveAgent`
     and verifying empirical match-reset sampling matches `deploy_minimax.weights` (plus GRU
     hidden-state preservation within a match and clean re-sampling across match resets).
"""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

# Enforce CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import btdb_env
from rl.train_v5 import build_sim2real_obs_mask as rl_build_sim2real_obs_mask

from btdb_live.config import (
    BLOON_KIND_LEAD,
    NUM_ACTIONS,
    NUM_SENDS,
    OBS_DIM,
    V5_ACTION_NAMES,
    V5_EXTRA_ECON_START,
    V5_EXTRA_LEAD_FRAC_START,
    V5_NUM_PTR_TYPES,
    V5_NUM_SENDS,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_SEND_TYPE_START,
    load_specs,
)
from btdb_live.map_loader import load_map_profile
from btdb_live.state_tracker import (
    KIND_ACE,
    KIND_DART,
    KIND_FARM,
    LiveStateTracker,
    TrackedTower,
)
from btdb_live.v5_adapter import (
    V5LiveAgent,
    build_v5_live_masks,
    build_v5_live_obs,
    build_v5_sim2real_mask_np,
    load_deploy_minimax_spec,
    load_v5_oracle_table,
    sync_stable_tower_slots,
)
from btdb_live.vision import DetectedBloon, DetectedOppTower


CKPT_R12_S2 = ROOT / "checkpoints_r12_qre_psro" / "psro" / "v5_psro_g1_s2" / "latest.pt"
CKPT_RANDLOCK_1103 = ROOT / "checkpoints_v5_nash_psro_r8" / "v5_randlock_anchor" / "latest.pt"
ENSEMBLE_DEPLOY_MINIMAX = (
    ROOT / "logs" / "r12_qre_psro" / "psro" / "payoff_gen1_post_main_deploy_minimax.json"
)


def test_1_v5_obs_layout_mask_parity_and_grouped_rainbows() -> None:
    # 1. Exact constant parity against btdb_env
    assert V5_OBS_DIM == int(btdb_env.V5_OBS_DIM) == 1102
    assert V5_NUM_TYPES == int(btdb_env.V5_NUM_TYPES) == 52
    assert V5_NUM_PTR_TYPES == int(btdb_env.V5_NUM_PTR_TYPES) == 14
    assert V5_NUM_SENDS == 24
    assert len(V5_ACTION_NAMES) == 52
    assert tuple(V5_ACTION_NAMES) == tuple(str(x) for x in btdb_env.V5_ACTION_NAMES)
    assert V5_ACTION_NAMES[51] == "SendGroupedRainbows"

    # Legacy V2/V3 constants remain 100% untouched
    assert NUM_ACTIONS == 63
    assert NUM_SENDS == 23
    assert OBS_DIM == 796

    # 2. Exact bit-for-bit sim2real mask parity with rl.train_v5.build_sim2real_obs_mask
    rl_mask = rl_build_sim2real_obs_mask(V5_OBS_DIM, torch.device("cpu"), torch.float32).numpy()
    live_mask = build_v5_sim2real_mask_np(V5_OBS_DIM)
    assert np.array_equal(rl_mask, live_mask), "Live V5 sim2real mask diverged from rl.train_v5.build_sim2real_obs_mask!"

    # 3. Build rich asymmetric R13 state with own/opp towers, AI/Sent Lead bloons, farm sell & visible send spend
    specs = load_specs()
    assert len(specs.sends) == 23, "Legacy specs.sends must stay 23 for V2/V3 compatibility"
    assert len(specs.all_sends) == 24, "specs.all_sends must include all 24 sends"
    assert specs.all_sends[23].name == "GroupedRainbows"
    assert specs.all_sends[23].unlock_round == 13
    assert abs(specs.all_sends[23].cost - 550.0) < 1e-6

    offside_prof = load_map_profile("offside", legacy_offside=False)
    oracle = load_v5_oracle_table("offside")
    assert oracle.cand_feats.shape == (3, 128, 17)
    assert oracle.cand_xy.shape == (3, 128, 2)
    assert oracle.static_valid.shape == (3, 128)
    assert int(oracle.static_valid[0].sum()) > 0
    assert int(oracle.static_valid[1].sum()) > 0
    assert int(oracle.static_valid[2].sum()) > 0

    tracker = LiveStateTracker(specs, practice_mode=False, old_school=False, map_profile=offside_prof)
    tracker.round_num = 13
    tracker.time_s = 120.0
    tracker.round_start_time_s = 112.0
    tracker.cash = 1200.0
    tracker.eco = 650.0
    tracker.lives_p0 = 142
    tracker.lives_p1 = 130

    # Place Dart (slot 0), Farm (slot 1), Ace (slot 2); then remove slot 1 to test stable slot retention!
    t_dart = TrackedTower(1, KIND_DART, float(oracle.cand_xy[0, 0, 0]), float(oracle.cand_xy[0, 0, 1]), path1=4, path2=2, total_invested=2500.0, target_mode=0, obs_slot=0)
    t_ace = TrackedTower(2, KIND_ACE, float(oracle.cand_xy[2, 0, 0]), float(oracle.cand_xy[2, 0, 1]), path1=2, path2=3, total_invested=4200.0, ace_path=0, obs_slot=2)
    t_farm = TrackedTower(3, KIND_FARM, float(oracle.cand_xy[1, 0, 0]), float(oracle.cand_xy[1, 0, 1]), path1=2, path2=0, total_invested=2050.0, obs_slot=4)
    tracker.towers = [t_dart, t_ace, t_farm]
    slots = sync_stable_tower_slots(tracker.towers)
    assert slots[0] is t_dart and slots[1] is None and slots[2] is t_ace and slots[4] is t_farm

    # Opponent visible towers + farm sell history (2s ago & 8s ago) + visible send spend (3s ago)
    opp_farm_prev = DetectedOppTower(KIND_FARM, 80.0, 90.0, path1=2, path2=0)
    opp_ace_cur = DetectedOppTower(KIND_ACE, 200.0, 220.0, path1=2, path2=3)
    opp_farm_cur = DetectedOppTower(KIND_FARM, 150.0, 90.0, path1=1, path2=0)
    tracker.update_opp_towers([opp_farm_prev, opp_ace_cur, opp_farm_cur])
    tracker.advance_timers(2.0)  # time_s = 122.0
    tracker.update_opp_towers([opp_ace_cur, opp_farm_cur])  # opp_farm_prev disappeared -> logged as sell!
    tracker.record_opp_farm_sell(1500.0, time_s=115.0)      # 7s ago -> inside 10s window, outside 3s window
    tracker.record_opp_visible_send(specs.all_sends[23], time_s=119.5)  # 2.5s ago -> inside 6s window!

    # AI vs Sent split bloons including Leads!
    self_ai = [DetectedBloon(200.0, 200.0, 0.25, 4, BLOON_KIND_LEAD, 2.0, 1800.0)]
    self_sent = [DetectedBloon(150.0, 300.0, 0.50, 8, BLOON_KIND_LEAD, 1.0, 950.0, camo=True)]
    opp_ai = [DetectedBloon(220.0, 220.0, 0.12, 1, 4, 3.0, 2700.0)]  # Pinks
    opp_sent = [DetectedBloon(250.0, 400.0, 0.75, 12, BLOON_KIND_LEAD, 2.0, 1800.0)]

    obs = build_v5_live_obs(
        tracker,
        self_ai_bloons=self_ai,
        self_sent_bloons=self_sent,
        opp_ai_bloons=opp_ai,
        opp_sent_bloons=opp_sent,
        opp_towers=tracker.opp_towers,
        map_profile=offside_prof,
        slot_towers=slots,
    )
    assert obs.shape == (1102,) and obs.dtype == np.float32
    assert np.all(np.isfinite(obs)), "V5 live obs contains NaN or Inf!"

    # Verify privileged indices are strictly 0.0 (except opp Ace plane_y at 508 + 0*12 + 10 since opp_towers[0] is Ace!)
    for idx in (3, 4, 16, 17, 27, 1004, 1005, 1006, 1007, 1008, 1025):
        assert obs[idx] == 0.0, f"Privileged index {idx} must be 0.0, got {obs[idx]}"
    # Opp tower 0 is Ace -> plane_y (+10) preserved while +8 and +11 are 0.0
    assert obs[508 + 3] == 1.0
    assert obs[508 + 8] == 0.0 and obs[508 + 11] == 0.0
    assert abs(obs[508 + 10] - (220.0 / 640.0)) < 1e-5
    # Opp tower 1 is Farm -> +8, +10, +11 are 0.0
    assert obs[508 + 12 + 2] == 1.0
    assert obs[508 + 12 + 8] == 0.0 and obs[508 + 12 + 10] == 0.0 and obs[508 + 12 + 11] == 0.0

    # Verify AI vs Sent histogram separation: self_ai bucket 4 in [28..124), self_sent bucket 8 in [802..898)
    assert obs[28 + 4 * 6 + 1] > 0.0 and obs[28 + 8 * 6 + 1] == 0.0
    assert obs[802 + 8 * 6 + 1] > 0.0 and obs[802 + 4 * 6 + 1] == 0.0
    # Verify 64-dim lead_frac tail [1030..1094)
    assert abs(obs[V5_EXTRA_LEAD_FRAC_START + 4] - 1.0) < 1e-6       # self_ai bucket 4 = 100% Lead
    assert abs(obs[V5_EXTRA_LEAD_FRAC_START + 16 + 8] - 1.0) < 1e-6  # self_sent bucket 8 = 100% Lead
    assert obs[V5_EXTRA_LEAD_FRAC_START + 32 + 1] == 0.0             # opp_ai bucket 1 = 0% Lead (Pinks)
    assert abs(obs[V5_EXTRA_LEAD_FRAC_START + 48 + 12] - 1.0) < 1e-6 # opp_sent bucket 12 = 100% Lead
    # Verify 8-dim screen-legal econ summary [1094..1102)
    assert obs[V5_EXTRA_ECON_START + 0] > 0.0  # opp_visible_farm_income_per_round
    assert obs[V5_EXTRA_ECON_START + 1] > 0.0  # opp_visible_farm_sell_liquidity
    assert obs[V5_EXTRA_ECON_START + 2] > 0.0  # opp_farm_sold_last_3s
    assert obs[V5_EXTRA_ECON_START + 3] > obs[V5_EXTRA_ECON_START + 2] * 0.5  # opp_farm_sold_last_10s includes 7s-ago sell
    assert abs(obs[V5_EXTRA_ECON_START + 4] - (550.0 / 5000.0)) < 1e-5  # opp_visible_send_spend_last_6s
    assert obs[V5_EXTRA_ECON_START + 6] > 0.0  # own_farm_sell_liquidity
    assert obs[V5_EXTRA_ECON_START + 7] > 0.0  # own_farm_income_per_round

    # 4. Verify 52-type masks: GroupedRainbows (#24, type 51), disable_reserve (18..23), 1.5s target / 2.0s Ace cooldowns
    tmask, pmask, cmask = build_v5_live_masks(tracker, oracle, disable_reserve=True, slot_towers=slots)
    assert tmask.shape == (52,) and pmask.shape == (14, 24) and cmask.shape == (3, 128)
    assert bool(tmask[V5_SEND_TYPE_START + 23]) is True, "GroupedRainbows (type 51) must be legal at R13 with $1200!"
    assert not np.any(tmask[18:24]), "Reserve actions 18..23 must be masked when disable_reserve=True!"
    assert not np.any(pmask[12:14]), "Reserve pointer masks 12..13 must be empty when disable_reserve=True!"
    # Occupied candidate 0 for Dart/Farm/Ace must be masked out!
    assert bool(cmask[0, 0]) is False
    assert bool(cmask[1, 0]) is False
    assert bool(cmask[2, 0]) is False
    # Dart at slot 0 is First -> Last/Strong/Close legal, First NOT
    assert not pmask[3, 0] and pmask[4, 0] and pmask[5, 0] and pmask[6, 0]
    # Ace at slot 2 is Circle -> FigInf/Fig8 legal, Circle NOT
    assert not pmask[7, 2] and pmask[8, 2] and pmask[9, 2]

    # GroupedRainbows must be ILLEGAL at R12 (unlock_round = 13) AND when cash < $550 at R13
    tracker.round_num = 12
    tmask_r12, _, _ = build_v5_live_masks(tracker, oracle, disable_reserve=True, slot_towers=slots)
    assert bool(tmask_r12[51]) is False, "GroupedRainbows must be masked at R12!"
    tracker.round_num = 13
    tracker.cash = 500.0
    tmask_poor, _, _ = build_v5_live_masks(tracker, oracle, disable_reserve=True, slot_towers=slots)
    assert bool(tmask_poor[51]) is False, "GroupedRainbows ($550) must be masked at $500!"
    tracker.cash = 1200.0

    # Verify 1.5s target cooldown & 2.0s Ace path cooldown gating
    tracker.target_toggle_cd_s = 1.5
    tracker.ace_path_toggle_cd_s = 2.0
    tmask_cd, pmask_cd, _ = build_v5_live_masks(tracker, oracle, disable_reserve=True, slot_towers=slots)
    assert not np.any(tmask_cd[9:13]) and not np.any(pmask_cd[3:7]), "Target toggles must be gated during 1.5s cd"
    assert not np.any(tmask_cd[13:16]) and not np.any(pmask_cd[7:10]), "Ace path toggles must be gated during 2.0s cd"
    tracker.advance_timers(1.6)
    tmask_mid, _, _ = build_v5_live_masks(tracker, oracle, disable_reserve=True, slot_towers=slots)
    assert np.any(tmask_mid[9:13]), "Target toggles must unlock after 1.6s > 1.5s"
    assert not np.any(tmask_mid[13:16]), "Ace path toggles must stay gated at 1.6s < 2.0s"
    tracker.advance_timers(0.5)
    tmask_done, _, _ = build_v5_live_masks(tracker, oracle, disable_reserve=True, slot_towers=slots)
    assert np.any(tmask_done[13:16]), "Ace path toggles must unlock after 2.1s > 2.0s"

    # Legacy V2/V3 backwards compatibility smoke check
    legacy_obs = tracker.build_observation(np.zeros((96,), dtype=np.float32))
    legacy_mask = tracker.compute_action_mask()
    assert legacy_obs.shape == (796,) and legacy_mask.shape == (63,)
    print("[PASS] test_1_v5_obs_layout_mask_parity_and_grouped_rainbows")


def _run_20_tick_rollout(ckpt_path: Path, map_slug: str, expected_obs_dim: int) -> dict:
    assert ckpt_path.exists(), f"Missing checkpoint: {ckpt_path}"
    specs = load_specs()
    mprof = load_map_profile(map_slug, legacy_offside=False)
    agent = V5LiveAgent(
        ckpt_path=ckpt_path,
        map_slug=map_slug,
        device="cpu",
        deterministic=False,
        seed=12345,
        specs=specs,
    )
    assert agent.active_member.obs_dim == expected_obs_dim
    assert agent.device.type == "cpu"
    assert all(p.device.type == "cpu" for p in agent.active_member.model.parameters())
    assert agent.map_slug == map_slug

    tracker = LiveStateTracker(specs, practice_mode=False, old_school=False, map_profile=mprof)
    tracker.round_num = 6
    tracker.pregame_remaining_s = 0.0
    tracker.cash = 1400.0
    tracker.eco = 350.0

    wait_ticks_seen = set()
    actions_seen = []
    hx_norms = []

    for tick in range(20):
        tracker.advance_timers(0.25)
        tracker.cash += 50.0
        # Simulate live round progression & incoming sent bloon on tick 10 to exercise wake triggers
        if tick == 10:
            tracker.round_num = 7
        bloons_self_ai = [DetectedBloon(200.0, 200.0, min(0.95, 0.05 * tick), min(15, tick // 2), 2, 3.0, 2700.0)]
        bloons_self_sent = [DetectedBloon(180.0, 250.0, 0.20, 3, 4, 2.0, 1900.0)] if tick == 14 else []

        decoded, obs_np, tmask = agent.step_live(
            tracker,
            self_ai_bloons=bloons_self_ai,
            self_sent_bloons=bloons_self_sent,
            map_profile=mprof,
            respect_wait_cadence=True,
        )
        assert obs_np.shape == (1102,) and np.all(np.isfinite(obs_np))
        assert 0 <= decoded.act_type < 52
        assert decoded.wait_ticks >= 1
        assert 0.0 <= decoded.value_est <= 1.0
        if not decoded.sleeping:
            assert bool(tmask[decoded.act_type]), f"Decoded illegal action {decoded.act_name} on {map_slug}!"
            assert decoded.wait_ticks in (1, 4, 12), f"Unexpected wait_ticks={decoded.wait_ticks}"
            wait_ticks_seen.add(decoded.wait_ticks)
            if decoded.act_type in (3, 4, 5):
                assert decoded.oracle_cand_idx is not None and 0 <= decoded.oracle_cand_idx < 128
                assert decoded.tower_xy is not None
                cx, cy = decoded.tower_xy
                assert 0.0 <= cx <= 480.0 and 0.0 <= cy <= 640.0
            if 6 <= decoded.act_type <= 19:
                assert decoded.ptr_slot is not None and 0 <= decoded.ptr_slot < 24
            plan = agent.apply_decoded_action(decoded, tracker, map_profile=mprof)
            # Clear pending expectation immediately in synthetic rollout so subsequent ticks can keep acting
            tracker._pending = None
            assert isinstance(plan, dict) and "type" in plan
        actions_seen.append(decoded.format_short())
        assert agent.hx is not None
        hx_norms.append(float(agent.hx.norm().item()))

    # Verify GRU hidden state actually updated and remained finite
    assert all(np.isfinite(x) for x in hx_norms)
    assert max(hx_norms) > 0.0, "GRU hidden state never became non-zero!"
    return {
        "ckpt": ckpt_path.name,
        "map": map_slug,
        "obs_dim": expected_obs_dim,
        "towers_placed": len(tracker.towers),
        "wait_ticks_seen": sorted(wait_ticks_seen),
        "sample_actions": actions_seen[:6],
    }


def test_2_real_checkpoints_1102_and_1103_on_offside_and_ood_maps() -> None:
    # Run 20 live ticks on Offside + OOD maps (`battle_park` and `marsh`) for BOTH 1102-dim and 1103-dim checkpoints
    r1 = _run_20_tick_rollout(CKPT_R12_S2, "offside", expected_obs_dim=1102)
    r2 = _run_20_tick_rollout(CKPT_R12_S2, "battle_park", expected_obs_dim=1102)
    r3 = _run_20_tick_rollout(CKPT_RANDLOCK_1103, "offside", expected_obs_dim=1103)
    r4 = _run_20_tick_rollout(CKPT_RANDLOCK_1103, "marsh", expected_obs_dim=1103)

    # Also explicitly test Semi-MDP Wait1/4/12 decoding & sleep/wake cadence mechanics
    specs = load_specs()
    agent = V5LiveAgent(ckpt_path=CKPT_R12_S2, map_slug="offside", device="cpu", deterministic=True, specs=specs)
    d1 = agent.decode_action(act_type=0)
    d4 = agent.decode_action(act_type=1)
    d12 = agent.decode_action(act_type=2)
    assert d1.wait_ticks == 1 and d4.wait_ticks == 4 and d12.wait_ticks == 12
    # Simulate Wait4 sleep followed by early wake on round transition
    tracker = LiveStateTracker(specs, practice_mode=False)
    tracker.round_num = 4
    agent._last_round = 4
    agent._last_lives_p0 = 150
    agent.wait_ticks_rem = 3
    assert not agent.should_wake(tracker), "Should remain sleeping while wait_ticks_rem > 0 and no event occurred"
    tracker.round_num = 5
    assert agent.should_wake(tracker), "Must wake immediately on round change!"

    print(
        "[PASS] test_2_real_checkpoints_1102_and_1103_on_offside_and_ood_maps:\n"
        f"  r12_s2 (1102) offside     : towers={r1['towers_placed']} waits={r1['wait_ticks_seen']} acts={r1['sample_actions']}\n"
        f"  r12_s2 (1102) battle_park : towers={r2['towers_placed']} waits={r2['wait_ticks_seen']} acts={r2['sample_actions']}\n"
        f"  randlock(1103) offside    : towers={r3['towers_placed']} waits={r3['wait_ticks_seen']} acts={r3['sample_actions']}\n"
        f"  randlock(1103) marsh      : towers={r4['towers_placed']} waits={r4['wait_ticks_seen']} acts={r4['sample_actions']}"
    )


def test_3_deploy_minimax_ensemble_sampling_and_gru_persistence() -> None:
    assert ENSEMBLE_DEPLOY_MINIMAX.exists(), f"Missing deploy_minimax JSON: {ENSEMBLE_DEPLOY_MINIMAX}"

    entries, dm_meta = load_deploy_minimax_spec(ENSEMBLE_DEPLOY_MINIMAX)
    expected_weights = {name: w for name, _, w in entries}
    assert len(entries) == 2, f"Expected 2 active support checkpoints in deploy_minimax, got {len(entries)}: {expected_weights}"
    assert abs(sum(expected_weights.values()) - 1.0) < 1e-6

    specs = load_specs()
    agent = V5LiveAgent(
        ensemble_json=ENSEMBLE_DEPLOY_MINIMAX,
        map_slug="offside",
        device="cpu",
        deterministic=True,
        seed=2026,
        specs=specs,
    )
    assert set(agent.member_names) == set(expected_weights.keys())

    # 1. Verify active member & GRU state persist across ticks within a single match
    chosen_match = agent.reset_match()
    assert chosen_match in expected_weights
    tracker = LiveStateTracker(specs, practice_mode=False)
    tracker.round_num = 3
    tracker.cash = 900.0
    for _ in range(5):
        dec, _, _ = agent.step_live(tracker, respect_wait_cadence=False)
        assert dec.active_member == chosen_match, "Active member must NOT change mid-match!"
    assert agent.hx is not None and float(agent.hx.norm().item()) > 0.0

    # 2. Verify empirical match-reset sampling across N=4000 matches matches deploy_minimax.weights within 3.5 sigma
    n_matches = 4000
    counts: Counter = Counter()
    for _ in range(n_matches):
        m_name = agent.reset_match()
        assert agent.hx is not None and float(agent.hx.abs().max().item()) == 0.0, "GRU hidden state must reset to 0 on reset_match!"
        counts[m_name] += 1

    summary_parts = []
    for name, target_p in expected_weights.items():
        emp_p = counts[name] / float(n_matches)
        se = float(np.sqrt(target_p * (1.0 - target_p) / n_matches))
        z_err = abs(emp_p - target_p) / max(se, 1e-9)
        summary_parts.append(f"{name}: emp={emp_p:.4f} vs target={target_p:.4f} (z={z_err:.2f})")
        assert abs(emp_p - target_p) <= max(0.025, 3.5 * se), (
            f"Empirical deploy_minimax weight mismatch for {name}: emp={emp_p:.4f} vs target={target_p:.4f}"
        )

    print(
        "[PASS] test_3_deploy_minimax_ensemble_sampling_and_gru_persistence:\n"
        f"  N={n_matches} resets | " + " | ".join(summary_parts)
    )


def main() -> None:
    test_1_v5_obs_layout_mask_parity_and_grouped_rainbows()
    test_2_real_checkpoints_1102_and_1103_on_offside_and_ood_maps()
    test_3_deploy_minimax_ensemble_sampling_and_gru_persistence()
    print("[ALL PASS] tests/test_btdb_live_v5.py (3/3 suites passed on CPU)")


if __name__ == "__main__":
    main()
