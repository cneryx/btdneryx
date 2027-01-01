"""
CPU-Only Unit Test Suite for Council Step-1 `btdb_live/` Audit, Bugfixes & Live-Obs Parity Gate.

Covers all 7 items strictly on CPU (`CUDA_VISIBLE_DEVICES=""`):
  1. Cold-cache constructor bug (`load_v5_oracle_table` + `V5LiveAgent` on a fresh `data_dir` without `oracle_cache/`).
  2. Exact `4.0s` Road Spikes global power cooldown parity across `LiveStateTracker`, `build_v5_live_masks`,
     `apply_decoded_action`, `apply_action_optimistic`, `compute_action_mask`, and `rollback_failed_plan`.
  3. `is_sent` propagation in `TemporalBloonTracker` (opponent AI bloons stay `is_sent=False`, known sends emit
     `is_sent=True`) + Round-30 natural AI Camo Lead (`rounds.toml`) in `split_ai_vs_sent_bloons`.
  4. Strict no-click & clean abort on unknown map (`MapDetectionGuard` + `auto_detect_map`).
  5. `--stochastic` vs `--deterministic` defaults & overrides (`resolve_live_launch_config` + `V5LiveAgent`).
  6. HUD-free map reference matching (`build_hud_free_mask`, `auto_detect_map` HUD-perturbation invariance,
     unknown-map rejection, and `OffsideVision.opp_tower_mask` HUD immunity).
  7. True Live-Obs & Live-Mask Parity Gate in `scripts/verify_btdb_live_release.py` routing real Rust
     `MatchStateSnapshot` states through `LiveStateTracker` -> `build_v5_live_obs` & `build_v5_live_masks`.

Run (CPU-only):
    $env:CUDA_VISIBLE_DEVICES=""; $env:RAYON_NUM_THREADS="4"
    .\\.venv\\Scripts\\python.exe -m unittest -v tests/test_btdb_live_council_step1.py
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

# Strictly enforce CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("RAYON_NUM_THREADS", "4")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from btdb_live.benchmark_readiness import RecordingExecutor
from btdb_live.bloon_tracker import TemporalBloonTracker, load_bloon_physics
from btdb_live.capture import ClientRect
from btdb_live.config import (
    BLOON_KIND_LEAD,
    CALIB_DIR,
    DATA_DIR,
    LEFT_PITCH_UV,
    MAP_HEIGHT,
    MAP_WIDTH,
    load_specs,
)
from btdb_live.map_loader import (
    auto_detect_map,
    build_hud_free_mask,
    clear_map_ref_cache,
    load_map_profile,
)
from btdb_live.run_live import (
    DEFAULT_V5_RELEASE_CKPT,
    DEFAULT_V5_RELEASE_ROUTER,
    MapDetectionGuard,
    resolve_live_launch_config,
)
from btdb_live.state_tracker import LiveStateTracker
from btdb_live.v5_adapter import (
    V5DecodedAction,
    V5LiveAgent,
    build_v5_live_masks,
    load_v5_oracle_table,
)
from btdb_live.vision import DetectedBloon, OffsideVision, split_ai_vs_sent_bloons
from scripts.verify_btdb_live_release import run_gate5_rust_parity


class TestBtdbLiveCouncilStep1(unittest.TestCase):
    """CPU-only verification of all 7 Council Step-1 `btdb_live` fixes."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.specs = load_specs()
        cls.offside = load_map_profile("offside", legacy_offside=False)
        cls.battle_park = load_map_profile("battle_park", legacy_offside=False)

    # ------------------------------------------------------------------
    # 1. Cold-cache constructor bug (`load_v5_oracle_table` + `V5LiveAgent`)
    # ------------------------------------------------------------------

    def test_1_cold_cache_oracle_and_agent_constructor(self) -> None:
        with tempfile.TemporaryDirectory(prefix="btdb_cold_cache_") as tmp:
            cold_data = Path(tmp) / "data"
            (cold_data / "maps").mkdir(parents=True, exist_ok=True)
            for fname in ("bloons.toml", "rounds.toml", "sends.toml", "towers.toml"):
                shutil.copy2(DATA_DIR / fname, cold_data / fname)
            shutil.copy2(DATA_DIR / "maps" / "offside.toml", cold_data / "maps" / "offside.toml")
            if (DATA_DIR / "offside.toml").exists():
                shutil.copy2(DATA_DIR / "offside.toml", cold_data / "offside.toml")
            # Ensure oracle_cache directory is completely absent (true cold cache!)
            self.assertFalse((cold_data / "oracle_cache").exists())

            tbl = load_v5_oracle_table("offside", data_dir=cold_data, allow_build=True)
            self.assertEqual(tbl.cand_feats.shape, (3, 128, 17))
            self.assertEqual(tbl.cand_xy.shape, (3, 128, 2))
            self.assertEqual(tbl.static_valid.shape, (3, 128))
            self.assertTrue(bool(np.all(np.isfinite(tbl.cand_feats))))
            self.assertTrue(bool(np.all(np.isfinite(tbl.cand_xy))))
            for k in range(3):
                self.assertGreater(int(tbl.static_valid[k].sum()), 0)

            # Construct V5LiveAgent against cold_data on a second map (`battle_park`) with NO pre-existing cache!
            shutil.copy2(DATA_DIR / "maps" / "battle_park.toml", cold_data / "maps" / "battle_park.toml")
            if DEFAULT_V5_RELEASE_CKPT.exists():
                agent = V5LiveAgent(
                    ckpt_path=DEFAULT_V5_RELEASE_CKPT,
                    map_slug="battle_park",
                    device="cpu",
                    seed=2026,
                    specs=self.specs,
                    data_dir=cold_data,
                )
                self.assertEqual(agent.map_slug, "battle_park")
                self.assertEqual(tuple(agent.map_summary.shape), (1, 48))
                self.assertTrue(bool(agent.map_summary.isfinite().all().item()))
                self.assertIn("battle_park", agent.active_member.oracle_keys_cache)
                self.assertIn("battle_park", agent.active_member.map_summary_cache)

    # ------------------------------------------------------------------
    # 2. Exact `4.0s` Road Spikes global power cooldown + rollback
    # ------------------------------------------------------------------

    def test_2_road_spikes_4s_cooldown_and_rollback(self) -> None:
        self.assertAlmostEqual(self.specs.spikes_cd, 4.0, places=5)
        oracle = load_v5_oracle_table("offside")
        tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.offside)
        tracker.round_num = 4
        tracker.pregame_remaining_s = 0.0
        tracker.tower_boost_cd_s = 0.0
        tracker.bloon_boost_cd_s = 0.0
        tracker.spikes_cd_s = 0.0

        # Initially Spikes (26, 27), TowerBoost (24), BloonBoost (25) are all legal
        tm0, _, _ = build_v5_live_masks(tracker, oracle)
        self.assertTrue(bool(tm0[24] and tm0[25] and tm0[26] and tm0[27]))
        leg0 = tracker.compute_action_mask()
        self.assertTrue(bool(leg0[59] and leg0[60]))

        # Apply V5 PlaceSpikesSentExit (26) via V5LiveAgent.apply_decoded_action -> sets 4.0s global power CD!
        agent_dummy = object.__new__(V5LiveAgent)
        agent_dummy.specs = self.specs
        agent_dummy._override_disable_reserve = True
        agent_dummy.reserved_intent = None
        dec_sp = V5DecodedAction(act_type=26, act_name="PlaceSpikesSentExit", spikes="sent_exit")
        plan = V5LiveAgent.apply_decoded_action(agent_dummy, dec_sp, tracker, map_profile=self.offside)
        self.assertEqual(plan["type"], "spikes")
        self.assertEqual(tracker.spikes_left, 2)
        self.assertAlmostEqual(tracker.spikes_cd_s, 4.0, places=5)
        self.assertAlmostEqual(tracker.tower_boost_cd_s, 4.0, places=5)
        self.assertAlmostEqual(tracker.bloon_boost_cd_s, 4.0, places=5)

        # Immediately masked across all powers for 4.0s!
        tm1, _, _ = build_v5_live_masks(tracker, oracle)
        self.assertFalse(bool(tm1[24] or tm1[25] or tm1[26] or tm1[27]))
        leg1 = tracker.compute_action_mask()
        self.assertFalse(bool(leg1[59] or leg1[60]))

        # Rollback failed spike placement restores EVERYTHING (spikes_left, spikes_cd_s, boost CDs, pierce, piles)
        self.assertTrue(tracker.rollback_failed_plan(plan))
        self.assertEqual(tracker.spikes_left, 3)
        self.assertAlmostEqual(tracker.spikes_cd_s, 0.0, places=5)
        self.assertAlmostEqual(tracker.tower_boost_cd_s, 0.0, places=5)
        self.assertAlmostEqual(tracker.bloon_boost_cd_s, 0.0, places=5)
        self.assertAlmostEqual(tracker.active_spike_pierce, 0.0, places=5)
        self.assertEqual(len(tracker.spike_piles_xyr), 0)

        # Re-apply spikes, advance 3.9s (still masked), then +0.2s (unlocked!)
        V5LiveAgent.apply_decoded_action(agent_dummy, dec_sp, tracker, map_profile=self.offside)
        tracker.advance_timers(3.9)
        tm_still, _, _ = build_v5_live_masks(tracker, oracle)
        self.assertFalse(bool(tm_still[26] or tm_still[27]))
        tracker.advance_timers(0.2)
        tm_done, _, _ = build_v5_live_masks(tracker, oracle)
        self.assertTrue(bool(tm_done[24] and tm_done[25] and tm_done[26] and tm_done[27]))

        # TowerBoost ALSO triggers the 4.0s global power cooldown on Spikes & BloonBoost!
        dec_tb = V5DecodedAction(act_type=24, act_name="TowerBoost", boost="tower")
        V5LiveAgent.apply_decoded_action(agent_dummy, dec_tb, tracker, map_profile=self.offside)
        self.assertAlmostEqual(tracker.spikes_cd_s, 4.0, places=5)
        self.assertAlmostEqual(tracker.bloon_boost_cd_s, 4.0, places=5)
        tm_tb, _, _ = build_v5_live_masks(tracker, oracle)
        self.assertFalse(bool(tm_tb[25] or tm_tb[26] or tm_tb[27]))

    # ------------------------------------------------------------------
    # 3. `is_sent` propagation + Round-30 natural AI Camo Lead
    # ------------------------------------------------------------------

    def test_3_is_sent_tracker_propagation_and_r30_camo_lead(self) -> None:
        # 3a. Opponent TemporalBloonTracker: visual AI bloons stay is_sent=False; enqueue_known_send emits is_sent=True
        phys = load_bloon_physics(map_path=self.battle_park.toml_path)
        tr_opp = TemporalBloonTracker(self.specs, physics=phys, is_opponent=True)
        tr_opp.set_map_profile(self.battle_park)
        # Visual natural AI Green bloon at entrance on opponent side
        ai_det = DetectedBloon(100.0, 100.0, 0.05, 0, kind=2, count_est=1.0, area=950.0, is_sent=False)
        _, out_ai = tr_opp.update([ai_det], dt=0.10, round_num=5)
        self.assertEqual(len(out_ai), 1)
        self.assertFalse(out_ai[0].is_sent, "Opponent natural AI bloons must NOT be tagged is_sent=True!")

        # Enqueue a known outgoing SpacedLeads send onto opponent tracker -> emits is_sent=True!
        lead_spec = next(s for s in self.specs.all_sends if s.name == "SpacedLeads")
        tr_opp.enqueue_known_send(lead_spec, delay_s=0.0)
        _, out_mix = tr_opp.update([], dt=0.10, round_num=10)
        lead_bloons = [b for b in out_mix if b.kind == BLOON_KIND_LEAD]
        self.assertGreaterEqual(len(lead_bloons), 1)
        self.assertTrue(all(b.is_sent for b in lead_bloons), "Known outgoing sends must emit is_sent=True!")

        # split_ai_vs_sent_bloons respects explicit is_sent=True on shared-path map
        ai_split, sent_split = split_ai_vs_sent_bloons(out_mix, self.battle_park, round_num=20)
        self.assertTrue(all(not b.is_sent for b in ai_split))
        self.assertTrue(any(b.kind == BLOON_KIND_LEAD and b.is_sent for b in sent_split))

        # 3b. Shared-path Round-30 natural AI Camo Lead (`rounds.toml`: R30 spawns 28 Lead Camo!)
        camo_lead = DetectedBloon(150.0, 200.0, 0.30, 4, kind=BLOON_KIND_LEAD, count_est=2.0, area=1900.0, camo=True)
        camo_rainbow = DetectedBloon(160.0, 240.0, 0.40, 6, kind=9, count_est=2.0, area=1900.0, camo=True)

        # On R12..R29, Camo Lead MUST still be classified as Sent!
        for r in (12, 18, 25, 29):
            ai_r, sent_r = split_ai_vs_sent_bloons([camo_lead], self.battle_park, round_num=r)
            self.assertEqual(len(ai_r), 0, f"R{r} Camo Lead must be classified as sent")
            self.assertEqual(len(sent_r), 1, f"R{r} Camo Lead must be classified as sent")

        # On R30+, natural AI Camo Lead MUST stay in ai_bloons (NOT falsely tagged as sent!),
        # while Camo Rainbow (never natural AI!) stays in sent_bloons!
        for r in (30, 31, 35):
            ai_r, sent_r = split_ai_vs_sent_bloons([camo_lead, camo_rainbow], self.battle_park, round_num=r)
            self.assertEqual(ai_r, [camo_lead], f"R{r} natural AI Camo Lead must NOT be misclassified as sent!")
            self.assertEqual(sent_r, [camo_rainbow], f"R{r} Camo Rainbow must still be classified as sent!")

        # Also verify R31-R32 BFB -> sent, R33 BFB -> AI; R34 Ceramic Regrow -> sent, R35 Ceramic Regrow -> AI
        bfb = DetectedBloon(150.0, 200.0, 0.20, 3, kind=12, count_est=1.0, area=4500.0)
        self.assertEqual(len(split_ai_vs_sent_bloons([bfb], self.battle_park, round_num=32)[1]), 1)
        self.assertEqual(len(split_ai_vs_sent_bloons([bfb], self.battle_park, round_num=33)[0]), 1)
        cer_reg = DetectedBloon(150.0, 200.0, 0.20, 3, kind=10, count_est=1.0, area=950.0, regrow=True)
        self.assertEqual(len(split_ai_vs_sent_bloons([cer_reg], self.battle_park, round_num=34)[1]), 1)
        self.assertEqual(len(split_ai_vs_sent_bloons([cer_reg], self.battle_park, round_num=35)[0]), 1)

    # ------------------------------------------------------------------
    # 4. Abort / strict zero-click on unknown map
    # ------------------------------------------------------------------

    def test_4_unknown_map_zero_clicks_and_abort(self) -> None:
        # Unknown synthetic frame (random noise / blank) must return None from auto_detect_map
        rng = np.random.default_rng(777)
        noise_frame = rng.integers(0, 256, size=(850, 1506, 3), dtype=np.uint8)
        self.assertIsNone(auto_detect_map(noise_frame, side="left"))

        guard = MapDetectionGuard(explicit_map=False, dry_run=False, offline=False, max_attempts=5)
        ex = RecordingExecutor(player_side="left")
        rect = ClientRect(0, 0, 0, 800, 600, True)
        dummy_plan = {"type": "place", "kind": 0, "x": 200.0, "y": 200.0}

        aborted_at = -1
        for step in range(10):
            det = auto_detect_map(noise_frame, side="left")
            self.assertIsNone(det)
            if guard.record_failure():
                aborted_at = step + 1
                break
            if guard.allow_live_clicks:
                ex.execute_plan(dummy_plan, rect)

        self.assertEqual(aborted_at, 5, "Live guard must abort cleanly at max_attempts=5")
        self.assertTrue(guard.aborted)
        self.assertFalse(guard.allow_live_clicks)
        self.assertEqual(len(ex.clicks), 0, "ZERO clicks may be emitted on an unknown map!")
        self.assertEqual(len(ex.keys), 0, "ZERO hotkeys may be emitted on an unknown map!")

        # Explicit --map <slug> unlocks immediately; --map auto unlocks ONLY after confident detection
        g_exp = MapDetectionGuard(explicit_map=True, dry_run=False, offline=False, max_attempts=5)
        self.assertTrue(g_exp.allow_live_clicks)

        g_auto = MapDetectionGuard(explicit_map=False, dry_run=False, offline=False, max_attempts=5)
        self.assertFalse(g_auto.allow_live_clicks)
        g_auto.record_success("offside", 0.95)
        self.assertTrue(g_auto.allow_live_clicks)

    # ------------------------------------------------------------------
    # 5. `--stochastic` vs `--deterministic` sampling policy defaults
    # ------------------------------------------------------------------

    def test_5_stochastic_vs_deterministic_defaults_and_overrides(self) -> None:
        def _ns(**kw):
            base = dict(
                arch="auto",
                ckpt="",
                v5_ckpt="",
                v5_ensemble_json="",
                v5_router_json="",
                old_school=False,
                decision_dt=0.0,
                deterministic=None,
                stochastic=None,
            )
            base.update(kw)
            return argparse.Namespace(**base)

        # V5 default: native T=1.0 stochastic sampling (`deterministic=False`)
        cfg_v5_default = resolve_live_launch_config(_ns(arch="v5"))
        self.assertTrue(cfg_v5_default["use_v5"])
        self.assertFalse(cfg_v5_default["deterministic"])

        # Explicit --deterministic overrides V5 to argmax (`deterministic=True`)
        cfg_v5_det = resolve_live_launch_config(_ns(arch="v5", deterministic=True))
        self.assertTrue(cfg_v5_det["deterministic"])

        # Explicit --stochastic forces stochastic (`deterministic=False`) on BOTH V5 and legacy V3
        cfg_v5_sto = resolve_live_launch_config(_ns(arch="v5", stochastic=True))
        self.assertFalse(cfg_v5_sto["deterministic"])
        cfg_v3_sto = resolve_live_launch_config(_ns(arch="v3", stochastic=True))
        self.assertFalse(cfg_v3_sto["deterministic"])

        # Legacy V3 default stays deterministic=True
        cfg_v3_default = resolve_live_launch_config(_ns(arch="v3"))
        self.assertFalse(cfg_v3_default["use_v5"])
        self.assertTrue(cfg_v3_default["deterministic"])

        # V5LiveAgent default is stochastic (deterministic=False)
        if DEFAULT_V5_RELEASE_CKPT.exists():
            ag = V5LiveAgent(ckpt_path=DEFAULT_V5_RELEASE_CKPT, map_slug="offside", device="cpu", seed=123, specs=self.specs)
            self.assertFalse(ag.deterministic)

    # ------------------------------------------------------------------
    # 6. HUD-free map reference matching & HUD-perturbation invariance
    # ------------------------------------------------------------------

    def test_6_hud_free_map_detection_invariance_and_vision_mask(self) -> None:
        clear_map_ref_cache()
        live_frame_path = CALIB_DIR / "offside_live_frame.png"
        if not live_frame_path.exists():
            self.skipTest(f"Missing {live_frame_path}")
        frame = cv2.imread(str(live_frame_path))
        self.assertIsNotNone(frame)

        det_clean = auto_detect_map(frame, side="left")
        self.assertIsNotNone(det_clean)
        slug_clean, score_clean = det_clean
        self.assertEqual(slug_clean, "offside")
        self.assertGreater(score_clean, 0.90, f"Expected high HUD-free Offside correlation >0.90, got {score_clean:.4f}")

        # Corrupt EVERY HUD overlay region inside LEFT_PITCH_UV with bright neon noise!
        # Map auto-detection MUST return the exact same map & identical correlation score (0.0 drift)!
        corrupted = frame.copy()
        h, w = corrupted.shape[:2]
        u0, v0, u1, v1 = LEFT_PITCH_UV
        px0, py0 = int(round(u0 * w)), int(round(v0 * h))
        px1, py1 = int(round(u1 * w)), int(round(v1 * h))
        pw, ph = px1 - px0, py1 - py0
        # Top username/lives bar (y < 44/640)
        corrupted[py0 : py0 + int(44 * ph / MAP_HEIGHT), px0:px1] = (255, 0, 255)
        # Top-right boost/round circles (y < 150/640, x >= 372/480)
        corrupted[py0 : py0 + int(150 * ph / MAP_HEIGHT), px0 + int(372 * pw / MAP_WIDTH) : px1] = (0, 255, 255)
        # Bottom-right timer corner (y >= 568/640, x >= 404/480)
        corrupted[py0 + int(568 * ph / MAP_HEIGHT) : py1, px0 + int(404 * pw / MAP_WIDTH) : px1] = (255, 255, 0)
        # Top-left mirrored spectator widget (y < 92/640, x < 72/480)
        corrupted[py0 : py0 + int(92 * ph / MAP_HEIGHT), px0 : px0 + int(72 * pw / MAP_WIDTH)] = (0, 0, 255)

        det_hud = auto_detect_map(corrupted, side="left")
        self.assertIsNotNone(det_hud)
        self.assertEqual(det_hud[0], "offside")
        self.assertAlmostEqual(det_hud[1], score_clean, places=4)

        # Unknown map (`debug_battle_school.png`) & menu (`btdb_menu_grid.png`) must be cleanly rejected as None
        for unk_name in ("debug_battle_school.png", "btdb_menu_grid.png"):
            unk_p = CALIB_DIR / unk_name
            if unk_p.exists():
                unk_im = cv2.imread(str(unk_p))
                self.assertIsNone(auto_detect_map(unk_im, side="left"), f"{unk_name} must NOT match any known map!")

        # Verify OffsideVision.opp_tower_mask excludes HUD regions (zero phantom opponent towers from HUD changes!)
        vision = OffsideVision(self.specs, enable_ocr=False)
        vision.set_map_profile(self.offside)
        hud_dirty_pitch = vision.ref_bgr.copy()
        hud_dirty_pitch[:46, :] = (255, 0, 255)
        hud_dirty_pitch[:152, 368:] = (0, 255, 255)
        hud_dirty_pitch[564:, 400:] = (255, 255, 0)
        hud_dirty_pitch[:96, :76] = (0, 0, 255)
        self.assertEqual(vision.extract_opp_towers(hud_dirty_pitch), [])

        mask = build_hud_free_mask(120, 160)
        self.assertEqual(mask.shape, (160, 120))
        self.assertFalse(bool(mask[:10, :].any()))
        self.assertTrue(float(mask.mean()) > 0.75)

    # ------------------------------------------------------------------
    # 7. True Live-Obs & Live-Mask Parity Gate against Rust `btdb_env`
    # ------------------------------------------------------------------

    def test_7_release_verifier_live_obs_and_mask_parity_gate(self) -> None:
        if not DEFAULT_V5_RELEASE_ROUTER.exists():
            self.skipTest(f"Missing release router: {DEFAULT_V5_RELEASE_ROUTER}")
        agent = V5LiveAgent(
            router_json=DEFAULT_V5_RELEASE_ROUTER,
            map_slug="offside",
            device="cpu",
            deterministic=True,
            seed=2026,
            specs=self.specs,
        )
        g5 = run_gate5_rust_parity(agent, ["offside", "battle_park"], steps_per_map=40)
        self.assertTrue(g5["passed"], msg=f"Gate 5 live-obs/mask parity failed: {g5}")
        self.assertLess(g5["max_live_obs_diff"], 1.5e-2)
        self.assertEqual(g5["live_type_mask_mismatches"], 0)
        self.assertEqual(g5["live_ptr_mask_mismatches"], 0)
        self.assertEqual(g5["live_cand_mask_mismatches"], 0)
        self.assertTrue(g5["spikes_cd_4s_parity_ok"])
        self.assertEqual(g5["illegal_actions"], 0)
        self.assertEqual(g5["argmax_match_pct"], 100.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
