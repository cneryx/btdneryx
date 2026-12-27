"""
CPU-Only Verification Suite for R15 Map-Aware Live Deployment Router (`v5_deploy_router_v1`).

Covers:
  1. `--single-ckpt` 1-member bundle export (`r14_s1_gen`, `D_map=48`) with full SHA-256,
     `sim_hash`, `map_summary_dim`, and `--verify-load-cpu`.
  2. `--export-router` combining R14 `logs/r14_gen5/deploy_bundle_end.json` (`offside`) with
     `r14_s1_gen` (`multimap` / `default`) + `--verify-load-cpu`.
  3. Map-aware routing across `offside` AND 5 unseen OOD25 maps (`bloon_circles`,
     `battle_park`, `battle_river`, `mayan_temple`, `yin_yang`):
       - `set_map("offside")` samples strictly from `deploy_bundle_end.json` members
         (`r14_s2_jugg`, `r14_s4_early`, `r13_s1_gen`, `r11_g2_s2`) with empirical weights
         matching target.
       - Non-Offside maps route 100% to `r14_s1_gen` (`D_map=48`) and produce finite legal
         actions.
  4. Shared checkpoint RAM deduplication (`member_a.model is member_b.model`) when both routes
     reference a common `.pt` checkpoint.
  5. End-to-end CLI execution of `btdb_live/run_live.py --v5-router-json <router.json> --cpu
     --offline calibration/offside_live_frame.png --dry-run --max-steps 1` (plus
     `--v5-ensemble-json` & non-Offside `Route=multimap` logging).

Run (CPU-only):
    $env:CUDA_VISIBLE_DEVICES=""
    .venv/Scripts/python.exe -m unittest tests/test_r15_live_map_router.py -v
"""

from __future__ import annotations

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

# Enforce strict CPU-only execution before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from btdb_live.config import MAP_HEIGHT, MAP_WIDTH, V5_NUM_TYPES, V5_OBS_DIM, load_specs
from btdb_live.map_loader import load_map_profile
from btdb_live.state_tracker import LiveStateTracker
from btdb_live.v5_adapter import (
    DEPLOY_ROUTER_SCHEMA,
    V5LiveAgent,
    is_deploy_router_json,
    load_deploy_router_spec,
)
from btdb_live.vision import DetectedBloon
from scripts.export_deploy_bundle import (
    BUNDLE_SCHEMA,
    ROUTER_SCHEMA,
    WEIGHT_DRIFT_TOL,
    export_deploy_router,
    export_single_ckpt_bundle,
    main as export_cli_main,
    sha256_file,
)


R14_OFFSIDE_BUNDLE = ROOT / "logs" / "r14_gen5" / "deploy_bundle_end.json"
R14_S1_GEN_CKPT = ROOT / "checkpoints_r14_gen5" / "end_league" / "r14_s1_gen.pt"
R13_S1_GEN_CKPT = ROOT / "checkpoints_r14_gen5" / "end_league" / "r13_s1_gen.pt"
OFFLINE_CALIB_PNG = ROOT / "calibration" / "offside_live_frame.png"

EXPECTED_OFFSIDE_MEMBERS = frozenset({"r14_s2_jugg", "r14_s4_early", "r13_s1_gen", "r11_g2_s2"})
OOD25_TEST_MAPS = ("bloon_circles", "battle_park", "battle_river", "mayan_temple", "yin_yang")


class TestR15LiveMapRouter(unittest.TestCase):
    """CPU-only verification suite for map-aware live deployment routing (`v5_deploy_router_v1`)."""

    @classmethod
    def setUpClass(cls) -> None:
        if not R14_OFFSIDE_BUNDLE.exists():
            raise unittest.SkipTest(f"Missing R14 Offside deploy bundle: {R14_OFFSIDE_BUNDLE}")
        if not R14_S1_GEN_CKPT.exists():
            raise unittest.SkipTest(f"Missing R14 generalist checkpoint: {R14_S1_GEN_CKPT}")

        cls._tmpdir = tempfile.TemporaryDirectory(prefix="test_r15_live_map_router_")
        cls.tmp_path = Path(cls._tmpdir.name)
        cls.specs = load_specs()
        cls.offside_bundle_data = json.loads(R14_OFFSIDE_BUNDLE.read_text(encoding="utf-8"))

        # 1. Export single-ckpt multimap bundle (100% r14_s1_gen, D_map=48) via CLI + --verify-load-cpu
        cls.multimap_bundle_path = cls.tmp_path / "deploy_bundle_multimap.json"
        buf_out, buf_err = io.StringIO(), io.StringIO()
        with redirect_stdout(buf_out), redirect_stderr(buf_err):
            rc_mm = export_cli_main(
                [
                    "--single-ckpt",
                    str(R14_S1_GEN_CKPT),
                    "--out",
                    str(cls.multimap_bundle_path),
                    "--verify-load-cpu",
                ]
            )
        cls.mm_cli_rc = rc_mm
        cls.mm_cli_stdout = buf_out.getvalue()
        cls.mm_cli_stderr = buf_err.getvalue()

        # 2. Export map-aware router combining R14 Offside bundle + r14_s1_gen multimap bundle via CLI + --verify-load-cpu
        cls.router_path = cls.tmp_path / "deploy_router_v1.json"
        buf_out2, buf_err2 = io.StringIO(), io.StringIO()
        with redirect_stdout(buf_out2), redirect_stderr(buf_err2):
            rc_rt = export_cli_main(
                [
                    "--export-router",
                    "--offside-bundle",
                    str(R14_OFFSIDE_BUNDLE),
                    "--multimap-bundle",
                    str(cls.multimap_bundle_path),
                    "--out",
                    str(cls.router_path),
                    "--verify-load-cpu",
                ]
            )
        cls.rt_cli_rc = rc_rt
        cls.rt_cli_stdout = buf_out2.getvalue()
        cls.rt_cli_stderr = buf_err2.getvalue()

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmpdir"):
            cls._tmpdir.cleanup()

    def test_1_single_ckpt_bundle_and_router_export_schema_and_cpu_verify(self) -> None:
        self.assertEqual(self.mm_cli_rc, 0, msg=f"single-ckpt CLI failed:\n{self.mm_cli_stderr}")
        self.assertIn("CPU VERIFY PASS", self.mm_cli_stdout)
        self.assertTrue(self.multimap_bundle_path.exists())

        mm_bundle = json.loads(self.multimap_bundle_path.read_text(encoding="utf-8"))
        self.assertEqual(mm_bundle["schema"], BUNDLE_SCHEMA)
        self.assertEqual(mm_bundle["source_weights_key"], "single_ckpt")
        self.assertEqual(mm_bundle["num_active_members"], 1)
        self.assertEqual(mm_bundle["weights"], {"r14_s1_gen": 1.0})
        self.assertEqual(len(mm_bundle["members"]), 1)
        mem = mm_bundle["members"][0]
        self.assertEqual(mem["name"], "r14_s1_gen")
        self.assertEqual(mem["sha256"], sha256_file(R14_S1_GEN_CKPT))
        self.assertTrue(bool(mem["sim_hash"]))
        self.assertEqual(mem["map_summary_dim"], 48)
        self.assertEqual(mem["cand_map_summary_dim"], 48)
        self.assertEqual(mm_bundle["env"]["map_summary_dim"], 48)
        self.assertTrue(mm_bundle["verification"]["verified_load_cpu"])
        self.assertTrue(mm_bundle["verification"]["all_members_passed"])

        # Router schema & verification assertions
        self.assertEqual(self.rt_cli_rc, 0, msg=f"export-router CLI failed:\n{self.rt_cli_stderr}")
        self.assertIn("CPU VERIFY PASS", self.rt_cli_stdout)
        self.assertTrue(self.router_path.exists())
        self.assertTrue(is_deploy_router_json(self.router_path))

        router = json.loads(self.router_path.read_text(encoding="utf-8"))
        self.assertEqual(router["schema"], ROUTER_SCHEMA)
        self.assertEqual(ROUTER_SCHEMA, DEPLOY_ROUTER_SCHEMA)
        self.assertEqual(set(router["routes"].keys()), {"offside", "default"})
        self.assertEqual(set(router["routes"]["offside"]["weights"].keys()), EXPECTED_OFFSIDE_MEMBERS)
        self.assertEqual(router["routes"]["default"]["weights"], {"r14_s1_gen": 1.0})
        self.assertEqual(router["routes"]["default"]["label"], "multimap")
        self.assertLess(router["routes"]["offside"]["weight_drift"], WEIGHT_DRIFT_TOL)
        self.assertLess(router["routes"]["default"]["weight_drift"], WEIGHT_DRIFT_TOL)
        self.assertEqual(router["dedup_checkpoint_count"], 5)
        self.assertEqual(router["total_route_member_slots"], 5)

        ver = router["verification"]
        self.assertTrue(ver["verified_load_cpu"])
        self.assertTrue(ver["all_routes_passed"])
        self.assertTrue(ver["all_members_passed"])
        self.assertEqual(ver["unique_loaded_models"], 5)
        self.assertEqual(ver["num_members_verified"], 5)
        self.assertEqual(set(ver["routes"]["offside"]["members"].keys()), EXPECTED_OFFSIDE_MEMBERS)
        self.assertEqual(set(ver["routes"]["default"]["members"].keys()), {"r14_s1_gen"})

        # Verify load_deploy_router_spec parser matches exactly
        route_entries, router_meta = load_deploy_router_spec(self.router_path)
        self.assertEqual({n for n, _, _ in route_entries["offside"]}, EXPECTED_OFFSIDE_MEMBERS)
        self.assertEqual({n for n, _, _ in route_entries["default"]}, {"r14_s1_gen"})
        self.assertEqual(router_meta["schema"], DEPLOY_ROUTER_SCHEMA)

    def test_2_offside_route_sampling_matches_deploy_bundle_end_weights(self) -> None:
        # Both --v5-ensemble-json (ensemble_json=...) and --v5-router-json (router_json=...) load router identically
        agent_via_ens = V5LiveAgent(
            ensemble_json=self.router_path,
            map_slug="offside",
            device="cpu",
            deterministic=True,
            seed=2026,
            specs=self.specs,
        )
        self.assertTrue(agent_via_ens.is_router)
        self.assertEqual(agent_via_ens.active_route, "offside")
        self.assertEqual(agent_via_ens.active_route_label, "offside")
        self.assertEqual(agent_via_ens.num_unique_loaded_models, 5)

        agent = V5LiveAgent(
            router_json=self.router_path,
            map_slug="battle_park",  # Start on a non-Offside map, then switch to Offside via set_map
            device="cpu",
            deterministic=True,
            seed=4242,
            specs=self.specs,
        )
        self.assertTrue(agent.is_router)
        self.assertEqual(agent.active_route, "default")
        self.assertEqual(agent.active_route_label, "multimap")
        self.assertEqual(agent.active_member.name, "r14_s1_gen")

        agent.set_map("offside")
        self.assertEqual(agent.active_route, "offside")
        self.assertEqual(agent.active_route_label, "offside")
        self.assertEqual(set(agent.member_names), EXPECTED_OFFSIDE_MEMBERS)
        self.assertIn(agent.active_member.name, EXPECTED_OFFSIDE_MEMBERS)

        # Sample N=4000 match resets on Offside and verify exact target weight match & zero leakage of r14_s1_gen
        target_weights = dict(self.offside_bundle_data["weights"])
        n_resets = 4000
        counts: Counter = Counter()
        for _ in range(n_resets):
            chosen = agent.reset_match()
            self.assertIn(chosen, EXPECTED_OFFSIDE_MEMBERS)
            self.assertNotEqual(chosen, "r14_s1_gen")
            self.assertIsNotNone(agent.hx)
            self.assertEqual(float(agent.hx.abs().max().item()), 0.0)
            counts[chosen] += 1

        self.assertEqual(set(counts.keys()), EXPECTED_OFFSIDE_MEMBERS)
        for name, target_p in target_weights.items():
            emp_p = counts[name] / float(n_resets)
            se = math.sqrt(target_p * (1.0 - target_p) / n_resets)
            self.assertLessEqual(
                abs(emp_p - target_p),
                max(0.025, 3.5 * se),
                msg=f"Offside empirical weight mismatch for {name}: emp={emp_p:.4f} vs target={target_p:.4f}",
            )

        # Run a live CPU forward step on Offside and verify finite legal action
        mprof = load_map_profile("offside", legacy_offside=False)
        tracker = LiveStateTracker(self.specs, practice_mode=False, old_school=False, map_profile=mprof)
        tracker.round_num = 6
        tracker.pregame_remaining_s = 0.0
        tracker.cash = 1400.0
        tracker.eco = 350.0
        decoded, obs_np, tmask = agent.step_live(
            tracker,
            self_ai_bloons=[DetectedBloon(200.0, 200.0, 0.25, 4, 2, 3.0, 2700.0)],
            map_profile=mprof,
            respect_wait_cadence=False,
            deterministic=True,
        )
        self.assertEqual(obs_np.shape, (V5_OBS_DIM,))
        self.assertTrue(bool(np.all(np.isfinite(obs_np))))
        self.assertTrue(0 <= decoded.act_type < V5_NUM_TYPES)
        self.assertTrue(bool(tmask[decoded.act_type]))
        self.assertTrue(math.isfinite(decoded.value_est) and 0.0 <= decoded.value_est <= 1.0)
        self.assertEqual(decoded.active_route, "offside")
        self.assertIn(decoded.active_member, EXPECTED_OFFSIDE_MEMBERS)

    def test_3_unseen_ood25_maps_route_100pct_to_r14_s1_gen_d48_with_legal_actions(self) -> None:
        agent = V5LiveAgent(
            router_json=self.router_path,
            map_slug="offside",
            device="cpu",
            deterministic=True,
            seed=777,
            specs=self.specs,
        )
        self.assertEqual(agent.active_route, "offside")

        for slug in OOD25_TEST_MAPS:
            agent.set_map(slug)
            self.assertEqual(agent.map_slug, slug)
            self.assertEqual(agent.active_route, "default", msg=f"Expected default route on {slug}")
            self.assertEqual(agent.active_route_label, "multimap", msg=f"Expected multimap label on {slug}")
            self.assertEqual(agent.member_names, ["r14_s1_gen"])
            self.assertEqual(agent.active_member.name, "r14_s1_gen")
            self.assertEqual(agent.active_member.map_summary_dim, 48)

            # Verify 20 consecutive resets route 100% to r14_s1_gen
            for _ in range(20):
                self.assertEqual(agent.reset_match(), "r14_s1_gen")

            mprof = load_map_profile(slug, legacy_offside=False)
            tracker = LiveStateTracker(self.specs, practice_mode=False, old_school=False, map_profile=mprof)
            tracker.round_num = 6
            tracker.pregame_remaining_s = 0.0
            tracker.cash = 1400.0
            tracker.eco = 350.0

            for tick in range(3):
                tracker.advance_timers(0.25)
                tracker.cash += 50.0
                decoded, obs_np, tmask = agent.step_live(
                    tracker,
                    self_ai_bloons=[DetectedBloon(200.0, 200.0, 0.15 + 0.1 * tick, 3 + tick, 2, 3.0, 2700.0)],
                    map_profile=mprof,
                    respect_wait_cadence=False,
                    deterministic=True,
                )
                self.assertEqual(obs_np.shape, (V5_OBS_DIM,))
                self.assertTrue(bool(np.all(np.isfinite(obs_np))), msg=f"Non-finite obs on {slug}")
                self.assertTrue(0 <= decoded.act_type < V5_NUM_TYPES)
                self.assertTrue(
                    bool(tmask[decoded.act_type]),
                    msg=f"Illegal action {decoded.act_name} on {slug} tick={tick}",
                )
                self.assertTrue(math.isfinite(decoded.value_est) and 0.0 <= decoded.value_est <= 1.0)
                self.assertIsNotNone(agent.hx)
                self.assertTrue(bool(torch.all(torch.isfinite(agent.hx))))
                self.assertEqual(decoded.active_route, "multimap")
                self.assertEqual(decoded.active_member, "r14_s1_gen")
                if decoded.act_type in (3, 4, 5):
                    self.assertIsNotNone(decoded.tower_xy)
                    cx, cy = decoded.tower_xy
                    self.assertTrue(0.0 <= cx <= MAP_WIDTH and 0.0 <= cy <= MAP_HEIGHT)
                plan = agent.apply_decoded_action(decoded, tracker, map_profile=mprof)
                tracker._pending = None
                self.assertIsInstance(plan, dict)

        # Switching back to Offside cleanly restores the Offside route
        agent.set_map("offside")
        self.assertEqual(agent.active_route, "offside")
        self.assertEqual(agent.active_route_label, "offside")
        self.assertIn(agent.active_member.name, EXPECTED_OFFSIDE_MEMBERS)

    def test_4_shared_checkpoint_ram_deduplication(self) -> None:
        if not R13_S1_GEN_CKPT.exists():
            self.skipTest(f"Missing shared checkpoint: {R13_S1_GEN_CKPT}")

        shared_mm_bundle = self.tmp_path / "shared_mm_r13.json"
        shared_router = self.tmp_path / "shared_router.json"
        export_single_ckpt_bundle(
            R13_S1_GEN_CKPT,
            shared_mm_bundle,
            verify_load_cpu=False,
            emit_warnings=False,
        )
        rt = export_deploy_router(
            R14_OFFSIDE_BUNDLE,
            shared_mm_bundle,
            shared_router,
            verify_load_cpu=True,
            emit_warnings=False,
        )
        # 4 offside members + 1 default member sharing r13_s1_gen.pt -> 4 unique models in RAM!
        self.assertEqual(rt["total_route_member_slots"], 5)
        self.assertEqual(rt["dedup_checkpoint_count"], 4)
        self.assertEqual(rt["verification"]["unique_loaded_models"], 4)

        agent = V5LiveAgent(
            ensemble_json=shared_router,
            map_slug="offside",
            device="cpu",
            deterministic=True,
            seed=123,
            specs=self.specs,
        )
        self.assertEqual(agent.num_unique_loaded_models, 4)
        off_r13 = next(m for m in agent.route_members["offside"] if m.name == "r13_s1_gen")
        def_r13 = next(m for m in agent.route_members["default"] if m.name == "r13_s1_gen")
        self.assertIs(off_r13.model, def_r13.model)
        self.assertIs(off_r13.oracle_keys_cache, def_r13.oracle_keys_cache)
        self.assertIs(off_r13.map_summary_cache, def_r13.map_summary_cache)

    def test_5_end_to_end_run_live_cli_router_flag(self) -> None:
        if not OFFLINE_CALIB_PNG.exists():
            self.skipTest(f"Missing offline calibration frame: {OFFLINE_CALIB_PNG}")

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""

        # 1. Exact CLI invocation from spec: direct script path + --v5-router-json on Offside frame
        proc = subprocess.run(
            [
                sys.executable,
                "btdb_live/run_live.py",
                "--v5-router-json",
                str(self.router_path),
                "--cpu",
                "--offline",
                str(OFFLINE_CALIB_PNG),
                "--dry-run",
                "--max-steps",
                "1",
            ],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"run_live.py --v5-router-json failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("Route=offside", proc.stdout)
        self.assertIn("Member=", proc.stdout)
        self.assertIn("Auto-detected map='Offside'", proc.stdout)
        self.assertIn("[step 0000", proc.stdout)

        # 2. Verify explicit non-Offside map (--map battle_park) with --v5-ensemble-json logs Route=multimap | Member=r14_s1_gen
        proc_mm = subprocess.run(
            [
                sys.executable,
                "-m",
                "btdb_live.run_live",
                "--v5-ensemble-json",
                str(self.router_path),
                "--map",
                "battle_park",
                "--cpu",
                "--offline",
                str(OFFLINE_CALIB_PNG),
                "--dry-run",
                "--max-steps",
                "1",
            ],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(
            proc_mm.returncode,
            0,
            msg=f"run_live.py --map battle_park failed:\nSTDOUT:\n{proc_mm.stdout}\nSTDERR:\n{proc_mm.stderr}",
        )
        self.assertIn("Route=multimap", proc_mm.stdout)
        self.assertIn("Member=r14_s1_gen", proc_mm.stdout)
        self.assertIn("[step 0000", proc_mm.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
