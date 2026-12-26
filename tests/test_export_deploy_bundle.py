"""
CPU-Only Verification Suite for `scripts/export_deploy_bundle.py`.

Covers:
  1. Mixture extraction (`--weights-key auto | deploy_minimax | nash_weights | qre_weights | dotted`),
     `min_weight` filtering, exact `1.000000000` renormalization (drift `< 1e-6`), and clean
     exclusion of non-checkpoint bots (`dfa_ref`, etc.) with loud warnings when they carry weight.
  2. Missing checkpoint error handling (`FileNotFoundError`), `--ckpt-dir` fallback resolution,
     and `--scorecard-json` provenance attachment.
  3. `SIM_PHYSICS_VERSION`, `V5_MASK_VERSION`, `sim_hash`, `cand_map_summary_dim`, and SHA-256
     schema validation (including strict mismatch rejection vs `--allow-version-mismatch` and
     `--strict-sim-hash`).
  4. Round-trip compatibility of exported `deploy_bundle.json` with BOTH:
       - `btdb_live/v5_adapter.py` (`load_deploy_minimax_spec`, `V5LiveAgent` on CPU, and
         `--verify-load-cpu` 1-tick synthetic forward pass per member)
       - `scripts/eval_r14_multimap_suite.py` (`load_ensemble_from_payoff_json` for `auto`,
         `deploy_minimax`, and `nash` views)
  5. Real committed R12 `logs/r12_qre_psro/psro/payoff_gen1_post_main_deploy_minimax.json`
     export to a temporary path + `--verify-load-cpu` + `btdb_live` dry-run compatibility
     (skips gracefully if R12 checkpoints are absent).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Dict, Optional

# Enforce strict CPU-only execution before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import btdb_env
from rl.train_v5 import (
    V5_MASK_VERSION,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5DFAGruPolicy,
)
from btdb_live.v5_adapter import V5LiveAgent, load_deploy_minimax_spec
from scripts.eval_r14_multimap_suite import load_ensemble_from_payoff_json
from scripts.export_deploy_bundle import (
    BUNDLE_SCHEMA,
    WEIGHT_DRIFT_TOL,
    export_deploy_bundle,
    extract_mixture_weights,
    filter_and_renormalize_weights,
    main as export_cli_main,
    sha256_file,
    verify_bundle_load_cpu,
)


R12_PAYOFF_JSON = ROOT / "logs" / "r12_qre_psro" / "psro" / "payoff_gen1_post_main_deploy_minimax.json"
R12_POST_MAIN_JSON = ROOT / "logs" / "r12_qre_psro" / "psro" / "payoff_gen1_post_main.json"
OFFLINE_CALIB_PNG = ROOT / "calibration" / "offside_live_frame.png"

SIM_PHYS_VER = str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "btdb-sim-v2026.5-parity"))


def _make_tiny_v5_ckpt(
    path: Path,
    *,
    seed: int = 0,
    obs_dim: int = V5_OBS_DIM,
    z_dim: int = 4,
    sim_hash: str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    sim_physics_version: Optional[str] = SIM_PHYS_VER,
    v5_mask_version: Optional[str] = V5_MASK_VERSION,
    cand_map_summary_dim: int = 0,
    update: int = 42,
    tag: str = "tiny_v5",
    strategy_z: str = "zero",
) -> Path:
    torch.manual_seed(seed)
    has_ep_locked = obs_dim == V5_OBS_DIM + 1
    model = V5DFAGruPolicy(
        obs_dim=obs_dim,
        num_types=V5_NUM_TYPES,
        spatial_arch="oracle_ptr",
        z_dim=z_dim,
        hidden=64,
        gru_dim=48,
        ptr_dim=32,
        oracle_feat_dim=17,
        spatial_feat_dim=11,
        has_ep_locked_feature=has_ep_locked,
    )
    payload: Dict[str, Any] = {
        "model": model.state_dict(),
        "arch": "v5_dfa_gru",
        "spatial_arch": "oracle_ptr",
        "obs_dim": int(obs_dim),
        "has_ep_locked_feature": bool(has_ep_locked),
        "num_types": int(V5_NUM_TYPES),
        "z_dim": int(z_dim),
        "hidden": 64,
        "gru_dim": 48,
        "ptr_dim": 32,
        "oracle_feat_dim": 17,
        "spatial_feat_dim": 11,
        "vf_loss": "bce",
        "sim_hash": sim_hash,
        "update": int(update),
        "tag": str(tag),
        "strategy_z": str(strategy_z),
        "disable_reserve": True,
        "wait1_only": False,
        "forbid_farm": False,
        "sim2real": True,
    }
    if sim_physics_version is not None:
        payload["sim_physics_version"] = sim_physics_version
    if v5_mask_version is not None:
        payload["v5_mask_version"] = v5_mask_version
    if cand_map_summary_dim:
        payload["cand_map_summary_dim"] = int(cand_map_summary_dim)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(path))
    return path


class TestExportDeployBundle(unittest.TestCase):
    def test_1_weight_filtering_renormalization_and_bot_exclusion(self) -> None:
        raw = {
            "pol_a": 0.45,
            "pol_b": 0.30,
            "pol_tiny": 5e-5,   # below min_weight=1e-4 -> excluded
            "pol_zero": 0.0,    # zero -> excluded
            "dfa_ref": 0.25,    # non-checkpoint bot with positive weight -> loud warning + excluded
            "Grandmaster": 0.0, # non-checkpoint bot with 0 weight -> excluded quietly
        }
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            norm, active_raw, excluded, warn_msgs, drift = filter_and_renormalize_weights(
                raw,
                min_weight=1e-4,
                emit_warnings=True,
            )

        self.assertEqual(set(norm.keys()), {"pol_a", "pol_b"})
        self.assertAlmostEqual(norm["pol_a"], 0.6, places=9)
        self.assertAlmostEqual(norm["pol_b"], 0.4, places=9)
        self.assertAlmostEqual(sum(norm.values()), 1.0, places=9)
        self.assertLess(drift, WEIGHT_DRIFT_TOL)
        self.assertEqual(active_raw, {"pol_a": 0.45, "pol_b": 0.30})

        # Loud warning emitted for dfa_ref (positive weight) and NOT for Grandmaster (0.0 weight)
        self.assertEqual(len(warn_msgs), 1)
        self.assertIn("dfa_ref", warn_msgs[0])
        self.assertTrue(any("dfa_ref" in str(w.message) for w in caught))

        excl_by_name = {e["name"]: e for e in excluded}
        self.assertEqual(excl_by_name["dfa_ref"]["reason"], "non_checkpoint_bot")
        self.assertAlmostEqual(excl_by_name["dfa_ref"]["raw_weight"], 0.25)
        self.assertEqual(excl_by_name["Grandmaster"]["reason"], "non_checkpoint_bot")
        self.assertEqual(excl_by_name["pol_tiny"]["reason"], "below_min_weight")
        self.assertEqual(excl_by_name["pol_zero"]["reason"], "below_min_weight")

        # Exact 1.000000000 sum even with repeating fractions (1/3, 1/3, 1/3)
        norm3, _, _, _, drift3 = filter_and_renormalize_weights(
            {"a": 1.0, "b": 1.0, "c": 1.0}, min_weight=1e-4, emit_warnings=False
        )
        self.assertEqual(round(sum(norm3.values()), 9), 1.0)
        self.assertLess(drift3, 1e-12)

        # Reject invalid inputs (negative weight, NaN, all-filtered)
        with self.assertRaises(ValueError):
            filter_and_renormalize_weights({"a": -0.1, "b": 1.1}, emit_warnings=False)
        with self.assertRaises(ValueError):
            filter_and_renormalize_weights({"a": float("nan")}, emit_warnings=False)
        with self.assertRaises(ValueError):
            filter_and_renormalize_weights({"dfa_ref": 1.0}, emit_warnings=False)

    def test_2_weights_key_extraction_variants(self) -> None:
        payoff = {
            "meta": {
                "deploy_minimax": {"solver": "simplex_lp", "weights": {"m1": 0.6, "m2": 0.4}},
                "neural_only_qre": {"solver": "qre_tau0.05", "weights": {"m1": 0.5, "m2": 0.5}},
            },
            "h2h": {
                "nash": {"solver": "qre_tau0.05", "weights": {"m1": 0.4, "m2": 0.4, "dfa_ref": 0.2}},
            },
        }
        w_auto, k_auto, _ = extract_mixture_weights(payoff, weights_key="auto")
        self.assertEqual(k_auto, "deploy_minimax")
        self.assertAlmostEqual(w_auto["m1"], 0.6)

        w_qre, k_qre, _ = extract_mixture_weights(payoff, weights_key="qre_weights")
        self.assertEqual(k_qre, "neural_only_qre")
        self.assertAlmostEqual(w_qre["m1"], 0.5)

        w_nash, k_nash, _ = extract_mixture_weights(payoff, weights_key="nash_weights")
        self.assertEqual(k_nash, "nash_weights")
        self.assertAlmostEqual(w_nash["dfa_ref"], 0.2)

        w_dot, _, _ = extract_mixture_weights(payoff, weights_key="meta.neural_only_qre.weights")
        self.assertAlmostEqual(w_dot["m2"], 0.5)

        with self.assertRaises(ValueError):
            extract_mixture_weights(payoff, weights_key="nonexistent_key")

    def test_3_missing_checkpoint_and_ckpt_dir_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ck_dir = tmp / "ckpts"
            _make_tiny_v5_ckpt(ck_dir / "alpha.pt", seed=1, tag="alpha_tag")
            _make_tiny_v5_ckpt(ck_dir / "beta" / "latest.pt", seed=2, tag="beta_tag")

            # Missing checkpoint raises FileNotFoundError
            bad_payoff = tmp / "bad_payoff.json"
            bad_payoff.write_text(
                json.dumps(
                    {
                        "deploy_minimax": {"weights": {"alpha": 0.5, "missing_bot_ckpt": 0.5}},
                        "checkpoint_paths": {
                            "alpha": str(ck_dir / "alpha.pt"),
                            "missing_bot_ckpt": str(ck_dir / "does_not_exist.pt"),
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(FileNotFoundError) as ctx:
                export_deploy_bundle(bad_payoff, tmp / "out_bad.json", emit_warnings=False)
            self.assertIn("missing_bot_ckpt", str(ctx.exception))

            # --ckpt-dir resolves both `<name>.pt` and `<name>/latest.pt` when paths absent
            dir_payoff = tmp / "dir_payoff.json"
            dir_payoff.write_text(
                json.dumps({"qre_weights": {"alpha": 0.7, "beta": 0.3}}),
                encoding="utf-8",
            )
            scorecard_p = tmp / "scorecard.json"
            scorecard_p.write_text(
                json.dumps({"timestamp_utc": "2026-12-26T00:00:00Z", "suites": ["ood9"], "ood9_wr_pct": 91.5}),
                encoding="utf-8",
            )
            out_p = tmp / "bundle_dir.json"
            bundle = export_deploy_bundle(
                dir_payoff,
                out_p,
                ckpt_dir=ck_dir,
                scorecard_json=scorecard_p,
                emit_warnings=False,
            )
            self.assertTrue(out_p.exists())
            self.assertEqual(bundle["source_weights_key"], "qre_weights")
            self.assertEqual(bundle["num_active_members"], 2)
            self.assertEqual(bundle["members"][0]["sha256"], sha256_file(ck_dir / "alpha.pt"))
            self.assertEqual(bundle["members"][1]["sha256"], sha256_file(ck_dir / "beta" / "latest.pt"))
            self.assertEqual(bundle["scorecard"]["data"]["ood9_wr_pct"], 91.5)
            self.assertEqual(
                bundle["scorecard"]["sha256"],
                hashlib.sha256(scorecard_p.read_bytes()).hexdigest(),
            )

    def test_4_sim_hash_and_version_schema_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p_a = _make_tiny_v5_ckpt(
                tmp / "a.pt",
                seed=11,
                sim_hash="1111111111111111111111111111111111111111111111111111111111111111",
                sim_physics_version=SIM_PHYS_VER,
                v5_mask_version=V5_MASK_VERSION,
                cand_map_summary_dim=48,
                tag="a_tag",
            )
            p_b_phys = _make_tiny_v5_ckpt(
                tmp / "b_phys.pt",
                seed=12,
                sim_hash="1111111111111111111111111111111111111111111111111111111111111111",
                sim_physics_version="btdb-sim-v2025.0-OLD",
                v5_mask_version=V5_MASK_VERSION,
                tag="b_phys_tag",
            )
            p_b_mask = _make_tiny_v5_ckpt(
                tmp / "b_mask.pt",
                seed=13,
                sim_hash="1111111111111111111111111111111111111111111111111111111111111111",
                sim_physics_version=SIM_PHYS_VER,
                v5_mask_version="v5-mask-2025.0-OLD",
                tag="b_mask_tag",
            )
            p_b_hash = _make_tiny_v5_ckpt(
                tmp / "b_hash.pt",
                seed=14,
                sim_hash="2222222222222222222222222222222222222222222222222222222222222222",
                sim_physics_version=SIM_PHYS_VER,
                v5_mask_version=V5_MASK_VERSION,
                cand_map_summary_dim=0,
                tag="b_hash_tag",
            )

            # 1) SIM_PHYSICS_VERSION mismatch raises ValueError by default
            pj_phys = tmp / "pj_phys.json"
            pj_phys.write_text(
                json.dumps(
                    {
                        "deploy_minimax": {"weights": {"a": 0.5, "b": 0.5}},
                        "paths": {"a": str(p_a), "b": str(p_b_phys)},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx1:
                export_deploy_bundle(pj_phys, tmp / "o1.json", emit_warnings=False)
            self.assertIn("SIM_PHYSICS_VERSION", str(ctx1.exception))
            self.assertFalse((tmp / "o1.json").exists())

            # With allow_version_mismatch=True, succeeds with explicit flag & warning
            b_allow = export_deploy_bundle(
                pj_phys, tmp / "o1_allow.json", allow_version_mismatch=True, emit_warnings=False
            )
            self.assertFalse(b_allow["env"]["uniform_sim_physics_version"])
            self.assertTrue(any("SIM_PHYSICS_VERSION" in w for w in b_allow["warnings"]))

            # 2) V5_MASK_VERSION mismatch raises ValueError by default
            pj_mask = tmp / "pj_mask.json"
            pj_mask.write_text(
                json.dumps(
                    {
                        "deploy_minimax": {"weights": {"a": 0.5, "b": 0.5}},
                        "paths": {"a": str(p_a), "b": str(p_b_mask)},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx2:
                export_deploy_bundle(pj_mask, tmp / "o2.json", emit_warnings=False)
            self.assertIn("V5_MASK_VERSION", str(ctx2.exception))

            # 3) Matching physics & mask versions with differing sim_hash warns by default & fails on strict_sim_hash
            pj_hash = tmp / "pj_hash.json"
            pj_hash.write_text(
                json.dumps(
                    {
                        "deploy_minimax": {"weights": {"a": 0.6, "b": 0.4}},
                        "paths": {"a": str(p_a), "b": str(p_b_hash)},
                    }
                ),
                encoding="utf-8",
            )
            b_hash = export_deploy_bundle(pj_hash, tmp / "o3.json", emit_warnings=False)
            self.assertTrue(b_hash["env"]["uniform_sim_physics_version"])
            self.assertTrue(b_hash["env"]["uniform_v5_mask_version"])
            self.assertFalse(b_hash["env"]["uniform_sim_hash"])
            self.assertEqual(b_hash["env"]["cand_map_summary_dims"], {"a": 48, "b": 0})
            self.assertFalse(b_hash["env"]["uniform_cand_map_summary_dim"])
            self.assertTrue(any("sim_hash" in w for w in b_hash["warnings"]))
            self.assertTrue(any("cand_map_summary_dim" in w for w in b_hash["warnings"]))

            with self.assertRaises(ValueError) as ctx3:
                export_deploy_bundle(pj_hash, tmp / "o3_strict.json", strict_sim_hash=True, emit_warnings=False)
            self.assertIn("sim_hash", str(ctx3.exception))

    def test_5_round_trip_btdb_live_and_eval_r14_multimap_suite(self) -> None:
        """
        Synthesizes heterogeneous 1102-dim + 1103-dim checkpoints, exports a bundle with
        `--verify-load-cpu` via the CLI, and verifies full round-trip loading in BOTH
        `btdb_live/v5_adapter.py` AND `scripts/eval_r14_multimap_suite.py` (all views).
        """
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p_1102 = _make_tiny_v5_ckpt(
                tmp / "mem_1102.pt",
                seed=101,
                obs_dim=V5_OBS_DIM,
                tag="mem_1102_tag",
                update=250,
            )
            p_1103 = _make_tiny_v5_ckpt(
                tmp / "mem_1103.pt",
                seed=102,
                obs_dim=V5_OBS_DIM + 1,
                tag="mem_1103_tag",
                update=500,
            )
            payoff_p = tmp / "payoff_synth.json"
            payoff_p.write_text(
                json.dumps(
                    {
                        "schema": "v5_nash_payoff_v1",
                        "env": {
                            "sim_hash": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                            "mask_version": V5_MASK_VERSION,
                        },
                        "meta": {
                            "paths": {
                                "mem_1102": str(p_1102),
                                "mem_1103": str(p_1103),
                            },
                            "deploy_minimax": {
                                "solver": "simplex_lp",
                                "weights": {
                                    "mem_1102": 0.625,
                                    "mem_1103": 0.250,
                                    "dfa_ref": 0.125,  # bot with weight -> excluded + loud warn
                                },
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            bundle_p = tmp / "deploy_bundle.json"

            buf_out, buf_err = io.StringIO(), io.StringIO()
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                rc = export_cli_main(
                    [
                        "--payoff-json",
                        str(payoff_p),
                        "--out",
                        str(bundle_p),
                        "--min-weight",
                        "1e-4",
                        "--verify-load-cpu",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("dfa_ref", buf_err.getvalue())
            self.assertIn("CPU VERIFY PASS", buf_out.getvalue())
            self.assertTrue(bundle_p.exists())

            bundle = json.loads(bundle_p.read_text(encoding="utf-8"))
            self.assertEqual(bundle["schema"], BUNDLE_SCHEMA)
            self.assertAlmostEqual(bundle["weights"]["mem_1102"], 0.625 / 0.875, places=6)
            self.assertAlmostEqual(bundle["weights"]["mem_1103"], 0.250 / 0.875, places=6)
            self.assertLess(abs(sum(bundle["weights"].values()) - 1.0), WEIGHT_DRIFT_TOL)
            self.assertTrue(bundle["verification"]["verified_load_cpu"])
            self.assertTrue(bundle["verification"]["all_members_passed"])
            self.assertEqual(set(bundle["verification"]["members"].keys()), {"mem_1102", "mem_1103"})

            # 1) Round-trip into btdb_live/v5_adapter.py
            entries, dm_meta = load_deploy_minimax_spec(bundle_p)
            self.assertEqual({n for n, _, _ in entries}, {"mem_1102", "mem_1103"})
            self.assertAlmostEqual(sum(w for _, _, w in entries), 1.0, places=9)
            agent = V5LiveAgent(ensemble_json=bundle_p, map_slug="offside", device="cpu", deterministic=True, seed=7)
            self.assertEqual(set(agent.member_names), {"mem_1102", "mem_1103"})

            # 2) Round-trip into scripts/eval_r14_multimap_suite.py across ALL supported views
            model_cache: Dict[str, Any] = {}
            for view in ("auto", "deploy_minimax", "nash"):
                subj = load_ensemble_from_payoff_json(
                    bundle_p,
                    label=f"bundle_{view}",
                    view=view,
                    min_weight=1e-4,
                    device=torch.device("cpu"),
                    amp_dtype=torch.float32,
                    expected_sim_hash="",
                    allow_hash_mismatch=True,
                    model_cache=model_cache,
                )
                self.assertTrue(subj.is_ensemble)
                self.assertEqual({m.name for m in subj.members}, {"mem_1102", "mem_1103"})
                w_map = {m.name: m.weight for m in subj.members}
                self.assertAlmostEqual(w_map["mem_1102"], bundle["weights"]["mem_1102"], places=6)
                self.assertAlmostEqual(w_map["mem_1103"], bundle["weights"]["mem_1103"], places=6)

    def test_6_real_r12_deploy_minimax_bundle_and_live_dryrun(self) -> None:
        if not R12_PAYOFF_JSON.exists():
            self.skipTest(f"Committed R12 payoff JSON absent: {R12_PAYOFF_JSON}")

        raw = json.loads(R12_PAYOFF_JSON.read_text(encoding="utf-8"))
        paths = (raw.get("meta") or {}).get("paths") or {}
        dm_w = ((raw.get("meta") or {}).get("deploy_minimax") or {}).get("weights") or {}
        missing = [
            name
            for name, w in dm_w.items()
            if float(w) >= 1e-4 and not (ROOT / str(paths.get(name, "")).replace("\\", "/")).exists()
        ]
        if missing:
            self.skipTest(f"R12 active checkpoints absent on disk: {missing}")

        with tempfile.TemporaryDirectory() as td:
            out_bundle = Path(td) / "r12_deploy_bundle.json"
            bundle = export_deploy_bundle(
                R12_PAYOFF_JSON,
                out_bundle,
                min_weight=1e-4,
                verify_load_cpu=True,
                emit_warnings=False,
            )
            self.assertEqual(bundle["schema"], BUNDLE_SCHEMA)
            self.assertEqual(bundle["num_active_members"], 2)
            self.assertEqual(set(bundle["weights"].keys()), {"v5_psro_g1_s2", "r11_v5_psro_g2_s2"})
            self.assertAlmostEqual(bundle["weights"]["v5_psro_g1_s2"], 0.56220096, places=6)
            self.assertAlmostEqual(bundle["weights"]["r11_v5_psro_g2_s2"], 0.43779904, places=6)
            self.assertLess(bundle["weight_drift"], WEIGHT_DRIFT_TOL)
            self.assertTrue(bundle["env"]["uniform_sim_physics_version"])
            self.assertTrue(bundle["env"]["uniform_v5_mask_version"])
            self.assertTrue(bundle["verification"]["verified_load_cpu"])
            self.assertTrue(bundle["verification"]["all_members_passed"])
            self.assertEqual(bundle["verification"]["num_members_verified"], 2)

            # Verify eval_r14_multimap_suite.py loads the real R12 bundle cleanly on CPU
            subj = load_ensemble_from_payoff_json(
                out_bundle,
                label="r12_bundle",
                view="auto",
                min_weight=1e-4,
                device=torch.device("cpu"),
                amp_dtype=torch.float32,
                expected_sim_hash="",
                allow_hash_mismatch=True,
                model_cache={},
            )
            self.assertEqual({m.name for m in subj.members}, {"v5_psro_g1_s2", "r11_v5_psro_g2_s2"})

            # Verify btdb_live/run_live.py dry-run compatibility on offline calibration frame (CPU-only)
            if OFFLINE_CALIB_PNG.exists():
                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = ""
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "btdb_live.run_live",
                        "--v5-ensemble-json",
                        str(out_bundle),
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
                    timeout=60,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    msg=f"btdb_live.run_live dry-run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
                )
                self.assertIn("[btdb_live] Arch=v5-OraclePtr(", proc.stdout)
                self.assertIn("[step 0000", proc.stdout)

        # Also verify extracting nash_weights from R12 post_main excludes dfa_ref with loud warning
        if R12_POST_MAIN_JSON.exists():
            raw_pm = json.loads(R12_POST_MAIN_JSON.read_text(encoding="utf-8"))
            pm_paths = (raw_pm.get("meta") or {}).get("paths") or {}
            pm_nash = ((raw_pm.get("h2h") or {}).get("nash") or {}).get("weights") or {}
            pm_missing = [
                name
                for name, w in pm_nash.items()
                if name != "dfa_ref"
                and float(w) >= 1e-4
                and not (ROOT / str(pm_paths.get(name, "")).replace("\\", "/")).exists()
            ]
            if not pm_missing:
                with tempfile.TemporaryDirectory() as td2:
                    b_pm = export_deploy_bundle(
                        R12_POST_MAIN_JSON,
                        Path(td2) / "r12_nash_bundle.json",
                        weights_key="nash_weights",
                        min_weight=1e-4,
                        emit_warnings=False,
                    )
                    self.assertNotIn("dfa_ref", b_pm["weights"])
                    self.assertTrue(any("dfa_ref" in w for w in b_pm["warnings"]))
                    self.assertLess(b_pm["weight_drift"], WEIGHT_DRIFT_TOL)


if __name__ == "__main__":
    unittest.main(verbosity=2)
