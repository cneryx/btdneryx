"""
CPU-Only Verification Suite for R14 Stage 0:
  - Zero-leakage `eval_r14_multimap_suite.py` map partitions (`OOD9`, `OOD_EXT15`, `OOD25`)
  - `D_map=48` (`cand_map_summary`) wiring in `eval_r14_multimap_suite.py`, `forensics_matchup.py`,
    and `btdb_live/v5_adapter.py`

Run (CPU-only):
    $env:CUDA_VISIBLE_DEVICES=""
    .venv/Scripts/python.exe -m unittest tests/test_r14_eval_and_live_map_summary.py -v
"""

from __future__ import annotations

import os
import py_compile
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

# Enforce strict CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from btdb_live.config import V5_NUM_TYPES, V5_OBS_DIM, load_specs
from btdb_live.map_loader import load_map_profile
from btdb_live.state_tracker import LiveStateTracker
from btdb_live.v5_adapter import (
    V5LiveAgent,
    _infer_map_summary_dim,
    build_v5_live_masks,
    build_v5_live_obs,
)
from rl.cand_map_summary import CAND_MAP_SUMMARY_DIM
from rl.map_partitions import (
    HELD_OUT_BP,
    HELD_OUT_EXTENDED,
    HELD_OUT_OOD7,
    HELD_OUT_OOD8,
    HELD_OUT_OOD9,
    OOD25,
    POOL_RESERVE,
    TRAIN_PRIOR,
    TRAIN_R12,
    TRAIN_R13,
    TRAIN_R14,
    resolve_map_paths,
)
from rl.train_v5 import (
    V5_NUM_PTR_TYPES,
    V5_ORACLE_K_DEFAULT,
    V5DFAGruPolicy,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
)
from scripts import eval_r14_multimap_suite as eval_suite
from scripts import forensics_matchup


def _save_tiny_v5_ckpt(
    path: Path,
    *,
    seed: int,
    map_summary_dim: int = 0,
    include_meta_dim: bool = True,
    nonzero_map_res: bool = False,
    use_legacy_proj_keys: bool = False,
) -> Path:
    torch.manual_seed(seed)
    model = V5DFAGruPolicy(
        obs_dim=V5_OBS_DIM,
        num_types=V5_NUM_TYPES,
        spatial_arch="oracle_ptr",
        z_dim=4,
        hidden=64,
        gru_dim=48,
        ptr_dim=32,
        oracle_feat_dim=17,
        spatial_feat_dim=11,
        has_ep_locked_feature=False,
        map_summary_dim=int(map_summary_dim),
    )

    if map_summary_dim > 0 and nonzero_map_res:
        with torch.no_grad():
            assert model.actor_map_res is not None and model.critic_map_res is not None
            torch.nn.init.normal_(model.actor_map_res.fc2.weight, mean=0.0, std=0.25)
            torch.nn.init.normal_(model.actor_map_res.fc2.bias, mean=0.0, std=0.05)
            torch.nn.init.normal_(model.critic_map_res.fc2.weight, mean=0.0, std=0.25)
            torch.nn.init.normal_(model.critic_map_res.fc2.bias, mean=0.0, std=0.05)

    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if map_summary_dim > 0:
        assert "actor_map_res.fc2.weight" in sd and "actor_map_res.fc2.bias" in sd
        assert "critic_map_res.fc2.weight" in sd and "critic_map_res.fc2.bias" in sd
    if use_legacy_proj_keys and map_summary_dim > 0:
        for res_k, leg_k in (
            ("actor_map_res.fc2.weight", "actor_map_proj.weight"),
            ("actor_map_res.fc2.bias", "actor_map_proj.bias"),
            ("critic_map_res.fc2.weight", "critic_map_proj.weight"),
            ("critic_map_res.fc2.bias", "critic_map_proj.bias"),
        ):
            sd[leg_k] = sd.pop(res_k)

    payload: Dict[str, Any] = {
        "model": sd,
        "arch": "v5_dfa_gru",
        "spatial_arch": "oracle_ptr",
        "obs_dim": int(V5_OBS_DIM),
        "has_ep_locked_feature": False,
        "num_types": int(V5_NUM_TYPES),
        "z_dim": 4,
        "hidden": 64,
        "gru_dim": 48,
        "ptr_dim": 32,
        "oracle_feat_dim": 17,
        "spatial_feat_dim": 11,
        "disable_reserve": True,
        "wait1_only": False,
        "forbid_farm": False,
        "strategy_z": "zero",
        "sim2real": True,
    }
    if include_meta_dim:
        payload["map_summary_dim"] = int(map_summary_dim)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(path))
    return path


class TestR14EvalAndLiveMapSummary(unittest.TestCase):
    # =========================================================================
    # 1. P0-1 Zero-Leakage & OOD25 Reporting Verification
    # =========================================================================

    def test_1_eval_r14_multimap_suite_zero_leakage_and_partition_parity(self) -> None:
        ood9_slugs = tuple(e["slug"] for e in eval_suite.OOD9_MAPS)
        ood_ext_slugs = tuple(e["slug"] for e in eval_suite.OOD_EXT_MAPS)
        ood25_slugs = tuple(e["slug"] for e in eval_suite.OOD25_MAPS)

        # Exact match against rl.map_partitions single source of truth
        self.assertEqual(ood9_slugs, HELD_OUT_OOD9)
        self.assertEqual(ood_ext_slugs, HELD_OUT_EXTENDED)
        self.assertEqual(ood25_slugs, OOD25)
        self.assertEqual(len(ood9_slugs), 9)
        self.assertEqual(len(ood_ext_slugs), 15)
        self.assertEqual(len(ood25_slugs), 25)

        # Exact path resolution
        self.assertEqual([e["path"] for e in eval_suite.OOD9_MAPS], resolve_map_paths(HELD_OUT_OOD9))
        self.assertEqual([e["path"] for e in eval_suite.OOD_EXT_MAPS], resolve_map_paths(HELD_OUT_EXTENDED))
        self.assertEqual([e["path"] for e in eval_suite.OOD25_MAPS], resolve_map_paths(OOD25))

        # 0% overlap with ALL training and reserve splits
        forbidden_splits = {
            "TRAIN_R12": set(TRAIN_R12),
            "TRAIN_R13": set(TRAIN_R13),
            "TRAIN_R14": set(TRAIN_R14),
            "TRAIN_PRIOR": set(TRAIN_PRIOR),
            "POOL_RESERVE": set(POOL_RESERVE),
        }
        for eval_name, eval_slugs in (
            ("OOD9_MAPS", set(ood9_slugs)),
            ("OOD_EXT_MAPS", set(ood_ext_slugs)),
            ("OOD25_MAPS", set(ood25_slugs)),
        ):
            for split_name, split_set in forbidden_splits.items():
                overlap = eval_slugs.intersection(split_set)
                self.assertEqual(
                    overlap,
                    set(),
                    f"Leakage detected: {eval_name} overlaps {split_name} on {sorted(overlap)}",
                )

        # Verify all previously leaked maps are strictly absent from OOD_EXT_MAPS
        for leaked in ("area_52", "a_game", "inlets", "in_ruins", "marsh", "interchange", "hot_tub"):
            self.assertNotIn(leaked, ood_ext_slugs)

        # Verify suite parsing includes ood25
        self.assertEqual(eval_suite.parse_suites("ood25"), ["ood25"])
        self.assertEqual(eval_suite.parse_suites("ood9,ood_ext"), ["ood9", "ood_ext"])

        # Verify JSON & Markdown reporting explicitly contain OOD9, OOD8, OOD7, battle_river,
        # bloon_circles, battle_park, OOD_EXT15, and OOD25
        dummy_stat = {
            "games": 100,
            "wins": 90,
            "draws": 0,
            "losses": 10,
            "wdl": "90-0-10",
            "wr_pct": 90.0,
            "wilson_ci95_pct": [82.6, 94.5],
            "boot_ci95_pct": [84.0, 95.0],
        }
        per_map_25 = {
            slug: {"gm": dummy_stat, "pf": dummy_stat, "combined": dummy_stat}
            for slug in OOD25
        }
        synth_ood25 = {
            "suite": "ood25",
            "seat": "P0",
            "num_maps": 25,
            "by_bot": {"Grandmaster": dummy_stat, "ProFarm": dummy_stat},
            "total": dummy_stat,
            "ood9": dummy_stat,
            "ood8": dummy_stat,
            "ood7": dummy_stat,
            "battle_river": dummy_stat,
            "bloon_circles": dummy_stat,
            "battle_park": dummy_stat,
            "ood_ext15": dummy_stat,
            "ood25": dummy_stat,
            "per_map": per_map_25,
        }
        splits_json = eval_suite.build_ood_splits_summary({"ood25": synth_ood25})
        for key in ("OOD9", "OOD8", "OOD7", "battle_river", "bloon_circles", "battle_park", "OOD_EXT15", "OOD25"):
            self.assertIsNotNone(splits_json[key], f"Missing {key} in build_ood_splits_summary")

        synth_report = {
            "timestamp_utc": "2026-12-26T00:00:00Z",
            "elapsed_s": 1.0,
            "env": {
                "device": "cpu",
                "dtype": "torch.float32",
                "offside_sim_hash": "deadbeef",
                "sim_physics_version": "test",
                "mask_version": "test",
                "v5_obs_dim": V5_OBS_DIM,
            },
            "config": {
                "suites": ["ood25"],
                "sim2real": True,
                "greedy": False,
                "seed": 1,
                "boot_resamples": 100,
            },
            "subjects": [
                {
                    "meta": {
                        "label": "test_pol",
                        "is_ensemble": False,
                        "spatial_arch": "oracle_ptr",
                        "obs_dim": V5_OBS_DIM,
                        "has_ep_locked_feature": False,
                        "update": 1,
                        "disable_reserve": True,
                        "path": "dummy.pt",
                    },
                    "ood_splits_summary": splits_json,
                    "suites": {"ood25": synth_ood25},
                }
            ],
        }
        md = eval_suite.render_markdown_report(synth_report)
        for token in ("OOD9", "OOD8", "OOD7", "battle_river", "bloon_circles", "battle_park", "OOD_EXT15", "OOD25"):
            self.assertIn(token, md, f"Markdown report missing explicit split token {token!r}")

    # =========================================================================
    # 2. P0-2 `btdb_live/v5_adapter.py` Legacy (0) & R14 (48) CPU Inference
    # =========================================================================

    def test_2_btdb_live_loads_legacy_and_map_summary_48_checkpoints_cpu(self) -> None:
        specs = load_specs()
        offside_prof = load_map_profile("offside", legacy_offside=False)
        bc_prof = load_map_profile("bloon_circles", legacy_offside=False)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt_legacy = _save_tiny_v5_ckpt(
                tmp / "legacy_d0.pt",
                seed=11,
                map_summary_dim=0,
                include_meta_dim=False,
            )
            ckpt_r14_meta = _save_tiny_v5_ckpt(
                tmp / "r14_d48_meta.pt",
                seed=22,
                map_summary_dim=CAND_MAP_SUMMARY_DIM,
                include_meta_dim=True,
                nonzero_map_res=True,
            )
            ckpt_r14_fallback_res = _save_tiny_v5_ckpt(
                tmp / "r14_d48_fallback_res.pt",
                seed=22,
                map_summary_dim=CAND_MAP_SUMMARY_DIM,
                include_meta_dim=False,
                nonzero_map_res=True,
            )
            ckpt_r14_fallback_proj = _save_tiny_v5_ckpt(
                tmp / "r14_d48_fallback_proj.pt",
                seed=22,
                map_summary_dim=CAND_MAP_SUMMARY_DIM,
                include_meta_dim=False,
                nonzero_map_res=True,
                use_legacy_proj_keys=True,
            )

            # Verify fallback dimension inference across all state_dict formats
            self.assertEqual(
                _infer_map_summary_dim({}, {"actor_map_res.fc2.weight": torch.zeros(64, 48)}),
                48,
            )
            self.assertEqual(
                _infer_map_summary_dim({}, {"actor_map_proj.weight": torch.zeros(64, 48)}),
                48,
            )
            self.assertEqual(_infer_map_summary_dim({}, {}), 0)

            # 1) Legacy map_summary_dim=0 checkpoint loads & runs cleanly on CPU
            agent_leg = V5LiveAgent(
                ckpt_path=ckpt_legacy,
                map_slug="offside",
                device="cpu",
                deterministic=True,
                seed=101,
                specs=specs,
            )
            self.assertEqual(agent_leg.active_member.map_summary_dim, 0)
            self.assertEqual(tuple(agent_leg.map_summary.shape), (1, CAND_MAP_SUMMARY_DIM))
            self.assertTrue(torch.isfinite(agent_leg.map_summary).all())

            tracker = LiveStateTracker(specs, practice_mode=False, old_school=False, map_profile=offside_prof)
            tracker.round_num = 5
            tracker.cash = 1000.0
            for _ in range(4):
                dec, obs_np, tmask = agent_leg.step_live(
                    tracker, map_profile=offside_prof, respect_wait_cadence=False
                )
                self.assertTrue(np.all(np.isfinite(obs_np)))
                self.assertTrue(bool(tmask[dec.act_type]))
                self.assertTrue(np.isfinite(dec.value_est))
                self.assertGreaterEqual(dec.value_est, 0.0)
                self.assertLessEqual(dec.value_est, 1.0)

            # 2) Synthetic map_summary_dim=48 checkpoints (explicit meta, actor_map_res.fc2 fallback,
            #    and actor_map_proj fallback) all load cleanly on CPU & produce finite legal actions
            for ck_path in (ckpt_r14_meta, ckpt_r14_fallback_res, ckpt_r14_fallback_proj):
                with self.subTest(ckpt=ck_path.name):
                    agent = V5LiveAgent(
                        ckpt_path=ck_path,
                        map_slug="offside",
                        device="cpu",
                        deterministic=True,
                        seed=202,
                        specs=specs,
                    )
                    self.assertEqual(agent.active_member.map_summary_dim, CAND_MAP_SUMMARY_DIM)
                    self.assertIn("offside", agent.active_member.map_summary_cache)
                    ms_off = agent.active_member.map_summary_cache["offside"]
                    self.assertEqual(tuple(ms_off.shape), (1, CAND_MAP_SUMMARY_DIM))
                    self.assertTrue(torch.isfinite(ms_off).all())

                    obs_fixed = build_v5_live_obs(tracker, map_profile=offside_prof)
                    tmask_off, pmask_off, cmask_off = build_v5_live_masks(
                        tracker, agent.oracle_table, disable_reserve=True
                    )
                    dec_off = agent.act(obs_fixed, tmask_off, pmask_off, cmask_off, map_profile=offside_prof)
                    self.assertTrue(bool(tmask_off[dec_off.act_type]))
                    self.assertTrue(np.isfinite(dec_off.value_est))

                    # Switching to bloon_circles caches a distinct finite (1, 48) map_summary and
                    # changes critic value / actor logits on identical obs when weights are non-zero!
                    agent.set_map("bloon_circles")
                    agent.reset_match()
                    ms_bc = agent.active_member.map_summary_cache["bloon_circles"]
                    self.assertEqual(tuple(ms_bc.shape), (1, CAND_MAP_SUMMARY_DIM))
                    self.assertTrue(torch.isfinite(ms_bc).all())
                    self.assertGreater(float(torch.norm(ms_off - ms_bc).item()), 0.5)

                    tmask_bc, pmask_bc, cmask_bc = build_v5_live_masks(
                        tracker, agent.oracle_table, disable_reserve=True
                    )
                    dec_bc = agent.act(obs_fixed, tmask_bc, pmask_bc, cmask_bc, map_profile=bc_prof)
                    self.assertTrue(bool(tmask_bc[dec_bc.act_type]))
                    self.assertTrue(np.isfinite(dec_bc.value_est))
                    self.assertNotAlmostEqual(dec_off.value_est, dec_bc.value_est, places=5)

                    # Fail-fast check: missing map_summary for map_summary_dim > 0 raises RuntimeError
                    agent.active_member.map_summary_cache.clear()
                    with self.assertRaises(RuntimeError):
                        agent.act(obs_fixed, tmask_bc, pmask_bc, cmask_bc, map_profile=bc_prof)

    # =========================================================================
    # 3. P0-2 Compilation & `(M, 48)` Precomputation in Eval & Forensics
    # =========================================================================

    def test_3_eval_suite_and_forensics_compile_and_precompute_map_summaries(self) -> None:
        # 1) Compile all three owned production modules cleanly
        for rel in (
            "scripts/eval_r14_multimap_suite.py",
            "scripts/forensics_matchup.py",
            "btdb_live/v5_adapter.py",
        ):
            py_compile.compile(str(REPO_ROOT / rel), doraise=True)

        # 2) Verify SubjectBatchContext precomputes finite (M, 48) map_summaries_g and executes act()
        map_paths = resolve_map_paths(["offside", "bloon_circles"])
        env = btdb_env.VecOffsideEnv(
            "data", 2, 6, 2000, 21, 0.0, False, map_paths, 0, True, False, 12345
        )
        device = torch.device("cpu")
        amp_dtype = torch.float32
        bm64 = _make_bit_masks_64(device)
        bm24 = _make_bit_masks_24(device)
        bm16 = _make_bit_masks_16(device)

        torch.manual_seed(77)
        model = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM,
            num_types=V5_NUM_TYPES,
            spatial_arch="oracle_ptr",
            z_dim=4,
            hidden=64,
            gru_dim=48,
            ptr_dim=32,
            oracle_feat_dim=17,
            spatial_feat_dim=11,
            has_ep_locked_feature=False,
            map_summary_dim=CAND_MAP_SUMMARY_DIM,
        ).to(device).eval()

        subject = eval_suite.PolicySubject(
            label="tiny_oracle",
            is_ensemble=False,
            members=[
                eval_suite.PolicyMember(
                    name="tiny_oracle",
                    weight=1.0,
                    model=model,
                    meta={
                        "path": "tiny.pt",
                        "obs_dim": V5_OBS_DIM,
                        "has_ep_locked_feature": False,
                        "spatial_arch": "oracle_ptr",
                        "update": 0,
                        "strategy_z": "zero",
                        "disable_reserve": True,
                        "wait1_only": False,
                        "forbid_farm": False,
                    },
                )
            ],
        )
        ctx = eval_suite.SubjectBatchContext(
            subject, env, "oracle_ptr", device, amp_dtype, bm64, bm24, bm16
        )
        self.assertIsNotNone(ctx.map_summaries_g)
        assert ctx.map_summaries_g is not None
        self.assertEqual(tuple(ctx.map_summaries_g.shape), (2, CAND_MAP_SUMMARY_DIM))
        self.assertTrue(torch.isfinite(ctx.map_summaries_g).all())
        self.assertGreater(
            float(torch.norm(ctx.map_summaries_g[0] - ctx.map_summaries_g[1]).item()),
            1.0,
        )

        # 3) Verify exact forensics precomputation parity & module wiring
        cf_np, _ = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        cand_feats_g = torch.from_numpy(cf_np).to(device, dtype=amp_dtype)
        forensics_ms = forensics_matchup.build_cand_map_summary(cand_feats_g).to(
            device=device, dtype=amp_dtype
        )
        self.assertEqual(tuple(forensics_ms.shape), (2, CAND_MAP_SUMMARY_DIM))
        self.assertTrue(torch.isfinite(forensics_ms).all())
        self.assertTrue(torch.allclose(ctx.map_summaries_g, forensics_ms, atol=1e-6))

        # 4) Smoke-test one batched SubjectBatchContext.act() call on CPU
        obs_np = np.empty((2, V5_OBS_DIM), dtype=np.uint16)
        tm_np = np.empty((2, V5_NUM_TYPES), dtype=np.bool_)
        pm_np = np.empty((2, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand_np = np.empty((2, 3, 2), dtype=np.uint64)
        mids_np = np.empty((2,), dtype=np.int64)
        env.reset_v5_into_bf16(
            obs_np, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np
        )
        obs_g = torch.from_numpy(obs_np).view(torch.bfloat16).to(device, dtype=amp_dtype)
        tm_g = torch.from_numpy(tm_np).to(device)
        pm_g = torch.from_numpy(pm_np.view(np.int32)).to(device)
        pb_g = torch.from_numpy(cand_np.view(np.int64)).to(device)
        mi_g = torch.from_numpy(mids_np).to(device)
        aw_bool = np.ones((2,), dtype=bool)
        aw_g = torch.from_numpy(aw_bool).to(device)
        bstate = ctx.init_batch_state(np.zeros((2,), dtype=np.int32))
        at_np, a1_np, a2_np = ctx.act(
            bstate, env, 0, obs_g, obs_g, tm_g, pm_g, pb_g, mi_g, mids_np, aw_bool, aw_g, greedy=True
        )
        self.assertEqual(at_np.shape, (2,))
        self.assertEqual(a1_np.shape, (2,))
        self.assertEqual(a2_np.shape, (2,))
        for i in range(2):
            self.assertTrue(bool(tm_np[i, int(at_np[i])]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
