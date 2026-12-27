"""
CPU-Only End-to-End Router Dispatch, Sim-vs-Adapter Parity, UI Mapping & Latency Audit Suite (R17).

Verifies:
  1. All-66-Map Router Dispatch (`logs/r16_gen7/deploy_router.json`):
       - `offside` routes to the 6-member Offside `deploy_minimax` portfolio with deterministic
         seeded sampling matching portfolio weights within statistical tolerance across 200 draws
         (plus exact sequence reproducibility and shared-checkpoint RAM deduplication: 7 slots -> 6 models).
       - All 65 remaining active maps route 100% to the `default` (`multimap`) route
         (`r16_s1_gen`, `map_summary_dim=48`) with finite `(1, 48)` `cand_map_summary` vectors.
  2. Real-Sim vs Adapter Action Legality, Exact Parity & CPU Latency (`btdb_env` / `btdb_py`):
       - Runs real CPU episodes via `btdb_env.VecOffsideEnv` across 5 diverse maps:
         `offside`, `bloon_circles`, `battle_park`, `battle_river`, `a_game`.
       - Verifies exact observation (`apply_v5_sim2real_mask_np` vs `rl.train_v5.apply_sim2real_obs_mask`),
         oracle table (`cand_feats`/`cand_xy`), `D_map=48` `cand_map_summary`, GRU hidden state,
         and policy forward-pass logit parity (`max_abs_diff < 1e-5` on identical obs/hidden states)
         against an independently loaded `rl.train_v5.load_v5_model` reference.
       - Verifies 100% legal action outputs (0 out-of-mask actions, 0 crashes, 0 NaNs).
       - Verifies CPU decision latency (`p50`, `p95`, `p99`, `max` ms) vs the `300 ms` live budget.
  3. Exact Live UI Mapping Verification:
       - `GroupedRainbows` (`act_type=51`, `send_idx=23`) -> Page 1 Slot 6 (`PRIVATE_SEND_UI_UV[6]`)
         with zero Camo/Regrow modifier clicks on both `left` and `right` sides.
       - `PlaceSpikesSentExit` (`act_type=26`) targets `sent_paths[0]` at `frac=0.94` on
         `offside`, `bloon_circles`, and `battle_park` (verifying `offside` targets `sent_paths[0]`
         rather than `ai_paths[0]`, ~390 px apart) with strictly in-bounds `[0, 800]x[0, 600]` clicks.

Run (strictly CPU-only):
    $env:CUDA_VISIBLE_DEVICES=""; $env:RAYON_NUM_THREADS="2"; $env:OMP_NUM_THREADS="2"; $env:MKL_NUM_THREADS="2"
    .\.venv\Scripts\python.exe tests/test_btdb_live_r17_parity.py
"""

from __future__ import annotations

from collections import Counter
import json
import math
import os
from pathlib import Path
import sys
import time
import unittest
from typing import Any, Dict, List, Optional, Tuple

# Strictly enforce CPU-only and low thread footprint before importing torch / btdb_env
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("RAYON_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import torch

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import btdb_env
from btdb_live import executor as executor_mod
from btdb_live.benchmark_readiness import RecordingExecutor, summarize_latencies_ms
from btdb_live.capture import ClientRect
from btdb_live.config import (
    DATA_DIR,
    MAP_HEIGHT,
    MAP_WIDTH,
    UI_UV,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K,
    V5_PLACE_TYPES,
    V5_PTR_TYPE_START,
    V5_SEND_TYPE_START,
    load_specs,
)
from btdb_live.executor import (
    CAMO_MOD_UV,
    PRIVATE_SEND_UI_UV,
    REGROW_MOD_UV,
    resolve_send_ui_page_slot,
)
from btdb_live.map_loader import load_map_profile
from btdb_live.state_tracker import LiveStateTracker
from btdb_live.v5_adapter import (
    DEPLOY_ROUTER_SCHEMA,
    V5LiveAgent,
    _polyline_point_at_frac,
    apply_v5_sim2real_mask_np,
    is_deploy_router_json,
    sample_spike_xy,
)
from btdb_live.vision import DetectedBloon
from rl.cand_map_summary import CAND_MAP_SUMMARY_DIM, build_cand_map_summary
from rl.map_partitions import ALL_ACTIVE_MAPS
from rl.train_v5 import (
    V5_ORACLE_K_DEFAULT,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
    load_v5_model,
    make_strategy_z_tensor,
)


DEPLOY_ROUTER_JSON = ROOT / "logs" / "r16_gen7" / "deploy_router.json"
PARITY_MAPS: Tuple[str, ...] = (
    "offside",
    "bloon_circles",
    "battle_park",
    "battle_river",
    "a_game",
)
SPIKE_CHECK_MAPS: Tuple[str, ...] = ("offside", "bloon_circles", "battle_park")
LIVE_TICK_BUDGET_MS = 300.0
LOGIT_PARITY_TOL = 1e-5
OBS_PARITY_TOL = 1e-6


def _unpack_ptr_masks_u32(pm_row: np.ndarray) -> np.ndarray:
    """Unpack `(14,)` uint32 bitmasks from Rust `btdb_env` into `(14, 24)` bool array."""
    bits = np.arange(24, dtype=np.uint32)[None, :]
    return ((pm_row.astype(np.uint32)[:, None] >> bits) & np.uint32(1)) != 0


def _unpack_cand_masks_u64(cand_row: np.ndarray) -> np.ndarray:
    """Unpack `(3, 2)` uint64 bitmasks from Rust `btdb_env` into `(3, 128)` bool array."""
    bits = np.arange(64, dtype=np.uint64)[None, :]
    lo = ((cand_row[:, 0:1].astype(np.uint64) >> bits) & np.uint64(1)) != 0
    hi = ((cand_row[:, 1:2].astype(np.uint64) >> bits) & np.uint64(1)) != 0
    return np.concatenate((lo, hi), axis=1)


def _select_masked_argmax_ref(logits_1d: torch.Tensor, mask_1d: np.ndarray) -> int:
    n = int(logits_1d.shape[0])
    m_bool = np.asarray(mask_1d[:n], dtype=np.bool_)
    if not np.any(m_bool):
        return 0
    arr = logits_1d.detach().cpu().float().numpy()
    masked = np.where(m_bool, arr, -1e9)
    return int(np.argmax(masked))


class TestBtdbLiveR17Parity(unittest.TestCase):
    """Comprehensive CPU-only R17 `btdb_live` router dispatch, sim parity, UI mapping & latency suite."""

    @classmethod
    def setUpClass(cls) -> None:
        if not DEPLOY_ROUTER_JSON.exists():
            raise unittest.SkipTest(f"Missing R16 deploy router JSON: {DEPLOY_ROUTER_JSON}")
        cls.router_data: Dict[str, Any] = json.loads(DEPLOY_ROUTER_JSON.read_text(encoding="utf-8"))
        cls.specs = load_specs()
        cls.agent = V5LiveAgent(
            router_json=DEPLOY_ROUTER_JSON,
            map_slug="offside",
            device="cpu",
            deterministic=True,
            seed=202617,
            specs=cls.specs,
        )
        cls.audit_summary: Dict[str, Any] = {}

    def test_1_all_66_map_router_dispatch_and_seeded_sampling(self) -> None:
        """
        Verify `logs/r16_gen7/deploy_router.json` routes:
          - `offside` -> 6-member Offside `deploy_minimax` portfolio (200 deterministic seeded draws
            match portfolio weights within statistical tolerance + exact reproducibility).
          - All other 65 active maps -> `default` (`multimap`) route (`r16_s1_gen`, `D_map=48`).
        """
        self.assertTrue(is_deploy_router_json(DEPLOY_ROUTER_JSON))
        self.assertEqual(self.router_data["schema"], DEPLOY_ROUTER_SCHEMA)
        self.assertEqual(len(ALL_ACTIVE_MAPS), 66)

        agent = self.agent
        self.assertTrue(agent.is_router)
        self.assertEqual(agent.device.type, "cpu")
        # 6 offside members + 1 default member sharing r16_s1_gen.pt -> 6 unique loaded models in RAM
        self.assertEqual(agent.num_unique_loaded_models, 6)

        off_r16 = next(m for m in agent.route_members["offside"] if m.name == "r16_s1_gen")
        def_r16 = next(m for m in agent.route_members["default"] if m.name == "r16_s1_gen")
        self.assertIs(off_r16.model, def_r16.model, "Shared r16_s1_gen checkpoint must be RAM-deduplicated")

        # 1a. Verify deterministic seeded sampling on `offside` across 200 draws
        expected_offside_weights: Dict[str, float] = dict(
            self.router_data["routes"]["offside"]["weights"]
        )
        expected_offside_members = set(expected_offside_weights.keys())
        self.assertEqual(len(expected_offside_members), 6)

        n_draws = 200
        sampler_a = V5LiveAgent(
            router_json=DEPLOY_ROUTER_JSON,
            map_slug="offside",
            device="cpu",
            deterministic=True,
            seed=202617,
            specs=self.specs,
        )
        sampler_b = V5LiveAgent(
            router_json=DEPLOY_ROUTER_JSON,
            map_slug="offside",
            device="cpu",
            deterministic=True,
            seed=202617,
            specs=self.specs,
        )
        draws_a: List[str] = []
        draws_b: List[str] = []
        for _ in range(n_draws):
            ma = sampler_a.reset_match()
            mb = sampler_b.reset_match()
            self.assertIn(ma, expected_offside_members)
            self.assertEqual(float(sampler_a.hx.abs().max().item()), 0.0)
            draws_a.append(ma)
            draws_b.append(mb)

        self.assertEqual(
            draws_a,
            draws_b,
            "Deterministic seeded router sampling must be 100% reproducible across identical seeds",
        )

        counts = Counter(draws_a)
        max_abs_err = 0.0
        sampling_report: Dict[str, Dict[str, float]] = {}
        for name, target_p in expected_offside_weights.items():
            emp_p = counts[name] / float(n_draws)
            se = math.sqrt(target_p * (1.0 - target_p) / float(n_draws))
            abs_err = abs(emp_p - target_p)
            max_abs_err = max(max_abs_err, abs_err)
            tol = max(0.035, 3.5 * se)
            sampling_report[name] = {
                "target": round(target_p, 6),
                "empirical": round(emp_p, 4),
                "count": int(counts[name]),
                "se": round(se, 4),
                "abs_err": round(abs_err, 4),
            }
            self.assertLessEqual(
                abs_err,
                tol,
                msg=(
                    f"Offside 200-draw weight mismatch for {name}: "
                    f"emp={emp_p:.4f} ({counts[name]}/{n_draws}) vs target={target_p:.4f} (tol={tol:.4f})"
                ),
            )

        # 1b. Verify dispatch across ALL 66 active maps
        offside_count = 0
        default_count = 0
        for slug in ALL_ACTIVE_MAPS:
            agent.set_map(slug)
            self.assertEqual(agent.map_slug, slug)
            self.assertEqual(tuple(agent.map_summary.shape), (1, CAND_MAP_SUMMARY_DIM))
            self.assertTrue(
                bool(torch.isfinite(agent.map_summary).all().item()),
                msg=f"Non-finite map_summary on {slug}",
            )
            if slug == "offside":
                offside_count += 1
                self.assertEqual(agent.active_route, "offside")
                self.assertEqual(agent.active_route_label, "offside")
                self.assertEqual(set(agent.member_names), expected_offside_members)
                for m in agent.members:
                    self.assertEqual(m.map_summary_dim, CAND_MAP_SUMMARY_DIM)
                    self.assertEqual(m.obs_dim, V5_OBS_DIM)
            else:
                default_count += 1
                self.assertEqual(agent.active_route, "default", msg=f"Map {slug} did not route to default")
                self.assertEqual(agent.active_route_label, "multimap")
                self.assertEqual(agent.member_names, ["r16_s1_gen"])
                self.assertEqual(agent.active_member.name, "r16_s1_gen")
                self.assertEqual(agent.active_member.map_summary_dim, CAND_MAP_SUMMARY_DIM)
                self.assertEqual(agent.active_member.obs_dim, V5_OBS_DIM)
                self.assertEqual(agent.reset_match(), "r16_s1_gen")

        self.assertEqual(offside_count, 1)
        self.assertEqual(default_count, 65)
        self.__class__.audit_summary["router_66_maps"] = {
            "offside_count": offside_count,
            "default_count": default_count,
            "unique_models": agent.num_unique_loaded_models,
            "offside_200_draws_max_abs_err": round(max_abs_err, 4),
            "offside_200_draws": sampling_report,
        }
        print(
            f"\n[PASS] Router 66-map dispatch: offside=1 (6 members, 200-draw max_abs_err={max_abs_err:.4f}), "
            f"default=65 (100% r16_s1_gen D_map=48), dedup_models={agent.num_unique_loaded_models}/7"
        )

    def test_2_sim_vs_adapter_parity_legality_and_latency(self) -> None:
        """
        Run real CPU episodes via `btdb_env` (`btdb_py`) on 5 diverse maps stepping through
        `btdb_live/v5_adapter.py`, verifying:
          - Exact obs + `D_map=48` map-summary + logit parity (`< 1e-5`) vs independent `rl/eval` policy.
          - 100% legal actions (0 out-of-mask actions, 0 crashes, 0 NaNs).
          - CPU decision latency (`p50` / `p99` ms) comfortably below the `300 ms` live budget.
        """
        device = torch.device("cpu")
        rl_sim2real_mask = build_sim2real_obs_mask(V5_OBS_DIM, device, torch.float32)

        # Cache independently loaded rl/eval reference policies by checkpoint path
        ref_model_cache: Dict[Path, Tuple[Any, Dict[str, Any]]] = {}

        def _get_ref_model(ckpt_path: Path) -> Tuple[Any, Dict[str, Any]]:
            p = ckpt_path.resolve()
            if p not in ref_model_cache:
                ref_m, ref_ckpt = load_v5_model(str(p), device)
                ref_m = ref_m.to(device=device, dtype=torch.float32).eval()
                ref_model_cache[p] = (ref_m, ref_ckpt)
            return ref_model_cache[p]

        agent = self.agent
        all_latencies_ms: List[float] = []
        per_map_metrics: Dict[str, Dict[str, Any]] = {}
        global_max_obs_diff = 0.0
        global_max_ms_diff = 0.0
        global_max_type_logit_diff = 0.0
        global_max_sub_logit_diff = 0.0
        global_max_hx_diff = 0.0
        global_max_val_diff = 0.0
        total_awake_steps = 0
        total_place_steps = 0
        total_ptr_steps = 0
        total_send_steps = 0
        max_awake_steps_per_map = 2500

        for map_i, slug in enumerate(PARITY_MAPS):
            toml_path = DATA_DIR / "maps" / f"{slug}.toml"
            self.assertTrue(toml_path.exists(), msg=f"Missing map TOML: {toml_path}")
            mprof = load_map_profile(slug, legacy_offside=False)

            # Route map via deploy_router.json
            agent.set_map(slug)
            active_mem = agent.active_member
            self.assertEqual(active_mem.map_summary_dim, CAND_MAP_SUMMARY_DIM)
            expected_route = "offside" if slug == "offside" else "default"
            self.assertEqual(agent.active_route, expected_route)

            # Load independent rl/eval reference model for the EXACT active checkpoint
            ref_model, ref_ckpt = _get_ref_model(active_mem.ckpt_path)
            self.assertEqual(int(getattr(ref_model, "map_summary_dim", 0)), CAND_MAP_SUMMARY_DIM)

            # Build real Rust VecOffsideEnv on CPU vs Grandmaster (mode=21)
            env = btdb_env.VecOffsideEnv(
                str(DATA_DIR),
                1,
                6,       # frame_skip=6 (300ms live decision envelope)
                12000,   # max_ticks
                21,      # Grandmaster bot
                0.0,     # shaping_weight
                False,   # debug
                [str(toml_path)],
                0,
                True,
                False,
                170001 + map_i * 37,
            )
            env.set_disable_reserve(True)

            # 2a. Exact oracle table + D_map=48 map-summary vector parity (env vs adapter)
            cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
            oracle_feat_diff = float(np.max(np.abs(agent.oracle_table.cand_feats - cf_np[0])))
            oracle_xy_diff = float(np.max(np.abs(agent.oracle_table.cand_xy - cxy_np[0])))
            self.assertLess(oracle_feat_diff, OBS_PARITY_TOL, msg=f"Oracle cand_feats mismatch on {slug}")
            self.assertLess(oracle_xy_diff, OBS_PARITY_TOL, msg=f"Oracle cand_xy mismatch on {slug}")

            cf_ref_t = torch.from_numpy(cf_np).to(device=device, dtype=torch.float32)
            cxy_ref_t = torch.from_numpy(cxy_np).to(device=device, dtype=torch.float32)
            ms_ref_t = build_cand_map_summary(cf_ref_t).to(device=device, dtype=torch.float32)
            static_k_ref = ref_model.encode_oracle_static_keys(cf_ref_t)

            ms_adapter_t = active_mem.map_summary_cache[slug]
            self.assertEqual(tuple(ms_adapter_t.shape), (1, CAND_MAP_SUMMARY_DIM))
            ms_diff = float((ms_adapter_t - ms_ref_t).abs().max().item())
            global_max_ms_diff = max(global_max_ms_diff, ms_diff)
            self.assertLess(
                ms_diff,
                OBS_PARITY_TOL,
                msg=f"D_map=48 map_summary mismatch on {slug}: {ms_diff:.3e}",
            )

            # Prepare Rust step buffers
            obs_u16 = np.empty((1, V5_OBS_DIM), dtype=np.uint16)
            tm_np = np.empty((1, V5_NUM_TYPES), dtype=np.bool_)
            pm_np = np.empty((1, V5_NUM_PTR_TYPES), dtype=np.uint32)
            cand_np = np.empty((1, 3, 2), dtype=np.uint64)
            rew_np = np.empty((1,), dtype=np.float32)
            done_np = np.empty((1,), dtype=np.float32)
            rnd_np = np.empty((1,), dtype=np.int32)
            win_np = np.empty((1,), dtype=np.int32)
            aw_np = np.ones((1,), dtype=np.uint8)
            dt_np = np.ones((1,), dtype=np.uint8)
            mids_np = np.empty((1,), dtype=np.int64)

            env.reset_v5_into_bf16(
                obs_u16,
                tm_np,
                pm_np,
                place_mode="oracle_ptr",
                cand_bits_p0=cand_np,
                map_ids=mids_np,
            )
            aw_np.fill(1)

            # Initialize identical zero hidden states for adapter and reference policy
            agent.hx = active_mem.model.init_hidden(1, device=device, dtype=torch.float32)
            agent.hc = active_mem.model.init_critic_hidden(1, device=device, dtype=torch.float32)
            ref_hx = ref_model.init_hidden(1, device=device, dtype=torch.float32)
            ref_hc = ref_model.init_critic_hidden(1, device=device, dtype=torch.float32)

            z_role = str(ref_ckpt.get("strategy_z", "") or "")
            z_ref = (
                make_strategy_z_tensor(z_role, 1, int(getattr(ref_model, "z_dim", 0)), device, torch.float32)
                if z_role
                else None
            )

            map_lat_ms: List[float] = []
            map_obs_diff = 0.0
            map_type_logit_diff = 0.0
            map_sub_logit_diff = 0.0
            map_hx_diff = 0.0
            map_awake = 0
            map_places = 0
            map_ptrs = 0
            map_sends = 0
            map_max_round = 1
            map_done = False
            map_winner = 0

            # Warm up 1 untimed pass on the first map so one-time PyTorch allocator setup isn't counted
            if map_i == 0:
                _warm_obs = np.zeros((V5_OBS_DIM,), dtype=np.float32)
                _warm_tm = np.ones((V5_NUM_TYPES,), dtype=np.bool_)
                _warm_pm = np.zeros((V5_NUM_PTR_TYPES, 24), dtype=np.bool_)
                _warm_cm = agent.oracle_table.static_valid.copy()
                with torch.no_grad():
                    _ = active_mem.model.forward_actor_step(
                        torch.from_numpy(_warm_obs).unsqueeze(0),
                        agent.hx,
                        z=agent._strategy_z_tensor(active_mem),
                        map_summary=ms_adapter_t,
                    )

            for _sim_step in range(3000):
                if map_awake >= max_awake_steps_per_map:
                    break

                if aw_np[0] == 0:
                    # Semi-MDP sleep frame: pass Wait1 no-op without advancing GRU state
                    env.step_v5_into_bf16(
                        np.array([0], dtype=np.int64),
                        np.array([0], dtype=np.int64),
                        np.array([0], dtype=np.int64),
                        None,
                        None,
                        None,
                        obs_u16,
                        tm_np,
                        pm_np,
                        rew_np,
                        done_np,
                        rnd_np,
                        win_np,
                        aw_np,
                        dt_np,
                        place_mode="oracle_ptr",
                        cand_bits_p0=cand_np,
                        map_ids=mids_np,
                    )
                    map_max_round = max(map_max_round, int(rnd_np[0]))
                    if done_np[0] > 0.5:
                        map_done = True
                        map_winner = int(win_np[0])
                        break
                    continue

                # Unpack real sim observation & compare sim2real masking (adapter vs rl/train_v5)
                obs_raw_t = torch.from_numpy(obs_u16).view(torch.bfloat16).to(device=device, dtype=torch.float32)
                obs_ref_t = apply_sim2real_obs_mask(obs_raw_t, rl_sim2real_mask)
                obs_adapter_np = apply_v5_sim2real_mask_np(obs_raw_t[0].numpy())

                obs_diff = float(np.max(np.abs(obs_adapter_np - obs_ref_t[0].numpy())))
                map_obs_diff = max(map_obs_diff, obs_diff)
                global_max_obs_diff = max(global_max_obs_diff, obs_diff)
                self.assertLess(
                    obs_diff,
                    OBS_PARITY_TOL,
                    msg=f"sim2real obs mask diff on {slug} step={map_awake}: {obs_diff:.3e}",
                )

                # Unpack exact Rust legality masks
                type_mask = tm_np[0].copy()
                type_mask[18:24] = False  # disable_reserve=True
                ptr_masks = _unpack_ptr_masks_u32(pm_np[0])
                cand_masks = _unpack_cand_masks_u64(cand_np[0])

                # Snapshot identical pre-step hidden states
                hx_before = agent.hx.clone()
                hc_before = agent.hc.clone()

                # Independent rl/eval reference forward pass on identical (obs, hx, hc, map_summary)
                with torch.no_grad():
                    ref_type_logits, ref_h_out, ref_hx_next = ref_model.forward_actor_step(
                        obs_ref_t, hx_before, z=z_ref, map_summary=ms_ref_t
                    )
                    ref_raw_val, ref_hc_next = ref_model.forward_critic_step(
                        obs_ref_t, hc_before, z=z_ref, map_summary=ms_ref_t
                    )
                    ref_val = float(ref_model.value_from_raw(ref_raw_val).item())
                    ref_act_type = _select_masked_argmax_ref(ref_type_logits[0], type_mask)

                    # Also compute adapter raw logits directly on identical input to measure exact logit diff
                    ad_obs_t = torch.from_numpy(obs_adapter_np).unsqueeze(0).to(device)
                    ad_type_logits, ad_h_out, _ = active_mem.model.forward_actor_step(
                        ad_obs_t,
                        hx_before,
                        z=agent._strategy_z_tensor(active_mem),
                        map_summary=ms_adapter_t,
                    )

                type_logit_diff = float((ad_type_logits - ref_type_logits).abs().max().item())
                map_type_logit_diff = max(map_type_logit_diff, type_logit_diff)
                global_max_type_logit_diff = max(global_max_type_logit_diff, type_logit_diff)
                self.assertLess(
                    type_logit_diff,
                    LOGIT_PARITY_TOL,
                    msg=f"Type logit parity exceeded 1e-5 on {slug} step={map_awake}: {type_logit_diff:.3e}",
                )

                # Timed live-adapter decision step through V5LiveAgent.act()
                t0 = time.perf_counter()
                decoded = agent.act(
                    obs_adapter_np,
                    type_mask,
                    ptr_masks,
                    cand_masks,
                    map_profile=mprof,
                    deterministic=True,
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                map_lat_ms.append(dt_ms)
                all_latencies_ms.append(dt_ms)

                # Verify hidden-state and value parity
                hx_diff = float((agent.hx - ref_hx_next).abs().max().item())
                hc_diff = float((agent.hc - ref_hc_next).abs().max().item())
                val_diff = abs(float(decoded.value_est) - ref_val)
                map_hx_diff = max(map_hx_diff, hx_diff, hc_diff)
                global_max_hx_diff = max(global_max_hx_diff, hx_diff, hc_diff)
                global_max_val_diff = max(global_max_val_diff, val_diff)
                self.assertLess(hx_diff, LOGIT_PARITY_TOL, msg=f"hx drift on {slug}: {hx_diff:.3e}")
                self.assertLess(hc_diff, LOGIT_PARITY_TOL, msg=f"hc drift on {slug}: {hc_diff:.3e}")
                self.assertLess(val_diff, LOGIT_PARITY_TOL, msg=f"val drift on {slug}: {val_diff:.3e}")

                # Verify 100% legal action & exact argmax match against rl/eval reference
                self.assertTrue(0 <= decoded.act_type < V5_NUM_TYPES)
                self.assertTrue(
                    bool(type_mask[decoded.act_type]),
                    msg=f"Out-of-mask action {decoded.act_name} ({decoded.act_type}) on {slug}!",
                )
                self.assertEqual(
                    decoded.act_type,
                    ref_act_type,
                    msg=f"Greedy action type mismatch on {slug}: adapter={decoded.act_type} vs ref={ref_act_type}",
                )

                arg1 = 0
                if decoded.act_type in V5_PLACE_TYPES:
                    map_places += 1
                    total_place_steps += 1
                    k_slot = decoded.act_type - 3
                    self.assertIsNotNone(decoded.oracle_cand_idx)
                    c_idx = int(decoded.oracle_cand_idx)
                    self.assertTrue(0 <= c_idx < V5_ORACLE_K)
                    self.assertTrue(
                        bool(cand_masks[k_slot, c_idx]),
                        msg=f"Illegal oracle candidate c={c_idx} for kind={k_slot} on {slug}!",
                    )
                    self.assertIsNotNone(decoded.tower_xy)
                    tx, ty = decoded.tower_xy
                    self.assertTrue(0.0 <= tx <= MAP_WIDTH and 0.0 <= ty <= MAP_HEIGHT)

                    with torch.no_grad():
                        t_slots = torch.tensor([k_slot], dtype=torch.long, device=device)
                        m_ids = torch.tensor([0], dtype=torch.long, device=device)
                        ref_cand_logits = ref_model.oracle_place_logits(
                            ref_h_out, obs_ref_t[:, :V5_OBS_DIM], t_slots, m_ids, static_k_ref, cxy_ref_t
                        )
                        ad_sk, ad_cxy = active_mem.oracle_keys_cache[slug]
                        ad_cand_logits = active_mem.model.oracle_place_logits(
                            ad_h_out, ad_obs_t[:, :V5_OBS_DIM], t_slots, m_ids, ad_sk, ad_cxy
                        )
                    sub_diff = float((ad_cand_logits - ref_cand_logits).abs().max().item())
                    map_sub_logit_diff = max(map_sub_logit_diff, sub_diff)
                    global_max_sub_logit_diff = max(global_max_sub_logit_diff, sub_diff)
                    self.assertLess(sub_diff, LOGIT_PARITY_TOL, msg=f"Place logit diff on {slug}: {sub_diff:.3e}")
                    ref_c_idx = _select_masked_argmax_ref(ref_cand_logits[0], cand_masks[k_slot])
                    self.assertEqual(c_idx, ref_c_idx)
                    arg1 = c_idx

                elif V5_PTR_TYPE_START <= decoded.act_type < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES:
                    map_ptrs += 1
                    total_ptr_steps += 1
                    verb_idx = decoded.act_type - V5_PTR_TYPE_START
                    self.assertIsNotNone(decoded.ptr_slot)
                    p_slot = int(decoded.ptr_slot)
                    self.assertTrue(0 <= p_slot < 24)
                    self.assertTrue(
                        bool(ptr_masks[verb_idx, p_slot]),
                        msg=f"Illegal pointer slot s={p_slot} for verb={verb_idx} on {slug}!",
                    )
                    with torch.no_grad():
                        v_t = torch.tensor([verb_idx], dtype=torch.long, device=device)
                        ref_ptr_logits = ref_model.tower_ptr_logits(ref_h_out, obs_ref_t[:, :V5_OBS_DIM], v_t)
                        ad_ptr_logits = active_mem.model.tower_ptr_logits(ad_h_out, ad_obs_t[:, :V5_OBS_DIM], v_t)
                    sub_diff = float((ad_ptr_logits - ref_ptr_logits).abs().max().item())
                    map_sub_logit_diff = max(map_sub_logit_diff, sub_diff)
                    global_max_sub_logit_diff = max(global_max_sub_logit_diff, sub_diff)
                    self.assertLess(sub_diff, LOGIT_PARITY_TOL, msg=f"Ptr logit diff on {slug}: {sub_diff:.3e}")
                    ref_p_slot = _select_masked_argmax_ref(ref_ptr_logits[0], ptr_masks[verb_idx])
                    self.assertEqual(p_slot, ref_p_slot)
                    arg1 = p_slot
                elif V5_SEND_TYPE_START <= decoded.act_type < V5_NUM_TYPES:
                    map_sends += 1
                    total_send_steps += 1

                ref_hx = ref_hx_next
                ref_hc = ref_hc_next
                map_awake += 1
                total_awake_steps += 1

                # Step real Rust simulator with adapter's chosen action
                env.step_v5_into_bf16(
                    np.array([decoded.act_type], dtype=np.int64),
                    np.array([arg1], dtype=np.int64),
                    np.array([0], dtype=np.int64),
                    None,
                    None,
                    None,
                    obs_u16,
                    tm_np,
                    pm_np,
                    rew_np,
                    done_np,
                    rnd_np,
                    win_np,
                    aw_np,
                    dt_np,
                    place_mode="oracle_ptr",
                    cand_bits_p0=cand_np,
                    map_ids=mids_np,
                )
                map_max_round = max(map_max_round, int(rnd_np[0]))
                if done_np[0] > 0.5:
                    map_done = True
                    map_winner = int(win_np[0])
                    break

            self.assertGreaterEqual(map_awake, 20, msg=f"Expected >=20 awake sim steps on {slug}, got {map_awake}")

            # Also smoke-check full `step_live()` tracker->obs->mask->act pipeline on this map
            tracker = LiveStateTracker(self.specs, practice_mode=False, old_school=False, map_profile=mprof)
            tracker.round_num = 13
            tracker.pregame_remaining_s = 0.0
            tracker.cash = 1500.0
            tracker.eco = 450.0
            dec_live, obs_live, tmask_live = agent.step_live(
                tracker,
                self_ai_bloons=[DetectedBloon(200.0, 200.0, 0.30, 4, 7, 2.0, 1800.0)],
                map_profile=mprof,
                respect_wait_cadence=False,
                deterministic=True,
            )
            self.assertEqual(obs_live.shape, (V5_OBS_DIM,))
            self.assertTrue(bool(np.all(np.isfinite(obs_live))))
            self.assertTrue(bool(tmask_live[dec_live.act_type]))

            lat_map = summarize_latencies_ms(map_lat_ms)
            per_map_metrics[slug] = {
                "route": agent.active_route,
                "member": active_mem.name,
                "awake_steps": map_awake,
                "place_steps": map_places,
                "ptr_steps": map_ptrs,
                "send_steps": map_sends,
                "max_round_reached": map_max_round,
                "episode_finished": map_done,
                "winner_code": map_winner,
                "max_obs_diff": map_obs_diff,
                "max_map_summary_diff": ms_diff,
                "max_type_logit_diff": map_type_logit_diff,
                "max_sub_logit_diff": map_sub_logit_diff,
                "max_hx_diff": map_hx_diff,
                "latency_ms": lat_map,
            }

        lat_all = summarize_latencies_ms(all_latencies_ms)
        self.assertGreater(total_awake_steps, 100)
        self.assertLess(lat_all["p50_ms"], LIVE_TICK_BUDGET_MS)
        self.assertLess(lat_all["p99_ms"], LIVE_TICK_BUDGET_MS)
        self.assertLess(lat_all["max_ms"], LIVE_TICK_BUDGET_MS)

        self.__class__.audit_summary["sim_vs_adapter_parity"] = {
            "maps": list(PARITY_MAPS),
            "total_awake_steps": total_awake_steps,
            "total_place_steps": total_place_steps,
            "total_ptr_steps": total_ptr_steps,
            "total_send_steps": total_send_steps,
            "max_obs_diff": global_max_obs_diff,
            "max_map_summary_diff": global_max_ms_diff,
            "max_type_logit_diff": global_max_type_logit_diff,
            "max_sub_logit_diff": global_max_sub_logit_diff,
            "max_hx_diff": global_max_hx_diff,
            "max_val_diff": global_max_val_diff,
            "latency_ms": lat_all,
            "budget_ms": LIVE_TICK_BUDGET_MS,
            "headroom_vs_p99_x": round(LIVE_TICK_BUDGET_MS / max(lat_all["p99_ms"], 1e-6), 2),
            "per_map": per_map_metrics,
        }
        print(
            f"\n[PASS] Sim-vs-Adapter 5-map parity ({total_awake_steps} awake steps; "
            f"places={total_place_steps}, ptrs={total_ptr_steps}, sends={total_send_steps}): "
            f"max_obs_diff={global_max_obs_diff:.2e}, max_d48_diff={global_max_ms_diff:.2e}, "
            f"max_type_logit_diff={global_max_type_logit_diff:.2e}, max_sub_logit_diff={global_max_sub_logit_diff:.2e}, "
            f"max_hx_diff={global_max_hx_diff:.2e} | "
            f"CPU latency p50={lat_all['p50_ms']:.2f}ms, p99={lat_all['p99_ms']:.2f}ms, max={lat_all['max_ms']:.2f}ms "
            f"(budget={LIVE_TICK_BUDGET_MS:.0f}ms)"
        )

    def test_3_ui_mapping_grouped_rainbows_and_sent_exit_spikes(self) -> None:
        """
        Verify exact live UI mapping for:
          1. `GroupedRainbows` (`act_type=51`, `send_idx=23`) -> Page 1 Slot 6 (`PRIVATE_SEND_UI_UV[6]`),
             zero Camo/Regrow modifier clicks, both `left` and `right` arena sides.
          2. `PlaceSpikesSentExit` (`act_type=26`) targets `sent_paths[0]` at `frac=0.94` on
             `offside`, `bloon_circles`, and `battle_park` (and explicitly diverges from
             `ai_paths[0]@0.94` on `offside`).
        """
        rect800 = ClientRect(0, 0, 0, 800, 600, True)
        orig_sleep = executor_mod.time.sleep
        executor_mod.time.sleep = lambda _s: None
        try:
            # 3a. GroupedRainbows (`act_type=51`, `send_idx=23`) -> Page 1 Slot 6
            page, slot = resolve_send_ui_page_slot(23)
            self.assertEqual((page, slot), (1, 6), f"Expected GroupedRainbows -> (1, 6), got {(page, slot)}")
            # Confirm RegrowRainbows (`send_idx=14`) maps to the exact same base button (Page 1 Slot 6)
            self.assertEqual(resolve_send_ui_page_slot(14), (1, 6))

            agent = self.agent
            agent.set_map("offside")
            dec_gr = agent.decode_action(act_type=V5_SEND_TYPE_START + 23)
            self.assertEqual(dec_gr.act_type, 51)
            self.assertEqual(dec_gr.act_name, "SendGroupedRainbows")
            self.assertEqual(dec_gr.send_idx, 23)
            self.assertIsNotNone(dec_gr.send_spec)
            self.assertEqual(dec_gr.send_spec.name, "GroupedRainbows")
            self.assertFalse(dec_gr.send_spec.camo)
            self.assertFalse(dec_gr.send_spec.regrow)

            for side in ("left", "right"):
                mprof = load_map_profile("offside", legacy_offside=False)
                tracker = LiveStateTracker(self.specs, practice_mode=False, old_school=False, map_profile=mprof)
                tracker.round_num = 13
                tracker.pregame_remaining_s = 0.0
                tracker.cash = 1200.0
                plan = agent.apply_decoded_action(dec_gr, tracker, map_profile=mprof)
                self.assertEqual(plan["type"], "send")
                self.assertEqual(plan["send_idx"], 23)

                ex = RecordingExecutor(player_side=side)
                self.assertEqual(ex._send_page, 0)
                ok = ex.execute_plan(plan, rect800)
                self.assertTrue(ok)
                self.assertEqual(ex._send_page, 1, f"GroupedRainbows must switch to Page 1 (side={side})")

                exp_next = rect800.uv_to_screen(*ex._ui_uv(UI_UV["send_next"], mirror_on_right=True))
                exp_slot6 = rect800.uv_to_screen(*ex._ui_uv(PRIVATE_SEND_UI_UV[6], mirror_on_right=True))
                camo_xy = rect800.uv_to_screen(*ex._ui_uv(CAMO_MOD_UV, mirror_on_right=True))
                regrow_xy = rect800.uv_to_screen(*ex._ui_uv(REGROW_MOD_UV, mirror_on_right=True))

                self.assertEqual(
                    ex.clicks,
                    [(exp_next[0], exp_next[1], False), (exp_slot6[0], exp_slot6[1], False)],
                    msg=f"GroupedRainbows click sequence mismatch on side={side}: {ex.clicks}",
                )
                click_xy = [(cx, cy) for cx, cy, _ in ex.clicks]
                self.assertNotIn(camo_xy, click_xy, "GroupedRainbows must NOT click Camo toggle")
                self.assertNotIn(regrow_xy, click_xy, "GroupedRainbows must NOT click Regrow toggle")
                for cx, cy in click_xy:
                    self.assertTrue(0 <= cx <= 800 and 0 <= cy <= 600)

            # 3b. PlaceSpikesSentExit (`act_type=26`) targeting `sent_paths[0]` on offside, bloon_circles, battle_park
            spike_report: Dict[str, Dict[str, Any]] = {}
            for slug in SPIKE_CHECK_MAPS:
                mprof = load_map_profile(slug, legacy_offside=False)
                self.assertTrue(len(mprof.sent_paths) >= 1, msg=f"{slug} missing sent_paths")
                exp_sx, exp_sy = _polyline_point_at_frac(mprof.sent_paths[0], 0.94)
                exp_sx = float(np.clip(exp_sx, 0.0, float(MAP_WIDTH)))
                exp_sy = float(np.clip(exp_sy, 0.0, float(MAP_HEIGHT)))
                ai_sx, ai_sy = _polyline_point_at_frac(mprof.ai_paths[0], 0.94)

                got_sx, got_sy, got_frac = sample_spike_xy(26, mprof, self.specs)
                self.assertAlmostEqual(got_frac, 0.94, places=6)
                self.assertAlmostEqual(got_sx, exp_sx, places=4)
                self.assertAlmostEqual(got_sy, exp_sy, places=4)

                agent.set_map(slug)
                dec_sp = agent.decode_action(act_type=26, map_profile=mprof)
                self.assertEqual(dec_sp.act_name, "PlaceSpikesSentExit")
                self.assertEqual(dec_sp.spikes, "sent_exit")
                self.assertIsNotNone(dec_sp.tower_xy)
                self.assertAlmostEqual(dec_sp.tower_xy[0], exp_sx, places=4)
                self.assertAlmostEqual(dec_sp.tower_xy[1], exp_sy, places=4)

                if slug == "offside":
                    # Offside has completely distinct sent vs AI exits (~390 px apart)
                    dist_from_ai = math.hypot(got_sx - ai_sx, got_sy - ai_sy)
                    self.assertGreater(
                        dist_from_ai,
                        300.0,
                        f"PlaceSpikesSentExit on offside must target sent_paths[0], not ai_paths[0] (dist={dist_from_ai:.1f}px)",
                    )

                for side in ("left", "right"):
                    tracker = LiveStateTracker(self.specs, practice_mode=False, old_school=False, map_profile=mprof)
                    tracker.round_num = 13
                    tracker.pregame_remaining_s = 0.0
                    plan_sp = agent.apply_decoded_action(dec_sp, tracker, map_profile=mprof)
                    self.assertEqual(plan_sp["type"], "spikes")
                    self.assertAlmostEqual(plan_sp["x"], exp_sx, places=4)
                    self.assertAlmostEqual(plan_sp["y"], exp_sy, places=4)
                    self.assertAlmostEqual(plan_sp["track_frac"], 0.94, places=6)

                    ex = RecordingExecutor(player_side=side)
                    self.assertTrue(ex.execute_plan(plan_sp, rect800))
                    exp_btn = rect800.uv_to_screen(*UI_UV["spikes"])
                    exp_pt = ex._to_screen(rect800, exp_sx, exp_sy)
                    self.assertEqual(
                        ex.clicks,
                        [(exp_btn[0], exp_btn[1], False), (exp_pt[0], exp_pt[1], False)],
                        msg=f"PlaceSpikesSentExit click sequence mismatch on {slug} ({side}): {ex.clicks}",
                    )
                    for cx, cy, _ in ex.clicks:
                        self.assertTrue(0 <= cx <= 800 and 0 <= cy <= 600)

                spike_report[slug] = {
                    "sent_exit_xy": [round(exp_sx, 2), round(exp_sy, 2)],
                    "ai_exit_xy": [round(ai_sx, 2), round(ai_sy, 2)],
                    "sent_vs_ai_dist_px": round(math.hypot(exp_sx - ai_sx, exp_sy - ai_sy), 2),
                }

            self.__class__.audit_summary["ui_mapping"] = {
                "grouped_rainbows_page_slot": [page, slot],
                "spikes_sent_exit": spike_report,
            }
            print(
                f"\n[PASS] UI Mapping: GroupedRainbows(send_idx=23)->Page {page} Slot {slot} (no Camo/Regrow); "
                f"PlaceSpikesSentExit targets sent_paths[0]@0.94 on {list(SPIKE_CHECK_MAPS)} "
                f"(offside sent-vs-ai separation={spike_report['offside']['sent_vs_ai_dist_px']:.1f}px)"
            )
        finally:
            executor_mod.time.sleep = orig_sleep


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestBtdbLiveR17Parity)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if result.wasSuccessful() and TestBtdbLiveR17Parity.audit_summary:
        out_path = ROOT / "logs" / "r17_live_audit" / "r17_parity_test_summary.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(TestBtdbLiveR17Parity.audit_summary, indent=2),
            encoding="utf-8",
        )
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
