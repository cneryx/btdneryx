"""
Step 2C — 5-Metric Honest Progress Evaluator (`scripts/eval_r4_metrics.py`).

Measures the EXACT 5 progress metrics from `docs/research_audit_r4_strategy.md`
(`N = 400`, `--sim2real`, `sim_hash` strictly enforced) across one or more `v4` checkpoints:
  1. H2H vs `v4_macro_v1`, `exploiter_vs_macro_v1`, `v4_champ_v3`, and `DFA Ref`
     (N=400 mirror-balanced, Wilson 95% CI, P0/P1 skew).
  2. `R25+` Rate vs Strong Defensive Opponents (`Grandmaster`, `DFA Ref`, `v4_macro_v1`, target > 30%).
  3. `UpgFarmP1` per game + `Max 2-0+ / 3-0+ / 4-2 BRF` + `ActSMFC` / `ActGZ` per game.
  4. Placement Quality vs Simulated Oracle: exact median & mean oracle percentile of every placed
     `Dart`, `Jugg` (upgraded `p1 >= 3` Darts), `Ace`, and `Farm` directly against
     `btdb_env.compute_placement_oracle(...)` (`all_spots` percentile table).
  5. Held-Out Late-Game Performance: N=400 mirror-balanced vs `v4_macro_v1` on 200 symmetric
     `R20-R30` states from a clean episode-split held-out archive (target > 60%).

DEPRECATION / RETIREMENT NOTICE:
  `data/fork_archives/offside_dfa_brf_r14_35_v4.btdbarch` is RETIRED for all future held-out
  evaluations (kept on disk solely for historical provenance). That archive suffered from
  twin-shuffle leakage across train/eval splits because mirrored twins were shuffled together
  before prefix/tail splitting. Future Step 2c archives MUST split strictly by source episode
  BEFORE mirroring and fork neural-only slots.

Outputs structured Markdown + JSON side-by-side comparison reports.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_spatial import (
    OBS_GLOBAL_DIM,
    SPATIAL_NUM_TYPES,
    SPATIAL_W,
    V4_OBS_DIM,
    _make_bit_masks_64,
    _make_v4_swap_cols,
    act_spatial_batch,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
    load_spatial_model,
)
from rl.train_v5 import (
    NUM_TOWER_SLOTS,
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
)
from scripts.build_fork_archive import load_fork_archive
from scripts.eval_spatial_scoreboard import wilson_ci
from scripts.test_dfa_feasibility import (
    DFAReferenceController,
    _bf16_u16_to_f32,
    build_oracle_role_priority,
)


class OraclePlacementScorer:
    """
    Exact nearest-neighbor oracle percentile scorer against `btdb_env.compute_placement_oracle`.
    Scores every placed Dart (`dart_trip`), Juggernaut (`dart_jugg`), Ace (`ace_ods`), and Farm (`farm_pack`).
    """

    def __init__(self, map_path: str, data_dir: str, cell_w: float, cell_h: float, sub_w: float, sub_h: float) -> None:
        self.cell_w = float(cell_w)
        self.cell_h = float(cell_h)
        self.sub_w = float(sub_w)
        self.sub_h = float(sub_h)
        oracle = btdb_env.compute_placement_oracle(
            map_path=map_path, data_dir=data_dir, grid_step=8.0, top_k=64, min_dist_px=24.0
        )
        self.xy: Dict[str, np.ndarray] = {}
        self.pct: Dict[str, np.ndarray] = {}
        for role in ("dart_trip", "dart_jugg", "dart_smfc", "ace_ods", "farm_pack"):
            arr = np.asarray(oracle[role]["all_spots"], dtype=np.float32)  # (M, 6): x,y,ai,sent,tot,pct
            self.xy[role] = arr[:, :2].copy()
            self.pct[role] = (arr[:, 5] * 100.0).copy()  # 0..100%

    def cell_sub_to_xy(self, coarse: np.ndarray, fine: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        gx = (coarse % SPATIAL_W).astype(np.float32)
        gy = (coarse // SPATIAL_W).astype(np.float32)
        sx = (fine & 7).astype(np.float32)
        sy = (fine >> 3).astype(np.float32)
        px = gx * self.cell_w + (sx + 0.5) * self.sub_w
        py = gy * self.cell_h + (sy + 0.5) * self.sub_h
        return px, py

    def score_xy(self, role: str, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        if px.size == 0:
            return np.empty((0,), dtype=np.float32)
        ref = self.xy[role]  # (M, 2)
        dx = px[:, None] - ref[None, :, 0]
        dy = py[:, None] - ref[None, :, 1]
        idx = np.argmin(dx * dx + dy * dy, axis=1)
        return self.pct[role][idx]


class EvalStatsAccumulator:
    """Collects per-game macro, micro, survival, and placement oracle percentiles."""

    def __init__(self, scorer: OraclePlacementScorer) -> None:
        self.scorer = scorer
        self.wins = 0
        self.draws = 0
        self.losses = 0
        self.p0_wins = 0
        self.p0_draws = 0
        self.p0_comp = 0
        self.p1_wins = 0
        self.p1_draws = 0
        self.p1_comp = 0
        self.rounds: List[int] = []
        self.upg_farm_p1: List[int] = []
        self.max_plant: List[int] = []
        self.max_repub: List[int] = []
        self.max_brf: List[int] = []
        self.max_42_brf: List[int] = []
        self.act_smfc: List[int] = []
        self.act_gz: List[int] = []
        self.place_farm: List[int] = []
        self.tower_boost: List[int] = []
        self.bloon_boost: List[int] = []
        # Placement oracle percentiles across all evaluated games
        self.pct_dart: List[float] = []
        self.pct_jugg: List[float] = []
        self.pct_ace: List[float] = []
        self.pct_farm: List[float] = []

    def init_batch(self, b: int) -> Dict[str, Any]:
        return {
            "upg_farm_p1": np.zeros(b, dtype=np.int32),
            "max_plant": np.zeros(b, dtype=np.int32),
            "max_repub": np.zeros(b, dtype=np.int32),
            "max_brf": np.zeros(b, dtype=np.int32),
            "max_42_brf": np.zeros(b, dtype=np.int32),
            "act_smfc": np.zeros(b, dtype=np.int32),
            "act_gz": np.zeros(b, dtype=np.int32),
            "place_farm": np.zeros(b, dtype=np.int32),
            "tower_boost": np.zeros(b, dtype=np.int32),
            "bloon_boost": np.zeros(b, dtype=np.int32),
            "seen_jugg_slots": [set() for _ in range(b)],
        }

    def update_step(
        self,
        batch: Dict[str, Any],
        active: np.ndarray,
        obs_own_u16: np.ndarray,  # (B, 994) own perspective (own towers at 220:508)
        at: np.ndarray,
        ac: np.ndarray,
        af: np.ndarray,
    ) -> None:
        if not active.any():
            return
        batch["upg_farm_p1"] += (active & (at == 6)).astype(np.int32)
        batch["act_smfc"] += (active & (at == 14)).astype(np.int32)
        batch["act_gz"] += (active & (at == 15)).astype(np.int32)
        batch["place_farm"] += (active & (at == 2)).astype(np.int32)
        batch["tower_boost"] += (active & (at == 16)).astype(np.int32)
        batch["bloon_boost"] += (active & (at == 17)).astype(np.int32)

        # Record placement oracle percentiles for Dart (1), Farm (2), Ace (3)
        for v4_t, role, dst_list in ((1, "dart_trip", self.pct_dart), (2, "farm_pack", self.pct_farm), (3, "ace_ods", self.pct_ace)):
            m = active & (at == v4_t)
            if m.any():
                px, py = self.scorer.cell_sub_to_xy(ac[m], af[m])
                sc = self.scorer.score_xy(role, px, py)
                dst_list.extend(sc.tolist())

        # Decode own towers for farm tiers + Juggernaut placement scoring
        tw = _bf16_u16_to_f32(obs_own_u16[:, OWN_TOWERS_START : OWN_TOWERS_START + NUM_TOWER_SLOTS * TOWER_FEAT_DIM]).reshape(
            -1, NUM_TOWER_SLOTS, TOWER_FEAT_DIM
        )
        pres = tw[:, :, 0] > 0.5
        is_farm = pres & (tw[:, :, 2] > 0.5)
        p1 = np.rint(tw[:, :, 6] * 4.0).astype(np.int32)
        p2 = np.rint(tw[:, :, 7] * 4.0).astype(np.int32)

        n_plant = (is_farm & (p1 >= 2)).sum(axis=1)
        n_repub = (is_farm & (p1 >= 3)).sum(axis=1)
        n_brf = (is_farm & (p1 >= 4)).sum(axis=1)
        n_42 = (is_farm & (p1 >= 4) & (p2 >= 2)).sum(axis=1)
        batch["max_plant"] = np.where(active, np.maximum(batch["max_plant"], n_plant), batch["max_plant"])
        batch["max_repub"] = np.where(active, np.maximum(batch["max_repub"], n_repub), batch["max_repub"])
        batch["max_brf"] = np.where(active, np.maximum(batch["max_brf"], n_brf), batch["max_brf"])
        batch["max_42_brf"] = np.where(active, np.maximum(batch["max_42_brf"], n_42), batch["max_42_brf"])

        # Score any newly-upgraded Juggernaut (Dart with p1 >= 3) once per unique (x, y) position
        is_jugg = pres & (tw[:, :, 1] > 0.5) & (p1 >= 3)
        j_envs, j_slots = np.nonzero(is_jugg & active[:, None])
        if j_envs.size > 0:
            j_px: List[float] = []
            j_py: List[float] = []
            for ei, sl in zip(j_envs.tolist(), j_slots.tolist()):
                x_px = float(tw[ei, sl, 4]) * 480.0
                y_px = float(tw[ei, sl, 5]) * 640.0
                key = (round(x_px, 1), round(y_px, 1))
                if key not in batch["seen_jugg_slots"][ei]:
                    batch["seen_jugg_slots"][ei].add(key)
                    j_px.append(x_px)
                    j_py.append(y_px)
            if j_px:
                sc = self.scorer.score_xy("dart_jugg", np.asarray(j_px, dtype=np.float32), np.asarray(j_py, dtype=np.float32))
                self.pct_jugg.extend(sc.tolist())

    def record_done(self, batch: Dict[str, Any], idx: int, outcome: int, final_round: int, is_p0: Optional[bool]) -> None:
        self.rounds.append(int(final_round))
        self.upg_farm_p1.append(int(batch["upg_farm_p1"][idx]))
        self.max_plant.append(int(batch["max_plant"][idx]))
        self.max_repub.append(int(batch["max_repub"][idx]))
        self.max_brf.append(int(batch["max_brf"][idx]))
        self.max_42_brf.append(int(batch["max_42_brf"][idx]))
        self.act_smfc.append(int(batch["act_smfc"][idx]))
        self.act_gz.append(int(batch["act_gz"][idx]))
        self.place_farm.append(int(batch["place_farm"][idx]))
        self.tower_boost.append(int(batch["tower_boost"][idx]))
        self.bloon_boost.append(int(batch["bloon_boost"][idx]))

        if outcome > 0:
            self.wins += 1
        elif outcome < 0:
            self.losses += 1
        else:
            self.draws += 1

        if is_p0 is True:
            self.p0_comp += 1
            if outcome > 0:
                self.p0_wins += 1
            elif outcome == 0:
                self.p0_draws += 1
        elif is_p0 is False:
            self.p1_comp += 1
            if outcome > 0:
                self.p1_wins += 1
            elif outcome == 0:
                self.p1_draws += 1

    def summarize(self) -> Dict[str, Any]:
        comp = self.wins + self.draws + self.losses
        wr, lo, hi = wilson_ci(self.wins + 0.5 * self.draws, comp)
        r_arr = np.asarray(self.rounds, dtype=np.float64) if self.rounds else np.zeros(1)

        def _m(lst: List[int]) -> float:
            return round(float(np.mean(lst)), 3) if lst else 0.0

        def _pstats(lst: List[float]) -> Dict[str, Any]:
            if not lst:
                return {"n": 0, "median": 0.0, "mean": 0.0}
            a = np.asarray(lst, dtype=np.float64)
            return {"n": int(a.size), "median": round(float(np.median(a)), 2), "mean": round(float(np.mean(a)), 2)}

        out: Dict[str, Any] = {
            "completed": int(comp),
            "wins": int(self.wins),
            "draws": int(self.draws),
            "losses": int(self.losses),
            "wr_pct": round(100.0 * wr, 2),
            "ci_lo_pct": round(100.0 * lo, 2),
            "ci_hi_pct": round(100.0 * hi, 2),
            "avg_round": round(float(np.mean(r_arr)), 2),
            "median_round": round(float(np.median(r_arr)), 1),
            "max_round": int(np.max(r_arr)),
            "r18_pct": round(100.0 * float(np.mean(r_arr >= 18.0)), 1),
            "r25_pct": round(100.0 * float(np.mean(r_arr >= 25.0)), 1),
            "r30_pct": round(100.0 * float(np.mean(r_arr >= 30.0)), 1),
            "upg_farm_p1": _m(self.upg_farm_p1),
            "max_plantation": _m(self.max_plant),
            "max_republic": _m(self.max_repub),
            "max_brf": _m(self.max_brf),
            "max_42_brf": _m(self.max_42_brf),
            "act_smfc": _m(self.act_smfc),
            "act_gz": _m(self.act_gz),
            "place_farm": _m(self.place_farm),
            "tower_boost": _m(self.tower_boost),
            "bloon_boost": _m(self.bloon_boost),
            "placement_oracle_pct": {
                "dart": _pstats(self.pct_dart),
                "jugg": _pstats(self.pct_jugg),
                "ace": _pstats(self.pct_ace),
                "farm": _pstats(self.pct_farm),
            },
        }
        if self.p0_comp > 0 or self.p1_comp > 0:
            p0_wr = 100.0 * (self.p0_wins + 0.5 * self.p0_draws) / max(self.p0_comp, 1)
            p1_wr = 100.0 * (self.p1_wins + 0.5 * self.p1_draws) / max(self.p1_comp, 1)
            out["p0_wr_pct"] = round(p0_wr, 2)
            out["p1_wr_pct"] = round(p1_wr, 2)
            out["p0_p1_skew_pp"] = round(p0_wr - p1_wr, 2)
        return out


@torch.no_grad()
def eval_v4_vs_v4_mirror(
    model_cand: Any,
    s2r_cand: Optional[torch.Tensor],
    model_opp: Any,
    s2r_opp: Optional[torch.Tensor],
    scorer: OraclePlacementScorer,
    data_dir: str,
    map_path: str,
    n_games: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
) -> Dict[str, Any]:
    acc = EvalStatsAccumulator(scorer)
    bit_masks_64 = _make_bit_masks_64(device)
    swap_cols = _make_v4_swap_cols(device)
    n_p0 = n_games // 2
    n_p1 = n_games - n_p0

    for half_idx, (cand_is_p0, half_n) in enumerate(((True, n_p0), (False, n_p1))):
        eff_b = max(1, min(batch_size, half_n))
        env = btdb_env.VecOffsideEnv(
            data_dir, eff_b, frame_skip, max_ticks, 0, 0.0, False, [map_path], 0, True, False,
            (seed * 1000003 + half_idx * 97 + 11) & 0xFFFFFFFFFFFFFFFF,
        )
        sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
        k_p0 = (model_cand if cand_is_p0 else model_opp).encode_coarse_table(sp_tab)
        k_p1 = (model_opp if cand_is_p0 else model_cand).encode_coarse_table(sp_tab)
        m_p0 = model_cand if cand_is_p0 else model_opp
        m_p1 = model_opp if cand_is_p0 else model_cand
        s_p0 = s2r_cand if cand_is_p0 else s2r_opp
        s_p1 = s2r_opp if cand_is_p0 else s2r_cand

        obs0 = np.empty((eff_b, V4_OBS_DIM), dtype=np.uint16)
        tm0 = np.empty((eff_b, SPATIAL_NUM_TYPES), dtype=np.bool_)
        obs1_c = np.empty((eff_b, OBS_GLOBAL_DIM), dtype=np.uint16)
        tm1 = np.empty((eff_b, SPATIAL_NUM_TYPES), dtype=np.bool_)
        mids = np.empty((eff_b,), dtype=np.int64)
        rew = np.empty((eff_b,), dtype=np.float32)
        done = np.empty((eff_b,), dtype=np.float32)
        rnd = np.empty((eff_b,), dtype=np.int32)
        win = np.empty((eff_b,), dtype=np.int32)
        o1_full = torch.empty((eff_b, V4_OBS_DIM), dtype=amp_dtype, device=device)

        max_steps = (max_ticks // frame_skip) + 16
        rem = half_n
        while rem > 0:
            take = min(eff_b, rem)
            env.reset_spatial_into_bf16(obs0, tm0, None, obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids)
            h0 = m_p0.init_hidden(eff_b, device, dtype=amp_dtype)
            h1 = m_p1.init_hidden(eff_b, device, dtype=amp_dtype)
            finished = np.zeros(eff_b, dtype=bool)
            if take < eff_b:
                finished[take:] = True
            batch = acc.init_batch(eff_b)

            for _ in range(max_steps):
                o0_raw = torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o1_g28 = torch.from_numpy(obs1_c).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o1_full[:, :OBS_GLOBAL_DIM].copy_(o1_g28)
                torch.index_select(o0_raw, 1, swap_cols, out=o1_full[:, OBS_GLOBAL_DIM:])

                o0_act = apply_sim2real_obs_mask(o0_raw, s_p0) if s_p0 is not None else o0_raw
                o1_act = apply_sim2real_obs_mask(o1_full, s_p1) if s_p1 is not None else o1_full
                tm0_g = torch.from_numpy(tm0).to(device, non_blocking=True)
                tm1_g = torch.from_numpy(tm1).to(device, non_blocking=True)
                mi_g = torch.from_numpy(mids).to(device, non_blocking=True)

                at0, ac0, af0, _, _, _, _, _, h0, _, _ = act_spatial_batch(
                    m_p0, env, 0, None, o0_act, tm0_g, None, mi_g, k_p0, h0, bit_masks_64, greedy=False, amp_dtype=amp_dtype
                )
                at1, ac1, af1, _, _, _, _, _, h1, _, _ = act_spatial_batch(
                    m_p1, env, 1, None, o1_act, tm1_g, None, mi_g, k_p1, h1, bit_masks_64, greedy=False, amp_dtype=amp_dtype
                )

                active = ~finished
                if cand_is_p0:
                    acc.update_step(batch, active, obs0, at0, ac0, af0)
                else:
                    # Build own-perspective tower view for P1 (P1's towers are at obs0[:, 508:796])
                    obs1_view = np.zeros_like(obs0)
                    obs1_view[:, 220:508] = obs0[:, 508:796]
                    acc.update_step(batch, active, obs1_view, at1, ac1, af1)

                env.step_spatial_into_bf16(
                    at0, ac0, af0, at1, ac1, af1,
                    obs0, tm0, None, rew, done, rnd, win,
                    obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids,
                )
                d_b = done > 0.5
                if d_b.any():
                    just = d_b & (~finished)
                    for i in np.flatnonzero(just):
                        finished[i] = True
                        w = int(win[i])
                        cand_w = w if cand_is_p0 else -w
                        acc.record_done(batch, i, cand_w, int(rnd[i]), cand_is_p0)
                    dg = torch.from_numpy(d_b).to(device)
                    h0[:, dg, :] = 0.0
                    h1[:, dg, :] = 0.0
                if finished.all():
                    break
            rem -= take

    return acc.summarize()


@torch.no_grad()
def eval_v4_vs_dfa_ref_mirror(
    model_cand: Any,
    s2r_cand: Optional[torch.Tensor],
    role_prio: Dict[str, List[int]],
    scorer: OraclePlacementScorer,
    data_dir: str,
    map_path: str,
    n_games: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
) -> Dict[str, Any]:
    acc = EvalStatsAccumulator(scorer)
    bit_masks_64 = _make_bit_masks_64(device)
    n_p0 = n_games // 2
    n_p1 = n_games - n_p0

    for half_idx, (cand_is_p0, half_n) in enumerate(((True, n_p0), (False, n_p1))):
        eff_b = max(1, min(batch_size, half_n))
        env = btdb_env.VecOffsideEnv(
            data_dir, eff_b, frame_skip, max_ticks, 0, 0.0, False, [map_path], 0, True, False,
            (seed * 1000003 + half_idx * 97 + 29) & 0xFFFFFFFFFFFFFFFF,
        )
        env.set_wait1_only(True)
        cf_np, _ = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        ctrl = DFAReferenceController(role_prio, cf_np[0], mode="outscale", close_round=20)
        sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
        k_cand = model_cand.encode_coarse_table(sp_tab)

        obs0 = np.empty((eff_b, V5_OBS_DIM), dtype=np.uint16)
        tm0 = np.empty((eff_b, V5_NUM_TYPES), dtype=np.bool_)
        pm0 = np.empty((eff_b, V5_NUM_PTR_TYPES), dtype=np.uint32)
        obs1 = np.empty((eff_b, V5_OBS_DIM), dtype=np.uint16)
        tm1 = np.empty((eff_b, V5_NUM_TYPES), dtype=np.bool_)
        pm1 = np.empty((eff_b, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand0 = np.empty((eff_b, 3, 2), dtype=np.uint64)
        cand1 = np.empty((eff_b, 3, 2), dtype=np.uint64)
        v4_tm = np.empty((eff_b, SPATIAL_NUM_TYPES), dtype=np.bool_)
        rew = np.empty((eff_b,), dtype=np.float32)
        done = np.empty((eff_b,), dtype=np.float32)
        rnd = np.empty((eff_b,), dtype=np.int32)
        win = np.empty((eff_b,), dtype=np.int32)
        aw0 = np.ones((eff_b,), dtype=np.uint8)
        aw1 = np.ones((eff_b,), dtype=np.uint8)
        mids = np.empty((eff_b,), dtype=np.int64)
        at_dfa = np.zeros((eff_b,), dtype=np.int64)
        a1_dfa = np.zeros((eff_b,), dtype=np.int64)
        a2_dfa = np.zeros((eff_b,), dtype=np.int64)

        cand_pi = 0 if cand_is_p0 else 1
        max_steps = (max_ticks // frame_skip) + 16
        rem = half_n

        while rem > 0:
            take = min(eff_b, rem)
            env.reset_v5_into_bf16(
                obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0,
                obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1, map_ids=mids,
            )
            aw0.fill(1)
            aw1.fill(1)
            h_c = model_cand.init_hidden(eff_b, device, dtype=amp_dtype)
            finished = np.zeros(eff_b, dtype=bool)
            if take < eff_b:
                finished[take:] = True
            batch = acc.init_batch(eff_b)

            for _ in range(max_steps):
                # DFA Ref side
                o_dfa_f32 = _bf16_u16_to_f32(obs1 if cand_is_p0 else obs0)
                tm_dfa = tm1 if cand_is_p0 else tm0
                pm_dfa = pm1 if cand_is_p0 else pm0
                cb_dfa = cand1 if cand_is_p0 else cand0
                for i in range(eff_b):
                    if finished[i]:
                        at_dfa[i] = a1_dfa[i] = a2_dfa[i] = 0
                    else:
                        a, x1, x2 = ctrl.act_single(o_dfa_f32[i], tm_dfa[i], pm_dfa[i], cb_dfa[i])
                        at_dfa[i], a1_dfa[i], a2_dfa[i] = a, x1, x2

                # Candidate v4 side
                o_c_u16 = (obs0 if cand_is_p0 else obs1)[:, :V4_OBS_DIM]
                o_c_raw = torch.from_numpy(o_c_u16).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o_c_act = apply_sim2real_obs_mask(o_c_raw, s2r_cand) if s2r_cand is not None else o_c_raw
                env.get_spatial_type_masks_into(cand_pi, v4_tm)
                tm_c_g = torch.from_numpy(v4_tm).to(device, non_blocking=True)
                mi_g = torch.from_numpy(mids).to(device, non_blocking=True)
                at_c, ac_c, af_c, _, _, _, _, _, h_c, _, _ = act_spatial_batch(
                    model_cand, env, cand_pi, None, o_c_act, tm_c_g, None, mi_g, k_cand, h_c,
                    bit_masks_64, greedy=False, amp_dtype=amp_dtype,
                )

                acc.update_step(batch, ~finished, o_c_u16, at_c, ac_c, af_c)

                if cand_is_p0:
                    at0_s, a10_s, a20_s = at_c, ac_c, af_c
                    at1_s, a11_s, a21_s = at_dfa, a1_dfa, a2_dfa
                else:
                    at0_s, a10_s, a20_s = at_dfa, a1_dfa, a2_dfa
                    at1_s, a11_s, a21_s = at_c, ac_c, af_c

                env.step_mixed_v4_v5_into_bf16(
                    (not cand_is_p0), cand_is_p0,
                    at0_s, a10_s, a20_s, at1_s, a11_s, a21_s,
                    obs0, tm0, pm0, obs1, tm1, pm1,
                    rew, done, rnd, win, aw0, aw1,
                    place_mode="oracle_ptr", cand_bits_p0=cand0, cand_bits_p1=cand1, map_ids=mids,
                )
                d_b = done > 0.5
                if d_b.any():
                    just = d_b & (~finished)
                    for i in np.flatnonzero(just):
                        finished[i] = True
                        w = int(win[i])
                        cand_w = w if cand_is_p0 else -w
                        acc.record_done(batch, i, cand_w, int(rnd[i]), cand_is_p0)
                    h_c[:, torch.from_numpy(d_b).to(device), :] = 0.0
                if finished.all():
                    break
            rem -= take

    return acc.summarize()


@torch.no_grad()
def eval_v4_vs_bot(
    model_cand: Any,
    s2r_cand: Optional[torch.Tensor],
    scorer: OraclePlacementScorer,
    data_dir: str,
    map_path: str,
    bot_mode: int,
    n_games: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
) -> Dict[str, Any]:
    acc = EvalStatsAccumulator(scorer)
    bit_masks_64 = _make_bit_masks_64(device)
    eff_b = max(1, min(batch_size, n_games))
    env = btdb_env.VecOffsideEnv(
        data_dir, eff_b, frame_skip, max_ticks, bot_mode, 0.0, False, [map_path], 0, True, False, seed
    )
    sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
    k_cand = model_cand.encode_coarse_table(sp_tab)

    obs0 = np.empty((eff_b, V4_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((eff_b, SPATIAL_NUM_TYPES), dtype=np.bool_)
    mids = np.empty((eff_b,), dtype=np.int64)
    rew = np.empty((eff_b,), dtype=np.float32)
    done = np.empty((eff_b,), dtype=np.float32)
    rnd = np.empty((eff_b,), dtype=np.int32)
    win = np.empty((eff_b,), dtype=np.int32)

    max_steps = (max_ticks // frame_skip) + 16
    rem = n_games
    while rem > 0:
        take = min(eff_b, rem)
        env.reset_spatial_into_bf16(obs0, tm0, None, map_ids=mids)
        h_c = model_cand.init_hidden(eff_b, device, dtype=amp_dtype)
        finished = np.zeros(eff_b, dtype=bool)
        if take < eff_b:
            finished[take:] = True
        batch = acc.init_batch(eff_b)

        for _ in range(max_steps):
            o0_raw = torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o0_act = apply_sim2real_obs_mask(o0_raw, s2r_cand) if s2r_cand is not None else o0_raw
            tm0_g = torch.from_numpy(tm0).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids).to(device, non_blocking=True)
            at0, ac0, af0, _, _, _, _, _, h_c, _, _ = act_spatial_batch(
                model_cand, env, 0, None, o0_act, tm0_g, None, mi_g, k_cand, h_c,
                bit_masks_64, greedy=False, amp_dtype=amp_dtype,
            )
            acc.update_step(batch, ~finished, obs0, at0, ac0, af0)
            env.step_spatial_into_bf16(
                at0, ac0, af0, None, None, None,
                obs0, tm0, None, rew, done, rnd, win, map_ids=mids,
            )
            d_b = done > 0.5
            if d_b.any():
                just = d_b & (~finished)
                for i in np.flatnonzero(just):
                    finished[i] = True
                    acc.record_done(batch, i, int(win[i]), int(rnd[i]), None)
                h_c[:, torch.from_numpy(d_b).to(device), :] = 0.0
            if finished.all():
                break
        rem -= take
    return acc.summarize()


@torch.no_grad()
def eval_heldout_lategame_mirror(
    model_cand: Any,
    s2r_cand: Optional[torch.Tensor],
    model_opp: Any,
    s2r_opp: Optional[torch.Tensor],
    snaps: List[Any],
    scorer: OraclePlacementScorer,
    data_dir: str,
    map_path: str,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
) -> Dict[str, Any]:
    acc = EvalStatsAccumulator(scorer)
    bit_masks_64 = _make_bit_masks_64(device)
    swap_cols = _make_v4_swap_cols(device)

    for half_idx, cand_is_p0 in enumerate((True, False)):
        m_p0 = model_cand if cand_is_p0 else model_opp
        m_p1 = model_opp if cand_is_p0 else model_cand
        s_p0 = s2r_cand if cand_is_p0 else s2r_opp
        s_p1 = s2r_opp if cand_is_p0 else s2r_cand

        for off in range(0, len(snaps), batch_size):
            chunk = snaps[off : off + batch_size]
            B = len(chunk)
            env = btdb_env.VecOffsideEnv(
                data_dir, B, frame_skip, max_ticks, 0, 0.0, False, [map_path], 0, True, False,
                (seed + half_idx * 7777 + off) & 0xFFFFFFFFFFFFFFFF,
            )
            sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
            k_p0 = m_p0.encode_coarse_table(sp_tab)
            k_p1 = m_p1.encode_coarse_table(sp_tab)

            obs0 = np.empty((B, V4_OBS_DIM), dtype=np.uint16)
            tm0 = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
            obs1_c = np.empty((B, OBS_GLOBAL_DIM), dtype=np.uint16)
            tm1 = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
            mids = np.empty((B,), dtype=np.int64)
            rew = np.empty((B,), dtype=np.float32)
            done = np.empty((B,), dtype=np.float32)
            rnd = np.empty((B,), dtype=np.int32)
            win = np.empty((B,), dtype=np.int32)
            o1_full = torch.empty((B, V4_OBS_DIM), dtype=amp_dtype, device=device)

            env.restore_groups_from_snapshots(chunk, 1)
            env.extract_obs_spatial_into_bf16(obs0, tm0, None, obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids)

            h0 = m_p0.init_hidden(B, device, dtype=amp_dtype)
            h1 = m_p1.init_hidden(B, device, dtype=amp_dtype)
            finished = np.zeros(B, dtype=bool)
            batch = acc.init_batch(B)

            max_steps = (max_ticks // frame_skip) + 16
            for _ in range(max_steps):
                if finished.all():
                    break
                o0_raw = torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o1_g28 = torch.from_numpy(obs1_c).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o1_full[:, :OBS_GLOBAL_DIM].copy_(o1_g28)
                torch.index_select(o0_raw, 1, swap_cols, out=o1_full[:, OBS_GLOBAL_DIM:])

                o0_act = apply_sim2real_obs_mask(o0_raw, s_p0) if s_p0 is not None else o0_raw
                o1_act = apply_sim2real_obs_mask(o1_full, s_p1) if s_p1 is not None else o1_full
                tm0_g = torch.from_numpy(tm0).to(device, non_blocking=True)
                tm1_g = torch.from_numpy(tm1).to(device, non_blocking=True)
                mi_g = torch.from_numpy(mids).to(device, non_blocking=True)

                at0, ac0, af0, _, _, _, _, _, h0, _, _ = act_spatial_batch(
                    m_p0, env, 0, None, o0_act, tm0_g, None, mi_g, k_p0, h0, bit_masks_64, greedy=False, amp_dtype=amp_dtype
                )
                at1, ac1, af1, _, _, _, _, _, h1, _, _ = act_spatial_batch(
                    m_p1, env, 1, None, o1_act, tm1_g, None, mi_g, k_p1, h1, bit_masks_64, greedy=False, amp_dtype=amp_dtype
                )

                active = ~finished
                if cand_is_p0:
                    acc.update_step(batch, active, obs0, at0, ac0, af0)
                else:
                    obs1_view = np.zeros_like(obs0)
                    obs1_view[:, 220:508] = obs0[:, 508:796]
                    acc.update_step(batch, active, obs1_view, at1, ac1, af1)

                env.step_spatial_into_bf16(
                    at0, ac0, af0, at1, ac1, af1,
                    obs0, tm0, None, rew, done, rnd, win,
                    obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids,
                )
                d_b = done > 0.5
                if d_b.any():
                    just = d_b & (~finished)
                    for i in np.flatnonzero(just):
                        finished[i] = True
                        w = int(win[i])
                        cand_w = w if cand_is_p0 else -w
                        acc.record_done(batch, i, cand_w, int(rnd[i]), cand_is_p0)
                    dg = torch.from_numpy(d_b).to(device)
                    h0[:, dg, :] = 0.0
                    h1[:, dg, :] = 0.0

    return acc.summarize()


def _aggregate_placement_quality(match_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Combines weighted placement oracle percentile summaries across all full-game matchups."""
    out: Dict[str, Any] = {}
    for role in ("dart", "jugg", "ace", "farm"):
        ns = []
        means = []
        meds = []
        for k, r in match_dict.items():
            if k == "heldout_lategame_r20_30":
                continue
            ps = r["placement_oracle_pct"][role]
            if ps["n"] > 0:
                ns.append(ps["n"])
                means.append(ps["mean"] * ps["n"])
                meds.append(ps["median"])
        tot_n = int(sum(ns))
        out[role] = {
            "n": tot_n,
            "mean": round(float(sum(means) / tot_n), 2) if tot_n > 0 else 0.0,
            "median_of_matchups": round(float(np.median(meds)), 2) if meds else 0.0,
        }
    return out


def format_comparison_md(report: Dict[str, Any]) -> str:
    labels = list(report["candidates"].keys())
    lines = [
        "# Step 2 — 5-Metric Honest Progress Comparison (`v4_macro_v1` vs `v4_skill_bc` vs `v4_skill_cf`)",
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"- **sim_hash:** `{report['sim_hash']}`",
        f"- **Games per matchup:** `N = {report['games']}` (mirror-balanced for H2H & Late-Game R20–R30)",
        f"- **sim2real:** `{report.get('sim2real', True)}` | **Frame skip:** `{report['frame_skip']}` | **Elapsed:** `{report['elapsed_s']:.1f}s`",
    ]
    if report.get("retired_archive_warning"):
        lines.append(f"- **WARNING:** {report['retired_archive_warning']}")
    lines += [
        "",
        "## Metric 1: H2H vs `v4_macro_v1`, `exploiter_vs_macro_v1`, `v4_champ_v3`, and `DFA Ref` (N=400 Mirror)",
        "",
        "| Checkpoint | vs `v4_macro_v1` | vs `exploiter_vs_macro_v1` | vs `v4_champ_v3` | vs `DFA Ref` | Mean H2H |",
        "| :--- | :---: | :---: | :---: | :---: | ---: |",
    ]
    for lb in labels:
        m = report["candidates"][lb]["matches"]
        cols = []
        wrs = []
        for opp in ("v4_macro_v1", "exploiter_vs_macro_v1", "v4_champ_v3", "DFA_Ref"):
            r = m[opp]
            wrs.append(r["wr_pct"])
            skew = r.get("p0_p1_skew_pp", 0.0)
            cols.append(f"**{r['wr_pct']:.1f}%** [{r['ci_lo_pct']:.1f},{r['ci_hi_pct']:.1f}] (Δ{skew:+.1f})")
        lines.append(f"| `{lb}` | " + " | ".join(cols) + f" | **{np.mean(wrs):.1f}%** |")

    lines += [
        "",
        "## Metric 2: `R25+` Rate vs Strong Defensive Opponents (Target `> 30%`)",
        "",
        "| Checkpoint | vs `Grandmaster` (WR% / AvgR / R25+%) | vs `DFA Ref` (AvgR / R25+%) | vs `v4_macro_v1` (AvgR / R25+%) | Mean Def `R25+%` |",
        "| :--- | :---: | :---: | :---: | ---: |",
    ]
    for lb in labels:
        m = report["candidates"][lb]["matches"]
        gm = m["Grandmaster"]
        df = m["DFA_Ref"]
        mc = m["v4_macro_v1"]
        mean_r25 = np.mean([gm["r25_pct"], df["r25_pct"], mc["r25_pct"]])
        lines.append(
            f"| `{lb}` | {gm['wr_pct']:.1f}% / R{gm['avg_round']:.1f} / **{gm['r25_pct']:.1f}%** | "
            f"R{df['avg_round']:.1f} / **{df['r25_pct']:.1f}%** | "
            f"R{mc['avg_round']:.1f} / **{mc['r25_pct']:.1f}%** | **{mean_r25:.1f}%** |"
        )

    lines += [
        "",
        "## Metric 3: Upgraded Farming & Ability Micro Telemetry (Per Game, Mean Across All 5 Full-Game Matchups)",
        "",
        "| Checkpoint | `UpgFarmP1` | `Max 2-0+` | `Max 3-0+` | `Max 4-0+` | `Max 4-2 BRF` | `ActSMFC` | `ActGZ` | `GM UpgFarmP1` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lb in labels:
        m = report["candidates"][lb]["matches"]
        full_keys = ("v4_macro_v1", "exploiter_vs_macro_v1", "v4_champ_v3", "DFA_Ref", "Grandmaster")
        def _avg(field: str) -> float:
            return float(np.mean([m[k][field] for k in full_keys]))
        lines.append(
            f"| `{lb}` | **{_avg('upg_farm_p1'):.2f}** | {_avg('max_plantation'):.2f} | {_avg('max_republic'):.2f} | "
            f"{_avg('max_brf'):.2f} | {_avg('max_42_brf'):.2f} | {_avg('act_smfc'):.2f} | {_avg('act_gz'):.2f} | "
            f"{m['Grandmaster']['upg_farm_p1']:.2f} |"
        )

    lines += [
        "",
        "## Metric 4: Placement Quality vs Simulated Oracle (Oracle Percentile `0–100%`, Mean / Med-of-Matchups)",
        "",
        "| Checkpoint | Dart (`dart_trip`) | Jugg (`dart_jugg`) | Ace (`ace_ods`) | Farm (`farm_pack`) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for lb in labels:
        pq = report["candidates"][lb]["placement_oracle_overall"]
        cols = []
        for role in ("dart", "jugg", "ace", "farm"):
            p = pq[role]
            if p["n"] > 0:
                cols.append(f"**{p['mean']:.1f}%** / {p['median_of_matchups']:.1f}% (n={p['n']})")
            else:
                cols.append("— (n=0)")
        lines.append(f"| `{lb}` | " + " | ".join(cols) + " |")

    lines += [
        "",
        "## Metric 5: Held-Out Late-Game Performance (`R20–R30` Symmetric Fork Archive vs `v4_macro_v1`, N=400, Target `> 60%`)",
        "",
        "| Checkpoint | WR% [95% Wilson CI] | W-D-L | P0 / P1 WR% | Avg End R (Med / Max) | R25+% | R30+% | `ActGZ` | `ActSMFC` | `UpgFarmP1` | `4-2 BRF` |",
        "| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lb in labels:
        lg = report["candidates"][lb]["matches"]["heldout_lategame_r20_30"]
        lines.append(
            f"| `{lb}` | **{lg['wr_pct']:.1f}%** [{lg['ci_lo_pct']:.1f}%, {lg['ci_hi_pct']:.1f}%] | "
            f"{lg['wins']}-{lg['draws']}-{lg['losses']} | {lg['p0_wr_pct']:.1f}% / {lg['p1_wr_pct']:.1f}% | "
            f"R{lg['avg_round']:.1f} ({lg['median_round']:.0f} / {lg['max_round']}) | "
            f"{lg['r25_pct']:.1f}% | {lg['r30_pct']:.1f}% | {lg['act_gz']:.2f} | {lg['act_smfc']:.2f} | "
            f"{lg['upg_farm_p1']:.2f} | {lg['max_42_brf']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


RETIRED_LEAKED_ARCHIVES: Tuple[str, ...] = ("offside_dfa_brf_r14_35_v4.btdbarch",)


def check_lategame_archive_not_retired(archive_path: str, allow_retired: bool = False) -> Optional[str]:
    """
    Guards against accidentally running future held-out evaluations against retired leaked
    archives (notably `offside_dfa_brf_r14_35_v4.btdbarch`, which had twin-shuffle leakage
    across train/eval). Future Step 2c archives must split by source episode before mirroring
    and fork neural-only slots.
    """
    name = Path(archive_path).name
    if name in RETIRED_LEAKED_ARCHIVES:
        msg = (
            f"RETIRED ARCHIVE: '{archive_path}' had twin-shuffle leakage across train/eval and is "
            f"retired for future held-out evals. Future Step 2c archives must split by source "
            f"episode before mirroring and fork neural-only slots."
        )
        if not allow_retired:
            raise ValueError(
                f"{msg} Supply a clean episode-split archive via --lategame-archive, or pass "
                f"--allow-retired-archive strictly for historical reproduction."
            )
        warnings.warn(msg, UserWarning, stacklevel=2)
        print(f"[WARN][RETIRED-ARCHIVE] {msg}", file=sys.stderr, flush=True)
        return msg
    return None


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step 2C: 5-Metric Honest Progress Evaluator")
    p.add_argument("--ckpts", nargs="+", required=True, help="List of label=path pairs or checkpoint paths")
    p.add_argument("--games", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--lategame-max-ticks", type=int, default=30000)
    p.add_argument("--sim2real", action="store_true", default=True)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-path", default="data/maps/offside.toml")
    p.add_argument("--macro-v1-ckpt", default="checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt")
    p.add_argument("--exploiter-ckpt", default="checkpoints_macro_v1/exploiter_vs_macro_v1/spatial_latest.pt")
    p.add_argument("--champ-v3-ckpt", default="checkpoints_gate4/v4_champ_v3/spatial_latest.pt")
    p.add_argument(
        "--lategame-archive",
        default="data/fork_archives/offside_dfa_brf_r14_35_v4.btdbarch",
        help=(
            "Held-out R20-R30 fork archive. NOTE: default offside_dfa_brf_r14_35_v4.btdbarch is "
            "RETIRED (twin-shuffle leakage across train/eval); pass a clean episode-split archive "
            "(or --allow-retired-archive strictly for historical reproduction)."
        ),
    )
    p.add_argument(
        "--allow-retired-archive",
        action="store_true",
        help="Explicitly allow evaluating against a retired/leaked archive (historical reproduction only).",
    )
    p.add_argument("--out-md", default="logs/step2_skills/step2_metrics_comparison.md")
    p.add_argument("--out-json", default="logs/step2_skills/step2_metrics_comparison.json")
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    retired_warning = check_lategame_archive_not_retired(
        args.lategame_archive,
        allow_retired=bool(getattr(args, "allow_retired_archive", False)),
    )
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    sim_hash_val = str(btdb_env.sim_hash(args.data_dir, [args.map_path]))

    # Parse candidate specs
    cand_specs: List[Tuple[str, str]] = []
    for raw in args.ckpts:
        if "=" in raw:
            lb, pth = raw.split("=", 1)
            cand_specs.append((lb.strip(), pth.strip()))
        else:
            cand_specs.append((Path(raw).stem, raw.strip()))

    def _load(path_str: str):
        m, ck = load_spatial_model(path_str, device, expected_sim_hash=sim_hash_val)
        m = m.to(device=device, dtype=amp_dtype).eval()
        if device.type == "cuda":
            m.gru.flatten_parameters()
        s2r = build_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype) if args.sim2real else None
        return m, s2r, ck

    # Precompute oracle scorer + DFA Ref role priorities once
    tmp_env = btdb_env.VecOffsideEnv(args.data_dir, 1, args.frame_skip, args.max_ticks, 0, 0.0, False, [args.map_path], 0, True, False, 1)
    geom = tmp_env.map_spatial_geometry()[0]
    cf_np, cxy_np = tmp_env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    role_prio = build_oracle_role_priority(args.map_path, args.data_dir, cxy_np[0], cf_np[0])
    scorer = OraclePlacementScorer(args.map_path, args.data_dir, geom[0], geom[1], geom[2], geom[3])
    del tmp_env

    # Load fixed reference opponents
    m_mac, s_mac, _ = _load(args.macro_v1_ckpt)
    m_exp, s_exp, _ = _load(args.exploiter_ckpt)
    m_ch3, s_ch3, _ = _load(args.champ_v3_ckpt)

    # Load strictly HELD-OUT R20-R30 symmetric fork snapshots (tail 400 reserved for eval; training/CF uses prefix)
    snaps_all, _ = load_fork_archive(
        args.lategame_archive, expected_sim_hash=sim_hash_val, min_round=20, max_round=30
    )
    heldout_pool = snaps_all[-400:] if len(snaps_all) >= 600 else snaps_all
    rng = np.random.default_rng(args.seed + 999)
    n_lg_states = min(len(heldout_pool), max(1, args.games // 2))
    sel_idx = rng.choice(len(heldout_pool), size=n_lg_states, replace=False)
    lg_snaps = [heldout_pool[int(i)] for i in sel_idx]

    candidates_out: Dict[str, Any] = {}
    for c_idx, (lb, ckpt_path) in enumerate(cand_specs):
        tc = time.perf_counter()
        print(f"\n[EvalR4] Evaluating candidate `{lb}` ({ckpt_path})...", flush=True)
        m_c, s_c, ck_c = _load(ckpt_path)
        matches: Dict[str, Any] = {}

        # 1. H2H vs v4_macro_v1, exploiter_vs_macro_v1, v4_champ_v3, DFA Ref
        for o_idx, (opp_name, m_o, s_o) in enumerate((
            ("v4_macro_v1", m_mac, s_mac),
            ("exploiter_vs_macro_v1", m_exp, s_exp),
            ("v4_champ_v3", m_ch3, s_ch3),
        )):
            res = eval_v4_vs_v4_mirror(
                m_c, s_c, m_o, s_o, scorer, args.data_dir, args.map_path,
                args.games, args.batch_size, args.frame_skip, args.max_ticks,
                device, amp_dtype, seed=args.seed + o_idx * 101,
            )
            matches[opp_name] = res
            print(
                f"  vs {opp_name:22s}: WR={res['wr_pct']:5.1f}% [{res['ci_lo_pct']:4.1f},{res['ci_hi_pct']:4.1f}] "
                f"(P0={res['p0_wr_pct']:.1f}%,P1={res['p1_wr_pct']:.1f}%) R={res['avg_round']:.1f} R25+={res['r25_pct']:.1f}% "
                f"UpgFP1={res['upg_farm_p1']:.2f} 2-0={res['max_plantation']:.2f} 3-0={res['max_republic']:.2f} "
                f"SMFC={res['act_smfc']:.2f} GZ={res['act_gz']:.2f}",
                flush=True,
            )

        res_dfa = eval_v4_vs_dfa_ref_mirror(
            m_c, s_c, role_prio, scorer, args.data_dir, args.map_path,
            args.games, args.batch_size, args.frame_skip, args.max_ticks,
            device, amp_dtype, seed=args.seed + 303,
        )
        matches["DFA_Ref"] = res_dfa
        print(
            f"  vs {'DFA_Ref':22s}: WR={res_dfa['wr_pct']:5.1f}% [{res_dfa['ci_lo_pct']:4.1f},{res_dfa['ci_hi_pct']:4.1f}] "
            f"(P0={res_dfa['p0_wr_pct']:.1f}%,P1={res_dfa['p1_wr_pct']:.1f}%) R={res_dfa['avg_round']:.1f} R25+={res_dfa['r25_pct']:.1f}% "
            f"UpgFP1={res_dfa['upg_farm_p1']:.2f} 2-0={res_dfa['max_plantation']:.2f} 3-0={res_dfa['max_republic']:.2f} "
            f"SMFC={res_dfa['act_smfc']:.2f} GZ={res_dfa['act_gz']:.2f}",
            flush=True,
        )

        # 2. Strong Defensive Bot: Grandmaster (N=400)
        res_gm = eval_v4_vs_bot(
            m_c, s_c, scorer, args.data_dir, args.map_path, 21,
            args.games, args.batch_size, args.frame_skip, args.max_ticks,
            device, amp_dtype, seed=args.seed + 404,
        )
        matches["Grandmaster"] = res_gm
        print(
            f"  vs {'Grandmaster':22s}: WR={res_gm['wr_pct']:5.1f}% [{res_gm['ci_lo_pct']:4.1f},{res_gm['ci_hi_pct']:4.1f}] "
            f"R={res_gm['avg_round']:.1f} R25+={res_gm['r25_pct']:.1f}% R30+={res_gm['r30_pct']:.1f}% "
            f"UpgFP1={res_gm['upg_farm_p1']:.2f} 2-0={res_gm['max_plantation']:.2f} 3-0={res_gm['max_republic']:.2f} "
            f"4-2={res_gm['max_42_brf']:.2f} SMFC={res_gm['act_smfc']:.2f} GZ={res_gm['act_gz']:.2f}",
            flush=True,
        )

        # 5. Held-Out Late-Game R20-R30 Performance vs v4_macro_v1 (N=400 mirror-balanced)
        res_lg = eval_heldout_lategame_mirror(
            m_c, s_c, m_mac, s_mac, lg_snaps, scorer, args.data_dir, args.map_path,
            args.batch_size, args.frame_skip, args.lategame_max_ticks,
            device, amp_dtype, seed=args.seed + 505,
        )
        matches["heldout_lategame_r20_30"] = res_lg
        print(
            f"  vs {'LateGame R20-30':22s}: WR={res_lg['wr_pct']:5.1f}% [{res_lg['ci_lo_pct']:4.1f},{res_lg['ci_hi_pct']:4.1f}] "
            f"(P0={res_lg['p0_wr_pct']:.1f}%,P1={res_lg['p1_wr_pct']:.1f}%) EndR={res_lg['avg_round']:.1f} "
            f"R25+={res_lg['r25_pct']:.1f}% R30+={res_lg['r30_pct']:.1f}% GZ={res_lg['act_gz']:.2f} SMFC={res_lg['act_smfc']:.2f}",
            flush=True,
        )

        pq = _aggregate_placement_quality(matches)
        print(
            f"  Oracle Placement %ile    : Dart={pq['dart']['mean']:.1f}% (n={pq['dart']['n']}), "
            f"Jugg={pq['jugg']['mean']:.1f}% (n={pq['jugg']['n']}), "
            f"Ace={pq['ace']['mean']:.1f}% (n={pq['ace']['n']}), "
            f"Farm={pq['farm']['mean']:.1f}% (n={pq['farm']['n']}) ({time.perf_counter()-tc:.1f}s)",
            flush=True,
        )

        candidates_out[lb] = {
            "ckpt_path": ckpt_path,
            "update": int(ck_c.get("update", -1)),
            "critic_arch": str(ck_c.get("critic_arch", "unknown")),
            "vf_loss": str(ck_c.get("vf_loss", "unknown")),
            "sim2real": bool(ck_c.get("sim2real", True)),
            "placement_oracle_overall": pq,
            "matches": matches,
        }

    report = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sim_hash": sim_hash_val,
        "games": int(args.games),
        "frame_skip": int(args.frame_skip),
        "sim2real": bool(args.sim2real),
        "lategame_archive": args.lategame_archive,
        "retired_archive_warning": retired_warning,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "candidates": candidates_out,
    }
    md = format_comparison_md(report)
    out_md = Path(args.out_md)
    out_json = Path(args.out_json)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
