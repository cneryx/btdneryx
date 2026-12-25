"""
Step 2A — Online Stateful DAgger Skill Distillation into `v4` `SpatialDFAGruPolicy`
(`rl/distill_dfa_skills_v4.py`).

Generates live stateful trajectories using the Pass-4 DFA Reference Teacher
(`DFAReferenceController`) playing against a diverse high-pressure opponent mix:
  - v4_macro_v1           (25% — R10-R14 SpacedLeads + R18 MOABs, native v4 via step_mixed_v4_v5_into_bf16)
  - exploiter_vs_macro_v1 (25% — R16-R18 SpacedLeads + FC-Ceramics + Regrow Rainbows, native v4)
  - v4_champ_v3           (15% — native v4)
  - Grandmaster / ProFarm (20% — 10% GM mode=21 + 10% ProFarm mode=5, real R20-R30 upgraded-Farm + GZ/SMFC macro)
  - DFA Ref Self-Mirror   (15% — real R20-R35 3-0 Republic / 4-2 BRF / GZ / SMFC endgame)

Maps EVERY teacher V5 action into exact legal `v4` `(type in 0..44, coarse in 0..1199, fine in 0..63)` labels,
verifying strict legality against `v4_type_mask`, `coarse_bits`, and `fine_bits`.

Trains BOTH:
  - Sim2Real Actor (`SpatialDFAGruPolicy`, `obs_dim=994`, `spatial_feat_dim=11`, `sim2real=True`):
      `L_actor = CE_type + 0.6 * CE_coarse + 0.3 * CE_fine` via exact `build_packed_gru_plan_into` PackedSequence.
  - Privileged `separate_gru + bce` Critic (`V_priv(s)` on unmasked 994-dim obs):
      `L_critic = BCEWithLogitsLoss(V_priv(s), y_mc)` using true episode outcomes (`1.0` win, `0.5` draw, `0.0` loss)
      propagated retroactively across every chunk of every completed R1-R35 episode!

Saves checkpoint to `checkpoints_step2_skills/v4_skill_bc.pt` and logs to `logs/step2_skills/distill_v4_skill_bc.log`.
"""

from __future__ import annotations

import argparse
from collections import deque
import datetime as _dt
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_spatial import (
    SPATIAL_CELLS,
    SPATIAL_FEAT_DIM,
    SPATIAL_FINE_CELLS,
    SPATIAL_NUM_TYPES,
    SPATIAL_W,
    SPATIAL_H,
    SPATIAL_WORDS,
    V4_OBS_DIM,
    SpatialDFAGruPolicy,
    _is_critic_param,
    _make_adamw_param_groups,
    _make_bit_masks_64,
    _sync_bf16_copy,
    act_spatial_batch,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
    load_spatial_model,
    save_spatial_checkpoint,
    u64_to_i64_view,
    unpack_u64_bits_64,
    unpack_u64_bits_1200,
)
from rl.train_v5 import (
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    v5_obs_to_v4_obs,
)
from scripts.test_dfa_feasibility import (
    DFAReferenceController,
    _bf16_u16_to_f32,
    build_oracle_role_priority,
)


class _TeeLogger:
    def __init__(self, log_path: Path) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = open(log_path, "w", encoding="utf-8", buffering=1)
        self._stdout = sys.stdout

    def write(self, data: str) -> int:
        self._stdout.write(data)
        self._fp.write(data)
        return len(data)

    def flush(self) -> None:
        self._stdout.flush()
        self._fp.flush()

    def close(self) -> None:
        try:
            self._fp.close()
        except Exception:
            pass


class V5ToV4ActionMapper:
    """
    Exact, strictly legal mapper from V5 teacher actions `(v5_at, v5_a1, v5_a2)`
    into v4 spatial labels `(v4_type in 0..44, coarse in 0..1199, fine in 0..63)`
    verified against live `v4_type_mask`, `coarse_bits (19 x u64)`, and `fine_bits (u64)`.
    """

    def __init__(self, cell_w: float, cell_h: float, sub_w: float, sub_h: float, cxy_map0: np.ndarray) -> None:
        self.cell_w = float(cell_w)
        self.cell_h = float(cell_h)
        self.sub_w = float(sub_w)
        self.sub_h = float(sub_h)
        self.cxy_map0 = np.asarray(cxy_map0, dtype=np.float32)  # (3, 128, 2)

        # Precompute coarse cell centers (1200, 2) and sub-pixel offsets (64, 2)
        c_idx = np.arange(SPATIAL_CELLS, dtype=np.int32)
        gx = (c_idx % SPATIAL_W).astype(np.float32)
        gy = (c_idx // SPATIAL_W).astype(np.float32)
        self.coarse_x0 = gx * self.cell_w
        self.coarse_y0 = gy * self.cell_h
        self.coarse_cx = self.coarse_x0 + 0.5 * self.cell_w
        self.coarse_cy = self.coarse_y0 + 0.5 * self.cell_h

        f_idx = np.arange(SPATIAL_FINE_CELLS, dtype=np.int32)
        sx = (f_idx & 7).astype(np.float32)
        sy = (f_idx >> 3).astype(np.float32)
        self.sub_ox = (sx + 0.5) * self.sub_w
        self.sub_oy = (sy + 0.5) * self.sub_h

        # Fast bit-unpacking helper
        self._bit_masks_64 = np.uint64(1) << np.arange(64, dtype=np.uint64)

        # Cumulative mapping diagnostics
        self.total_mapped = 0
        self.total_placements = 0
        self.exact_cell_hits = 0
        self.nearest_cell_snaps = 0
        self.illegal_fallback_nonplace = 0
        self.illegal_fallback_place = 0

    @staticmethod
    def _tower_kind_at_slot(obs_v5_row: np.ndarray, slot: int) -> int:
        b = OWN_TOWERS_START + int(slot) * TOWER_FEAT_DIM
        if obs_v5_row[b] <= 0.5:
            return -1
        if obs_v5_row[b + 1] > 0.5:
            return 0  # Dart
        if obs_v5_row[b + 2] > 0.5:
            return 1  # Farm
        if obs_v5_row[b + 3] > 0.5:
            return 2  # Ace
        return -1

    def _map_nonplace_type(self, v5_at: int, v5_a1: int, obs_v5_row: np.ndarray) -> int:
        if v5_at <= 2:
            return 0  # Wait1/4/12 -> Noop
        if v5_at == 6:  # UpgradeP1
            k = self._tower_kind_at_slot(obs_v5_row, v5_a1)
            return 4 if k == 0 else (6 if k == 1 else (8 if k == 2 else 0))
        if v5_at == 7:  # UpgradeP2
            k = self._tower_kind_at_slot(obs_v5_row, v5_a1)
            return 5 if k == 0 else (7 if k == 1 else (9 if k == 2 else 0))
        if v5_at == 8:  # Sell
            k = self._tower_kind_at_slot(obs_v5_row, v5_a1)
            return 11 if k == 0 else (10 if k == 1 else (43 if k == 2 else 0))
        if 9 <= v5_at <= 12:  # SetTarget* -> ToggleDartTarget
            return 44
        if 13 <= v5_at <= 15:  # SetAce* -> CycleAcePath
            return 13
        if v5_at == 16:  # Ability
            k = self._tower_kind_at_slot(obs_v5_row, v5_a1)
            return 14 if k == 0 else (15 if k == 2 else 0)
        if v5_at == 17:  # CollectBank
            return 12
        if v5_at == 24:  # TowerBoost
            return 16
        if v5_at == 25:  # BloonBoost
            return 17
        if v5_at == 26:  # PlaceSpikesSentExit
            return 41
        if v5_at == 27:  # PlaceSpikesAiExit
            return 42
        if 28 <= v5_at <= 50:  # Bloon Sends 0..22 (1-to-1 -> V4 18..40)
            return v5_at - 10
        if v5_at == 51:  # SendGroupedRainbows (send 23 -> V4 45)
            return 45
        return 0

    def map_batch(
        self,
        env: btdb_env.VecOffsideEnv,
        v5_at: np.ndarray,          # (B,) int64
        v5_a1: np.ndarray,          # (B,) int64
        obs_v5_f32: np.ndarray,     # (B, 1030) float32
        v4_tm: np.ndarray,          # (B, 45) bool
        player_idx: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns strictly legal `(et, ec, ef, cb_sel_i64, fb_i64)`:
          - `et`: (B,) int64 in 0..44, guaranteed `v4_tm[i, et[i]] == True`
          - `ec`: (B,) int64 in 0..1199
          - `ef`: (B,) int64 in 0..63
          - `cb_sel_i64`: (B, 19) int64 live coarse mask (valid wherever `et in 1..3`)
          - `fb_i64`: (B,) int64 live fine mask (valid wherever `et in 1..3`)
        """
        B = v5_at.shape[0]
        et = np.zeros((B,), dtype=np.int64)
        ec = np.zeros((B,), dtype=np.int64)
        ef = np.zeros((B,), dtype=np.int64)
        cb_sel = np.zeros((B, SPATIAL_WORDS), dtype=np.int64)
        fb_out = np.zeros((B,), dtype=np.int64)

        pl_env: List[int] = []
        pl_slot: List[int] = []
        pl_tx: List[float] = []
        pl_ty: List[float] = []

        for i in range(B):
            self.total_mapped += 1
            a = int(v5_at[i])
            x1 = int(v5_a1[i])
            if 3 <= a <= 5:
                v4_t = a - 2  # 1=Dart, 2=Farm, 3=Ace
                if v4_tm[i, v4_t]:
                    slot = v4_t - 1
                    tx = float(self.cxy_map0[slot, x1, 0])
                    ty = float(self.cxy_map0[slot, x1, 1])
                    et[i] = v4_t
                    pl_env.append(i)
                    pl_slot.append(slot)
                    pl_tx.append(tx)
                    pl_ty.append(ty)
                else:
                    et[i] = 0
                    self.illegal_fallback_place += 1
            else:
                v4_t = self._map_nonplace_type(a, x1, obs_v5_f32[i])
                if v4_tm[i, v4_t]:
                    et[i] = v4_t
                else:
                    et[i] = 0
                    if v4_t != 0:
                        self.illegal_fallback_nonplace += 1

        k = len(pl_env)
        if k > 0:
            env_idx_arr = np.asarray(pl_env, dtype=np.int64)
            slot_arr = np.asarray(pl_slot, dtype=np.int64)
            cb_tmp = np.empty((k, SPATIAL_WORDS), dtype=np.int64)
            env.get_spatial_coarse_bits_into(int(player_idx), env_idx_arr, slot_arr, cb_tmp)

            chosen_c = np.zeros((k,), dtype=np.int64)
            valid_pl = np.ones((k,), dtype=np.bool_)
            for j in range(k):
                tx = pl_tx[j]
                ty = pl_ty[j]
                gx = max(0, min(SPATIAL_W - 1, int(tx / self.cell_w)))
                gy = max(0, min(SPATIAL_H - 1, int(ty / self.cell_h)))
                c0 = gy * SPATIAL_W + gx
                words_u64 = cb_tmp[j].view(np.uint64)
                if (int(words_u64[c0 >> 6]) >> (c0 & 63)) & 1:
                    chosen_c[j] = c0
                    self.exact_cell_hits += 1
                else:
                    # Find nearest legal coarse cell from live bitmask
                    bits_bool = ((words_u64[:, None] & self._bit_masks_64[None, :]) != 0).reshape(-1)[:SPATIAL_CELLS]
                    legal_c = np.flatnonzero(bits_bool)
                    if legal_c.size == 0:
                        valid_pl[j] = False
                        continue
                    dx = self.coarse_cx[legal_c] - tx
                    dy = self.coarse_cy[legal_c] - ty
                    chosen_c[j] = int(legal_c[int(np.argmin(dx * dx + dy * dy))])
                    self.nearest_cell_snaps += 1

            fb_tmp = np.empty((k,), dtype=np.int64)
            env.get_spatial_fine_bits_into(int(player_idx), env_idx_arr, slot_arr, chosen_c, fb_tmp)

            for j in range(k):
                ei = pl_env[j]
                if not valid_pl[j]:
                    et[ei] = 0
                    self.illegal_fallback_place += 1
                    continue
                fm_u64 = int(np.uint64(fb_tmp[j]))
                if fm_u64 == 0:
                    et[ei] = 0
                    self.illegal_fallback_place += 1
                    continue
                c_sel = int(chosen_c[j])
                # Pick nearest legal sub-pixel inside c_sel
                x0 = float(self.coarse_x0[c_sel])
                y0 = float(self.coarse_y0[c_sel])
                tx = pl_tx[j]
                ty = pl_ty[j]
                legal_f = np.flatnonzero((np.uint64(fm_u64) & self._bit_masks_64) != 0)
                px = x0 + self.sub_ox[legal_f]
                py = y0 + self.sub_oy[legal_f]
                f_sel = int(legal_f[int(np.argmin((px - tx) ** 2 + (py - ty) ** 2))])

                # Strict legality assertions
                assert ((int(cb_tmp[j].view(np.uint64)[c_sel >> 6]) >> (c_sel & 63)) & 1) == 1
                assert ((fm_u64 >> f_sel) & 1) == 1

                ec[ei] = c_sel
                ef[ei] = f_sel
                cb_sel[ei] = cb_tmp[j]
                fb_out[ei] = fb_tmp[j]
                self.total_placements += 1

        return et, ec, ef, cb_sel, fb_out


class OpponentPool:
    """
    Encapsulates one homogeneous opponent slice of the multi-opponent DAgger rollout:
      - `kind == "v4_neural"`: external v4 P1 via `step_mixed_v4_v5_into_bf16(False, False, ...)`
      - `kind == "bot"`:       built-in Rust bot via `step_spatial_into_bf16` + `extract_obs_v5_into_bf16`
      - `kind == "dfa_mirror"`: external V5 DFA Ref P1 via `step_mixed_v4_v5_into_bf16(False, True, ...)`
    """

    def __init__(
        self,
        name: str,
        kind: str,
        n_envs: int,
        data_dir: str,
        map_path: str,
        frame_skip: int,
        max_ticks: int,
        seed: int,
        device: torch.device,
        amp_dtype: torch.dtype,
        sim_hash_val: str,
        teacher_mode: str,
        teacher_close_round: int,
        bot_mode: int = 0,
        opp_ckpt_path: Optional[str] = None,
        shared_role_prio: Optional[Dict[str, List[int]]] = None,
    ) -> None:
        self.name = name
        self.kind = kind
        self.n_envs = int(n_envs)
        self.device = device
        self.amp_dtype = amp_dtype

        env_mode = int(bot_mode) if kind == "bot" else 0
        self.env = btdb_env.VecOffsideEnv(
            data_dir, self.n_envs, frame_skip, max_ticks, env_mode,
            0.0, False, [map_path], 0, True, False, int(seed) & 0xFFFFFFFFFFFFFFFF,
        )
        self.env.set_wait1_only(True)
        cf_np, cxy_np = self.env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        self.cxy_map0 = cxy_np[0].copy()
        self.cf_map0 = cf_np[0].copy()
        self.role_prio = (
            shared_role_prio
            if shared_role_prio is not None
            else build_oracle_role_priority(map_path, data_dir, self.cxy_map0, self.cf_map0)
        )
        self.teacher = DFAReferenceController(
            self.role_prio, self.cf_map0, mode=teacher_mode, close_round=teacher_close_round
        )

        geom = self.env.map_spatial_geometry()[0]
        self.mapper = V5ToV4ActionMapper(geom[0], geom[1], geom[2], geom[3], self.cxy_map0)

        # Opponent controller
        self.opp_model: Optional[SpatialDFAGruPolicy] = None
        self.opp_k_table: Optional[torch.Tensor] = None
        self.opp_h: Optional[torch.Tensor] = None
        self.opp_s2r: Optional[torch.Tensor] = None
        self.opp_dfa: Optional[DFAReferenceController] = None
        if kind == "v4_neural":
            assert opp_ckpt_path is not None
            m, ck = load_spatial_model(opp_ckpt_path, device, expected_sim_hash=sim_hash_val)
            m = m.to(device=device, dtype=amp_dtype).eval()
            if device.type == "cuda":
                m.gru.flatten_parameters()
            self.opp_model = m
            with torch.no_grad():
                sp_tab = torch.from_numpy(self.env.map_spatial_table()).to(device, dtype=amp_dtype)
                self.opp_k_table = m.encode_coarse_table(sp_tab)
            self.opp_h = m.init_hidden(self.n_envs, device, dtype=amp_dtype)
            self.opp_s2r = build_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype) if bool(ck.get("sim2real", False)) else None
        elif kind == "dfa_mirror":
            self.opp_dfa = DFAReferenceController(self.role_prio, self.cf_map0, mode="endurance_mirror", close_round=99)

        # Preallocated buffers
        N = self.n_envs
        self.obs0_v5 = np.empty((N, V5_OBS_DIM), dtype=np.uint16)
        self.tm0_v5 = np.empty((N, V5_NUM_TYPES), dtype=np.bool_)
        self.pm0_v5 = np.empty((N, V5_NUM_PTR_TYPES), dtype=np.uint32)
        self.cand0 = np.empty((N, 3, 2), dtype=np.uint64)
        self.v4_tm0 = np.empty((N, SPATIAL_NUM_TYPES), dtype=np.bool_)
        self.mids = np.empty((N,), dtype=np.int64)

        self.obs1_v5 = np.empty((N, V5_OBS_DIM), dtype=np.uint16) if kind != "bot" else None
        self.tm1_v5 = np.empty((N, V5_NUM_TYPES), dtype=np.bool_) if kind != "bot" else None
        self.pm1_v5 = np.empty((N, V5_NUM_PTR_TYPES), dtype=np.uint32) if kind != "bot" else None
        self.cand1 = np.empty((N, 3, 2), dtype=np.uint64) if kind != "bot" else None
        self.v4_tm1 = np.empty((N, SPATIAL_NUM_TYPES), dtype=np.bool_) if kind == "v4_neural" else None
        self.obs0_v4_bot = np.empty((N, V4_OBS_DIM), dtype=np.uint16) if kind == "bot" else None

        self.rew = np.empty((N,), dtype=np.float32)
        self.done = np.empty((N,), dtype=np.float32)
        self.rnd = np.empty((N,), dtype=np.int32)
        self.win = np.empty((N,), dtype=np.int32)
        self.aw0 = np.ones((N,), dtype=np.uint8)
        self.aw1 = np.ones((N,), dtype=np.uint8)

        self.v5_at0 = np.zeros((N,), dtype=np.int64)
        self.v5_a10 = np.zeros((N,), dtype=np.int64)
        self.v5_at1 = np.zeros((N,), dtype=np.int64)
        self.v5_a11 = np.zeros((N,), dtype=np.int64)
        self.v5_a21 = np.zeros((N,), dtype=np.int64)

        # Rolling episode telemetry
        self.ep_wins = 0
        self.ep_draws = 0
        self.ep_losses = 0
        self.ep_rounds: Deque[int] = deque(maxlen=400)
        self.reset()

    def reset(self) -> None:
        if self.kind == "bot":
            self.env.reset_spatial_into_bf16(self.obs0_v4_bot, self.v4_tm0, None, map_ids=self.mids)
            self.env.extract_obs_v5_into_bf16(
                self.obs0_v5, self.tm0_v5, self.pm0_v5,
                place_mode="oracle_ptr", cand_bits_p0=self.cand0, map_ids=self.mids,
            )
        else:
            self.env.reset_v5_into_bf16(
                self.obs0_v5, self.tm0_v5, self.pm0_v5,
                place_mode="oracle_ptr",
                cand_bits_p0=self.cand0,
                obs_p1=self.obs1_v5,
                type_mask_p1=self.tm1_v5,
                ptr_mask_p1=self.pm1_v5,
                cand_bits_p1=self.cand1,
                map_ids=self.mids,
            )
            self.env.get_spatial_type_masks_into(0, self.v4_tm0)
            if self.kind == "v4_neural":
                self.env.get_spatial_type_masks_into(1, self.v4_tm1)
        self.aw0.fill(1)
        self.aw1.fill(1)
        if self.opp_h is not None:
            self.opp_h.zero_()

    def obs_p0_v4_u16(self) -> np.ndarray:
        if self.kind == "bot":
            return self.obs0_v4_bot
        return v5_obs_to_v4_obs(self.obs0_v5)

    def teacher_labels(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        o0_f32 = _bf16_u16_to_f32(self.obs0_v5)
        for i in range(self.n_envs):
            pm = self.pm0_v5[i].copy()
            # Eliminate V4 multi-tower cyclic ToggleDartTarget(44) / CycleAcePath(13) ping-pong loops
            # (V4 auto-sets Juggernauts to Last on 3-0 upgrade; V5 per-slot targeting collides with V4's cyclic toggle).
            pm[3:10] = 0
            # Guard V4 pick_upgrade_target collision: if a 2-0 non-Jugg Dart exists, don't ask V4 UpgDartP1
            # to upgrade 0-0/1-0 support darts (V4 would upgrade the 2-0 dart to 3-0 Spiked Balls instead).
            has_20_dart = False
            sup_dart_slots: List[int] = []
            for s in range(24):
                b = OWN_TOWERS_START + s * TOWER_FEAT_DIM
                if o0_f32[i, b] > 0.5 and o0_f32[i, b + 1] > 0.5:
                    p1 = int(round(float(o0_f32[i, b + 6]) * 4.0))
                    p2 = int(round(float(o0_f32[i, b + 7]) * 4.0))
                    if p1 == 2 and p2 < 3:
                        has_20_dart = True
                    elif p1 < 2 and p2 < 3:
                        sup_dart_slots.append(s)
            if has_20_dart and sup_dart_slots:
                m0 = int(pm[0])
                for s in sup_dart_slots:
                    m0 &= (~(1 << s) & 0xFFFFFFFF)
                pm[0] = np.uint32(m0)

            a, x1, _ = self.teacher.act_single(o0_f32[i], self.tm0_v5[i], pm, self.cand0[i])
            self.v5_at0[i] = a
            self.v5_a10[i] = x1
        return self.mapper.map_batch(self.env, self.v5_at0, self.v5_a10, o0_f32, self.v4_tm0, player_idx=0)

    @torch.no_grad()
    def step(
        self,
        at0: np.ndarray,
        ac0: np.ndarray,
        af0: np.ndarray,
        bit_masks_64: torch.Tensor,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Steps pool 1 macro frame with P0 executing native v4 `(at0, ac0, af0)` -> `(done_bool, win_i32, rnd_i32)`."""
        if self.kind == "bot":
            self.env.step_spatial_into_bf16(
                at0, ac0, af0, None, None, None,
                self.obs0_v4_bot, self.v4_tm0, None,
                self.rew, self.done, self.rnd, self.win,
                map_ids=self.mids,
            )
            self.env.extract_obs_v5_into_bf16(
                self.obs0_v5, self.tm0_v5, self.pm0_v5,
                place_mode="oracle_ptr", cand_bits_p0=self.cand0, map_ids=self.mids,
            )
        elif self.kind == "v4_neural":
            assert self.opp_model is not None and self.opp_k_table is not None and self.opp_h is not None
            o1_priv = torch.from_numpy(v5_obs_to_v4_obs(self.obs1_v5)).view(torch.bfloat16).to(
                self.device, dtype=self.amp_dtype, non_blocking=True
            )
            o1_act = apply_sim2real_obs_mask(o1_priv, self.opp_s2r) if self.opp_s2r is not None else o1_priv
            tm1_g = torch.from_numpy(self.v4_tm1).to(self.device, non_blocking=True)
            mi_g = torch.from_numpy(self.mids).to(self.device, non_blocking=True)
            at1, ac1, af1, _, _, _, _, _, self.opp_h, _, _ = act_spatial_batch(
                self.opp_model, self.env, 1, None, o1_act, tm1_g, None, mi_g,
                self.opp_k_table, self.opp_h, bit_masks_64, greedy=False, amp_dtype=self.amp_dtype,
            )
            self.env.step_mixed_v4_v5_into_bf16(
                False, False,
                at0, ac0, af0,
                at1, ac1, af1,
                self.obs0_v5, self.tm0_v5, self.pm0_v5,
                self.obs1_v5, self.tm1_v5, self.pm1_v5,
                self.rew, self.done, self.rnd, self.win,
                self.aw0, self.aw1,
                place_mode="oracle_ptr",
                cand_bits_p0=self.cand0,
                cand_bits_p1=self.cand1,
                map_ids=self.mids,
            )
            self.env.get_spatial_type_masks_into(0, self.v4_tm0)
            self.env.get_spatial_type_masks_into(1, self.v4_tm1)
        elif self.kind == "dfa_mirror":
            assert self.opp_dfa is not None
            o1_f32 = _bf16_u16_to_f32(self.obs1_v5)
            for i in range(self.n_envs):
                b, y1, y2 = self.opp_dfa.act_single(o1_f32[i], self.tm1_v5[i], self.pm1_v5[i], self.cand1[i])
                self.v5_at1[i], self.v5_a11[i], self.v5_a21[i] = b, y1, y2
            self.env.step_mixed_v4_v5_into_bf16(
                False, True,
                at0, ac0, af0,
                self.v5_at1, self.v5_a11, self.v5_a21,
                self.obs0_v5, self.tm0_v5, self.pm0_v5,
                self.obs1_v5, self.tm1_v5, self.pm1_v5,
                self.rew, self.done, self.rnd, self.win,
                self.aw0, self.aw1,
                place_mode="oracle_ptr",
                cand_bits_p0=self.cand0,
                cand_bits_p1=self.cand1,
                map_ids=self.mids,
            )
            self.env.get_spatial_type_masks_into(0, self.v4_tm0)
        else:
            raise ValueError(f"Unknown pool kind: {self.kind}")

        done_b = self.done > 0.5
        if done_b.any():
            if self.opp_h is not None:
                self.opp_h[:, torch.from_numpy(done_b).to(self.device), :] = 0.0
            for i in np.flatnonzero(done_b):
                self.ep_rounds.append(int(self.rnd[i]))
                w = int(self.win[i])
                if w > 0:
                    self.ep_wins += 1
                elif w < 0:
                    self.ep_losses += 1
                else:
                    self.ep_draws += 1
        return done_b, self.win.copy(), self.rnd.copy()


class CriticEpisodeBuffer:
    """
    Retroactively stamps true terminal episode outcomes `y_mc in {0.0, 0.5, 1.0}`
    onto every fixed-length segment `(obs_priv_u16[T, 994], done[T], hc_init_f16[gru_dim], rounds[T])`
    of every completed episode across R1-R35, enabling unbiased MC BCE supervision for `V_priv(s)`.
    """

    def __init__(self, num_envs: int, max_labeled_segments: int = 2048) -> None:
        self.num_envs = int(num_envs)
        self.pending: List[List[Dict[str, Any]]] = [[] for _ in range(self.num_envs)]
        self.ready: Deque[Dict[str, Any]] = deque(maxlen=int(max_labeled_segments))
        self.total_completed_eps = 0

    def push_rollout_chunk(
        self,
        obs_priv_u16: np.ndarray,   # (T, N, 994) uint16 bf16
        done_prev: np.ndarray,      # (T, N) bool  (done BEFORE step t, resets GRU at step t)
        done_after: np.ndarray,     # (T, N) bool  (done AFTER step t)
        win_after: np.ndarray,      # (T, N) int32
        rnd_at: np.ndarray,         # (T, N) int32
        hc_init_cpu: np.ndarray,    # (N, gru_dim) float16
    ) -> None:
        T, N = done_after.shape
        for i in range(N):
            # Split env i's T-step trajectory at episode termination boundaries
            seg_start = 0
            for t in range(T):
                if done_after[t, i]:
                    # Segment [seg_start .. t] belongs to the finishing episode
                    seg_obs = np.ascontiguousarray(obs_priv_u16[seg_start : t + 1, i])
                    seg_rnd = np.ascontiguousarray(rnd_at[seg_start : t + 1, i])
                    # Initial critic hidden state is hc_init_cpu[i] ONLY if seg_start == 0 and not done_prev[0, i]
                    seg_hc = hc_init_cpu[i].copy() if (seg_start == 0 and not done_prev[0, i]) else None
                    self.pending[i].append({"obs": seg_obs, "rnd": seg_rnd, "hc": seg_hc})

                    w = int(win_after[t, i])
                    y_mc = 1.0 if w > 0 else (0.0 if w < 0 else 0.5)
                    for item in self.pending[i]:
                        item["y"] = y_mc
                        self.ready.append(item)
                    self.pending[i].clear()
                    self.total_completed_eps += 1
                    seg_start = t + 1

            # Remaining tail [seg_start .. T-1] continues into next rollout
            if seg_start < T:
                seg_obs = np.ascontiguousarray(obs_priv_u16[seg_start:T, i])
                seg_rnd = np.ascontiguousarray(rnd_at[seg_start:T, i])
                seg_hc = hc_init_cpu[i].copy() if (seg_start == 0 and not done_prev[0, i]) else None
                self.pending[i].append({"obs": seg_obs, "rnd": seg_rnd, "hc": seg_hc})
                # Prevent unbounded memory if a single env somehow stalls > 40 chunks
                if len(self.pending[i]) > 40:
                    self.pending[i] = self.pending[i][-40:]

    def sample_batch(
        self,
        batch_size: int,
        gru_dim: int,
        device: torch.device,
        amp_dtype: torch.dtype,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Packs `batch_size` variable-length episode segments sorted descending by length into
        exact PyTorch PackedSequence inputs `(obs_packed, batch_sizes_cpu, hc_init, y_packed, rnd_packed)`.
        """
        n_avail = len(self.ready)
        if n_avail < batch_size:
            return None
        idxs = np.random.choice(n_avail, size=batch_size, replace=False)
        items = [self.ready[int(k)] for k in idxs]
        items.sort(key=lambda x: x["obs"].shape[0], reverse=True)

        lens = [it["obs"].shape[0] for it in items]
        max_len = lens[0]
        bs_list = [0] * max_len
        for L in lens:
            for t in range(L):
                bs_list[t] += 1
        batch_sizes_cpu = torch.tensor(bs_list, dtype=torch.int64)
        n_tok = sum(lens)

        obs_packed_np = np.empty((n_tok, V4_OBS_DIM), dtype=np.uint16)
        y_packed_np = np.empty((n_tok,), dtype=np.float32)
        rnd_packed_np = np.empty((n_tok,), dtype=np.int32)
        hc_init_np = np.zeros((1, batch_size, gru_dim), dtype=np.float32)

        for b, it in enumerate(items):
            if it["hc"] is not None:
                hc_init_np[0, b] = it["hc"].astype(np.float32)

        pos = 0
        for t in range(max_len):
            bs_t = bs_list[t]
            for b in range(bs_t):
                obs_packed_np[pos] = items[b]["obs"][t]
                y_packed_np[pos] = items[b]["y"]
                rnd_packed_np[pos] = items[b]["rnd"][t]
                pos += 1

        obs_g = torch.from_numpy(obs_packed_np).view(torch.bfloat16).to(device, dtype=amp_dtype)
        hc_g = torch.from_numpy(hc_init_np).to(device, dtype=amp_dtype)
        y_g = torch.from_numpy(y_packed_np).to(device)
        rnd_g = torch.from_numpy(rnd_packed_np).to(device)
        return obs_g, batch_sizes_cpu, hc_g, y_g, rnd_g


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step 2A: Online Stateful DAgger Skill Distillation into v4")
    p.add_argument("--updates", type=int, default=250)
    p.add_argument("--envs", type=int, default=256, help="Total parallel envs split across 6 opponent pools")
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--lr-start", type=float, default=5e-4)
    p.add_argument("--lr-end", type=float, default=5e-5)
    p.add_argument("--critic-lr-start", type=float, default=5e-4)
    p.add_argument("--critic-lr-end", type=float, default=5e-5)
    p.add_argument("--beta-warmup-updates", type=int, default=25)
    p.add_argument("--beta-end", type=float, default=0.25)
    p.add_argument("--actor-epochs", type=int, default=2)
    p.add_argument("--critic-batches", type=int, default=4)
    p.add_argument("--critic-batch-size", type=int, default=64)
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-path", default="data/maps/offside.toml")
    p.add_argument("--macro-v1-ckpt", default="checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt")
    p.add_argument("--exploiter-ckpt", default="checkpoints_macro_v1/exploiter_vs_macro_v1/spatial_latest.pt")
    p.add_argument("--champ-v3-ckpt", default="checkpoints_gate4/v4_champ_v3/spatial_latest.pt")
    p.add_argument("--out-ckpt", default="checkpoints_step2_skills/v4_skill_bc.pt")
    p.add_argument("--log-file", default="logs/step2_skills/distill_v4_skill_bc.log")
    p.add_argument("--seed", type=int, default=202601)
    p.add_argument(
        "--unweighted-ce",
        action="store_true",
        help="Use unweighted cross-entropy (weight=1.0 on Wait/NoOp and all actions) instead of class-balanced 3x/5x weights.",
    )
    p.add_argument(
        "--teacher-mode",
        choices=["mixed", "outscale", "endurance_gm", "endurance_mirror"],
        default="mixed",
        help="Teacher strategy mode across opponent pools ('mixed' preserves legacy per-pool modes; single mode applies uniformly).",
    )
    p.add_argument(
        "--teacher-close-round",
        type=int,
        default=20,
        help="Teacher close_round when --teacher-mode is a single strategy (ignored when --teacher-mode=mixed).",
    )
    return p.parse_args(argv)


def _cosine_lr(step: int, total: int, lr_start: float, lr_end: float) -> float:
    frac = min(1.0, max(0.0, float(step) / float(max(total, 1))))
    return lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * frac))


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    log_path = Path(args.log_file)
    tee = _TeeLogger(log_path)
    sys.stdout = tee

    try:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_cuda = device.type == "cuda"
        amp_dtype = torch.bfloat16 if use_cuda else torch.float32
        sim_hash_val = str(btdb_env.sim_hash(args.data_dir, [args.map_path]))

        # Allocate exact opponent mix counts summing to args.envs:
        # 25% v4_macro_v1, 25% exploiter_vs_macro_v1, 15% v4_champ_v3, 10% Grandmaster, 10% ProFarm, 15% DFA_Mirror
        N = int(args.envs)
        n_mac = max(1, int(round(N * 0.25)))
        n_exp = max(1, int(round(N * 0.25)))
        n_ch3 = max(1, int(round(N * 0.15)))
        n_gm = max(1, int(round(N * 0.10)))
        n_pf = max(1, int(round(N * 0.10)))
        n_mir = max(1, N - (n_mac + n_exp + n_ch3 + n_gm + n_pf))
        N = n_mac + n_exp + n_ch3 + n_gm + n_pf + n_mir

        print(
            f"[Step2A-DAgger] Starting Online Stateful DAgger Skill Distillation -> {args.out_ckpt}\n"
            f"  timestamp_utc={_dt.datetime.now(_dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}\n"
            f"  device={device} amp_dtype={amp_dtype} sim_hash={sim_hash_val}\n"
            f"  updates={args.updates} N={N} T={args.rollout_steps} lr={args.lr_start}->{args.lr_end} "
            f"beta=1.0->{args.beta_end} (warmup={args.beta_warmup_updates})\n"
            f"  ce_mode={'unweighted' if args.unweighted_ce else 'weighted_3x_5x'} "
            f"teacher_mode={args.teacher_mode} teacher_close_round={args.teacher_close_round} seed={args.seed}\n"
            f"  mix: v4_macro_v1={n_mac}, exploiter={n_exp}, v4_champ_v3={n_ch3}, "
            f"Grandmaster={n_gm}, ProFarm={n_pf}, DFA_Mirror={n_mir}",
            flush=True,
        )

        # Build opponent pools
        if args.teacher_mode == "mixed":
            pool_specs = [
                ("v4_macro_v1", "v4_neural", n_mac, "outscale", 20, 0, args.macro_v1_ckpt),
                ("exploiter_v1", "v4_neural", n_exp, "outscale", 20, 0, args.exploiter_ckpt),
                ("v4_champ_v3", "v4_neural", n_ch3, "outscale", 20, 0, args.champ_v3_ckpt),
                ("Grandmaster", "bot", n_gm, "endurance_gm", 30, 21, None),
                ("ProFarm", "bot", n_pf, "endurance_gm", 30, 5, None),
                ("DFA_Mirror", "dfa_mirror", n_mir, "endurance_mirror", 99, 0, None),
            ]
        else:
            tm_single = str(args.teacher_mode)
            cr_single = int(args.teacher_close_round)
            pool_specs = [
                ("v4_macro_v1", "v4_neural", n_mac, tm_single, cr_single, 0, args.macro_v1_ckpt),
                ("exploiter_v1", "v4_neural", n_exp, tm_single, cr_single, 0, args.exploiter_ckpt),
                ("v4_champ_v3", "v4_neural", n_ch3, tm_single, cr_single, 0, args.champ_v3_ckpt),
                ("Grandmaster", "bot", n_gm, tm_single, cr_single, 21, None),
                ("ProFarm", "bot", n_pf, tm_single, cr_single, 5, None),
                ("DFA_Mirror", "dfa_mirror", n_mir, tm_single, cr_single, 0, None),
            ]
        pools: List[OpponentPool] = []
        pool_slices: List[Tuple[int, int]] = []
        shared_role_prio: Optional[Dict[str, List[int]]] = None
        off = 0
        for idx, (nm, kind, cnt, tmode, tcr, bmode, ckpt_p) in enumerate(pool_specs):
            pool = OpponentPool(
                name=nm, kind=kind, n_envs=cnt,
                data_dir=args.data_dir, map_path=args.map_path,
                frame_skip=args.frame_skip, max_ticks=args.max_ticks,
                seed=args.seed + (idx + 1) * 10007,
                device=device, amp_dtype=amp_dtype, sim_hash_val=sim_hash_val,
                teacher_mode=tmode, teacher_close_round=tcr,
                bot_mode=bmode, opp_ckpt_path=ckpt_p,
                shared_role_prio=shared_role_prio,
            )
            if shared_role_prio is None:
                shared_role_prio = pool.role_prio
            pools.append(pool)
            pool_slices.append((off, off + cnt))
            off += cnt

        # Build v4 SpatialDFAGruPolicy (separate_gru + bce + sim2real=True)
        model = SpatialDFAGruPolicy(
            obs_dim=V4_OBS_DIM,
            num_types=SPATIAL_NUM_TYPES,
            hidden=512,
            gru_dim=384,
            ptr_dim=64,
            spatial_feat_dim=SPATIAL_FEAT_DIM,
            critic_arch="separate_gru",
            vf_loss="bce",
        ).to(device)
        pol_inf = SpatialDFAGruPolicy(
            obs_dim=V4_OBS_DIM,
            num_types=SPATIAL_NUM_TYPES,
            hidden=512,
            gru_dim=384,
            ptr_dim=64,
            spatial_feat_dim=SPATIAL_FEAT_DIM,
            critic_arch="separate_gru",
            vf_loss="bce",
        ).to(device, dtype=amp_dtype).eval()
        if use_cuda:
            pol_inf.gru.flatten_parameters()
            assert pol_inf.critic_gru is not None
            pol_inf.critic_gru.flatten_parameters()

        actor_named = [(n, p) for n, p in model.named_parameters() if not _is_critic_param(n)]
        critic_named = [(n, p) for n, p in model.named_parameters() if _is_critic_param(n)]
        opt_actor = torch.optim.AdamW(
            _make_adamw_param_groups(actor_named, args.lr_start, 1e-4), fused=use_cuda
        )
        opt_critic = torch.optim.AdamW(
            _make_adamw_param_groups(critic_named, args.critic_lr_start, 1e-4), fused=use_cuda
        )

        sp_table = torch.from_numpy(pools[0].env.map_spatial_table()).to(device)
        sp_table_inf = sp_table.to(amp_dtype)
        bit_masks_64 = _make_bit_masks_64(device)
        s2r_mask = build_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype)

        T = int(args.rollout_steps)
        h_act = pol_inf.init_hidden(N, device, dtype=amp_dtype)
        hc_crit = pol_inf.init_critic_hidden(N, device, dtype=amp_dtype)
        assert hc_crit is not None

        # GPU rollout buffers for actor DAgger
        buf_obs_act = torch.empty((T, N, V4_OBS_DIM), dtype=amp_dtype, device=device)
        buf_tmask = torch.empty((T, N, SPATIAL_NUM_TYPES), dtype=torch.bool, device=device)
        buf_cbits = torch.empty((T, N, SPATIAL_WORDS), dtype=torch.int64, device=device)
        buf_fbits = torch.empty((T, N), dtype=torch.int64, device=device)
        buf_mids = torch.empty((T, N), dtype=torch.int64, device=device)
        buf_et = torch.empty((T, N), dtype=torch.int64, device=device)
        buf_ec = torch.empty((T, N), dtype=torch.int64, device=device)
        buf_ef = torch.empty((T, N), dtype=torch.int64, device=device)

        # CPU buffers for PackedSequence plan + retroactive MC critic labeling
        buf_done_prev = np.zeros((T, N), dtype=np.bool_)
        buf_done_after = np.zeros((T, N), dtype=np.bool_)
        buf_win_after = np.zeros((T, N), dtype=np.int32)
        buf_rnd_at = np.zeros((T, N), dtype=np.int32)
        buf_obs_priv_u16 = np.empty((T, N, V4_OBS_DIM), dtype=np.uint16)

        flat_src = np.empty(T * N, dtype=np.int64)
        bs_arr = np.empty(T, dtype=np.int64)
        isrc = np.empty(N, dtype=np.int64)
        idst = np.empty(N, dtype=np.int64)

        critic_buf = CriticEpisodeBuffer(N, max_labeled_segments=2400)
        prev_done = np.zeros((N,), dtype=np.bool_)

        # Action histogram of teacher labels across training
        teacher_act_counts = np.zeros((SPATIAL_NUM_TYPES,), dtype=np.int64)
        t0 = time.perf_counter()

        for upd in range(1, args.updates + 1):
            # Cosine LR decay
            lr_a = _cosine_lr(upd - 1, args.updates, args.lr_start, args.lr_end)
            lr_c = _cosine_lr(upd - 1, args.updates, args.critic_lr_start, args.critic_lr_end)
            for pg in opt_actor.param_groups:
                pg["lr"] = lr_a
            for pg in opt_critic.param_groups:
                pg["lr"] = lr_c

            # DAgger beta schedule: 1.0 during warmup, then linear 1.0 -> beta_end
            if upd <= args.beta_warmup_updates:
                beta = 1.0
            else:
                frac = float(upd - args.beta_warmup_updates) / float(max(args.updates - args.beta_warmup_updates, 1))
                beta = max(args.beta_end, 1.0 - (1.0 - args.beta_end) * frac)

            h_init_roll = h_act.detach().clone()
            hc_init_cpu = hc_crit.squeeze(0).detach().float().cpu().numpy().astype(np.float16)
            _sync_bf16_copy(model, pol_inf)
            with torch.no_grad():
                k_table_inf = pol_inf.encode_coarse_table(sp_table_inf)

            # ---- 1. Online Rollout Collection (T steps across all 6 opponent pools) ----
            for t in range(T):
                buf_done_prev[t] = prev_done
                step_at = np.empty((N,), dtype=np.int64)
                step_ac = np.empty((N,), dtype=np.int64)
                step_af = np.empty((N,), dtype=np.int64)

                # Gather current obs/masks & compute teacher labels per pool
                for p_idx, (pool, (s0, s1)) in enumerate(zip(pools, pool_slices)):
                    o_u16 = pool.obs_p0_v4_u16()
                    buf_obs_priv_u16[t, s0:s1] = o_u16
                    # Approximate current round from obs col 0
                    o_r = _bf16_u16_to_f32(o_u16[:, 0])
                    buf_rnd_at[t, s0:s1] = np.rint(o_r * 40.0).astype(np.int32)

                    et_p, ec_p, ef_p, cb_p, fb_p = pool.teacher_labels()
                    for a_val in et_p:
                        teacher_act_counts[int(a_val)] += 1

                    # Student forward on this pool's slice (needed for GRU h_act & DAgger actions)
                    obs_priv_g = torch.from_numpy(o_u16).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                    obs_act_g = apply_sim2real_obs_mask(obs_priv_g, s2r_mask)
                    tm_g = torch.from_numpy(pool.v4_tm0).to(device, non_blocking=True)
                    mi_g = torch.from_numpy(pool.mids).to(device, non_blocking=True)

                    with torch.no_grad():
                        at_s, ac_s, af_s, _, _, _, _, _, h_new_sl, _, _ = act_spatial_batch(
                            pol_inf, pool.env, 0, None, obs_act_g, tm_g, None, mi_g,
                            k_table_inf, h_act[:, s0:s1, :].contiguous(), bit_masks_64,
                            greedy=False, amp_dtype=amp_dtype,
                        )
                        _, hc_new_sl = pol_inf.forward_critic_step(
                            obs_priv_g, hc_crit[:, s0:s1, :].contiguous()
                        )
                    h_act[:, s0:s1, :].copy_(h_new_sl)
                    hc_crit[:, s0:s1, :].copy_(hc_new_sl)

                    buf_obs_act[t, s0:s1].copy_(obs_act_g)
                    buf_tmask[t, s0:s1].copy_(tm_g)
                    buf_mids[t, s0:s1].copy_(mi_g)
                    buf_et[t, s0:s1].copy_(torch.from_numpy(et_p).to(device, non_blocking=True))
                    buf_ec[t, s0:s1].copy_(torch.from_numpy(ec_p).to(device, non_blocking=True))
                    buf_ef[t, s0:s1].copy_(torch.from_numpy(ef_p).to(device, non_blocking=True))
                    buf_cbits[t, s0:s1].copy_(torch.from_numpy(cb_p).to(device, non_blocking=True))
                    buf_fbits[t, s0:s1].copy_(torch.from_numpy(fb_p).to(device, non_blocking=True))

                    # DAgger action mix (execute teacher with prob beta, else student)
                    if beta >= 0.9999:
                        st_t, st_c, st_f = et_p, ec_p, ef_p
                    else:
                        use_t = np.random.rand(pool.n_envs) < beta
                        st_t = np.where(use_t, et_p, at_s)
                        st_c = np.where(use_t, ec_p, ac_s)
                        st_f = np.where(use_t, ef_p, af_s)

                    step_at[s0:s1] = st_t
                    step_ac[s0:s1] = st_c
                    step_af[s0:s1] = st_f

                # Step all 6 pools
                next_done = np.zeros((N,), dtype=np.bool_)
                for pool, (s0, s1) in zip(pools, pool_slices):
                    d_b, w_i, r_i = pool.step(step_at[s0:s1], step_ac[s0:s1], step_af[s0:s1], bit_masks_64)
                    next_done[s0:s1] = d_b
                    buf_done_after[t, s0:s1] = d_b
                    buf_win_after[t, s0:s1] = w_i

                if next_done.any():
                    d_gpu = torch.from_numpy(next_done).to(device)
                    h_act[:, d_gpu, :] = 0.0
                    hc_crit[:, d_gpu, :] = 0.0
                prev_done = next_done

            # Push rollout chunk to retroactive MC episode buffer
            critic_buf.push_rollout_chunk(
                buf_obs_priv_u16, buf_done_prev, buf_done_after, buf_win_after, buf_rnd_at, hc_init_cpu
            )

            # ---- 2. Actor PackedSequence DAgger Update ----
            model.train()
            n_mbs = 4
            while n_mbs > 1 and (N % n_mbs) != 0:
                n_mbs -= 1
            mb_size = N // n_mbs
            perm = np.random.permutation(N)

            lt_acc = lc_acc = lf_acc = acc_top1 = 0.0
            n_place_acc = 0
            n_actor_steps = 0

            for _ep in range(args.actor_epochs):
                for mb in range(n_mbs):
                    mb_idx = perm[mb * mb_size : (mb + 1) * mb_size].astype(np.int64)
                    n_seg, n_init, max_len = btdb_env.build_packed_gru_plan_into(
                        buf_done_prev, mb_idx, flat_src, bs_arr, isrc, idst
                    )
                    n_tok = T * mb_size
                    f_idx = torch.from_numpy(flat_src[:n_tok]).to(device, non_blocking=True)
                    bs_cpu = torch.from_numpy(bs_arr[:max_len].copy())

                    h0 = torch.zeros((1, n_seg, model.gru_dim), dtype=amp_dtype, device=device)
                    if n_init > 0:
                        h0[:, torch.from_numpy(idst[:n_init]).to(device)] = h_init_roll[
                            :, torch.from_numpy(isrc[:n_init]).to(device)
                        ].to(amp_dtype)

                    obs_p = buf_obs_act.view(-1, V4_OBS_DIM).index_select(0, f_idx)
                    tm_p = buf_tmask.view(-1, SPATIAL_NUM_TYPES).index_select(0, f_idx)
                    et_p = buf_et.view(-1).index_select(0, f_idx)
                    ec_p = buf_ec.view(-1).index_select(0, f_idx)
                    ef_p = buf_ef.view(-1).index_select(0, f_idx)
                    cb_p = buf_cbits.view(-1, SPATIAL_WORDS).index_select(0, f_idx)
                    fb_p = buf_fbits.view(-1).index_select(0, f_idx)
                    mi_p = buf_mids.view(-1).index_select(0, f_idx)

                    opt_actor.zero_grad(set_to_none=True)
                    if use_cuda:
                        t_logits, _, h_out = model.forward_trunk_packed_bf16(obs_p, bs_cpu, h0)
                    else:
                        t_logits, _, h_out = model.forward_trunk_packed(obs_p.float(), bs_cpu, h0.float())

                    t_logits_m = t_logits.float().masked_fill(~tm_p, -1e9)
                    if args.unweighted_ce:
                        # Unweighted CE (weight=1.0 on Wait/NoOp and all actions) — preserves exact teacher Wait-vs-Act timing.
                        loss_type = F.cross_entropy(t_logits_m, et_p)
                    else:
                        # Class-balanced CE_type: upweight non-Noop actions (3x) and clutch micro/ability/send actions (5x)
                        # so ~92% Noop steps don't drown out SMFC/GZ/Boost/R20-send timings under stochastic sampling!
                        ce_per_tok = F.cross_entropy(t_logits_m, et_p, reduction="none")
                        tok_w = torch.ones_like(ce_per_tok)
                        tok_w = torch.where(et_p > 0, torch.full_like(tok_w, 3.0), tok_w)
                        is_clutch = ((et_p >= 14) & (et_p <= 42))
                        tok_w = torch.where(is_clutch, torch.full_like(tok_w, 5.0), tok_w)
                        loss_type = (ce_per_tok * tok_w).sum() / tok_w.sum().clamp_min(1.0)

                    # Top-1 agreement on non-Noop teacher actions (diagnostic)
                    with torch.no_grad():
                        non_noop = et_p > 0
                        if non_noop.any():
                            acc_top1 += float((t_logits_m[non_noop].argmax(dim=-1) == et_p[non_noop]).float().mean().item())

                    pm = (et_p >= 1) & (et_p <= 3) & (fb_p != 0)
                    p_idx = pm.nonzero(as_tuple=False).squeeze(-1)
                    if p_idx.numel() > 0:
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                            k_tab = model.encode_coarse_table(sp_table)
                            slots = et_p[p_idx] - 1
                            mids_s = mi_p[p_idx]
                            h_p = h_out[p_idx]
                            c_logits = model.coarse_logits_for_placements(h_p, slots, mids_s, k_tab)
                            f_logits = model.fine_logits_for_placements(h_p, slots, mids_s, ec_p[p_idx], k_tab)
                        c_mask = unpack_u64_bits_1200(cb_p[p_idx], bit_masks_64)
                        f_mask = unpack_u64_bits_64(fb_p[p_idx], bit_masks_64)
                        loss_coarse = F.cross_entropy(c_logits.float().masked_fill(~c_mask, -1e9), ec_p[p_idx])
                        loss_fine = F.cross_entropy(f_logits.float().masked_fill(~f_mask, -1e9), ef_p[p_idx])
                        n_place_acc += int(p_idx.numel())
                    else:
                        loss_coarse = torch.zeros((), device=device)
                        loss_fine = torch.zeros((), device=device)

                    loss_actor = loss_type + 0.6 * loss_coarse + 0.3 * loss_fine
                    loss_actor.backward()
                    torch.nn.utils.clip_grad_norm_([p for _, p in actor_named], 1.0)
                    opt_actor.step()

                    lt_acc += float(loss_type.item())
                    lc_acc += float(loss_coarse.item())
                    lf_acc += float(loss_fine.item())
                    n_actor_steps += 1

            # ---- 3. Privileged Critic Monte-Carlo BCE Update ----
            c_bce_acc = c_brier_acc = 0.0
            c_brier_r1 = c_brier_r13 = c_brier_r20 = 0.0
            c_steps = 0
            for _ in range(args.critic_batches):
                batch_c = critic_buf.sample_batch(args.critic_batch_size, model.gru_dim, device, amp_dtype)
                if batch_c is None:
                    break
                obs_cp, bs_c_cpu, hc0, y_cp, rnd_cp = batch_c
                opt_critic.zero_grad(set_to_none=True)
                if use_cuda:
                    raw_v = model.forward_critic_packed_bf16(obs_cp, bs_c_cpu, hc0)
                else:
                    raw_v = model.forward_critic_packed(obs_cp.float(), bs_c_cpu, hc0.float())
                loss_c = F.binary_cross_entropy_with_logits(raw_v.float(), y_cp)
                loss_c.backward()
                torch.nn.utils.clip_grad_norm_([p for _, p in critic_named], 1.0)
                opt_critic.step()

                with torch.no_grad():
                    prob_v = torch.sigmoid(raw_v.float())
                    sq_err = (prob_v - y_cp).pow(2)
                    c_bce_acc += float(loss_c.item())
                    c_brier_acc += float(sq_err.mean().item())
                    m1 = rnd_cp <= 12
                    m2 = (rnd_cp >= 13) & (rnd_cp <= 19)
                    m3 = rnd_cp >= 20
                    if m1.any():
                        c_brier_r1 += float(sq_err[m1].mean().item())
                    if m2.any():
                        c_brier_r13 += float(sq_err[m2].mean().item())
                    if m3.any():
                        c_brier_r20 += float(sq_err[m3].mean().item())
                c_steps += 1

            # ---- 4. Periodic Logging & Checkpoint ----
            if upd == 1 or upd % 10 == 0 or upd == args.updates:
                el = time.perf_counter() - t0
                d_a = max(n_actor_steps, 1)
                d_c = max(c_steps, 1)
                pool_str = " | ".join(
                    f"{p.name}:{100.0*(p.ep_wins+0.5*p.ep_draws)/max(p.ep_wins+p.ep_draws+p.ep_losses,1):.0f}%"
                    f"(R{np.mean(p.ep_rounds) if p.ep_rounds else 0.0:.1f})"
                    for p in pools
                )
                tot_map = sum(p.mapper.total_mapped for p in pools)
                tot_fb_np = sum(p.mapper.illegal_fallback_nonplace for p in pools)
                tot_fb_pl = sum(p.mapper.illegal_fallback_place for p in pools)
                tot_pl = sum(p.mapper.total_placements for p in pools)
                tot_ex = sum(p.mapper.exact_cell_hits for p in pools)
                print(
                    f"[Step2A] upd={upd:3d}/{args.updates} beta={beta:.2f} lr={lr_a:.1e} | "
                    f"L_t={lt_acc/d_a:.3f} L_c={lc_acc/d_a:.3f} L_f={lf_acc/d_a:.3f} "
                    f"nonNoopAcc={100.0*acc_top1/d_a:4.1f}% nPl={n_place_acc:4d} | "
                    f"V_bce={c_bce_acc/d_c:.3f} Brier={c_brier_acc/d_c:.3f} "
                    f"(R1-12:{c_brier_r1/d_c:.3f} R13-19:{c_brier_r13/d_c:.3f} R20+:{c_brier_r20/d_c:.3f} eps={critic_buf.total_completed_eps}) | "
                    f"exactCell={100.0*tot_ex/max(tot_pl,1):.1f}% fb={tot_fb_np+tot_fb_pl}/{tot_map} ({el:.1f}s)\n"
                    f"         pools: {pool_str}",
                    flush=True,
                )

        # Save final checkpoint
        out_ckpt = Path(args.out_ckpt)
        extra_meta = {
            "tag": "v4_skill_bc",
            "sim2real": True,
            "seed": int(args.seed),
            "dagger_updates": int(args.updates),
            "beta_end": float(args.beta_end),
            "unweighted_ce": bool(args.unweighted_ce),
            "teacher_mode": str(args.teacher_mode),
            "teacher_close_round": int(args.teacher_close_round),
            "completed_episodes": int(critic_buf.total_completed_eps),
        }
        save_spatial_checkpoint(
            str(out_ckpt), model, opt_actor, args.updates,
            extra=extra_meta, optimizer_critic=opt_critic, sim_hash=sim_hash_val,
        )

        # Save concise summary JSON
        summary = {
            "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "sim_hash": sim_hash_val,
            "out_ckpt": str(out_ckpt),
            "updates": int(args.updates),
            "envs": int(N),
            "rollout_steps": int(T),
            "seed": int(args.seed),
            "unweighted_ce": bool(args.unweighted_ce),
            "teacher_mode": str(args.teacher_mode),
            "teacher_close_round": int(args.teacher_close_round),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "completed_episodes": int(critic_buf.total_completed_eps),
            "mapper_stats": {
                "total_mapped": int(sum(p.mapper.total_mapped for p in pools)),
                "total_placements": int(sum(p.mapper.total_placements for p in pools)),
                "exact_cell_hits": int(sum(p.mapper.exact_cell_hits for p in pools)),
                "nearest_cell_snaps": int(sum(p.mapper.nearest_cell_snaps for p in pools)),
                "illegal_fallback_nonplace": int(sum(p.mapper.illegal_fallback_nonplace for p in pools)),
                "illegal_fallback_place": int(sum(p.mapper.illegal_fallback_place for p in pools)),
            },
            "pools": {
                p.name: {
                    "wins": int(p.ep_wins),
                    "draws": int(p.ep_draws),
                    "losses": int(p.ep_losses),
                    "wr_pct": round(100.0 * (p.ep_wins + 0.5 * p.ep_draws) / max(p.ep_wins + p.ep_draws + p.ep_losses, 1), 2),
                    "avg_round": round(float(np.mean(p.ep_rounds)) if p.ep_rounds else 0.0, 2),
                    "r25_pct": round(100.0 * float(np.mean(np.asarray(p.ep_rounds) >= 25)) if p.ep_rounds else 0.0, 1),
                }
                for p in pools
            },
            "key_teacher_actions": {
                "PlaceDart": int(teacher_act_counts[1]),
                "PlaceFarm": int(teacher_act_counts[2]),
                "PlaceAce": int(teacher_act_counts[3]),
                "UpgDartP1": int(teacher_act_counts[4]),
                "UpgDartP2": int(teacher_act_counts[5]),
                "UpgFarmP1": int(teacher_act_counts[6]),
                "UpgFarmP2": int(teacher_act_counts[7]),
                "UpgAceP1": int(teacher_act_counts[8]),
                "UpgAceP2": int(teacher_act_counts[9]),
                "SellFarm": int(teacher_act_counts[10]),
                "SellDart": int(teacher_act_counts[11]),
                "SellAce": int(teacher_act_counts[43]),
                "ActSMFC": int(teacher_act_counts[14]),
                "ActGZ": int(teacher_act_counts[15]),
                "TowerBoost": int(teacher_act_counts[16]),
                "BloonBoost": int(teacher_act_counts[17]),
                "ToggleDartTarget": int(teacher_act_counts[44]),
            },
        }
        sum_path = log_path.with_suffix(".json")
        sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[Step2A] Saved {out_ckpt} and {sum_path} in {summary['elapsed_s']:.1f}s.", flush=True)
        return 0
    finally:
        sys.stdout = tee._stdout
        tee.close()


if __name__ == "__main__":
    raise SystemExit(main())
