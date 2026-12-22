"""
Fast CPU-only exact 2px spatial placement heatmap renderer for Offside v4
Unrestricted Spatial (`30x40 x 8x8 = 240x320` -> `480x640`) RL checkpoints.

Safety:
  - Defaults to `--device cpu` and forces `CUDA_VISIBLE_DEVICES=""` BEFORE importing
    torch so it never contends with an active GPU PPO training run.
  - Uses bounded CPU threads (`--cpu-threads`, default 4) to avoid starving training.

Modes:
  1. Single checkpoint:
     python scripts/render_spatial_heatmap.py \
       --ckpt checkpoints_spatial_offside/spatial_offside_c1.pt \
       --out replays/heatmaps/offside_c1_heatmap.png \
       --label "Cycle 1"
  2. All-cycles / progression strip (renders any missing BC / c*.pt heatmaps
     and stitches a side-by-side Dart-spot evolution strip):
     python scripts/render_spatial_heatmap.py \
       --all-cycles \
       --progression-dir replays/heatmaps \
       --progression-out replays/heatmaps/offside_progression.png
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Force CPU-only before importing torch unless explicitly overridden with --device cuda
def _preparse_cpu_guard() -> None:
    is_cuda = False
    for i, arg in enumerate(sys.argv):
        if arg == "--device" and i + 1 < len(sys.argv) and sys.argv[i + 1].lower().startswith("cuda"):
            is_cuda = True
        elif arg.startswith("--device=cuda"):
            is_cuda = True
    if not is_cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("RAYON_NUM_THREADS", "4")


_preparse_cpu_guard()

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import btdb_env
from rl.train_spatial import (
    SPATIAL_CELLS,
    SPATIAL_FINE_CELLS,
    SPATIAL_NUM_TYPES,
    SPATIAL_WORDS,
    V4_OBS_DIM,
    SpatialDFAGruPolicy,
    _make_bit_masks_64,
    load_spatial_model,
    u64_to_i64_view,
    unpack_u64_bits_64,
    unpack_u64_bits_1200,
)

GRID_W = 240  # 30 * 8
GRID_H = 320  # 40 * 8
PITCH_W = 480
PITCH_H = 640
TOWER_NAMES = ("Dart Monkey", "Banana Farm", "Monkey Ace")
TOWER_SHORT = ("Dart", "Farm", "Ace")
TOWER_ACCENTS = (
    (56, 189, 248),   # Sky blue (Dart)
    (74, 222, 128),   # Emerald (Farm)
    (192, 132, 252),  # Violet (Ace)
)
EVAL_MODES = (
    ("Greedy", 19),
    ("ProFarm", 5),
    ("FAO", 17),
)

# Dark-slate palette (RGB)
BG_CANVAS = (11, 17, 32)
BG_HEADER = (20, 29, 47)
BG_PANEL = (17, 24, 39)
BG_TABLE = (15, 23, 42)
BG_ROW_ALT = (23, 33, 53)
BORDER_SUBTLE = (51, 65, 85)
TEXT_PRIMARY = (241, 245, 249)
TEXT_SECONDARY = (148, 163, 184)
TEXT_MUTED = (100, 116, 139)
WARN_AMBER = (251, 191, 36)


def _load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    candidates: List[str]
    if mono:
        candidates = (
            [r"C:\Windows\Fonts\consolab.ttf", r"C:\Windows\Fonts\CascadiaMono.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
            if bold
            else [r"C:\Windows\Fonts\consola.ttf", r"C:\Windows\Fonts\CascadiaMono.ttf", r"C:\Windows\Fonts\arial.ttf"]
        )
    else:
        candidates = (
            [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\calibrib.ttf"]
            if bold
            else [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\calibri.ttf"]
        )
    for fp in candidates:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def _label_to_slug(label: str, ckpt_path: Optional[Path] = None) -> str:
    if ckpt_path is not None:
        stem = ckpt_path.stem.lower()
        if "bc" in stem:
            return "bc"
        m = re.search(r"_c(\d+)(?:\D|$)", stem)
        if m:
            return f"c{m.group(1)}"
    s = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    return s or "ckpt"


def _compute_exact_slot_heat(
    model: SpatialDFAGruPolicy,
    env: btdb_env.VecOffsideEnv,
    h_p: torch.Tensor,            # (K_ev, gru_dim)
    slots_np: np.ndarray,         # (K_ev,) int64 in 0..2
    env_idxs_np: np.ndarray,      # (K_ev,) int64
    cbits_sel_u64: np.ndarray,    # (K_ev, 19) uint64
    mids_p: torch.Tensor,         # (K_ev,) int64
    k_table: torch.Tensor,        # (M, 1200, ptr_dim)
    bit_masks_64: torch.Tensor,
    top_k_max: int = 48,
    mass_target: float = 0.992,
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """
    For a batch of K_ev placement decisions (same env), computes:
      - Per-event list of `(coarse_idx, fine_probs_64, p_coarse_val)`? Even faster:
        returns exact `(K_ev, 320, 240)`? No, accumulates directly per event or returns sparse!
    Returns:
      - `sampled_c`: (K_ev,) int64 sampled coarse cell (exact legal)
      - `sampled_f`: (K_ev,) int64 sampled fine subcell (exact legal)
      - `contrib`: list of `(slot, coarse_arr, mass_grid_240)` -> actually we return
        `(slot_add_maps, sampled_c, sampled_f)` where `slot_add_maps` is `(3, 320, 240)` float64!
    """
    K = len(env_idxs_np)
    device = h_p.device
    slots_t = torch.from_numpy(slots_np).to(device)
    c_bits_i64 = torch.from_numpy(np.ascontiguousarray(u64_to_i64_view(cbits_sel_u64))).to(device)
    c_mask = unpack_u64_bits_1200(c_bits_i64, bit_masks_64)  # (K, 1200) bool

    c_logits = model.coarse_logits_for_placements(h_p, slots_t, mids_p, k_table)
    c_masked = c_logits.float().masked_fill(~c_mask, -1e9)
    p_coarse = F.softmax(c_masked, dim=-1)  # (K, 1200)

    # Sample coarse cells from exact legal distribution for rollout progression
    sampled_c_t = torch.multinomial(p_coarse.clamp_min(0.0), 1).squeeze(-1)
    sampled_c = sampled_c_t.cpu().numpy().astype(np.int64)

    # Determine top-K coarse cells per event covering >= mass_target (up to top_k_max)
    k_eff = min(top_k_max, SPATIAL_CELLS)
    top_vals, top_idxs = torch.topk(p_coarse, k_eff, dim=-1)  # (K, k_eff)
    top_vals_np = top_vals.cpu().numpy()
    top_idxs_np = top_idxs.cpu().numpy().astype(np.int64)

    # Build flat query lists only for cells needed to reach mass_target (plus sampled_c if outside)
    q_ev: List[int] = []
    q_env: List[int] = []
    q_slot: List[int] = []
    q_cell: List[int] = []
    q_pc: List[float] = []
    sampled_q_pos = np.full(K, -1, dtype=np.int64)

    for i in range(K):
        cum = 0.0
        sc = int(sampled_c[i])
        env_i = int(env_idxs_np[i])
        sl_i = int(slots_np[i])
        for j in range(k_eff):
            pv = float(top_vals_np[i, j])
            if pv <= 1e-6:
                break
            cc = int(top_idxs_np[i, j])
            if cc == sc:
                sampled_q_pos[i] = len(q_ev)
            q_ev.append(i)
            q_env.append(env_i)
            q_slot.append(sl_i)
            q_cell.append(cc)
            q_pc.append(pv)
            cum += pv
            if cum >= mass_target:
                break
        if sampled_q_pos[i] < 0:
            sampled_q_pos[i] = len(q_ev)
            q_ev.append(i)
            q_env.append(env_i)
            q_slot.append(sl_i)
            q_cell.append(sc)
            q_pc.append(float(p_coarse[i, sc].item()))

    q_env_arr = np.asarray(q_env, dtype=np.int64)
    q_slot_arr = np.asarray(q_slot, dtype=np.int64)
    q_cell_arr = np.asarray(q_cell, dtype=np.int64)
    q_ev_arr = np.asarray(q_ev, dtype=np.int64)
    q_pc_arr = np.asarray(q_pc, dtype=np.float64)

    # One single Rust call for all exact 64-bit fine legality bitmasks
    f_bits_u64 = env.get_spatial_fine_bits(0, q_env_arr, q_slot_arr, q_cell_arr)
    f_bits_t = torch.from_numpy(u64_to_i64_view(f_bits_u64)).to(device)
    f_mask = unpack_u64_bits_64(f_bits_t, bit_masks_64)  # (Q, 64) bool

    q_ev_t = torch.from_numpy(q_ev_arr).to(device)
    q_slot_t = torch.from_numpy(q_slot_arr).to(device)
    q_cell_t = torch.from_numpy(q_cell_arr).to(device)
    q_mid_t = mids_p.index_select(0, q_ev_t)
    q_h_t = h_p.index_select(0, q_ev_t)

    f_logits = model.fine_logits_for_placements(q_h_t, q_slot_t, q_mid_t, q_cell_t, k_table)
    f_masked = f_logits.float().masked_fill(~f_mask, -1e9)
    p_fine = F.softmax(f_masked, dim=-1)  # (Q, 64)
    p_fine_np = p_fine.cpu().numpy().astype(np.float64)

    # Handle any degenerate row where mask was somehow empty
    valid_f = (f_bits_u64 != 0)
    p_fine_np[~valid_f] = 0.0

    # Sample fine sub-pixel for each event's chosen coarse cell
    sampled_f = np.zeros(K, dtype=np.int64)
    for i in range(K):
        pos = int(sampled_q_pos[i])
        pf = p_fine_np[pos]
        s = pf.sum()
        if s > 0:
            pf_norm = pf / s
            sampled_f[i] = int(np.random.choice(64, p=pf_norm))
        else:
            sampled_f[i] = 0

    # Scatter exact p_coarse[c] * p_fine[c, f] into (3, 320, 240)
    slot_add = np.zeros((3, GRID_H, GRID_W), dtype=np.float64)
    # Normalize each event's retained coarse mass? Keep exact unnormalized mass so each event
    # contributes <= 1.0 (typically >0.992), matching true exact probability density.
    # Vectorized scatter using np.add.at
    gx = q_cell_arr % 30
    gy = q_cell_arr // 30
    sx = np.arange(64, dtype=np.int64) & 7
    sy = np.arange(64, dtype=np.int64) >> 3
    px_base = (gx[:, None] * 8) + sx[None, :]  # (Q, 64)
    py_base = (gy[:, None] * 8) + sy[None, :]  # (Q, 64)
    weights = p_fine_np * q_pc_arr[:, None]    # (Q, 64)
    sl_grid = np.broadcast_to(q_slot_arr[:, None], weights.shape)

    nz = weights > 0.0
    if nz.any():
        np.add.at(slot_add, (sl_grid[nz], py_base[nz], px_base[nz]), weights[nz])

    return slot_add, sampled_c, sampled_f


@torch.no_grad()
def collect_spatial_data(
    ckpt_path: Path,
    map_path: str,
    data_dir: str,
    total_games: int,
    max_round: int,
    device: torch.device,
    seed: int = 42,
    frame_skip: int = 6,
    top_k_max: int = 48,
) -> dict:
    """Runs fast CPU batched eval rollouts and returns exact 2px heatmaps + placements + metadata."""
    t0 = time.perf_counter()
    np.random.seed(seed)
    torch.manual_seed(seed)

    model, ckpt = load_spatial_model(str(ckpt_path), device)
    model.eval()
    ckpt_update = int(ckpt.get("update", 0))
    bit_masks_64 = _make_bit_masks_64(device)

    games_per_mode = max(1, total_games // len(EVAL_MODES))
    actual_games = games_per_mode * len(EVAL_MODES)
    # R16 is reached well inside 8500 ticks (~7.1 minutes game time at 20 Hz); cap safely
    max_ticks = 9500
    max_steps = (max_ticks // frame_skip) + 10

    heat_sum = np.zeros((3, GRID_H, GRID_W), dtype=np.float64)
    placements: List[List[Tuple[float, float, int]]] = [[], [], []]
    n_events = np.zeros(3, dtype=np.int64)

    # Track best fallback snapshot per slot for 0-placement priors (prefer first R>=12, else highest R)
    prior_snap: List[Optional[dict]] = [None, None, None]

    wins = 0
    draws = 0
    losses = 0
    rnd_finals: List[float] = []
    mode_stats: Dict[str, dict] = {}

    for m_idx, (m_label, mode) in enumerate(EVAL_MODES):
        env = btdb_env.VecOffsideEnv(
            data_dir, games_per_mode, frame_skip, max_ticks, mode, 0.0, False, [map_path], 0, True, False
        )
        sp_table = torch.from_numpy(env.map_spatial_table()).to(device, dtype=torch.float32)
        k_table = model.encode_coarse_table(sp_table)

        obs_np = np.empty((games_per_mode, V4_OBS_DIM), dtype=np.uint16)
        tmask_np = np.empty((games_per_mode, SPATIAL_NUM_TYPES), dtype=np.bool_)
        cbits_np = np.empty((games_per_mode, 3, SPATIAL_WORDS), dtype=np.uint64)
        mids_np = np.empty((games_per_mode,), dtype=np.int64)
        rew_np = np.empty((games_per_mode,), dtype=np.float32)
        done_np = np.empty((games_per_mode,), dtype=np.float32)
        rnd_np = np.ones((games_per_mode,), dtype=np.int32)
        win_np = np.empty((games_per_mode,), dtype=np.int32)

        env.reset_spatial_into_bf16(obs_np, tmask_np, cbits_np, map_ids=mids_np)
        h = model.init_hidden(games_per_mode, device, dtype=torch.float32)
        finished = np.zeros(games_per_mode, dtype=bool)
        cur_rnd = np.ones(games_per_mode, dtype=np.int32)
        m_wins = m_draws = m_losses = 0
        m_rnds: List[float] = []

        for step in range(max_steps):
            obs_t = torch.from_numpy(obs_np).view(torch.bfloat16).to(device, dtype=torch.float32)
            tm_t = torch.from_numpy(tmask_np).to(device)
            mi_t = torch.from_numpy(mids_np).to(device)

            t_logits, _, h_out, h_new = model.forward_trunk_step(obs_t, h)
            masked_tl = t_logits.float().masked_fill(~tm_t, -1e9)
            p_type = F.softmax(masked_tl, dim=-1)
            a_type = torch.multinomial(p_type.clamp_min(0.0), 1).squeeze(-1)
            at_np = a_type.cpu().numpy().astype(np.int64)
            # Finished envs just noop so they don't pollute placement stats
            at_np[finished] = 0
            ac_np = np.zeros(games_per_mode, dtype=np.int64)
            af_np = np.zeros(games_per_mode, dtype=np.int64)

            # Save fallback prior snapshots for any tower slot with 0 placements (prefer R>=12, else latest/highest R)
            for s in range(3):
                if n_events[s] > 0:
                    continue
                cur_snap = prior_snap[s]
                if cur_snap is not None and cur_snap.get("is_r12"):
                    continue
                # Find active env with a legal mask for slot s
                cand_envs = np.flatnonzero(~finished)
                if cand_envs.size == 0:
                    continue
                best_e = -1
                best_r = -1
                for ei in cand_envs:
                    if bool(cbits_np[ei, s].any()):
                        r_ei = int(cur_rnd[ei])
                        if r_ei >= 12:
                            best_e = int(ei)
                            best_r = r_ei
                            break
                        if r_ei > best_r:
                            best_e = int(ei)
                            best_r = r_ei
                if best_e >= 0 and (cur_snap is None or best_r > cur_snap["round"]):
                    # Query exact 2px distribution immediately while env is in this state
                    sl_arr = np.array([s], dtype=np.int64)
                    ev_arr = np.array([best_e], dtype=np.int64)
                    cb_sel = cbits_np[ev_arr, sl_arr]
                    h_one = h_out[ev_arr].detach()
                    mi_one = mi_t[ev_arr]
                    add_map, _, _ = _compute_exact_slot_heat(
                        model, env, h_one, sl_arr, ev_arr, cb_sel, mi_one, k_table, bit_masks_64,
                        top_k_max=64, mass_target=0.995,
                    )
                    prior_snap[s] = {
                        "heat": add_map[s],
                        "round": best_r,
                        "is_r12": best_r >= 12,
                        "mode": m_label,
                    }

            # Process active placement steps with exact 2px distribution accumulation
            p_envs = np.flatnonzero((~finished) & (at_np >= 1) & (at_np <= 3))
            if p_envs.size > 0:
                slots_np = at_np[p_envs] - 1
                cb_sel = cbits_np[p_envs, slots_np]
                valid_mask = cb_sel.any(axis=-1)
                if not valid_mask.all():
                    bad = p_envs[~valid_mask]
                    at_np[bad] = 0
                    p_envs = p_envs[valid_mask]
                    slots_np = slots_np[valid_mask]
                    cb_sel = cb_sel[valid_mask]

            if p_envs.size > 0:
                p_envs_t = torch.from_numpy(p_envs).to(device)
                h_p = h_out[p_envs_t]
                mids_p = mi_t[p_envs_t]
                add_map, sc_arr, sf_arr = _compute_exact_slot_heat(
                    model, env, h_p, slots_np, p_envs, cb_sel, mids_p, k_table, bit_masks_64,
                    top_k_max=top_k_max, mass_target=0.992,
                )
                heat_sum += add_map
                ac_np[p_envs] = sc_arr
                af_np[p_envs] = sf_arr
                for idx_i, ei in enumerate(p_envs):
                    s = int(slots_np[idx_i])
                    cc = int(sc_arr[idx_i])
                    ff = int(sf_arr[idx_i])
                    gx = cc % 30
                    gy = cc // 30
                    sx = ff & 7
                    sy = ff >> 3
                    x = gx * 16.0 + (sx + 0.5) * 2.0
                    y = gy * 16.0 + (sy + 0.5) * 2.0
                    placements[s].append((x, y, int(cur_rnd[ei])))
                    n_events[s] += 1

            h = h_new
            env.step_spatial_into_bf16(
                at_np, ac_np, af_np, None, None, None,
                obs_np, tmask_np, cbits_np, rew_np, done_np, rnd_np, win_np,
                map_ids=mids_np,
            )

            # Record finished games (natural done OR reached max_round)
            cur_rnd = rnd_np.copy()
            done_flag = done_np > 0.5
            cap_flag = (rnd_np > max_round)
            newly_done = (done_flag | cap_flag) & (~finished)
            if newly_done.any():
                for ei in np.flatnonzero(newly_done):
                    finished[ei] = True
                    r_val = float(min(int(rnd_np[ei]), max_round)) if cap_flag[ei] and not done_flag[ei] else float(rnd_np[ei])
                    rnd_finals.append(r_val)
                    m_rnds.append(r_val)
                    if done_flag[ei]:
                        if win_np[ei] > 0:
                            wins += 1
                            m_wins += 1
                        elif win_np[ei] < 0:
                            losses += 1
                            m_losses += 1
                        else:
                            draws += 1
                            m_draws += 1
                    else:
                        draws += 1
                        m_draws += 1
            if done_flag.any():
                h[:, torch.from_numpy(done_flag).to(device), :] = 0.0
            if finished.all():
                break

        # Any game still alive at max_steps
        still_alive = np.flatnonzero(~finished)
        for ei in still_alive:
            r_val = float(min(int(cur_rnd[ei]), max_round))
            rnd_finals.append(r_val)
            m_rnds.append(r_val)
            draws += 1
            m_draws += 1

        mode_stats[m_label] = {
            "games": games_per_mode,
            "wins": m_wins,
            "losses": m_losses,
            "draws": m_draws,
            "avg_r": float(np.mean(m_rnds)) if m_rnds else 0.0,
        }

    # Finalize normalized 2px probability maps and fallback priors
    heat_norm = np.zeros((3, GRID_H, GRID_W), dtype=np.float32)
    is_prior = [False, False, False]
    prior_round = [0, 0, 0]
    for s in range(3):
        tot = float(heat_sum[s].sum())
        if n_events[s] > 0 and tot > 0:
            heat_norm[s] = (heat_sum[s] / tot).astype(np.float32)
        elif prior_snap[s] is not None and float(prior_snap[s]["heat"].sum()) > 0:
            p_h = prior_snap[s]["heat"]
            heat_norm[s] = (p_h / float(p_h.sum())).astype(np.float32)
            is_prior[s] = True
            prior_round[s] = int(prior_snap[s]["round"])

    elapsed_s = time.perf_counter() - t0
    avg_round = float(np.mean(rnd_finals)) if rnd_finals else 0.0
    wr_pct = 100.0 * (wins + 0.5 * draws) / max(actual_games, 1)

    hotspots = []
    for s in range(3):
        hotspots.append(extract_hotspots(heat_norm[s], placements[s], is_prior[s], max_peaks=8, nms_radius_px=20.0))

    return {
        "ckpt_path": str(ckpt_path),
        "ckpt_update": ckpt_update,
        "games": actual_games,
        "max_round": max_round,
        "avg_round": avg_round,
        "wr_pct": wr_pct,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "mode_stats": mode_stats,
        "heat_norm": heat_norm,          # (3, 320, 240) float32 sums to 1 per slot
        "n_events": [int(x) for x in n_events],
        "placements": placements,        # list of 3 lists of (x, y, round)
        "is_prior": is_prior,
        "prior_round": prior_round,
        "hotspots": hotspots,
        "elapsed_s": elapsed_s,
    }


def extract_hotspots(
    heat_2px: np.ndarray,
    placements: List[Tuple[float, float, int]],
    is_prior: bool,
    max_peaks: int = 8,
    nms_radius_px: float = 20.0,
) -> List[dict]:
    """Greedy NMS hotspot clustering on the 240x320 exact 2px probability map (radius in 480x640 px)."""
    tot = float(heat_2px.sum())
    if tot <= 1e-12:
        return []
    r_2px = nms_radius_px / 2.0
    r_sq = r_2px * r_2px
    yy, xx = np.ogrid[:GRID_H, :GRID_W]

    # Compute cluster mass map (box/Gaussian over cluster radius) so NMS prefers true
    # high-share clusters over tiny 1px shoulders protruding next to a dominant peak.
    base_prob = heat_2px.astype(np.float32) / tot
    nms_map = cv2.GaussianBlur(base_prob, (0, 0), sigmaX=2.8, sigmaY=2.8)
    rem_mass = base_prob.astype(np.float64)
    max_peak = float(nms_map.max())
    if max_peak <= 0:
        return []

    peaks: List[dict] = []
    # Gather a few extra candidates, drop tiny <0.8% slivers, then sort cleanly by share_pct
    for _ in range(max_peaks * 3):
        idx = int(np.argmax(nms_map))
        py, px = divmod(idx, GRID_W)
        pv = float(nms_map[py, px])
        if pv < max_peak * 0.012 or rem_mass.sum() < 0.005:
            break
        dist_sq = (xx - px) ** 2 + (yy - py) ** 2
        mask = dist_sq <= r_sq
        share = float(rem_mass[mask].sum())

        # Sub-pixel centroid within tight r=3.0 (6px) window of raw density
        tight = dist_sq <= (3.0 * 3.0)
        tw = rem_mass[tight]
        tsum = float(tw.sum())
        if tsum > 1e-12:
            ty_idx, tx_idx = np.where(tight)
            cx = float(np.sum((tx_idx + 0.5) * 2.0 * tw) / tsum)
            cy = float(np.sum((ty_idx + 0.5) * 2.0 * tw) / tsum)
        else:
            cx = (px + 0.5) * 2.0
            cy = (py + 0.5) * 2.0

        nms_map[mask] = 0.0
        rem_mass[mask] = 0.0
        if share < 0.008 and len(peaks) > 0:
            continue
        peaks.append({
            "rank": 0,
            "x": round(cx, 1),
            "y": round(cy, 1),
            "share_pct": round(share * 100.0, 1),
            "avg_r": None,
            "hits": 0,
        })

    peaks.sort(key=lambda d: d["share_pct"], reverse=True)
    peaks = peaks[:max_peaks]
    for i, pk in enumerate(peaks):
        pk["rank"] = i + 1

    # Assign each discrete placed coordinate to nearest hotspot within 24px on 480x640
    if not is_prior and placements and peaks:
        rnd_buckets: List[List[int]] = [[] for _ in peaks]
        for x, y, r in placements:
            best_i = -1
            best_d2 = 24.0 * 24.0
            for i, pk in enumerate(peaks):
                d2 = (x - pk["x"]) ** 2 + (y - pk["y"]) ** 2
                if d2 <= best_d2:
                    best_d2 = d2
                    best_i = i
            if best_i >= 0:
                rnd_buckets[best_i].append(int(r))
        for i, b in enumerate(rnd_buckets):
            if b:
                peaks[i]["hits"] = len(b)
                peaks[i]["avg_r"] = round(float(np.mean(b)), 1)

    return peaks


def _prepare_bg(bg_path: Path) -> np.ndarray:
    """Loads offside_left.png as RGB uint8 (640, 480, 3), slightly dimmed & desaturated so heatmap pops."""
    bgr = cv2.imread(str(bg_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read background map image: {bg_path}")
    if bgr.shape[1] != PITCH_W or bgr.shape[0] != PITCH_H:
        bgr = cv2.resize(bgr, (PITCH_W, PITCH_H), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    # Slight desaturation (20%) and brightness ~60% so fiery inferno heatmap pops while pitch/track stay crisp
    gray = rgb.mean(axis=2, keepdims=True)
    rgb = (rgb * 0.80 + gray * 0.20) * 0.60
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _compose_heatmap_pitch(
    bg_rgb: np.ndarray,
    heat_2px: np.ndarray,
    placements: List[Tuple[float, float, int]],
    hotspots: List[dict],
    accent_rgb: Tuple[int, int, int],
    is_prior: bool,
    gamma: float = 0.42,
    max_alpha: float = 0.92,
    show_dots: bool = True,
    max_badges: int = 8,
) -> Image.Image:
    """Renders a crisp 480x640 pitch with glowing exact 2px heatmap, dots, and non-overlapping rank badges."""
    base = bg_rgb.astype(np.float32)
    h_max = float(heat_2px.max())
    if h_max > 1e-12:
        # Upscale 240x320 -> 480x640 with dual-scale glow (sharp 2px core + soft halo)
        # so narrow 2px optima and wider clouds both pop vividly over the Offside pitch.
        up_raw = cv2.resize(heat_2px.astype(np.float32), (PITCH_W, PITCH_H), interpolation=cv2.INTER_LINEAR)
        blur_core = cv2.GaussianBlur(up_raw, (0, 0), sigmaX=2.8, sigmaY=2.8)
        blur_halo = cv2.GaussianBlur(up_raw, (0, 0), sigmaX=8.5, sigmaY=8.5)
        nc = blur_core / max(float(blur_core.max()), 1e-12)
        nh = blur_halo / max(float(blur_halo.max()), 1e-12)
        norm = np.clip(0.68 * nc + 0.58 * nh, 0.0, 1.0)
        disp = np.power(norm, gamma)
        lut_in = np.clip(disp * 255.0, 0, 255).astype(np.uint8)
        cmap_bgr = cv2.applyColorMap(lut_in, cv2.COLORMAP_INFERNO)
        cmap_rgb = cv2.cvtColor(cmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        alpha = np.where(norm < 0.020, 0.0, np.clip(np.power(norm, 0.45) * max_alpha, 0.0, max_alpha))[..., None]
        base = base * (1.0 - alpha) + cmap_rgb * alpha

    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (PITCH_W, PITCH_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # 1. Actual discrete placed spots (compact semi-transparent dots so heatmap core shines through)
    if show_dots and not is_prior and placements:
        for x, y, r in placements:
            if r <= 6:
                col = (125, 211, 252, 165)
            elif r <= 11:
                col = (248, 250, 252, 160)
            else:
                col = (253, 224, 71, 175)
            draw.ellipse([x - 2.3, y - 2.3, x + 2.3, y + 2.3], fill=col, outline=(10, 15, 28, 150), width=1)

    # 2. Hotspot rings & smart non-overlapping badges
    font_badge = _load_font(12, bold=True, mono=True)
    placed_boxes: List[Tuple[int, int, int, int]] = []
    show_peaks = hotspots[:max_badges]
    for pk in show_peaks:
        x, y = pk["x"], pk["y"]
        rk = pk["rank"]
        rad = 15 if rk == 1 else (13 if rk <= 4 else 11)
        ring_col = (253, 224, 71, 255) if rk == 1 else (*accent_rgb, 240)
        # Hollow outer dark halo + bright inner ring so the glowing peak shines inside
        draw.ellipse([x - rad - 1.5, y - rad - 1.5, x + rad + 1.5, y + rad + 1.5], outline=(9, 13, 22, 220), width=4)
        draw.ellipse([x - rad, y - rad, x + rad, y + rad], outline=ring_col, width=2)

    def _overlaps(box: Tuple[int, int, int, int], others: List[Tuple[int, int, int, int]]) -> bool:
        x0, y0, x1, y1 = box
        for ox0, oy0, ox1, oy1 in others:
            if x0 < ox1 + 2 and x1 + 2 > ox0 and y0 < oy1 + 2 and y1 + 2 > oy0:
                return True
        return False

    for pk in show_peaks:
        x, y = pk["x"], pk["y"]
        rk = pk["rank"]
        rad = 14 if rk == 1 else (12 if rk <= 4 else 10)
        txt = f"#{rk}"
        bb = draw.textbbox((0, 0), txt, font=font_badge)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        bw, bh = tw + 8, th + 5
        # Try 8 clean radial positions around the ring
        off = rad + 4
        cands = [
            (x + off, y - off - bh + 6),
            (x - off - bw, y - off - bh + 6),
            (x + off, y + off - 6),
            (x - off - bw, y + off - 6),
            (x - bw / 2, y - off - bh),
            (x - bw / 2, y + off),
            (x + off + 4, y - bh / 2),
            (x - off - bw - 4, y - bh / 2),
        ]
        chosen_box = None
        for cx0, cy0 in cands:
            ix0 = int(round(max(4, min(PITCH_W - bw - 4, cx0))))
            iy0 = int(round(max(4, min(PITCH_H - bh - 4, cy0))))
            box = (ix0, iy0, ix0 + bw, iy0 + bh)
            if not _overlaps(box, placed_boxes):
                chosen_box = box
                break
        if chosen_box is None:
            ix0 = int(round(max(4, min(PITCH_W - bw - 4, x + off))))
            iy0 = int(round(max(4, min(PITCH_H - bh - 4, y - off))))
            chosen_box = (ix0, iy0, ix0 + bw, iy0 + bh)
        placed_boxes.append(chosen_box)
        bx0, by0, bx1, by1 = chosen_box
        outline_col = (253, 224, 71, 255) if rk == 1 else (*accent_rgb, 240)
        draw.rounded_rectangle([bx0, by0, bx1, by1], radius=5, fill=(10, 15, 28, 228), outline=outline_col, width=1)
        draw.text((bx0 + 4, by0 + 2 - bb[1]), txt, font=font_badge, fill=outline_col)

    out = Image.alpha_composite(img, overlay).convert("RGB")
    return out


def _draw_colorbar(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, font: ImageFont.FreeTypeFont) -> None:
    grad = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
    bar_bgr = cv2.applyColorMap(np.repeat(grad, h, axis=0), cv2.COLORMAP_INFERNO)
    bar_rgb = cv2.cvtColor(bar_bgr, cv2.COLOR_BGR2RGB)
    draw._image.paste(Image.fromarray(bar_rgb, mode="RGB"), (x, y))
    draw.rectangle([x, y, x + w, y + h], outline=BORDER_SUBTLE, width=1)
    draw.text((x, y + h + 3), "0%", font=font, fill=TEXT_MUTED)
    draw.text((x + w // 2 - 22, y + h + 3), "rel. density", font=font, fill=TEXT_MUTED)
    draw.text((x + w - 28, y + h + 3), "peak", font=font, fill=TEXT_SECONDARY)


def render_single_png(data: dict, label: str, bg_path: Path, out_path: Path) -> None:
    """Renders the 3-panel dark-slate high-DPI heatmap PNG for one checkpoint."""
    bg_rgb = _prepare_bg(bg_path)

    pad = 24
    gap = 20
    header_h = 92
    panel_title_h = 44
    table_h = 204
    footer_h = 46

    panel_w = PITCH_W
    card_w = panel_w + 16
    total_w = pad * 2 + 3 * card_w + 2 * gap
    card_h = panel_title_h + PITCH_H + 10 + table_h + 10
    total_h = header_h + pad + card_h + footer_h

    canvas = Image.new("RGB", (total_w, total_h), BG_CANVAS)
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(26, bold=True)
    f_sub = _load_font(14, bold=False)
    f_pill = _load_font(13, bold=True, mono=True)
    f_ptit = _load_font(18, bold=True)
    f_psub = _load_font(13, bold=False)
    f_th = _load_font(12, bold=True, mono=True)
    f_td = _load_font(12, bold=False, mono=True)
    f_foot = _load_font(12, bold=False)

    # Header bar
    draw.rectangle([0, 0, total_w, header_h], fill=BG_HEADER)
    draw.line([0, header_h, total_w, header_h], fill=BORDER_SUBTLE, width=2)
    draw.text((pad, 18), f"OFFSIDE v4 2px SPATIAL  ·  {label}", font=f_title, fill=TEXT_PRIMARY)

    games = data["games"]
    n_ev = data["n_events"]
    sub_line = (
        f"Exact 240×320 (2px) policy density overlaid on live Offside pitch  ·  "
        f"{games} games (Greedy / ProFarm / FAO) up to R{data['max_round']}  ·  "
        f"avg round R{data['avg_round']:.1f}  ·  "
        f"avg placed/game: Dart {n_ev[0]/max(games,1):.1f}  ·  Farm {n_ev[1]/max(games,1):.1f}  ·  Ace {n_ev[2]/max(games,1):.1f}"
    )
    draw.text((pad, 56), sub_line, font=f_sub, fill=TEXT_SECONDARY)

    # Header pills on right
    pills = [
        (f"UPD {data['ckpt_update']}", (56, 189, 248)),
        (f"GAMES {games}", (148, 163, 184)),
        (f"R{data['avg_round']:.1f} AVG", (74, 222, 128)),
        (f"WR {data['wr_pct']:.0f}%", (251, 191, 36)),
    ]
    px_cur = total_w - pad
    for text, col in reversed(pills):
        bb = draw.textbbox((0, 0), text, font=f_pill)
        pw = (bb[2] - bb[0]) + 18
        ph = 26
        px0 = px_cur - pw
        py0 = 19
        draw.rounded_rectangle([px0, py0, px_cur, py0 + ph], radius=6, fill=(15, 23, 42), outline=col, width=1)
        draw.text((px0 + 9, py0 + 6 - bb[1]), text, font=f_pill, fill=col)
        px_cur = px0 - 10

    # 3 Tower panels
    y_card = header_h + pad
    for s in range(3):
        x_card = pad + s * (card_w + gap)
        accent = TOWER_ACCENTS[s]
        is_prior = data["is_prior"][s]
        draw.rounded_rectangle(
            [x_card, y_card, x_card + card_w, y_card + card_h],
            radius=10,
            fill=BG_PANEL,
            outline=BORDER_SUBTLE,
            width=1,
        )
        # Top accent stripe
        draw.rounded_rectangle([x_card + 1, y_card + 1, x_card + card_w - 1, y_card + 5], radius=3, fill=accent)

        title_txt = TOWER_NAMES[s]
        draw.text((x_card + 12, y_card + 12), title_txt, font=f_ptit, fill=TEXT_PRIMARY)

        if is_prior:
            pr_txt = f"PRIOR @ R{data['prior_round'][s]} (0 placed)"
            bb = draw.textbbox((0, 0), pr_txt, font=f_psub)
            draw.text((x_card + card_w - 12 - (bb[2] - bb[0]), y_card + 16), pr_txt, font=f_psub, fill=WARN_AMBER)
        else:
            cnt_txt = f"{n_ev[s]} placed ({n_ev[s]/max(games,1):.1f}/game)"
            bb = draw.textbbox((0, 0), cnt_txt, font=f_psub)
            draw.text((x_card + card_w - 12 - (bb[2] - bb[0]), y_card + 16), cnt_txt, font=f_psub, fill=TEXT_SECONDARY)

        # Pitch heatmap
        pitch_img = _compose_heatmap_pitch(
            bg_rgb=bg_rgb,
            heat_2px=data["heat_norm"][s],
            placements=data["placements"][s],
            hotspots=data["hotspots"][s],
            accent_rgb=accent,
            is_prior=is_prior,
        )
        px_pitch = x_card + 8
        py_pitch = y_card + panel_title_h
        canvas.paste(pitch_img, (px_pitch, py_pitch))
        draw.rectangle([px_pitch, py_pitch, px_pitch + PITCH_W, py_pitch + PITCH_H], outline=BORDER_SUBTLE, width=1)

        # Subtle prior watermark badge inside pitch if 0 placed
        if is_prior:
            wm = f"FALLBACK PRIOR @ R{data['prior_round'][s]} — 0 PLACED IN ROLLOUTS"
            bb = draw.textbbox((0, 0), wm, font=f_th)
            ww = bb[2] - bb[0] + 16
            wx0 = px_pitch + (PITCH_W - ww) // 2
            wy0 = py_pitch + 10
            draw.rounded_rectangle([wx0, wy0, wx0 + ww, wy0 + 22], radius=5, fill=(15, 23, 42), outline=WARN_AMBER, width=1)
            draw.text((wx0 + 8, wy0 + 4), wm, font=f_th, fill=WARN_AMBER)

        # Hotspot callout table
        tx0 = x_card + 8
        ty0 = py_pitch + PITCH_H + 10
        draw.rounded_rectangle([tx0, ty0, tx0 + PITCH_W, ty0 + table_h], radius=6, fill=BG_TABLE, outline=BORDER_SUBTLE, width=1)
        draw.rectangle([tx0 + 1, ty0 + 1, tx0 + PITCH_W - 1, ty0 + 24], fill=BG_ROW_ALT)
        col_x = (tx0 + 12, tx0 + 62, tx0 + 190, tx0 + 286, tx0 + 382)
        for cx, htxt in zip(col_x, ("RANK", "(X, Y) 480×640", "SHARE", "AVG R", "HITS")):
            draw.text((cx, ty0 + 6), htxt, font=f_th, fill=TEXT_SECONDARY)

        spots = data["hotspots"][s]
        row_h = 21
        for i in range(8):
            ry = ty0 + 28 + i * row_h
            if i % 2 == 1:
                draw.rectangle([tx0 + 2, ry - 1, tx0 + PITCH_W - 2, ry + row_h - 2], fill=(20, 29, 47))
            if i < len(spots):
                pk = spots[i]
                rk_col = (253, 224, 71) if pk["rank"] == 1 else accent
                draw.text((col_x[0], ry + 2), f"#{pk['rank']}", font=f_td, fill=rk_col)
                draw.text((col_x[1], ry + 2), f"({pk['x']:5.1f}, {pk['y']:5.1f})", font=f_td, fill=TEXT_PRIMARY)
                draw.text((col_x[2], ry + 2), f"{pk['share_pct']:5.1f}%", font=f_td, fill=TEXT_PRIMARY)
                ar_s = "—" if pk["avg_r"] is None else f"R{pk['avg_r']:.1f}"
                draw.text((col_x[3], ry + 2), ar_s, font=f_td, fill=TEXT_SECONDARY)
                ht_s = "prior" if is_prior else str(pk["hits"])
                draw.text((col_x[4], ry + 2), ht_s, font=f_td, fill=TEXT_MUTED if is_prior else TEXT_SECONDARY)
            else:
                draw.text((col_x[0], ry + 2), "—", font=f_td, fill=TEXT_MUTED)

    # Footer legend + colorbar
    fy = total_h - footer_h + 8
    _draw_colorbar(draw, pad, fy + 2, 220, 12, f_foot)
    legend_x = pad + 260
    draw.text(
        (legend_x, fy + 4),
        "Display: Inferno dual-scale glow (γ=0.42, zero-prob transparent)  ·  "
        "Dots = placements (cyan R1-6, white R7-11, yellow R12+)  ·  "
        "NMS r=20px (sorted by share)",
        font=f_foot,
        fill=TEXT_SECONDARY,
    )
    ts_txt = f"ckpt: {Path(data['ckpt_path']).name}  ·  CPU eval {data['elapsed_s']:.1f}s"
    bb = draw.textbbox((0, 0), ts_txt, font=f_foot)
    draw.text((total_w - pad - (bb[2] - bb[0]), fy + 4), ts_txt, font=f_foot, fill=TEXT_MUTED)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.png")
    canvas.save(tmp_path, format="PNG", optimize=False)
    os.replace(tmp_path, out_path)


def _save_cache(cache_path: Path, data: dict) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {k: v for k, v in data.items() if k != "heat_norm"}
    np.savez_compressed(cache_path, heat_norm=data["heat_norm"], meta_json=json.dumps(meta))


def _load_cache(cache_path: Path) -> Optional[dict]:
    if not cache_path.exists():
        return None
    try:
        z = np.load(cache_path, allow_pickle=False)
        meta = json.loads(str(z["meta_json"]))
        meta["heat_norm"] = z["heat_norm"]
        return meta
    except Exception:
        return None


def _parse_training_log() -> Dict[str, str]:
    """Reads optional WR/Greedy summary from logs/spatial_offside_log.md for progression labels."""
    log_path = ROOT / "logs" / "spatial_offside_log.md"
    info: Dict[str, str] = {}
    if not log_path.exists():
        return info
    try:
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.startswith("| C"):
                continue
            parts = [p.strip() for p in line.strip("|").split("|")]
            if len(parts) >= 9:
                cyc_k = parts[0].lower()  # e.g. "c1"
                info[cyc_k] = f"Train WR {parts[3]} · avgR {parts[4]} · Greedy {parts[8]}"
    except Exception:
        pass
    return info


def _discover_checkpoints(ckpt_dir: Path) -> List[Tuple[str, str, Path]]:
    """Returns ordered list of `(slug, label, path)` for BC + spatial_offside_c*.pt."""
    items: List[Tuple[str, str, Path]] = []
    bc = ckpt_dir / "spatial_bc_clean.pt"
    if bc.exists():
        items.append(("bc", "BC Clean", bc))
    cyc_files: List[Tuple[int, Path]] = []
    for fp in ckpt_dir.glob("spatial_offside_c*.pt"):
        m = re.search(r"spatial_offside_c(\d+)\.pt$", fp.name)
        if m:
            cyc_files.append((int(m.group(1)), fp))
    for cyc_num, fp in sorted(cyc_files, key=lambda x: x[0]):
        items.append((f"c{cyc_num}", f"Cycle {cyc_num}", fp))
    return items


def render_progression_png(entries: List[Tuple[str, str, dict]], bg_path: Path, out_path: Path) -> None:
    """Stitches a crisp side-by-side Dart-spot evolution strip across BC and all rendered cycles."""
    if not entries:
        return
    bg_rgb = _prepare_bg(bg_path)
    log_info = _parse_training_log()

    n = len(entries)
    col_w = 380  # Scaled-down crisp pitch width (480 -> 380, height 640 -> 507)
    col_h = int(round(PITCH_H * (col_w / PITCH_W)))
    pad = 24
    gap = 18
    header_h = 84
    col_hdr_h = 56
    tbl_h = 132
    footer_h = 44

    card_w = col_w + 16
    card_h = col_hdr_h + col_h + 8 + tbl_h + 8
    total_w = max(860, pad * 2 + n * card_w + (n - 1) * gap)
    total_h = header_h + pad + card_h + footer_h

    canvas = Image.new("RGB", (total_w, total_h), BG_CANVAS)
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(24, bold=True)
    f_sub = _load_font(13, bold=False)
    f_ctit = _load_font(18, bold=True)
    f_csub = _load_font(12, bold=False)
    f_th = _load_font(11, bold=True, mono=True)
    f_td = _load_font(11, bold=False, mono=True)
    f_foot = _load_font(12, bold=False)

    draw.rectangle([0, 0, total_w, header_h], fill=BG_HEADER)
    draw.line([0, header_h, total_w, header_h], fill=BORDER_SUBTLE, width=2)
    draw.text((pad, 16), "OFFSIDE v4 2px SPATIAL  ·  DART SPOT PROGRESSION", font=f_title, fill=TEXT_PRIMARY)
    draw.text(
        (pad, 50),
        f"Exact 240×320 Dart Monkey density across {n} checkpoint(s)  ·  "
        f"Top-5 NMS clusters (r=20px, sorted by share %)",
        font=f_sub,
        fill=TEXT_SECONDARY,
    )

    accent = TOWER_ACCENTS[0]
    start_x = pad + max(0, (total_w - (pad * 2 + n * card_w + (n - 1) * gap)) // 2)
    y_card = header_h + pad

    for i, (slug, label, data) in enumerate(entries):
        xc = start_x + i * (card_w + gap)
        draw.rounded_rectangle([xc, y_card, xc + card_w, y_card + card_h], radius=10, fill=BG_PANEL, outline=BORDER_SUBTLE, width=1)
        draw.rounded_rectangle([xc + 1, y_card + 1, xc + card_w - 1, y_card + 5], radius=3, fill=accent)

        draw.text((xc + 12, y_card + 11), label, font=f_ctit, fill=TEXT_PRIMARY)
        upd_txt = f"UPD {data['ckpt_update']}  ·  R{data['avg_round']:.1f}"
        bb = draw.textbbox((0, 0), upd_txt, font=f_th)
        draw.text((xc + card_w - 12 - (bb[2] - bb[0]), y_card + 15), upd_txt, font=f_th, fill=accent)

        sub2 = log_info.get(slug, f"{data['n_events'][0]} Darts placed ({data['n_events'][0]/max(data['games'],1):.1f}/g)")
        draw.text((xc + 12, y_card + 35), sub2, font=f_csub, fill=TEXT_SECONDARY)

        # Render full-res pitch then crisp LANCZOS downscale for ultra-sharp badges
        full_pitch = _compose_heatmap_pitch(
            bg_rgb=bg_rgb,
            heat_2px=data["heat_norm"][0],
            placements=data["placements"][0],
            hotspots=data["hotspots"][0],
            accent_rgb=accent,
            is_prior=data["is_prior"][0],
            max_badges=5,
        )
        small_pitch = full_pitch.resize((col_w, col_h), resample=Image.Resampling.LANCZOS)
        xp = xc + 8
        yp = y_card + col_hdr_h
        canvas.paste(small_pitch, (xp, yp))
        draw.rectangle([xp, yp, xp + col_w, yp + col_h], outline=BORDER_SUBTLE, width=1)

        # Subtle arrow between consecutive panels
        if i < n - 1:
            ax = xc + card_w + 3
            ay = yp + col_h // 2
            draw.polygon([(ax, ay - 7), (ax + gap - 6, ay), (ax, ay + 7)], fill=accent)

        # Compact top-5 table
        tx0 = xp
        ty0 = yp + col_h + 8
        draw.rounded_rectangle([tx0, ty0, tx0 + col_w, ty0 + tbl_h], radius=6, fill=BG_TABLE, outline=BORDER_SUBTLE, width=1)
        draw.rectangle([tx0 + 1, ty0 + 1, tx0 + col_w - 1, ty0 + 22], fill=BG_ROW_ALT)
        cx_arr = (tx0 + 10, tx0 + 48, tx0 + 178, tx0 + 266, tx0 + 328)
        for cx, htxt in zip(cx_arr, ("RK", "(X, Y)", "SHARE", "AVG R", "HITS")):
            draw.text((cx, ty0 + 5), htxt, font=f_th, fill=TEXT_SECONDARY)

        spots = data["hotspots"][0]
        for r_i in range(5):
            ry = ty0 + 25 + r_i * 21
            if r_i % 2 == 1:
                draw.rectangle([tx0 + 2, ry - 1, tx0 + col_w - 2, ry + 19], fill=(20, 29, 47))
            if r_i < len(spots):
                pk = spots[r_i]
                rk_col = (253, 224, 71) if pk["rank"] == 1 else accent
                draw.text((cx_arr[0], ry + 2), f"#{pk['rank']}", font=f_td, fill=rk_col)
                draw.text((cx_arr[1], ry + 2), f"({pk['x']:5.1f}, {pk['y']:5.1f})", font=f_td, fill=TEXT_PRIMARY)
                draw.text((cx_arr[2], ry + 2), f"{pk['share_pct']:5.1f}%", font=f_td, fill=TEXT_PRIMARY)
                ar_s = "—" if pk["avg_r"] is None else f"R{pk['avg_r']:.1f}"
                draw.text((cx_arr[3], ry + 2), ar_s, font=f_td, fill=TEXT_SECONDARY)
                draw.text((cx_arr[4], ry + 2), str(pk["hits"]), font=f_td, fill=TEXT_SECONDARY)
            else:
                draw.text((cx_arr[0], ry + 2), "—", font=f_td, fill=TEXT_MUTED)

    fy = total_h - footer_h + 9
    _draw_colorbar(draw, pad, fy + 1, 200, 12, f_foot)
    draw.text(
        (pad + 230, fy + 3),
        "Yellow ring = #1 Dart peak  ·  Cyan dots R1-6, White R7-11, Yellow R12+  ·  100% CPU exact 2px rollouts",
        font=f_foot,
        fill=TEXT_SECONDARY,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.png")
    canvas.save(tmp_path, format="PNG", optimize=False)
    os.replace(tmp_path, out_path)


def _print_summary(label: str, out_path: Path, data: dict) -> None:
    print(
        f"[HEATMAP] {label} -> {out_path} | upd={data['ckpt_update']} | "
        f"games={data['games']} avgR={data['avg_round']:.1f} WR={data['wr_pct']:.1f}% | "
        f"placed D/F/A={data['n_events'][0]}/{data['n_events'][1]}/{data['n_events'][2]} | "
        f"{data['elapsed_s']:.1f}s",
        flush=True,
    )
    for s in range(3):
        tag = f" [PRIOR@R{data['prior_round'][s]}]" if data["is_prior"][s] else ""
        top3 = data["hotspots"][s][:3]
        if top3:
            s_txt = ", ".join(f"#{p['rank']}=({p['x']:.0f},{p['y']:.0f}) {p['share_pct']:.1f}%" for p in top3)
        else:
            s_txt = "none"
        print(f"  {TOWER_SHORT[s]:4s}{tag}: {s_txt}", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Render exact 2px spatial placement heatmaps on CPU")
    ap.add_argument("--ckpt", default="", help="Path to a single spatial checkpoint (.pt)")
    ap.add_argument("--out", default="", help="Output PNG path for single checkpoint")
    ap.add_argument("--label", default="", help="Display label for single checkpoint")
    ap.add_argument("--map", default="data/maps/offside.toml", help="Map TOML path")
    ap.add_argument("--bg", default="calibration/maps/offside_left.png", help="Background pitch PNG path")
    ap.add_argument("--data-dir", default="data", help="BTDB data directory")
    ap.add_argument("--games", type=int, default=18, help="Total eval games (split across Greedy/ProFarm/FAO)")
    ap.add_argument("--max-round", type=int, default=16, help="Max round per rollout game")
    ap.add_argument("--device", default="cpu", help="Compute device (default: cpu)")
    ap.add_argument("--cpu-threads", type=int, default=4, help="PyTorch CPU thread count")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for reproducible eval rollouts")
    ap.add_argument("--progression-dir", default="", help="Directory holding individual heatmap PNGs & cache")
    ap.add_argument("--progression-out", default="", help="Output PNG path for Dart progression strip")
    ap.add_argument("--ckpt-dir", default="checkpoints_spatial_offside", help="Directory to scan in --all-cycles mode")
    ap.add_argument("--all-cycles", action="store_true", help="Render any missing BC / c*.pt heatmaps and build progression strip")
    ap.add_argument("--force", action="store_true", help="Re-render even if PNG and cache already exist")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.device.lower() == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        torch.set_num_threads(max(1, args.cpu_threads))
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    bg_path = Path(args.bg)
    if not bg_path.is_absolute():
        bg_path = ROOT / bg_path
    map_path = args.map
    if not Path(map_path).is_absolute():
        map_path = str(ROOT / map_path)
    data_dir = args.data_dir
    if not Path(data_dir).is_absolute():
        data_dir = str(ROOT / data_dir)

    prog_dir = Path(args.progression_dir) if args.progression_dir else (ROOT / "replays" / "heatmaps")
    if not prog_dir.is_absolute():
        prog_dir = ROOT / prog_dir
    cache_dir = prog_dir / "cache"

    # 1. Single checkpoint render
    if args.ckpt:
        ckpt_path = Path(args.ckpt)
        if not ckpt_path.is_absolute():
            ckpt_path = ROOT / ckpt_path
        slug = _label_to_slug(args.label or ckpt_path.stem, ckpt_path)
        label = args.label or ("BC Clean" if slug == "bc" else f"Cycle {slug[1:]}" if slug.startswith("c") and slug[1:].isdigit() else ckpt_path.stem)
        out_path = Path(args.out) if args.out else (prog_dir / f"offside_{slug}_heatmap.png")
        if not out_path.is_absolute():
            out_path = ROOT / out_path

        data = collect_spatial_data(
            ckpt_path=ckpt_path,
            map_path=map_path,
            data_dir=data_dir,
            total_games=args.games,
            max_round=args.max_round,
            device=device,
            seed=args.seed,
        )
        render_single_png(data, label, bg_path, out_path)
        _save_cache(cache_dir / f"{slug}.npz", data)
        _print_summary(label, out_path, data)

    # 2. All-cycles / progression strip update
    if args.all_cycles or args.progression_out:
        ckpt_dir = Path(args.ckpt_dir)
        if not ckpt_dir.is_absolute():
            ckpt_dir = ROOT / ckpt_dir
        prog_out = Path(args.progression_out) if args.progression_out else (prog_dir / "offside_progression.png")
        if not prog_out.is_absolute():
            prog_out = ROOT / prog_out

        discovered = _discover_checkpoints(ckpt_dir)
        prog_entries: List[Tuple[str, str, dict]] = []
        for slug, label, ckpt_fp in discovered:
            ind_png = prog_dir / f"offside_{slug}_heatmap.png"
            c_fp = cache_dir / f"{slug}.npz"
            need_render = args.all_cycles and (args.force or not ind_png.exists() or not c_fp.exists())
            # Also skip re-rendering the checkpoint we just rendered above
            if args.ckpt and ckpt_fp.resolve() == (ROOT / args.ckpt if not Path(args.ckpt).is_absolute() else Path(args.ckpt)).resolve():
                need_render = False
            if need_render:
                d = collect_spatial_data(
                    ckpt_path=ckpt_fp,
                    map_path=map_path,
                    data_dir=data_dir,
                    total_games=args.games,
                    max_round=args.max_round,
                    device=device,
                    seed=args.seed,
                )
                render_single_png(d, label, bg_path, ind_png)
                _save_cache(c_fp, d)
                _print_summary(label, ind_png, d)
                prog_entries.append((slug, label, d))
            else:
                cached = _load_cache(c_fp)
                if cached is not None:
                    prog_entries.append((slug, label, cached))

        if prog_entries:
            render_progression_png(prog_entries, bg_path, prog_out)
            print(f"[PROGRESSION] Stitched {len(prog_entries)} checkpoint(s) -> {prog_out}", flush=True)


if __name__ == "__main__":
    main()
