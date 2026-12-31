"""
Unified Multi-Map Production Acceptance Suite (`scripts/eval_r14_multimap_suite.py`).

Consolidates all canonical V5 acceptance evaluations into a single modular, GPU/CPU-capable CLI
supporting:
  - One or more single V5 checkpoints (`--ckpts label=path.pt ...`, supporting BOTH `1102`-dim and
    `1103`-dim `has_ep_locked_feature=True` checkpoints, plus optional `:z` strategy suffixes).
  - True multi-checkpoint `deploy_minimax` (or Nash/QRE) ensembles (`--ensemble-json ...`) where
    each game samples an active checkpoint from the ensemble weights (exact real-world deployment
    behavior), reporting BOTH true sampled WR with exact CIs AND per-member breakdowns.

Standardized Evaluation Modules (`--suites all` or comma-separated subset):
  1. `ood9`       : Strictly held-out Part A4 OOD9 (9 maps x 50g x 2 bots GM + ProFarm = 900g;
                    full per-map table, OOD9, OOD8, OOD7, battle_river, bloon_circles, exact W-D-L,
                    Wilson + bootstrap 95% CIs; seat=P0).
  2. `dfa_ref`    : Native Rust `DfaReferenceBot` (`mode=26`) across `offside` (400g, in-pool),
                    `concrete_alley` (100g, in-pool), `water_hazard` (100g, in-pool), and strictly
                    held-out `battle_park` (100g), explicitly labeled `seat=P0`, reporting W-D-L,
                    WR% + 95% CIs, AvgR, R18+%, R20+%, Farm%, Max 2-0+, UpgFarmP1.
  3. `gauntlet`   : Offside 10-Bot Gauntlet (200g/bot = 2,000g, seat=P0), reporting macro WR%,
                    pooled WR%, worst single bot, W-D-L, AvgR, farm telemetry.
  4. `v4_heldout` : Strictly held-out 3-V4 suite (`c3_t128_fork25`, `c3_post_e2_cross_t128`,
                    `s1_stage2_unlocked`) + `baked_W` canary (400g true paired-seed mirrored each),
                    reporting W-D-L, (W+0.5D)/N, paired-by-seed 95% bootstrap CI, and seat_skew_pp.
  5. `forks`      : Held-out R16-R28 late-game forks (`offside_v2026_4_r16_28_eval.btdbarch`,
                    400g true paired-snapshot mirrored each) vs `c3_t256_fork25` (V4) AND
                    `v5_randlock_anchor` (V5 1103-dim), reporting W-D-L, (W+0.5D)/N, paired 95% CI,
                    seat_skew_pp, AvgR, R25+%, SMFC/g, GZ/g.
  Optional extra  : `ood_ext` (15 strictly unseen extended held-out maps from `HELD_OUT_EXTENDED`
                    x 50g x 2 bots, 0% overlap with `TRAIN_R14` or `POOL_RESERVE`), and `ood25`
                    (full 25-map strictly held-out `OOD25 = OOD9 + battle_park + OOD_EXT15`,
                    explicitly reporting `OOD9`, `OOD8`, `OOD7`, `battle_river`, `bloon_circles`,
                    `battle_park`, `OOD_EXT15`, and `OOD25`).

Usage examples:
  .venv/Scripts/python.exe scripts/eval_r14_multimap_suite.py \\
    --ckpts r12_s2=checkpoints_r12_qre_psro/psro/v5_psro_g1_s2/latest.pt \\
    --ensemble-json logs/r12_qre_psro/psro/payoff_gen1_post_main_deploy_minimax.json \\
    --ensemble-label deploy_minimax \\
    --suites all --out-json logs/r14/acceptance.json --out-md logs/r14/acceptance.md
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import datetime as _dt
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.cand_map_summary import build_cand_map_summary
from rl.map_partitions import (
    HELD_OUT_BP,
    HELD_OUT_BP_SET,
    HELD_OUT_EXTENDED,
    HELD_OUT_EXTENDED_SET,
    HELD_OUT_OOD7,
    HELD_OUT_OOD7_SET,
    HELD_OUT_OOD8,
    HELD_OUT_OOD8_SET,
    HELD_OUT_OOD9,
    HELD_OUT_OOD9_SET,
    HOME_MAP,
    OOD25,
    TRAIN_R14,
    resolve_map_paths,
)
from rl.train_spatial import (
    SPATIAL_NUM_TYPES,
    V4_OBS_DIM,
    act_spatial_batch,
    apply_sim2real_obs_mask as apply_v4_sim2real,
    build_sim2real_obs_mask as build_v4_sim2real_mask,
    load_spatial_model,
)
from rl.train_v5 import (
    NUM_TOWER_SLOTS,
    OWN_TOWERS_END,
    OWN_TOWERS_START,
    SPATIAL_WORDS,
    TOWER_FEAT_DIM,
    V5_ACTION_NAMES,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    act_v5_batch,
    apply_sim2real_obs_mask as apply_v5_sim2real,
    build_sim2real_obs_mask as build_v5_sim2real_mask,
    make_strategy_z_tensor,
    v5_obs_to_v4_obs,
)
from scripts.build_fork_archive import load_fork_archive
from scripts.eval_v5_scoreboard import (
    BOT_MODE_REGISTRY,
    DEFAULT_BOT_POOL,
    _V5OracleSingleGraphRunner,
    _compute_live_oracle_bits_from_obs,
    _decode_bf16_u16_to_f32,
    _load_v5_for_eval,
    _oracle_actions_to_resunet_coords,
    _pin_np,
    parse_ckpt_z_spec,
    two_proportion_z,
    wilson_ci,
)


# =============================================================================
# Canonical Benchmark Definitions
# =============================================================================

DEFAULT_SUITES: Tuple[str, ...] = ("ood9", "dfa_ref", "gauntlet", "v4_heldout", "forks")
ALL_VALID_SUITES: Tuple[str, ...] = DEFAULT_SUITES + ("ood_ext", "ood25", "train_r14")

OFFSIDE_MAP = resolve_map_paths([HOME_MAP])[0]
DEFAULT_FORK_ARCHIVE = "data/fork_archives/offside_v2026_4_r16_28_eval.btdbarch"
DEFAULT_FORK_V4_CKPT = "checkpoints_phase2_c3/c3_t256_fork25/spatial_latest.pt"
DEFAULT_FORK_V5_CKPT = "checkpoints_v5_nash_psro_r8/v5_randlock_anchor/latest.pt"


def _build_map_entries(slugs: Sequence[str], category: str) -> List[Dict[str, Any]]:
    """Build canonical `{slug, path, category}` map entries directly from `rl.map_partitions`."""
    paths = resolve_map_paths(slugs)
    return [
        {"slug": str(slug), "path": str(path), "category": str(category)}
        for slug, path in zip(slugs, paths)
    ]


# Strictly held-out Part A4 OOD9 (9 maps, sourced directly from rl.map_partitions)
OOD9_MAPS: List[Dict[str, Any]] = _build_map_entries(HELD_OUT_OOD9, "held_out_ood9")

# Strictly held-out Battle Park (1 map, sourced directly from rl.map_partitions)
OOD_BP_MAPS: List[Dict[str, Any]] = _build_map_entries(HELD_OUT_BP, "held_out_bp")

# Strictly unseen extended held-out maps (15 maps, 0% overlap with TRAIN_R14 or POOL_RESERVE)
OOD_EXT_MAPS: List[Dict[str, Any]] = _build_map_entries(HELD_OUT_EXTENDED, "held_out_extended")

# Full 25-map strictly held-out OOD25 benchmark (HELD_OUT_OOD9 + HELD_OUT_BP + HELD_OUT_EXTENDED)
OOD25_MAPS: List[Dict[str, Any]] = _build_map_entries(OOD25, "held_out_ood25")

# Canonical 16-map in-pool TRAIN_R14 suite (sourced directly from rl.map_partitions)
TRAIN_R14_MAPS: List[Dict[str, Any]] = _build_map_entries(TRAIN_R14, "train_r14")

OOD_BOTS: List[Tuple[str, int]] = [
    ("Grandmaster", 21),
    ("ProFarm", 5),
]

DFA_REF_MAPS: List[Dict[str, Any]] = [
    {"slug": HOME_MAP, "path": resolve_map_paths([HOME_MAP])[0], "in_pool": True, "default_games": 400},
    {"slug": "concrete_alley", "path": resolve_map_paths(["concrete_alley"])[0], "in_pool": True, "default_games": 100},
    {"slug": "water_hazard", "path": resolve_map_paths(["water_hazard"])[0], "in_pool": True, "default_games": 100},
    {"slug": HELD_OUT_BP[0], "path": resolve_map_paths(HELD_OUT_BP)[0], "in_pool": False, "default_games": 100},
]

DEFAULT_V4_HELDOUT: List[Dict[str, Any]] = [
    {
        "label": "c3_t128_fork25",
        "path": "checkpoints_phase2_c3/c3_t128_fork25/spatial_latest.pt",
        "is_canary": False,
    },
    {
        "label": "c3_post_e2_cross_t128",
        "path": "checkpoints_phase2_c3/c3_post_e2_cross_t128/spatial_latest.pt",
        "is_canary": False,
    },
    {
        "label": "s1_stage2_unlocked",
        "path": "checkpoints_v4_rushlock/s1_stage2_unlocked/spatial_latest.pt",
        "is_canary": False,
    },
    {
        "label": "baked_W",
        "path": "checkpoints_step0/v4_bc_weighted_baked.pt",
        "is_canary": True,
    },
]

ACT_UPGRADE_P1 = 6
ACT_ABILITY = 16


# =============================================================================
# Logging & Statistical Utilities
# =============================================================================

def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    print(f"[{_utc_now()}][R14-Eval] {msg}", file=sys.stderr, flush=True)


def _resolve_repo_path(raw: str, fallback_dir: Optional[Path] = None) -> Path:
    p = Path(raw)
    if p.is_absolute() and p.exists():
        return p
    cand_cwd = Path.cwd() / p
    if cand_cwd.exists():
        return cand_cwd
    cand_repo = REPO_ROOT / p
    if cand_repo.exists():
        return cand_repo
    if fallback_dir is not None:
        cand_fb = fallback_dir / p
        if cand_fb.exists():
            return cand_fb
        cand_fb_name = fallback_dir / p.name
        if cand_fb_name.exists():
            return cand_fb_name
    return cand_repo


def bootstrap_ci_1d(
    scores: Sequence[float],
    n_boot: int = 5000,
    seed: int = 202614,
) -> Tuple[float, float]:
    """Non-parametric percentile bootstrap 95% CI over scalar per-game scores in [0, 1]."""
    arr = np.asarray(scores, dtype=np.float64)
    n = arr.size
    if n == 0:
        return 0.0, 1.0
    if n == 1:
        v = float(arr[0])
        return v, v
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def paired_bootstrap_ci(
    p0_scores: Sequence[float],
    p1_scores: Sequence[float],
    n_boot: int = 5000,
    seed: int = 202614,
) -> Tuple[float, float, int]:
    """
    Paired-by-seed / paired-by-snapshot 95% bootstrap CI over mirrored game scores.
    Each pair k combines `0.5 * (p0_scores[k] + p1_scores[k])` on the exact same seed/snapshot.
    """
    s0 = np.asarray(p0_scores, dtype=np.float64)
    s1 = np.asarray(p1_scores, dtype=np.float64)
    n = min(s0.size, s1.size)
    if n == 0:
        return 0.0, 1.0, 0
    pair_means = 0.5 * (s0[:n] + s1[:n])
    if n == 1:
        v = float(pair_means[0])
        return v, v, 1
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = pair_means[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(lo), float(hi), int(n)


def summarize_wdl_scores(
    outcomes: Sequence[int],
    *,
    n_boot: int = 5000,
    boot_seed: int = 202614,
) -> Dict[str, Any]:
    """Summarizes outcomes (+1 win, 0 draw, -1 loss) with Wilson + bootstrap 95% CIs."""
    arr = np.asarray(outcomes, dtype=np.int32)
    wins = int((arr > 0).sum())
    draws = int((arr == 0).sum())
    losses = int((arr < 0).sum())
    n = wins + draws + losses
    scores = np.where(arr > 0, 1.0, np.where(arr < 0, 0.0, 0.5))
    wr, w_lo, w_hi = wilson_ci(wins + 0.5 * draws, n)
    b_lo, b_hi = bootstrap_ci_1d(scores, n_boot=n_boot, seed=boot_seed)
    return {
        "games": int(n),
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "wdl": f"{wins}-{draws}-{losses}",
        "wr_pct": round(100.0 * wr, 2),
        "wilson_ci95_pct": [round(100.0 * w_lo, 2), round(100.0 * w_hi, 2)],
        "boot_ci95_pct": [round(100.0 * b_lo, 2), round(100.0 * b_hi, 2)],
    }


def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    return (arr_u16.astype(np.uint32) << 16).view(np.float32)


# =============================================================================
# Unified Single-Checkpoint & True-Sampled Ensemble Abstraction
# =============================================================================

@dataclasses.dataclass
class PolicyMember:
    name: str
    weight: float
    model: Any
    meta: Dict[str, Any]


@dataclasses.dataclass
class PolicySubject:
    label: str
    is_ensemble: bool
    members: List[PolicyMember]
    ensemble_source: Optional[str] = None
    ensemble_view: Optional[str] = None
    eff_support: float = 1.0

    @property
    def weights_np(self) -> np.ndarray:
        w = np.asarray([m.weight for m in self.members], dtype=np.float64)
        s = float(w.sum())
        return (w / s) if s > 0.0 else np.full((len(self.members),), 1.0 / max(len(self.members), 1))

    @property
    def all_disable_reserve(self) -> bool:
        return all(bool(m.meta.get("disable_reserve", False)) for m in self.members)

    @property
    def all_wait1_only(self) -> bool:
        return all(bool(m.meta.get("wait1_only", False)) for m in self.members)

    @property
    def env_place_mode(self) -> str:
        arches = {str(m.meta.get("spatial_arch", "oracle_ptr")) for m in self.members}
        return "oracle_ptr" if arches == {"oracle_ptr"} else "resunet_micro"

    def sample_member_indices(self, n_games: int, rng: np.random.Generator) -> np.ndarray:
        if len(self.members) == 1:
            return np.zeros((int(n_games),), dtype=np.int32)
        return rng.choice(len(self.members), size=int(n_games), replace=True, p=self.weights_np).astype(np.int32)

    def to_meta_dict(self) -> Dict[str, Any]:
        if not self.is_ensemble:
            m = self.members[0]
            return {
                "label": self.label,
                "is_ensemble": False,
                "eff_support": 1.0,
                **m.meta,
            }
        return {
            "label": self.label,
            "is_ensemble": True,
            "ensemble_source": self.ensemble_source,
            "ensemble_view": self.ensemble_view,
            "eff_support": round(float(self.eff_support), 4),
            "num_active_members": len(self.members),
            "members": [
                {
                    "name": m.name,
                    "weight": round(float(m.weight), 6),
                    "weight_pct": round(100.0 * float(m.weight), 2),
                    "path": m.meta["path"],
                    "obs_dim": int(m.meta["obs_dim"]),
                    "has_ep_locked_feature": bool(m.meta["has_ep_locked_feature"]),
                    "spatial_arch": str(m.meta["spatial_arch"]),
                    "update": int(m.meta["update"]),
                    "strategy_z": str(m.meta.get("strategy_z", "")),
                    "disable_reserve": bool(m.meta.get("disable_reserve", False)),
                }
                for m in self.members
            ],
        }


def summarize_ensemble_members(
    subject: PolicySubject,
    member_indices: Sequence[int],
    outcomes: Sequence[int],
    *,
    rounds: Optional[Sequence[int]] = None,
    extra_per_game: Optional[Mapping[str, Sequence[float]]] = None,
) -> Optional[Dict[str, Any]]:
    """Builds exact per-member breakdown for an ensemble run (returns None for single ckpts)."""
    if not subject.is_ensemble:
        return None
    m_arr = np.asarray(member_indices, dtype=np.int32)
    o_arr = np.asarray(outcomes, dtype=np.int32)
    r_arr = np.asarray(rounds, dtype=np.float64) if rounds is not None else None
    n_tot = int(m_arr.size)
    out: Dict[str, Any] = {}
    weighted_exp_num = 0.0
    weighted_exp_den = 0.0
    for idx, mem in enumerate(subject.members):
        sel = np.flatnonzero(m_arr == idx)
        cnt = int(sel.size)
        if cnt > 0:
            sub_o = o_arr[sel]
            w = int((sub_o > 0).sum())
            d = int((sub_o == 0).sum())
            l = int((sub_o < 0).sum())
            wr, lo, hi = wilson_ci(w + 0.5 * d, cnt)
            rec: Dict[str, Any] = {
                "target_weight": round(float(mem.weight), 6),
                "empirical_weight": round(cnt / max(n_tot, 1), 6),
                "sampled_games": cnt,
                "wins": w,
                "draws": d,
                "losses": l,
                "wdl": f"{w}-{d}-{l}",
                "wr_pct": round(100.0 * wr, 2),
                "wilson_ci95_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
            }
            if r_arr is not None and r_arr.size == n_tot:
                rec["avg_round"] = round(float(r_arr[sel].mean()), 2)
            if extra_per_game:
                for ek, ev in extra_per_game.items():
                    ev_arr = np.asarray(ev, dtype=np.float64)
                    if ev_arr.size == n_tot:
                        rec[ek] = round(float(ev_arr[sel].mean()), 3)
            weighted_exp_num += float(mem.weight) * wr
            weighted_exp_den += float(mem.weight)
        else:
            rec = {
                "target_weight": round(float(mem.weight), 6),
                "empirical_weight": 0.0,
                "sampled_games": 0,
                "wins": 0,
                "draws": 0,
                "losses": 0,
                "wdl": "0-0-0",
                "wr_pct": None,
                "wilson_ci95_pct": None,
            }
        out[mem.name] = rec
    if weighted_exp_den > 0.0:
        out["_theoretical_weighted_wr_pct"] = round(100.0 * (weighted_exp_num / weighted_exp_den), 2)
    return out


class SubjectBatchContext:
    """
    Holds pre-encoded map spatial/oracle tables and executes batched inference for a
    `PolicySubject` (either 1 single checkpoint or a K-member game-sampled ensemble)
    across any `VecOffsideEnv` batch, transparently supporting:
      - `obs_dim = 1102` AND `obs_dim = 1103` (`has_ep_locked_feature=True`, unlocked `0.0`)
      - Heterogeneous per-member `disable_reserve`, `wait1_only`, `forbid_farm`, `strategy_z`
      - Same-arch (`oracle_ptr` or `resunet_micro`) AND mixed-arch ensembles!
    """

    def __init__(
        self,
        subject: PolicySubject,
        env: btdb_env.VecOffsideEnv,
        env_place_mode: str,
        device: torch.device,
        amp_dtype: torch.dtype,
        bit_masks_64: torch.Tensor,
        bit_masks_24: torch.Tensor,
        bit_masks_16: torch.Tensor,
    ) -> None:
        self.subject = subject
        self.env_place_mode = env_place_mode
        self.device = device
        self.amp_dtype = amp_dtype
        self.bit_masks_64 = bit_masks_64
        self.bit_masks_24 = bit_masks_24
        self.bit_masks_16 = bit_masks_16

        need_oracle = any(m.model.spatial_arch == "oracle_ptr" for m in subject.members)
        need_resunet = any(m.model.spatial_arch == "resunet_micro" for m in subject.members)

        self.cand_feats_g: Optional[torch.Tensor] = None
        self.cand_xy_g: Optional[torch.Tensor] = None
        self.cand_xy_np: Optional[np.ndarray] = None
        self.map_summaries_g: Optional[torch.Tensor] = None
        self.oracle_keys: List[Optional[torch.Tensor]] = []
        self.static_grids: List[Optional[torch.Tensor]] = []

        with torch.no_grad():
            if need_oracle:
                cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
                self.cand_xy_np = cxy_np
                self.cand_feats_g = torch.from_numpy(cf_np).to(device, dtype=amp_dtype)
                self.cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)
                self.map_summaries_g = build_cand_map_summary(self.cand_feats_g).to(
                    device=self.device, dtype=self.amp_dtype
                )
            sp_tab = (
                torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
                if need_resunet
                else None
            )
            for mem in subject.members:
                if mem.model.spatial_arch == "oracle_ptr":
                    self.oracle_keys.append(mem.model.encode_oracle_static_keys(self.cand_feats_g))
                    self.static_grids.append(None)
                else:
                    self.oracle_keys.append(None)
                    self.static_grids.append(mem.model.build_static_map_grid(sp_tab))

    def init_batch_state(self, slot_member_idx: np.ndarray) -> Dict[str, Any]:
        """Initializes per-member GRU hidden states and strategy-z tensors for a batch."""
        B = int(slot_member_idx.shape[0])
        state: Dict[str, Any] = {
            "B": B,
            "slot_member_idx": slot_member_idx.astype(np.int32, copy=True),
            "groups": [],
        }
        for m_idx, mem in enumerate(self.subject.members):
            slots_np = np.flatnonzero(slot_member_idx == m_idx).astype(np.int64)
            if slots_np.size == 0:
                continue
            slots_g = torch.from_numpy(slots_np).to(self.device)
            bm = int(slots_np.size)
            h_m = mem.model.init_hidden(bm, self.device, dtype=self.amp_dtype)
            strat_z = str(mem.meta.get("strategy_z", ""))
            z_gpu = (
                make_strategy_z_tensor(
                    strat_z, bm, int(getattr(mem.model, "z_dim", 0)), self.device, self.amp_dtype
                )
                if strat_z
                else None
            )
            state["groups"].append(
                {
                    "m_idx": m_idx,
                    "mem": mem,
                    "slots_np": slots_np,
                    "slots_g": slots_g,
                    "full_batch": bool(bm == B),
                    "h": h_m,
                    "z_gpu": z_gpu,
                }
            )
        return state

    def reset_done_hidden(self, state: Dict[str, Any], done_mask_np: np.ndarray) -> None:
        if not done_mask_np.any():
            return
        for grp in state["groups"]:
            if grp["full_batch"]:
                d_g = torch.from_numpy(done_mask_np).to(self.device)
                grp["h"][:, d_g, :] = 0.0
            else:
                sub_done = done_mask_np[grp["slots_np"]]
                if sub_done.any():
                    d_g = torch.from_numpy(sub_done).to(self.device)
                    grp["h"][:, d_g, :] = 0.0

    @torch.no_grad()
    def act(
        self,
        state: Dict[str, Any],
        env: btdb_env.VecOffsideEnv,
        player_idx: int,
        obs_priv_g: torch.Tensor,
        obs_act_g: torch.Tensor,
        tm_g: torch.Tensor,
        pm_g: torch.Tensor,
        pb_g: torch.Tensor,
        mi_g: torch.Tensor,
        mids_np: np.ndarray,
        aw_bool_np: np.ndarray,
        aw_g: torch.Tensor,
        greedy: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Runs one batched Semi-MDP step for all active members and returns `(at, arg1, arg2)`."""
        B = state["B"]
        if len(state["groups"]) == 1 and state["groups"][0]["full_batch"]:
            grp = state["groups"][0]
            at_np, a1_np, a2_np = self._act_group(
                grp, env, player_idx, obs_priv_g, obs_act_g, tm_g, pm_g, pb_g, mi_g, mids_np, aw_bool_np, aw_g, greedy
            )
            return at_np, a1_np, a2_np

        at_out = np.zeros((B,), dtype=np.int64)
        a1_out = np.zeros((B,), dtype=np.int64)
        a2_out = np.zeros((B,), dtype=np.int64)

        for grp in state["groups"]:
            s_np = grp["slots_np"]
            s_g = grp["slots_g"]
            at_s, a1_s, a2_s = self._act_group(
                grp,
                env,
                player_idx,
                obs_priv_g.index_select(0, s_g),
                obs_act_g.index_select(0, s_g),
                tm_g.index_select(0, s_g),
                pm_g.index_select(0, s_g),
                pb_g.index_select(0, s_g),
                mi_g.index_select(0, s_g),
                mids_np[s_np],
                aw_bool_np[s_np],
                aw_g.index_select(0, s_g),
                greedy,
            )
            at_out[s_np] = at_s
            a1_out[s_np] = a1_s
            a2_out[s_np] = a2_s
        return at_out, a1_out, a2_out

    def _act_group(
        self,
        grp: Dict[str, Any],
        env: btdb_env.VecOffsideEnv,
        player_idx: int,
        obs_priv_sub: torch.Tensor,
        obs_act_sub: torch.Tensor,
        tm_sub: torch.Tensor,
        pm_sub: torch.Tensor,
        pb_sub: torch.Tensor,
        mi_sub: torch.Tensor,
        mids_sub_np: np.ndarray,
        aw_sub_np: np.ndarray,
        aw_sub_g: torch.Tensor,
        greedy: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        m_idx = grp["m_idx"]
        mem: PolicyMember = grp["mem"]
        meta = mem.meta
        arch = mem.model.spatial_arch

        tm_use = tm_sub
        need_clone = (
            bool(meta.get("forbid_farm", False))
            or bool(meta.get("disable_reserve", False))
            or bool(meta.get("wait1_only", False))
            or (self.env_place_mode == "resunet_micro" and arch == "oracle_ptr")
        )
        if need_clone:
            tm_use = tm_sub.clone()
        if meta.get("forbid_farm", False):
            tm_use[:, 4] = False
            tm_use[:, 21] = False
        if meta.get("disable_reserve", False):
            tm_use[:, 18:24] = False
        if meta.get("wait1_only", False):
            tm_use[:, 1:3] = False

        pb_use = pb_sub
        convert_oracle = False
        if self.env_place_mode == "resunet_micro" and arch == "oracle_ptr":
            pb_use, has_any = _compute_live_oracle_bits_from_obs(
                obs_priv_sub, mi_sub, self.cand_feats_g, self.cand_xy_g, pb_sub, self.bit_masks_64
            )
            tm_use[:, 3:6] = tm_use[:, 3:6] & has_any
            convert_oracle = True

        env_idx_arg = None if grp["full_batch"] else grp["slots_np"]
        out = act_v5_batch(
            model=mem.model,
            env=env,
            player_idx=player_idx,
            env_indices_np=env_idx_arg,
            obs_actor_gpu=obs_act_sub,
            obs_priv_gpu=None,
            tmask_gpu=tm_use,
            pmask_gpu=pm_sub,
            place_bits_gpu=pb_use,
            map_ids_gpu=mi_sub,
            awake_mask_gpu=aw_sub_g,
            awake_mask_cpu=aw_sub_np,
            h=grp["h"],
            hc=None,
            bit_masks_64=self.bit_masks_64,
            bit_masks_24=self.bit_masks_24,
            bit_masks_16=self.bit_masks_16,
            oracle_static_keys=self.oracle_keys[m_idx],
            oracle_cand_xy=self.cand_xy_g,
            static_map_grid=self.static_grids[m_idx],
            z_gpu=grp["z_gpu"],
            greedy=greedy,
            compute_logp=False,
            amp_dtype=self.amp_dtype,
            map_summaries=self.map_summaries_g,
        )
        grp["h"] = out["h"]
        at_np = out["at_np"]
        a1_np = out["arg1_np"]
        a2_np = out["arg2_np"]
        if convert_oracle and self.cand_xy_np is not None:
            a1_np, a2_np = _oracle_actions_to_resunet_coords(at_np, a1_np, a2_np, mids_sub_np, self.cand_xy_np)
        return at_np, a1_np, a2_np


# =============================================================================
# Checkpoint & Ensemble Loaders
# =============================================================================

def parse_labeled_ckpt_spec(raw: str, default_z: str = "") -> Tuple[str, Path, str]:
    """
    Parses either `label=path.pt[:z]` or bare `path.pt[:z]`.
    Windows drive letters (e.g. `C:\\dir\\ckpt.pt`) are preserved cleanly.
    """
    s = raw.strip()
    custom_label = ""
    if "=" in s:
        cand_label, rest = s.split("=", 1)
        if cand_label.strip() and rest.strip() and "\\" not in cand_label and "/" not in cand_label:
            custom_label = cand_label.strip()
            s = rest.strip()
    p_raw, z_role = parse_ckpt_z_spec(s, default_z=default_z)
    p = _resolve_repo_path(str(p_raw))
    if not custom_label:
        base = p.stem if p.stem not in ("latest", "spatial_latest") else f"{p.parent.name}"
        custom_label = f"{base}:{z_role}" if z_role else base
    return custom_label, p, z_role


def load_ensemble_from_payoff_json(
    json_path: Path,
    *,
    label: str,
    view: str,
    min_weight: float,
    device: torch.device,
    amp_dtype: torch.dtype,
    expected_sim_hash: str,
    allow_hash_mismatch: bool,
    model_cache: Dict[str, Tuple[Any, Dict[str, Any]]],
    default_z: str = "",
) -> PolicySubject:
    """
    Loads a true multi-checkpoint ensemble from `payoff_*_deploy_minimax.json` (or any
    `v5_nash_payoff_v1` / custom weights JSON), resolving every positive-weight member checkpoint.
    """
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    meta_block = raw.get("meta") or {}
    h2h_block = raw.get("h2h") or {}

    weights_map: Optional[Mapping[str, Any]] = None
    resolved_view = view
    if view == "deploy_minimax" or (view == "auto" and isinstance(meta_block.get("deploy_minimax"), Mapping)):
        dm = meta_block.get("deploy_minimax") or {}
        if isinstance(dm.get("weights"), Mapping):
            weights_map = dm["weights"]
            resolved_view = "deploy_minimax"
    if weights_map is None and (view in ("auto", "nash")):
        nash_b = h2h_block.get("nash") or {}
        if isinstance(nash_b.get("weights"), Mapping):
            weights_map = nash_b["weights"]
            resolved_view = str(meta_block.get("view") or nash_b.get("solver") or "nash")
    if weights_map is None and isinstance(raw.get("weights"), Mapping):
        weights_map = raw["weights"]
        resolved_view = "custom_weights"
    if not weights_map:
        raise ValueError(f"Could not locate ensemble weights in {json_path} (view={view!r})")

    # Build name -> checkpoint path lookup from meta.paths and checkpoints[].meta
    paths_lookup: Dict[str, str] = {}
    if isinstance(meta_block.get("paths"), Mapping):
        for k, v in meta_block["paths"].items():
            if v:
                paths_lookup[str(k)] = str(v)
    for ck_entry in raw.get("checkpoints") or []:
        cm = ck_entry.get("meta") or {}
        lb = str(cm.get("label", "")).strip()
        pt = str(cm.get("path", "")).strip()
        if lb and pt and lb not in paths_lookup:
            paths_lookup[lb] = pt
    if isinstance(raw.get("paths"), Mapping):
        for k, v in raw["paths"].items():
            if v and str(k) not in paths_lookup:
                paths_lookup[str(k)] = str(v)

    active_raw: List[Tuple[str, float, Path, str]] = []
    for name, w_val in weights_map.items():
        w_f = float(w_val)
        if w_f < float(min_weight):
            continue
        p_str = paths_lookup.get(str(name), "")
        if not p_str:
            raise FileNotFoundError(
                f"Ensemble member '{name}' has weight {w_f:.6f} > 0 in {json_path}, "
                f"but no checkpoint path was found in meta.paths or checkpoints[]."
            )
        p_spec, z_role = parse_ckpt_z_spec(p_str, default_z=default_z)
        resolved = _resolve_repo_path(str(p_spec), fallback_dir=json_path.parent)
        if not resolved.exists():
            raise FileNotFoundError(
                f"Ensemble member '{name}' checkpoint not found: {resolved} (from '{p_str}' in {json_path})"
            )
        active_raw.append((str(name), w_f, resolved, z_role))

    if not active_raw:
        raise ValueError(f"Ensemble {json_path} has zero active members above min_weight={min_weight}.")

    total_w = sum(x[1] for x in active_raw)
    members: List[PolicyMember] = []
    for name, w_f, resolved, z_role in active_raw:
        norm_w = w_f / total_w
        cache_key = f"{resolved.resolve()}|{z_role}"
        if cache_key in model_cache:
            model, meta = model_cache[cache_key]
            meta = dict(meta)
        else:
            model, meta = _load_v5_for_eval(
                resolved,
                device,
                amp_dtype,
                strategy_z=z_role,
                expected_sim_hash=expected_sim_hash,
                allow_hash_mismatch=allow_hash_mismatch,
            )
            model_cache[cache_key] = (model, meta)
            meta = dict(meta)
        meta["label"] = name
        members.append(PolicyMember(name=name, weight=norm_w, model=model, meta=meta))

    w_vec = np.asarray([m.weight for m in members], dtype=np.float64)
    eff_sup = float(1.0 / np.sum(np.square(w_vec)))
    return PolicySubject(
        label=label,
        is_ensemble=True,
        members=members,
        ensemble_source=str(json_path),
        ensemble_view=resolved_view,
        eff_support=eff_sup,
    )


# =============================================================================
# Core Vectorized Evaluators (Bot P0, Mirrored V4 H2H, Mirrored Forks)
# =============================================================================

_U64_MASK = 0xFFFFFFFFFFFFFFFF


def _vec_slot_seed(env_seed: int, slot_idx: int) -> int:
    """
    Exact Python mirror of `VecOffsideEnv` per-slot SplitMix64 seed derivation
    (`crates/btdb-py/src/lib.rs`, `VecOffsideEnv::new` / `set_seed`).
    """
    s = int(env_seed) & _U64_MASK
    idx = int(slot_idx) & _U64_MASK
    if s == 0:
        return (idx + 1) & _U64_MASK
    z = ((s * 0x9E3779B97F4A7C15) + (idx + 1)) & _U64_MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    return (z ^ (z >> 31)) & _U64_MASK


def _decode_own_tower_telemetry_cpu(
    obs_np: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Zero-GPU-sync CPU decode of own-tower type flags and upgrade tiers from bf16-encoded `obs_np`.
    Bit-exact with GPU `obs_priv_g[:, OWN_TOWERS_START:OWN_TOWERS_END].float().cpu().numpy()`.
    """
    eff_batch = int(obs_np.shape[0])
    tw_u16 = obs_np[:, OWN_TOWERS_START:OWN_TOWERS_END].reshape(eff_batch, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
    present_np = _decode_bf16_u16_to_f32(tw_u16[..., 0]) > 0.5
    cur_is_dart = present_np & (_decode_bf16_u16_to_f32(tw_u16[..., 1]) > 0.5)
    cur_is_farm = present_np & (_decode_bf16_u16_to_f32(tw_u16[..., 2]) > 0.5)
    cur_is_ace = present_np & (_decode_bf16_u16_to_f32(tw_u16[..., 3]) > 0.5)
    cur_p1 = np.rint(_decode_bf16_u16_to_f32(tw_u16[..., 6]) * 4.0).astype(np.int32)
    cur_p2 = np.rint(_decode_bf16_u16_to_f32(tw_u16[..., 7]) * 4.0).astype(np.int32)
    return cur_is_dart, cur_is_farm, cur_is_ace, cur_p1, cur_p2


def _maybe_build_single_oracle_graph_runner(
    subject: PolicySubject,
    ctx: SubjectBatchContext,
    *,
    batch_size: int,
    place_mode: str,
    use_cuda_graph: bool,
    device: torch.device,
    amp_dtype: torch.dtype,
    sim2real_mask: Optional[torch.Tensor],
    greedy: bool,
) -> Optional[_V5OracleSingleGraphRunner]:
    """
    Builds a static CUDA Graph runner for single-member `oracle_ptr` subjects on CUDA,
    falling back gracefully to eager inference on CPU, ensembles, `resunet_micro`, or `RuntimeError`.
    """
    if (
        not bool(use_cuda_graph)
        or device.type != "cuda"
        or place_mode != "oracle_ptr"
        or subject.is_ensemble
        or len(subject.members) != 1
    ):
        return None
    mem = subject.members[0]
    if getattr(mem.model, "spatial_arch", "") != "oracle_ptr":
        return None
    strat_z = str(mem.meta.get("strategy_z", ""))
    z_gpu = (
        make_strategy_z_tensor(
            strat_z, int(batch_size), int(getattr(mem.model, "z_dim", 0)), device, amp_dtype
        )
        if strat_z
        else None
    )
    try:
        return _V5OracleSingleGraphRunner(
            mem.model,
            batch_size=int(batch_size),
            device=device,
            amp_dtype=amp_dtype,
            sim2real_mask=sim2real_mask,
            oracle_static_keys=ctx.oracle_keys[0],
            oracle_cand_xy=ctx.cand_xy_g,
            map_summaries=ctx.map_summaries_g,
            bit_masks_64=ctx.bit_masks_64,
            bit_masks_24=ctx.bit_masks_24,
            z_gpu=z_gpu,
            greedy=bool(greedy),
            forbid_farm=bool(mem.meta.get("forbid_farm", False)),
            disable_reserve=bool(mem.meta.get("disable_reserve", False)),
            wait1_only=bool(mem.meta.get("wait1_only", False)),
            track_r14_pf_prob=False,
        )
    except RuntimeError as exc:
        _log(f"[WARN] CUDA Graph capture failed ({exc}); falling back to eager inference.")
        return None


def _summarize_single_map_bot_result(
    subject: PolicySubject,
    *,
    bot_mode: int,
    seed: int,
    n_boot: int,
    outcomes: np.ndarray,
    rounds: np.ndarray,
    all_member_idx: np.ndarray,
    max_farms: np.ndarray,
    max_20: np.ndarray,
    peak_30_plus: np.ndarray,
    peak_42_brf: np.ndarray,
    brf_40_plus: np.ndarray,
    has_ace: np.ndarray,
    gz_per_g_arr: np.ndarray,
    smfc_per_g_arr: np.ndarray,
    upg_farm_p1: np.ndarray,
) -> Dict[str, Any]:
    """Builds the canonical per-map bot summary dictionary + `_raw_*` telemetry arrays."""
    base = summarize_wdl_scores(outcomes, n_boot=n_boot, boot_seed=int(seed) + int(bot_mode) * 31)
    r_f = rounds.astype(np.float64)
    out: Dict[str, Any] = {
        "seat": "P0",
        **base,
        "avg_round": round(float(r_f.mean()) if r_f.size > 0 else 0.0, 2),
        "r18_pct": round(100.0 * float((r_f >= 18.0).mean()) if r_f.size > 0 else 0.0, 2),
        "r20_pct": round(100.0 * float((r_f >= 20.0).mean()) if r_f.size > 0 else 0.0, 2),
        "r25_pct": round(100.0 * float((r_f >= 25.0).mean()) if r_f.size > 0 else 0.0, 2),
        "farm_pct": round(100.0 * float((max_farms >= 1).mean()) if max_farms.size > 0 else 0.0, 2),
        "max_farms": round(float(max_farms.mean()) if max_farms.size > 0 else 0.0, 3),
        "max_20": round(float(max_20.mean()) if max_20.size > 0 else 0.0, 3),
        "peak_30_plus": round(float(peak_30_plus.mean()) if peak_30_plus.size > 0 else 0.0, 3),
        "peak_42_brf": round(float(peak_42_brf.mean()) if peak_42_brf.size > 0 else 0.0, 3),
        "brf_40_plus": round(float(brf_40_plus.mean()) if brf_40_plus.size > 0 else 0.0, 3),
        "ace_pct": round(100.0 * float(has_ace.mean()) if has_ace.size > 0 else 0.0, 2),
        "gz_per_game": round(float(gz_per_g_arr.mean()) if gz_per_g_arr.size > 0 else 0.0, 3),
        "smfc_per_game": round(float(smfc_per_g_arr.mean()) if smfc_per_g_arr.size > 0 else 0.0, 3),
        "upg_farm_p1": round(float(upg_farm_p1.mean()) if upg_farm_p1.size > 0 else 0.0, 3),
        "_raw_outcomes": outcomes,
        "_raw_rounds": rounds,
        "_raw_member_idx": all_member_idx,
        "_raw_max_farms": max_farms,
        "_raw_max_20": max_20,
        "_raw_peak_30_plus": peak_30_plus,
        "_raw_peak_42_brf": peak_42_brf,
        "_raw_brf_40_plus": brf_40_plus,
        "_raw_has_ace": has_ace,
        "_raw_gz": gz_per_g_arr,
        "_raw_smfc": smfc_per_g_arr,
        "_raw_upg_farm_p1": upg_farm_p1,
    }
    pm = summarize_ensemble_members(subject, all_member_idx, outcomes, rounds=rounds)
    if pm is not None:
        out["per_member"] = pm
    return out


@torch.no_grad()
def eval_subject_vs_bot_single_map(
    subject: PolicySubject,
    *,
    data_dir: str,
    map_path: str,
    bot_mode: int,
    n_games: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    sim2real_mask: Optional[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
    n_boot: int,
    use_cuda_graph: bool = True,
) -> Dict[str, Any]:
    """
    Runs `n_games` with `subject` as P0 vs native Rust scripted bot (`bot_mode`) as P1.
    Explicitly labeled `seat="P0"`. For ensembles, samples an active member independently per game.
    Uses zero-GPU-sync CPU bf16 tower telemetry decoding, pinned host buffers, and static CUDA Graph
    inference (`_V5OracleSingleGraphRunner`) for single-member `oracle_ptr` subjects on CUDA.
    """
    eff_batch = max(1, min(int(batch_size), int(n_games)))
    place_mode = subject.env_place_mode
    use_cuda = device.type == "cuda"
    env_seed = (int(seed) * 1000003 + int(bot_mode) * 97 + 1) & _U64_MASK
    env = btdb_env.VecOffsideEnv(
        data_dir, eff_batch, frame_skip, max_ticks, bot_mode, 0.0, False, [map_path], 0, True, False, env_seed
    )
    if subject.all_disable_reserve:
        env.set_disable_reserve(True)
    if subject.all_wait1_only:
        env.set_wait1_only(True)

    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)
    ctx = SubjectBatchContext(subject, env, place_mode, device, amp_dtype, bm64, bm24, bm16)

    obs_pin, obs_np = _pin_np((eff_batch, V5_OBS_DIM), torch.bfloat16, use_cuda, np.uint16)
    tm_pin, tm_np = _pin_np((eff_batch, V5_NUM_TYPES), torch.bool, use_cuda)
    pm_pin, pm_np = _pin_np((eff_batch, V5_NUM_PTR_TYPES), torch.int32, use_cuda, np.uint32)
    if place_mode == "oracle_ptr":
        pb_pin, cand_np = _pin_np((eff_batch, 3, 2), torch.int64, use_cuda, np.uint64)
        cb_np = None
    else:
        pb_pin, cb_np = _pin_np((eff_batch, 3, SPATIAL_WORDS), torch.int64, use_cuda, np.uint64)
        cand_np = None
    rew_np = np.empty((eff_batch,), dtype=np.float32)
    done_np = np.empty((eff_batch,), dtype=np.float32)
    rnd_np = np.empty((eff_batch,), dtype=np.int32)
    win_np = np.empty((eff_batch,), dtype=np.int32)
    aw_pin, aw_np = _pin_np((eff_batch,), torch.uint8, use_cuda)
    aw_np.fill(1)
    dt_np = np.ones((eff_batch,), dtype=np.uint8)
    mids_pin, mids_np = _pin_np((eff_batch,), torch.int64, use_cuda)
    rst_pin, rst_np = _pin_np((eff_batch,), torch.bool, use_cuda)
    rst_np.fill(False)

    cg_runner = _maybe_build_single_oracle_graph_runner(
        subject,
        ctx,
        batch_size=eff_batch,
        place_mode=place_mode,
        use_cuda_graph=use_cuda_graph,
        device=device,
        amp_dtype=amp_dtype,
        sim2real_mask=sim2real_mask,
        greedy=greedy,
    )

    rng_ens = np.random.default_rng((int(seed) ^ (int(bot_mode) * 0x9E3779B1)) & 0xFFFFFFFF)
    all_member_idx = subject.sample_member_indices(int(n_games), rng_ens)

    outcomes = np.zeros((int(n_games),), dtype=np.int32)
    rounds = np.zeros((int(n_games),), dtype=np.int32)
    max_farms = np.zeros((int(n_games),), dtype=np.int32)
    max_20 = np.zeros((int(n_games),), dtype=np.int32)
    peak_30_plus = np.zeros((int(n_games),), dtype=np.int32)
    peak_42_brf = np.zeros((int(n_games),), dtype=np.int32)
    brf_40_plus = np.zeros((int(n_games),), dtype=np.int32)
    has_ace = np.zeros((int(n_games),), dtype=np.bool_)
    gz_per_g_arr = np.zeros((int(n_games),), dtype=np.int32)
    smfc_per_g_arr = np.zeros((int(n_games),), dtype=np.int32)
    upg_farm_p1 = np.zeros((int(n_games),), dtype=np.int32)

    max_steps = (max_ticks // max(frame_skip, 1)) + 16
    cursor = 0
    while cursor < int(n_games):
        take = min(eff_batch, int(n_games) - cursor)
        slot_mem = np.zeros((eff_batch,), dtype=np.int32)
        slot_mem[:take] = all_member_idx[cursor : cursor + take]
        bstate = ctx.init_batch_state(slot_mem) if cg_runner is None else None

        env.reset_v5_into_bf16(
            obs_np,
            tm_np,
            pm_np,
            place_mode=place_mode,
            cand_bits_p0=cand_np,
            coarse_bits_p0=cb_np,
            map_ids=mids_np,
        )
        aw_np.fill(1)
        rst_np.fill(False)
        if cg_runner is not None:
            cg_runner.reset_state()

        finished = np.zeros(eff_batch, dtype=bool)
        if take < eff_batch:
            finished[take:] = True

        c_max_farms = np.zeros(eff_batch, dtype=np.int32)
        c_max_20 = np.zeros(eff_batch, dtype=np.int32)
        c_max_30 = np.zeros(eff_batch, dtype=np.int32)
        c_max_42 = np.zeros(eff_batch, dtype=np.int32)
        c_max_40 = np.zeros(eff_batch, dtype=np.int32)
        c_has_ace = np.zeros(eff_batch, dtype=bool)
        c_max_04_ace = np.zeros(eff_batch, dtype=np.int32)
        c_max_x4_dart = np.zeros(eff_batch, dtype=np.int32)
        c_gz_ab = np.zeros(eff_batch, dtype=np.int32)
        c_smfc_ab = np.zeros(eff_batch, dtype=np.int32)
        c_upg_fp1 = np.zeros(eff_batch, dtype=np.int32)
        prev_is_farm = np.zeros((eff_batch, NUM_TOWER_SLOTS), dtype=bool)
        prev_p1 = np.zeros((eff_batch, NUM_TOWER_SLOTS), dtype=np.int32)
        has_prev = np.zeros(eff_batch, dtype=bool)

        for _ in range(max_steps):
            if finished.all():
                break
            aw_bool = aw_np > 0

            # Live simultaneous farm, BRF, Ace, GZ & SMFC tracking directly from CPU obs_np (zero GPU sync!)
            cur_is_dart, cur_is_farm, cur_is_ace, cur_p1, cur_p2 = _decode_own_tower_telemetry_cpu(obs_np)
            active = ~finished
            np.maximum(c_max_farms, cur_is_farm.sum(axis=1).astype(np.int32) * active, out=c_max_farms)
            np.maximum(
                c_max_20,
                (cur_is_farm & (cur_p1 >= 2)).sum(axis=1).astype(np.int32) * active,
                out=c_max_20,
            )
            np.maximum(
                c_max_30,
                (cur_is_farm & (cur_p1 >= 3)).sum(axis=1).astype(np.int32) * active,
                out=c_max_30,
            )
            np.maximum(
                c_max_42,
                (cur_is_farm & (cur_p1 >= 4) & (cur_p2 >= 2)).sum(axis=1).astype(np.int32) * active,
                out=c_max_42,
            )
            np.maximum(
                c_max_40,
                (cur_is_farm & (cur_p1 >= 4)).sum(axis=1).astype(np.int32) * active,
                out=c_max_40,
            )
            c_has_ace |= active & cur_is_ace.any(axis=1)
            np.maximum(
                c_max_04_ace,
                (cur_is_ace & (cur_p2 >= 4)).sum(axis=1).astype(np.int32) * active,
                out=c_max_04_ace,
            )
            np.maximum(
                c_max_x4_dart,
                (cur_is_dart & (cur_p2 >= 4)).sum(axis=1).astype(np.int32) * active,
                out=c_max_x4_dart,
            )
            same_live = active & has_prev
            if same_live.any():
                s_idx = np.flatnonzero(same_live)
                delta = np.maximum(0, cur_p1[s_idx] - prev_p1[s_idx]) * (prev_is_farm[s_idx] & cur_is_farm[s_idx])
                c_upg_fp1[s_idx] += delta.sum(axis=1).astype(np.int32)
            prev_is_farm = cur_is_farm
            prev_p1 = cur_p1
            has_prev |= active

            if cg_runner is not None:
                at_np, a1_np, a2_np = cg_runner.step(
                    obs_pin, tm_pin, pm_pin, pb_pin, mids_pin, aw_pin, rst_pin
                )
            else:
                assert bstate is not None
                obs_priv_g = obs_pin.to(device, dtype=amp_dtype, non_blocking=use_cuda)
                obs_act_g = apply_v5_sim2real(obs_priv_g, sim2real_mask)
                tm_g = tm_pin.to(device, non_blocking=use_cuda)
                pm_g = pm_pin.to(device, non_blocking=use_cuda)
                pb_g = pb_pin.to(device, non_blocking=use_cuda)
                mi_g = mids_pin.to(device, non_blocking=use_cuda)
                aw_g = aw_pin.to(device, non_blocking=use_cuda) > 0
                at_np, a1_np, a2_np = ctx.act(
                    bstate,
                    env,
                    0,
                    obs_priv_g,
                    obs_act_g,
                    tm_g,
                    pm_g,
                    pb_g,
                    mi_g,
                    mids_np,
                    aw_bool,
                    aw_g,
                    greedy,
                )

            direct_u1 = np.zeros(eff_batch, dtype=np.int32)
            u1_idx = np.flatnonzero(active & aw_bool & (at_np == ACT_UPGRADE_P1))
            if u1_idx.size > 0:
                sl = np.clip(a1_np[u1_idx], 0, NUM_TOWER_SLOTS - 1)
                direct_u1[u1_idx[cur_is_farm[u1_idx, sl]]] = 1
            ab_idx = np.flatnonzero(active & aw_bool & (at_np == ACT_ABILITY))
            if ab_idx.size > 0:
                for i in ab_idx:
                    sl_ab = int(a1_np[i])
                    if 0 <= sl_ab < NUM_TOWER_SLOTS:
                        if cur_is_dart[i, sl_ab]:
                            c_smfc_ab[i] += 1
                        elif cur_is_ace[i, sl_ab]:
                            c_gz_ab[i] += 1

            env.step_v5_into_bf16(
                at_np,
                a1_np,
                a2_np,
                None,
                None,
                None,
                obs_np,
                tm_np,
                pm_np,
                rew_np,
                done_np,
                rnd_np,
                win_np,
                aw_np,
                dt_np,
                place_mode=place_mode,
                cand_bits_p0=cand_np,
                coarse_bits_p0=cb_np,
                map_ids=mids_np,
            )

            done_mask = done_np > 0.5
            if cg_runner is not None:
                rst_np[:] = done_mask
            if done_mask.any():
                just_done = done_mask & (~finished)
                for i in np.flatnonzero(just_done):
                    finished[i] = True
                    has_prev[i] = False
                    if direct_u1[i] > 0:
                        c_upg_fp1[i] += direct_u1[i]
                    g_idx = cursor + i
                    outcomes[g_idx] = int(win_np[i])
                    rounds[g_idx] = int(rnd_np[i])
                    max_farms[g_idx] = int(c_max_farms[i])
                    max_20[g_idx] = int(c_max_20[i])
                    peak_30_plus[g_idx] = int(c_max_30[i])
                    peak_42_brf[g_idx] = int(c_max_42[i])
                    brf_40_plus[g_idx] = int(c_max_40[i])
                    has_ace[g_idx] = bool(c_has_ace[i])
                    gz_per_g_arr[g_idx] = int(max(c_gz_ab[i], c_max_04_ace[i]))
                    smfc_per_g_arr[g_idx] = int(max(c_smfc_ab[i], c_max_x4_dart[i]))
                    upg_farm_p1[g_idx] = int(c_upg_fp1[i])
                if cg_runner is None:
                    assert bstate is not None
                    ctx.reset_done_hidden(bstate, done_mask)

        cursor += take

    if cg_runner is not None:
        del cg_runner

    return _summarize_single_map_bot_result(
        subject,
        bot_mode=bot_mode,
        seed=seed,
        n_boot=n_boot,
        outcomes=outcomes,
        rounds=rounds,
        all_member_idx=all_member_idx,
        max_farms=max_farms,
        max_20=max_20,
        peak_30_plus=peak_30_plus,
        peak_42_brf=peak_42_brf,
        brf_40_plus=brf_40_plus,
        has_ace=has_ace,
        gz_per_g_arr=gz_per_g_arr,
        smfc_per_g_arr=smfc_per_g_arr,
        upg_farm_p1=upg_farm_p1,
    )


@torch.no_grad()
def eval_subject_vs_bot_multimap_chunk(
    subject: PolicySubject,
    *,
    data_dir: str,
    map_paths: Sequence[str],
    seeds_per_map: Sequence[int],
    bot_mode: int,
    games_per_map: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    sim2real_mask: Optional[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    n_boot: int,
    use_cuda_graph: bool = True,
) -> List[Dict[str, Any]]:
    """
    Evaluates a chunk of `M_chunk` maps concurrently in a single `VecOffsideEnv` of size
    `eff_batch = M_chunk * games_per_map` for a single-member `oracle_ptr` subject.

    Preserves 100% exact per-slot RNG / scripted-bot seed parity with serial single-map
    `eval_subject_vs_bot_single_map`: slot `i = g * M_chunk + m` plays strictly 1 game on
    `map_paths[m]` seeded identically to slot `g` of `VecOffsideEnv(..., [map_paths[m]], seed=env_seed_m)`
    via `env.reseed_env_opponents(slot_seeds)` prior to `reset_v5_into_bf16(...)`.
    """
    m_chunk = len(map_paths)
    g_per_map = int(games_per_map)
    if m_chunk == 0:
        return []
    if len(seeds_per_map) != m_chunk:
        raise ValueError(f"seeds_per_map length ({len(seeds_per_map)}) != map_paths length ({m_chunk})")

    eff_batch = m_chunk * g_per_map
    place_mode = subject.env_place_mode
    use_cuda = device.type == "cuda"

    env_seeds = [(int(s) * 1000003 + int(bot_mode) * 97 + 1) & _U64_MASK for s in seeds_per_map]
    env = btdb_env.VecOffsideEnv(
        data_dir,
        eff_batch,
        frame_skip,
        max_ticks,
        bot_mode,
        0.0,
        False,
        list(map_paths),
        0,
        True,
        False,
        env_seeds[0],
    )
    if subject.all_disable_reserve:
        env.set_disable_reserve(True)
    if subject.all_wait1_only:
        env.set_wait1_only(True)

    # Exact 1-to-1 per-slot seed mapping: slot i = g * M_chunk + m has map_idx == m and game == g
    slot_seeds = [0] * eff_batch
    for g in range(g_per_map):
        base_i = g * m_chunk
        for m in range(m_chunk):
            slot_seeds[base_i + m] = _vec_slot_seed(env_seeds[m], g)
    env.reseed_env_opponents(slot_seeds)

    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)
    ctx = SubjectBatchContext(subject, env, place_mode, device, amp_dtype, bm64, bm24, bm16)

    obs_pin, obs_np = _pin_np((eff_batch, V5_OBS_DIM), torch.bfloat16, use_cuda, np.uint16)
    tm_pin, tm_np = _pin_np((eff_batch, V5_NUM_TYPES), torch.bool, use_cuda)
    pm_pin, pm_np = _pin_np((eff_batch, V5_NUM_PTR_TYPES), torch.int32, use_cuda, np.uint32)
    if place_mode == "oracle_ptr":
        pb_pin, cand_np = _pin_np((eff_batch, 3, 2), torch.int64, use_cuda, np.uint64)
        cb_np = None
    else:
        pb_pin, cb_np = _pin_np((eff_batch, 3, SPATIAL_WORDS), torch.int64, use_cuda, np.uint64)
        cand_np = None
    rew_np = np.empty((eff_batch,), dtype=np.float32)
    done_np = np.empty((eff_batch,), dtype=np.float32)
    rnd_np = np.empty((eff_batch,), dtype=np.int32)
    win_np = np.empty((eff_batch,), dtype=np.int32)
    aw_pin, aw_np = _pin_np((eff_batch,), torch.uint8, use_cuda)
    aw_np.fill(1)
    dt_np = np.ones((eff_batch,), dtype=np.uint8)
    mids_pin, mids_np = _pin_np((eff_batch,), torch.int64, use_cuda)
    rst_pin, rst_np = _pin_np((eff_batch,), torch.bool, use_cuda)
    rst_np.fill(False)

    cg_runner = _maybe_build_single_oracle_graph_runner(
        subject,
        ctx,
        batch_size=eff_batch,
        place_mode=place_mode,
        use_cuda_graph=use_cuda_graph,
        device=device,
        amp_dtype=amp_dtype,
        sim2real_mask=sim2real_mask,
        greedy=greedy,
    )
    bstate = ctx.init_batch_state(np.zeros((eff_batch,), dtype=np.int32)) if cg_runner is None else None

    env.reset_v5_into_bf16(
        obs_np,
        tm_np,
        pm_np,
        place_mode=place_mode,
        cand_bits_p0=cand_np,
        coarse_bits_p0=cb_np,
        map_ids=mids_np,
    )
    expected_mids = np.arange(eff_batch, dtype=np.int64) % m_chunk
    if not np.array_equal(mids_np, expected_mids):
        raise RuntimeError(
            f"Multi-map chunk map_ids mismatch after reset: expected i % {m_chunk} layout."
        )
    aw_np.fill(1)
    rst_np.fill(False)
    if cg_runner is not None:
        cg_runner.reset_state()

    outcomes = np.zeros((m_chunk, g_per_map), dtype=np.int32)
    rounds = np.zeros((m_chunk, g_per_map), dtype=np.int32)
    max_farms = np.zeros((m_chunk, g_per_map), dtype=np.int32)
    max_20 = np.zeros((m_chunk, g_per_map), dtype=np.int32)
    peak_30_plus = np.zeros((m_chunk, g_per_map), dtype=np.int32)
    peak_42_brf = np.zeros((m_chunk, g_per_map), dtype=np.int32)
    brf_40_plus = np.zeros((m_chunk, g_per_map), dtype=np.int32)
    has_ace = np.zeros((m_chunk, g_per_map), dtype=np.bool_)
    gz_per_g_arr = np.zeros((m_chunk, g_per_map), dtype=np.int32)
    smfc_per_g_arr = np.zeros((m_chunk, g_per_map), dtype=np.int32)
    upg_farm_p1 = np.zeros((m_chunk, g_per_map), dtype=np.int32)

    finished = np.zeros(eff_batch, dtype=bool)
    c_max_farms = np.zeros(eff_batch, dtype=np.int32)
    c_max_20 = np.zeros(eff_batch, dtype=np.int32)
    c_max_30 = np.zeros(eff_batch, dtype=np.int32)
    c_max_42 = np.zeros(eff_batch, dtype=np.int32)
    c_max_40 = np.zeros(eff_batch, dtype=np.int32)
    c_has_ace = np.zeros(eff_batch, dtype=bool)
    c_max_04_ace = np.zeros(eff_batch, dtype=np.int32)
    c_max_x4_dart = np.zeros(eff_batch, dtype=np.int32)
    c_gz_ab = np.zeros(eff_batch, dtype=np.int32)
    c_smfc_ab = np.zeros(eff_batch, dtype=np.int32)
    c_upg_fp1 = np.zeros(eff_batch, dtype=np.int32)
    prev_is_farm = np.zeros((eff_batch, NUM_TOWER_SLOTS), dtype=bool)
    prev_p1 = np.zeros((eff_batch, NUM_TOWER_SLOTS), dtype=np.int32)
    has_prev = np.zeros(eff_batch, dtype=bool)

    max_steps = (max_ticks // max(frame_skip, 1)) + 16
    for _ in range(max_steps):
        if finished.all():
            break
        aw_bool = aw_np > 0

        cur_is_dart, cur_is_farm, cur_is_ace, cur_p1, cur_p2 = _decode_own_tower_telemetry_cpu(obs_np)
        active = ~finished
        np.maximum(c_max_farms, cur_is_farm.sum(axis=1).astype(np.int32) * active, out=c_max_farms)
        np.maximum(
            c_max_20,
            (cur_is_farm & (cur_p1 >= 2)).sum(axis=1).astype(np.int32) * active,
            out=c_max_20,
        )
        np.maximum(
            c_max_30,
            (cur_is_farm & (cur_p1 >= 3)).sum(axis=1).astype(np.int32) * active,
            out=c_max_30,
        )
        np.maximum(
            c_max_42,
            (cur_is_farm & (cur_p1 >= 4) & (cur_p2 >= 2)).sum(axis=1).astype(np.int32) * active,
            out=c_max_42,
        )
        np.maximum(
            c_max_40,
            (cur_is_farm & (cur_p1 >= 4)).sum(axis=1).astype(np.int32) * active,
            out=c_max_40,
        )
        c_has_ace |= active & cur_is_ace.any(axis=1)
        np.maximum(
            c_max_04_ace,
            (cur_is_ace & (cur_p2 >= 4)).sum(axis=1).astype(np.int32) * active,
            out=c_max_04_ace,
        )
        np.maximum(
            c_max_x4_dart,
            (cur_is_dart & (cur_p2 >= 4)).sum(axis=1).astype(np.int32) * active,
            out=c_max_x4_dart,
        )
        same_live = active & has_prev
        if same_live.any():
            s_idx = np.flatnonzero(same_live)
            delta = np.maximum(0, cur_p1[s_idx] - prev_p1[s_idx]) * (prev_is_farm[s_idx] & cur_is_farm[s_idx])
            c_upg_fp1[s_idx] += delta.sum(axis=1).astype(np.int32)
        prev_is_farm = cur_is_farm
        prev_p1 = cur_p1
        has_prev |= active

        if cg_runner is not None:
            at_np, a1_np, a2_np = cg_runner.step(
                obs_pin, tm_pin, pm_pin, pb_pin, mids_pin, aw_pin, rst_pin
            )
        else:
            assert bstate is not None
            obs_priv_g = obs_pin.to(device, dtype=amp_dtype, non_blocking=use_cuda)
            obs_act_g = apply_v5_sim2real(obs_priv_g, sim2real_mask)
            tm_g = tm_pin.to(device, non_blocking=use_cuda)
            pm_g = pm_pin.to(device, non_blocking=use_cuda)
            pb_g = pb_pin.to(device, non_blocking=use_cuda)
            mi_g = mids_pin.to(device, non_blocking=use_cuda)
            aw_g = aw_pin.to(device, non_blocking=use_cuda) > 0
            at_np, a1_np, a2_np = ctx.act(
                bstate,
                env,
                0,
                obs_priv_g,
                obs_act_g,
                tm_g,
                pm_g,
                pb_g,
                mi_g,
                mids_np,
                aw_bool,
                aw_g,
                greedy,
            )

        direct_u1 = np.zeros(eff_batch, dtype=np.int32)
        u1_idx = np.flatnonzero(active & aw_bool & (at_np == ACT_UPGRADE_P1))
        if u1_idx.size > 0:
            sl = np.clip(a1_np[u1_idx], 0, NUM_TOWER_SLOTS - 1)
            direct_u1[u1_idx[cur_is_farm[u1_idx, sl]]] = 1
        ab_idx = np.flatnonzero(active & aw_bool & (at_np == ACT_ABILITY))
        if ab_idx.size > 0:
            for i in ab_idx:
                sl_ab = int(a1_np[i])
                if 0 <= sl_ab < NUM_TOWER_SLOTS:
                    if cur_is_dart[i, sl_ab]:
                        c_smfc_ab[i] += 1
                    elif cur_is_ace[i, sl_ab]:
                        c_gz_ab[i] += 1

        env.step_v5_into_bf16(
            at_np,
            a1_np,
            a2_np,
            None,
            None,
            None,
            obs_np,
            tm_np,
            pm_np,
            rew_np,
            done_np,
            rnd_np,
            win_np,
            aw_np,
            dt_np,
            place_mode=place_mode,
            cand_bits_p0=cand_np,
            coarse_bits_p0=cb_np,
            map_ids=mids_np,
        )

        done_mask = done_np > 0.5
        if cg_runner is not None:
            rst_np[:] = done_mask
        if done_mask.any():
            just_done = done_mask & (~finished)
            for i in np.flatnonzero(just_done):
                finished[i] = True
                has_prev[i] = False
                if direct_u1[i] > 0:
                    c_upg_fp1[i] += direct_u1[i]
                m = int(i % m_chunk)
                g = int(i // m_chunk)
                outcomes[m, g] = int(win_np[i])
                rounds[m, g] = int(rnd_np[i])
                max_farms[m, g] = int(c_max_farms[i])
                max_20[m, g] = int(c_max_20[i])
                peak_30_plus[m, g] = int(c_max_30[i])
                peak_42_brf[m, g] = int(c_max_42[i])
                brf_40_plus[m, g] = int(c_max_40[i])
                has_ace[m, g] = bool(c_has_ace[i])
                gz_per_g_arr[m, g] = int(max(c_gz_ab[i], c_max_04_ace[i]))
                smfc_per_g_arr[m, g] = int(max(c_smfc_ab[i], c_max_x4_dart[i]))
                upg_farm_p1[m, g] = int(c_upg_fp1[i])
            if cg_runner is None:
                assert bstate is not None
                ctx.reset_done_hidden(bstate, done_mask)

    if cg_runner is not None:
        del cg_runner

    results: List[Dict[str, Any]] = []
    for m in range(m_chunk):
        results.append(
            _summarize_single_map_bot_result(
                subject,
                bot_mode=bot_mode,
                seed=int(seeds_per_map[m]),
                n_boot=n_boot,
                outcomes=outcomes[m],
                rounds=rounds[m],
                all_member_idx=np.zeros((g_per_map,), dtype=np.int32),
                max_farms=max_farms[m],
                max_20=max_20[m],
                peak_30_plus=peak_30_plus[m],
                peak_42_brf=peak_42_brf[m],
                brf_40_plus=brf_40_plus[m],
                has_ace=has_ace[m],
                gz_per_g_arr=gz_per_g_arr[m],
                smfc_per_g_arr=smfc_per_g_arr[m],
                upg_farm_p1=upg_farm_p1[m],
            )
        )
    return results


def _strip_raw(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_raw_")}


# =============================================================================
# Suite 1: OOD9, OOD_EXT (OOD_EXT15), and OOD25
# =============================================================================

def run_suite_ood(
    subject: PolicySubject,
    *,
    maps_spec: List[Dict[str, Any]],
    suite_name: str,
    data_dir: str,
    games_per_map: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    sim2real_mask: Optional[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
    n_boot: int,
    reuse_raw_by_map: Optional[Dict[str, Dict[str, Any]]] = None,
    use_cuda_graph: bool = True,
    use_multimap_batch: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    per_map: Dict[str, Dict[str, Any]] = {}
    bot_outcomes: Dict[str, List[np.ndarray]] = {bn: [] for bn, _ in OOD_BOTS}
    all_outcomes_list: List[np.ndarray] = []
    all_rounds_list: List[np.ndarray] = []
    all_mem_list: List[np.ndarray] = []

    ood9_outcomes: List[np.ndarray] = []
    ood8_outcomes: List[np.ndarray] = []
    ood7_outcomes: List[np.ndarray] = []
    ood_ext15_outcomes: List[np.ndarray] = []
    bp_outcomes: List[np.ndarray] = []

    # Pre-evaluate uncached maps in multi-map chunks when eligible (single-member oracle_ptr),
    # preserving exact per-map RNG seeds & original maps_spec aggregation order!
    precomputed_by_slug: Dict[str, Dict[str, Dict[str, Any]]] = {}
    uncached_entries: List[Tuple[int, Dict[str, Any]]] = [
        (m_idx, minfo)
        for m_idx, minfo in enumerate(maps_spec)
        if not (reuse_raw_by_map is not None and minfo["slug"] in reuse_raw_by_map)
    ]
    max_chunk_envs = max(int(batch_size), 512)
    can_multimap = (
        bool(use_multimap_batch)
        and (not subject.is_ensemble)
        and len(subject.members) == 1
        and subject.env_place_mode == "oracle_ptr"
        and len(uncached_entries) >= 2
        and int(games_per_map) <= max_chunk_envs
    )
    if can_multimap:
        max_maps_per_chunk = max(1, max_chunk_envs // max(int(games_per_map), 1))
        for start in range(0, len(uncached_entries), max_maps_per_chunk):
            chunk = uncached_entries[start : start + max_maps_per_chunk]
            chunk_paths = [minfo["path"] for _, minfo in chunk]
            chunk_slugs = [minfo["slug"] for _, minfo in chunk]
            for sl in chunk_slugs:
                precomputed_by_slug[sl] = {}
            for b_idx, (bname, bmode) in enumerate(OOD_BOTS):
                chunk_seeds = [int(seed) + 14000 + b_idx * 1000 + m_idx * 37 for m_idx, _ in chunk]
                chunk_res = eval_subject_vs_bot_multimap_chunk(
                    subject,
                    data_dir=data_dir,
                    map_paths=chunk_paths,
                    seeds_per_map=chunk_seeds,
                    bot_mode=bmode,
                    games_per_map=games_per_map,
                    frame_skip=frame_skip,
                    max_ticks=max_ticks,
                    greedy=greedy,
                    sim2real_mask=sim2real_mask,
                    device=device,
                    amp_dtype=amp_dtype,
                    n_boot=n_boot,
                    use_cuda_graph=use_cuda_graph,
                )
                for sl, r_sub in zip(chunk_slugs, chunk_res):
                    precomputed_by_slug[sl][bname] = r_sub

    for m_idx, minfo in enumerate(maps_spec):
        slug = minfo["slug"]
        mpath = minfo["path"]
        cached_map = reuse_raw_by_map.get(slug) if reuse_raw_by_map is not None else None
        if cached_map is not None:
            map_res = dict(cached_map["map_res"])
            for bname, _ in OOD_BOTS:
                o_vec = cached_map["bot_outcomes"][bname]
                r_vec = cached_map["bot_rounds"][bname]
                m_vec = cached_map["bot_members"][bname]
                bot_outcomes[bname].append(o_vec)
                all_outcomes_list.append(o_vec)
                all_rounds_list.append(r_vec)
                all_mem_list.append(m_vec)
                if slug in HELD_OUT_OOD9_SET:
                    ood9_outcomes.append(o_vec)
                if slug in HELD_OUT_OOD8_SET:
                    ood8_outcomes.append(o_vec)
                if slug in HELD_OUT_OOD7_SET:
                    ood7_outcomes.append(o_vec)
                if slug in HELD_OUT_BP_SET:
                    bp_outcomes.append(o_vec)
                if slug in HELD_OUT_EXTENDED_SET:
                    ood_ext15_outcomes.append(o_vec)
            per_map[slug] = map_res
            continue

        map_res = {"category": minfo.get("category", "ood"), "seat": "P0"}
        map_outcomes: List[np.ndarray] = []
        map_rounds: List[np.ndarray] = []
        raw_bot_o: Dict[str, np.ndarray] = {}
        raw_bot_r: Dict[str, np.ndarray] = {}
        raw_bot_m: Dict[str, np.ndarray] = {}

        for b_idx, (bname, bmode) in enumerate(OOD_BOTS):
            if slug in precomputed_by_slug and bname in precomputed_by_slug[slug]:
                r_sub = precomputed_by_slug[slug][bname]
            else:
                r_sub = eval_subject_vs_bot_single_map(
                    subject,
                    data_dir=data_dir,
                    map_path=mpath,
                    bot_mode=bmode,
                    n_games=games_per_map,
                    batch_size=batch_size,
                    frame_skip=frame_skip,
                    max_ticks=max_ticks,
                    greedy=greedy,
                    sim2real_mask=sim2real_mask,
                    device=device,
                    amp_dtype=amp_dtype,
                    seed=int(seed) + 14000 + b_idx * 1000 + m_idx * 37,
                    n_boot=n_boot,
                    use_cuda_graph=use_cuda_graph,
                )
            key_pref = "gm" if bname == "Grandmaster" else "pf"
            map_res[key_pref] = _strip_raw(r_sub)
            o_vec = r_sub["_raw_outcomes"]
            r_vec = r_sub["_raw_rounds"]
            m_vec = r_sub["_raw_member_idx"]

            raw_bot_o[bname] = o_vec
            raw_bot_r[bname] = r_vec
            raw_bot_m[bname] = m_vec
            bot_outcomes[bname].append(o_vec)
            map_outcomes.append(o_vec)
            map_rounds.append(r_vec)
            all_outcomes_list.append(o_vec)
            all_rounds_list.append(r_vec)
            all_mem_list.append(m_vec)
            if slug in HELD_OUT_OOD9_SET:
                ood9_outcomes.append(o_vec)
            if slug in HELD_OUT_OOD8_SET:
                ood8_outcomes.append(o_vec)
            if slug in HELD_OUT_OOD7_SET:
                ood7_outcomes.append(o_vec)
            if slug in HELD_OUT_BP_SET:
                bp_outcomes.append(o_vec)
            if slug in HELD_OUT_EXTENDED_SET:
                ood_ext15_outcomes.append(o_vec)

        comb_o = np.concatenate(map_outcomes)
        comb_r = np.concatenate(map_rounds)
        comb_sum = summarize_wdl_scores(comb_o, n_boot=n_boot, boot_seed=int(seed) + 14500 + m_idx)
        comb_sum["avg_round"] = round(float(comb_r.mean()), 2)
        for tkey in ("peak_30_plus", "peak_42_brf", "brf_40_plus", "ace_pct", "gz_per_game", "smfc_per_game", "max_20"):
            vals = [float(map_res[kp][tkey]) for kp in ("gm", "pf") if kp in map_res and tkey in map_res[kp]]
            if vals:
                comb_sum[tkey] = round(float(np.mean(vals)), 3 if tkey != "ace_pct" else 2)
        map_res["combined"] = comb_sum
        per_map[slug] = map_res
        if reuse_raw_by_map is not None:
            reuse_raw_by_map[slug] = {
                "map_res": map_res,
                "bot_outcomes": raw_bot_o,
                "bot_rounds": raw_bot_r,
                "bot_members": raw_bot_m,
            }

    all_o = np.concatenate(all_outcomes_list)
    all_r = np.concatenate(all_rounds_list)
    all_m = np.concatenate(all_mem_list)

    by_bot: Dict[str, Any] = {}
    for b_idx, (bname, _) in enumerate(OOD_BOTS):
        bo = np.concatenate(bot_outcomes[bname])
        by_bot[bname] = summarize_wdl_scores(bo, n_boot=n_boot, boot_seed=int(seed) + 14800 + b_idx)

    total_sum = summarize_wdl_scores(all_o, n_boot=n_boot, boot_seed=int(seed) + 14900)
    total_sum["avg_round"] = round(float(all_r.mean()), 2)
    for tkey in ("peak_30_plus", "peak_42_brf", "brf_40_plus", "ace_pct", "gz_per_game", "smfc_per_game", "max_20"):
        vals = [float(per_map[s]["combined"][tkey]) for s in per_map if tkey in per_map[s].get("combined", {})]
        if vals:
            total_sum[tkey] = round(float(np.mean(vals)), 3 if tkey != "ace_pct" else 2)
    worst_slug = min(per_map.keys(), key=lambda s: float(per_map[s]["combined"]["wr_pct"])) if per_map else ""

    out: Dict[str, Any] = {
        "suite": suite_name,
        "seat": "P0",
        "games_per_map_per_bot": int(games_per_map),
        "num_maps": len(maps_spec),
        "bots": [b[0] for b in OOD_BOTS],
        "by_bot": by_bot,
        "total": total_sum,
        "worst_map": worst_slug,
        "worst_map_wr_pct": float(per_map[worst_slug]["combined"]["wr_pct"]) if worst_slug else 0.0,
        "per_map": per_map,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    present_slugs = set(per_map.keys())
    if HELD_OUT_OOD9_SET.issubset(present_slugs):
        out["ood9"] = (
            total_sum
            if suite_name == "ood9"
            else summarize_wdl_scores(
                np.concatenate(ood9_outcomes), n_boot=n_boot, boot_seed=int(seed) + 14909
            )
        )
        out["ood8"] = summarize_wdl_scores(
            np.concatenate(ood8_outcomes), n_boot=n_boot, boot_seed=int(seed) + 14908
        )
        out["ood7"] = summarize_wdl_scores(
            np.concatenate(ood7_outcomes), n_boot=n_boot, boot_seed=int(seed) + 14907
        )
        out["battle_river"] = per_map["battle_river"]["combined"]
        out["bloon_circles"] = per_map["bloon_circles"]["combined"]
    if HELD_OUT_BP_SET.issubset(present_slugs):
        out["battle_park"] = per_map[HELD_OUT_BP[0]]["combined"]
    if HELD_OUT_EXTENDED_SET.issubset(present_slugs):
        out["ood_ext15"] = (
            total_sum
            if suite_name == "ood_ext"
            else summarize_wdl_scores(
                np.concatenate(ood_ext15_outcomes), n_boot=n_boot, boot_seed=int(seed) + 14915
            )
        )
    if set(OOD25).issubset(present_slugs):
        out["ood25"] = total_sum

    pm = summarize_ensemble_members(subject, all_m, all_o, rounds=all_r)
    if pm is not None:
        out["per_member"] = pm

    if suite_name == "ood25":
        _log(
            f"[{suite_name}] {subject.label}: OOD25={out['ood25']['wr_pct']:.2f}% ({out['ood25']['wdl']}) "
            f"| OOD9={out['ood9']['wr_pct']:.2f}% | OOD8={out['ood8']['wr_pct']:.2f}% | OOD7={out['ood7']['wr_pct']:.2f}% "
            f"| BP={out['battle_park']['wr_pct']:.2f}% | OOD_EXT15={out['ood_ext15']['wr_pct']:.2f}% "
            f"| BR={per_map['battle_river']['gm']['wr_pct']:.0f}/{per_map['battle_river']['pf']['wr_pct']:.0f}% "
            f"| BC={per_map['bloon_circles']['gm']['wr_pct']:.0f}/{per_map['bloon_circles']['pf']['wr_pct']:.0f}% "
            f"({out['elapsed_s']:.1f}s)"
        )
    elif suite_name == "ood9":
        _log(
            f"[{suite_name}] {subject.label}: OOD9={out['ood9']['wr_pct']:.2f}% ({out['ood9']['wdl']}) "
            f"| OOD8={out['ood8']['wr_pct']:.2f}% | OOD7={out['ood7']['wr_pct']:.2f}% "
            f"| BR={per_map['battle_river']['gm']['wr_pct']:.0f}/{per_map['battle_river']['pf']['wr_pct']:.0f}% "
            f"| BC={per_map['bloon_circles']['gm']['wr_pct']:.0f}/{per_map['bloon_circles']['pf']['wr_pct']:.0f}% "
            f"({out['elapsed_s']:.1f}s)"
        )
    elif suite_name == "ood_ext":
        _log(
            f"[{suite_name}] {subject.label}: OOD_EXT15={out['ood_ext15']['wr_pct']:.2f}% ({out['ood_ext15']['wdl']}) ({out['elapsed_s']:.1f}s)"
        )
    elif suite_name == "train_r14":
        _log(
            f"[{suite_name}] {subject.label}: TRAIN_R14={total_sum['wr_pct']:.2f}% ({total_sum['wdl']}) "
            f"| Worst={out['worst_map']} ({out['worst_map_wr_pct']:.1f}%) "
            f"| 3-0+={total_sum.get('peak_30_plus', 0.0):.2f} 4-2={total_sum.get('peak_42_brf', 0.0):.2f} "
            f"Ace%={total_sum.get('ace_pct', 0.0):.1f}% GZ/g={total_sum.get('gz_per_game', 0.0):.2f} ({out['elapsed_s']:.1f}s)"
        )
    else:
        _log(
            f"[{suite_name}] {subject.label}: Total={total_sum['wr_pct']:.2f}% ({total_sum['wdl']}) ({out['elapsed_s']:.1f}s)"
        )
    return out


def build_ood_splits_summary(suite_results: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Consolidates canonical held-out split metrics (`OOD9`, `OOD8`, `OOD7`, `battle_river`,
    `bloon_circles`, `battle_park`, `OOD_EXT15`, `OOD25`, plus `battle_park_dfa_ref`) into a
    single explicitly keyed JSON dictionary.
    """
    ood25_s = suite_results.get("ood25") or {}
    ood9_s = suite_results.get("ood9") or {}
    ood_ext_s = suite_results.get("ood_ext") or {}
    dfa_s = suite_results.get("dfa_ref") or {}
    bp_slug = HELD_OUT_BP[0]
    bp_dfa = (dfa_s.get("per_map") or {}).get(bp_slug)
    return {
        "OOD9": ood25_s.get("ood9") or ood9_s.get("ood9"),
        "OOD8": ood25_s.get("ood8") or ood9_s.get("ood8"),
        "OOD7": ood25_s.get("ood7") or ood9_s.get("ood7"),
        "battle_river": ood25_s.get("battle_river") or ood9_s.get("battle_river"),
        "bloon_circles": ood25_s.get("bloon_circles") or ood9_s.get("bloon_circles"),
        "battle_park": ood25_s.get("battle_park") or bp_dfa,
        "battle_park_dfa_ref": bp_dfa,
        "OOD_EXT15": ood25_s.get("ood_ext15") or ood_ext_s.get("ood_ext15") or ood_ext_s.get("total"),
        "OOD25": ood25_s.get("ood25"),
    }


# =============================================================================
# Suite 2: Native Rust DfaReferenceBot (mode=26, seat=P0)
# =============================================================================

def run_suite_dfa_ref(
    subject: PolicySubject,
    *,
    data_dir: str,
    offside_games: int,
    secondary_games: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    sim2real_mask: Optional[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
    n_boot: int,
    use_cuda_graph: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    per_map: Dict[str, Any] = {}
    all_o: List[np.ndarray] = []
    all_r: List[np.ndarray] = []
    all_m: List[np.ndarray] = []

    for m_idx, minfo in enumerate(DFA_REF_MAPS):
        slug = minfo["slug"]
        n_g = int(offside_games if slug == "offside" else secondary_games)
        res = eval_subject_vs_bot_single_map(
            subject,
            data_dir=data_dir,
            map_path=minfo["path"],
            bot_mode=26,
            n_games=n_g,
            batch_size=batch_size,
            frame_skip=frame_skip,
            max_ticks=max_ticks,
            greedy=greedy,
            sim2real_mask=sim2real_mask,
            device=device,
            amp_dtype=amp_dtype,
            seed=int(seed) + 26000 + m_idx * 101,
            n_boot=n_boot,
            use_cuda_graph=use_cuda_graph,
        )
        all_o.append(res["_raw_outcomes"])
        all_r.append(res["_raw_rounds"])
        all_m.append(res["_raw_member_idx"])
        clean = _strip_raw(res)
        clean["in_pool"] = bool(minfo["in_pool"])
        per_map[slug] = clean
        tag = "in-pool" if minfo["in_pool"] else "HELD-OUT"
        _log(
            f"[dfa_ref|{slug}({tag}), seat=P0] {subject.label}: {clean['wdl']} | {clean['wr_pct']:.2f}% "
            f"[{clean['wilson_ci95_pct'][0]:.1f}, {clean['wilson_ci95_pct'][1]:.1f}] | "
            f"AvgR={clean['avg_round']:.2f} R18+={clean['r18_pct']:.1f}% R20+={clean['r20_pct']:.1f}% | "
            f"Farm%={clean['farm_pct']:.1f}% Max20+={clean['max_20']:.2f} UpgFP1={clean['upg_farm_p1']:.2f}"
        )

    out: Dict[str, Any] = {
        "suite": "dfa_ref",
        "bot_mode": 26,
        "seat": "P0",
        "seat_note": "Subject plays seat=P0 vs native Rust DfaReferenceBot (mode=26) as P1 (non-mirrored).",
        "per_map": per_map,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    pm = summarize_ensemble_members(subject, np.concatenate(all_m), np.concatenate(all_o), rounds=np.concatenate(all_r))
    if pm is not None:
        out["per_member"] = pm
    return out


# =============================================================================
# Suite 3: Offside 10-Bot Gauntlet (200g/bot = 2,000g, seat=P0)
# =============================================================================

def run_suite_gauntlet(
    subject: PolicySubject,
    *,
    data_dir: str,
    games_per_bot: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    sim2real_mask: Optional[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
    n_boot: int,
    use_cuda_graph: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    per_bot: Dict[str, Any] = {}
    all_o: List[np.ndarray] = []
    all_r: List[np.ndarray] = []
    all_m: List[np.ndarray] = []
    all_mf: List[np.ndarray] = []
    all_m20: List[np.ndarray] = []
    all_ufp1: List[np.ndarray] = []

    for b_idx, bname in enumerate(DEFAULT_BOT_POOL):
        _, bmode = BOT_MODE_REGISTRY[bname.lower()]
        res = eval_subject_vs_bot_single_map(
            subject,
            data_dir=data_dir,
            map_path=OFFSIDE_MAP,
            bot_mode=bmode,
            n_games=games_per_bot,
            batch_size=batch_size,
            frame_skip=frame_skip,
            max_ticks=max_ticks,
            greedy=greedy,
            sim2real_mask=sim2real_mask,
            device=device,
            amp_dtype=amp_dtype,
            seed=int(seed) + 30000 + b_idx * 53,
            n_boot=n_boot,
            use_cuda_graph=use_cuda_graph,
        )
        all_o.append(res["_raw_outcomes"])
        all_r.append(res["_raw_rounds"])
        all_m.append(res["_raw_member_idx"])
        all_mf.append(res["_raw_max_farms"])
        all_m20.append(res["_raw_max_20"])
        all_ufp1.append(res["_raw_upg_farm_p1"])
        per_bot[bname] = _strip_raw(res)

    cat_o = np.concatenate(all_o)
    cat_r = np.concatenate(all_r)
    cat_m = np.concatenate(all_m)
    cat_mf = np.concatenate(all_mf)
    cat_m20 = np.concatenate(all_m20)
    cat_ufp1 = np.concatenate(all_ufp1)

    pooled = summarize_wdl_scores(cat_o, n_boot=n_boot, boot_seed=int(seed) + 30999)
    macro_wr = float(np.mean([per_bot[bn]["wr_pct"] for bn in DEFAULT_BOT_POOL]))
    worst_name = min(DEFAULT_BOT_POOL, key=lambda bn: per_bot[bn]["wr_pct"])
    best_name = max(DEFAULT_BOT_POOL, key=lambda bn: per_bot[bn]["wr_pct"])

    out: Dict[str, Any] = {
        "suite": "gauntlet",
        "seat": "P0",
        "map": "offside",
        "games_per_bot": int(games_per_bot),
        "macro_wr_pct": round(macro_wr, 2),
        **pooled,
        "worst_bot": worst_name,
        "worst_bot_wr_pct": per_bot[worst_name]["wr_pct"],
        "best_bot": best_name,
        "best_bot_wr_pct": per_bot[best_name]["wr_pct"],
        "avg_round": round(float(cat_r.mean()), 2),
        "r18_pct": round(100.0 * float((cat_r >= 18).mean()), 2),
        "r20_pct": round(100.0 * float((cat_r >= 20).mean()), 2),
        "farm_pct": round(100.0 * float((cat_mf >= 1).mean()), 2),
        "max_20": round(float(cat_m20.mean()), 3),
        "upg_farm_p1": round(float(cat_ufp1.mean()), 3),
        "per_bot": per_bot,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    pm = summarize_ensemble_members(subject, cat_m, cat_o, rounds=cat_r)
    if pm is not None:
        out["per_member"] = pm

    _log(
        f"[gauntlet] {subject.label}: Macro={out['macro_wr_pct']:.2f}% ({out['wdl']}) "
        f"| Worst={worst_name} ({out['worst_bot_wr_pct']:.1f}%) | AvgR={out['avg_round']:.2f} ({out['elapsed_s']:.1f}s)"
    )
    return out


# =============================================================================
# Suite 4: Strictly Held-Out 3-V4 Suite + baked_W Canary (True Paired-Seed Mirrored)
# =============================================================================

@torch.no_grad()
def _eval_subject_vs_v4_paired(
    subject: PolicySubject,
    v4_model: Any,
    *,
    data_dir: str,
    map_path: str,
    n_pairs: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    v5_s2r_mask: Optional[torch.Tensor],
    v4_s2r_mask: Optional[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
    n_boot: int,
    fork_snaps: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """
    True paired-seed (or paired-snapshot) mirror-balanced V5-vs-V4 evaluator via
    `step_mixed_v4_v5_into_bf16`. Uses IDENTICAL env seeds (and snapshots if `fork_snaps`
    is provided) for Half 0 (`Subject=P0`) and Half 1 (`Subject=P1`), indexed strictly by slot.
    """
    eff_pairs = len(fork_snaps) if fork_snaps is not None else int(n_pairs)
    eff_batch = max(1, min(int(batch_size), eff_pairs))
    place_mode = subject.env_place_mode

    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)

    p0_outcomes = np.zeros((eff_pairs,), dtype=np.int32)
    p1_outcomes = np.zeros((eff_pairs,), dtype=np.int32)
    p0_rounds = np.zeros((eff_pairs,), dtype=np.int32)
    p1_rounds = np.zeros((eff_pairs,), dtype=np.int32)
    p0_v5_farm = np.zeros((eff_pairs,), dtype=np.bool_)
    p1_v5_farm = np.zeros((eff_pairs,), dtype=np.bool_)
    p0_v4_farm = np.zeros((eff_pairs,), dtype=np.bool_)
    p1_v4_farm = np.zeros((eff_pairs,), dtype=np.bool_)
    p0_smfc = np.zeros((eff_pairs,), dtype=np.int32)
    p1_smfc = np.zeros((eff_pairs,), dtype=np.int32)
    p0_gz = np.zeros((eff_pairs,), dtype=np.int32)
    p1_gz = np.zeros((eff_pairs,), dtype=np.int32)

    rng_ens = np.random.default_rng((int(seed) ^ 0x51A7F00D) & 0xFFFFFFFF)
    mem_p0 = subject.sample_member_indices(eff_pairs, rng_ens)
    mem_p1 = subject.sample_member_indices(eff_pairs, rng_ens)

    max_steps = (max_ticks // max(frame_skip, 1)) + 16
    pair_env_seed = (int(seed) * 1000003 + 17) & 0xFFFFFFFFFFFFFFFF

    for subj_is_p0 in (True, False):
        v5_pi = 0 if subj_is_p0 else 1
        v4_pi = 1 if subj_is_p0 else 0
        mem_half = mem_p0 if subj_is_p0 else mem_p1
        out_arr = p0_outcomes if subj_is_p0 else p1_outcomes
        rnd_arr = p0_rounds if subj_is_p0 else p1_rounds
        f5_arr = p0_v5_farm if subj_is_p0 else p1_v5_farm
        f4_arr = p0_v4_farm if subj_is_p0 else p1_v4_farm
        smfc_arr = p0_smfc if subj_is_p0 else p1_smfc
        gz_arr = p0_gz if subj_is_p0 else p1_gz

        # Exact same env seed sequence for BOTH seats -> true paired-seed mirroring!
        env = btdb_env.VecOffsideEnv(
            data_dir, eff_batch, frame_skip, max_ticks, 0, 0.0, False, [map_path], 0, True, False, pair_env_seed
        )
        if subject.all_disable_reserve:
            env.set_disable_reserve(True)
        if subject.all_wait1_only:
            env.set_wait1_only(True)

        sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
        v4_k_table = v4_model.encode_coarse_table(sp_tab)
        ctx = SubjectBatchContext(subject, env, place_mode, device, amp_dtype, bm64, bm24, bm16)

        obs0_np = np.empty((eff_batch, V5_OBS_DIM), dtype=np.uint16)
        tm0_np = np.empty((eff_batch, V5_NUM_TYPES), dtype=np.bool_)
        pm0_np = np.empty((eff_batch, V5_NUM_PTR_TYPES), dtype=np.uint32)
        obs1_np = np.empty((eff_batch, V5_OBS_DIM), dtype=np.uint16)
        tm1_np = np.empty((eff_batch, V5_NUM_TYPES), dtype=np.bool_)
        pm1_np = np.empty((eff_batch, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand0_np = np.empty((eff_batch, 3, 2), dtype=np.uint64) if place_mode == "oracle_ptr" else None
        cand1_np = np.empty((eff_batch, 3, 2), dtype=np.uint64) if place_mode == "oracle_ptr" else None
        cb0_np = np.empty((eff_batch, 3, SPATIAL_WORDS), dtype=np.uint64) if place_mode == "resunet_micro" else None
        cb1_np = np.empty((eff_batch, 3, SPATIAL_WORDS), dtype=np.uint64) if place_mode == "resunet_micro" else None

        v4_tm_np = np.empty((eff_batch, SPATIAL_NUM_TYPES), dtype=np.bool_)
        rew_np = np.empty((eff_batch,), dtype=np.float32)
        done_np = np.empty((eff_batch,), dtype=np.float32)
        rnd_np = np.empty((eff_batch,), dtype=np.int32)
        win_np = np.empty((eff_batch,), dtype=np.int32)
        aw0_np = np.ones((eff_batch,), dtype=np.uint8)
        aw1_np = np.ones((eff_batch,), dtype=np.uint8)
        mids_np = np.empty((eff_batch,), dtype=np.int64)

        cursor = 0
        while cursor < eff_pairs:
            take = min(eff_batch, eff_pairs - cursor)
            slot_mem = np.zeros((eff_batch,), dtype=np.int32)
            slot_mem[:take] = mem_half[cursor : cursor + take]
            bstate = ctx.init_batch_state(slot_mem)

            env.reset_v5_into_bf16(
                obs0_np,
                tm0_np,
                pm0_np,
                place_mode=place_mode,
                cand_bits_p0=cand0_np,
                coarse_bits_p0=cb0_np,
                obs_p1=obs1_np,
                type_mask_p1=tm1_np,
                ptr_mask_p1=pm1_np,
                cand_bits_p1=cand1_np,
                coarse_bits_p1=cb1_np,
                map_ids=mids_np,
            )
            if fork_snaps is not None:
                for i in range(take):
                    env.restore_env(i, fork_snaps[cursor + i])
                env.extract_obs_v5_into_bf16(
                    obs0_np,
                    tm0_np,
                    pm0_np,
                    place_mode=place_mode,
                    cand_bits_p0=cand0_np,
                    coarse_bits_p0=cb0_np,
                    obs_p1=obs1_np,
                    type_mask_p1=tm1_np,
                    ptr_mask_p1=pm1_np,
                    cand_bits_p1=cand1_np,
                    coarse_bits_p1=cb1_np,
                    map_ids=mids_np,
                )
            aw0_np.fill(1)
            aw1_np.fill(1)
            h_v4 = v4_model.init_hidden(eff_batch, device, dtype=amp_dtype)

            finished = np.zeros(eff_batch, dtype=bool)
            if take < eff_batch:
                finished[take:] = True
            v5_farm_b = np.zeros(eff_batch, dtype=bool)
            v4_farm_b = np.zeros(eff_batch, dtype=bool)
            smfc_b = np.zeros(eff_batch, dtype=np.int32)
            gz_b = np.zeros(eff_batch, dtype=np.int32)

            for _ in range(max_steps):
                if finished.all():
                    break
                o0_priv = torch.from_numpy(obs0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o1_priv = torch.from_numpy(obs1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)

                o_v5_priv = o0_priv if subj_is_p0 else o1_priv
                o_v4_priv = o1_priv if subj_is_p0 else o0_priv
                obs_v5_u16 = obs0_np if subj_is_p0 else obs1_np

                active = ~finished
                tw5 = o_v5_priv[:, OWN_TOWERS_START:OWN_TOWERS_END].view(eff_batch, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
                tw4 = o_v4_priv[:, OWN_TOWERS_START:OWN_TOWERS_END].view(eff_batch, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
                v5_farm_b |= active & ((tw5[..., 0] > 0.5) & (tw5[..., 2] > 0.5)).any(dim=-1).cpu().numpy()
                v4_farm_b |= active & ((tw4[..., 0] > 0.5) & (tw4[..., 2] > 0.5)).any(dim=-1).cpu().numpy()

                o_v5_act = apply_v5_sim2real(o_v5_priv, v5_s2r_mask)
                tm_v5_g = torch.from_numpy(tm0_np if subj_is_p0 else tm1_np).to(device, non_blocking=True)
                pm_v5_g = torch.from_numpy((pm0_np if subj_is_p0 else pm1_np).view(np.int32)).to(device, non_blocking=True)
                pb_src = (
                    (cand0_np if subj_is_p0 else cand1_np)
                    if place_mode == "oracle_ptr"
                    else (cb0_np if subj_is_p0 else cb1_np)
                )
                pb_v5_g = torch.from_numpy(pb_src.view(np.int64)).to(device, non_blocking=True)
                aw_v5_bool = (aw0_np if subj_is_p0 else aw1_np) > 0
                aw_v5_g = torch.from_numpy(aw_v5_bool).to(device, non_blocking=True)

                at5, a15, a25 = ctx.act(
                    bstate,
                    env,
                    v5_pi,
                    o_v5_priv,
                    o_v5_act,
                    tm_v5_g,
                    pm_v5_g,
                    pb_v5_g,
                    mi_g,
                    mids_np,
                    aw_v5_bool,
                    aw_v5_g,
                    greedy,
                )

                ab_mask = active & aw_v5_bool & (at5 == ACT_ABILITY)
                if ab_mask.any():
                    tw_f = _bf16_u16_to_f32(obs_v5_u16[:, OWN_TOWERS_START:OWN_TOWERS_END]).reshape(
                        eff_batch, NUM_TOWER_SLOTS, TOWER_FEAT_DIM
                    )
                    for i in np.flatnonzero(ab_mask):
                        sl = int(a15[i])
                        if 0 <= sl < NUM_TOWER_SLOTS and tw_f[i, sl, 0] > 0.5:
                            if tw_f[i, sl, 1] > 0.5:
                                smfc_b[i] += 1
                            elif tw_f[i, sl, 3] > 0.5:
                                gz_b[i] += 1

                o_v4_v4 = v5_obs_to_v4_obs(o_v4_priv)
                o_v4_act = apply_v4_sim2real(o_v4_v4, v4_s2r_mask) if v4_s2r_mask is not None else o_v4_v4
                env.get_spatial_type_masks_into(v4_pi, v4_tm_np)
                v4_tm_g = torch.from_numpy(v4_tm_np).to(device, non_blocking=True)
                at4, ac4, af4, _, _, _, _, _, h_v4, _, _ = act_spatial_batch(
                    v4_model,
                    env,
                    v4_pi,
                    None,
                    o_v4_act,
                    v4_tm_g,
                    None,
                    mi_g,
                    v4_k_table,
                    h_v4,
                    bm64,
                    greedy=greedy,
                    amp_dtype=amp_dtype,
                )

                if subj_is_p0:
                    at0, a10, a20 = at5, a15, a25
                    at1, a11, a21 = at4, ac4, af4
                else:
                    at0, a10, a20 = at4, ac4, af4
                    at1, a11, a21 = at5, a15, a25

                env.step_mixed_v4_v5_into_bf16(
                    subj_is_p0,
                    (not subj_is_p0),
                    at0,
                    a10,
                    a20,
                    at1,
                    a11,
                    a21,
                    obs0_np,
                    tm0_np,
                    pm0_np,
                    obs1_np,
                    tm1_np,
                    pm1_np,
                    rew_np,
                    done_np,
                    rnd_np,
                    win_np,
                    aw0_np,
                    aw1_np,
                    place_mode=place_mode,
                    cand_bits_p0=cand0_np,
                    cand_bits_p1=cand1_np,
                    coarse_bits_p0=cb0_np,
                    coarse_bits_p1=cb1_np,
                    map_ids=mids_np,
                )

                done_mask = done_np > 0.5
                if done_mask.any():
                    just_done = done_mask & (~finished)
                    for i in np.flatnonzero(just_done):
                        finished[i] = True
                        g_idx = cursor + i
                        wc = int(win_np[i])
                        out_arr[g_idx] = wc if subj_is_p0 else -wc
                        rnd_arr[g_idx] = int(rnd_np[i])
                        f5_arr[g_idx] = bool(v5_farm_b[i])
                        f4_arr[g_idx] = bool(v4_farm_b[i])
                        smfc_arr[g_idx] = int(smfc_b[i])
                        gz_arr[g_idx] = int(gz_b[i])
                    ctx.reset_done_hidden(bstate, done_mask)
                    h_v4[:, torch.from_numpy(done_mask).to(device), :] = 0.0

            cursor += take

    return _summarize_paired_h2h(
        subject=subject,
        p0_outcomes=p0_outcomes,
        p1_outcomes=p1_outcomes,
        p0_rounds=p0_rounds,
        p1_rounds=p1_rounds,
        mem_p0=mem_p0,
        mem_p1=mem_p1,
        p0_smfc=p0_smfc,
        p1_smfc=p1_smfc,
        p0_gz=p0_gz,
        p1_gz=p1_gz,
        p0_v5_farm=p0_v5_farm,
        p1_v5_farm=p1_v5_farm,
        p0_opp_farm=p0_v4_farm,
        p1_opp_farm=p1_v4_farm,
        n_boot=n_boot,
        boot_seed=int(seed) + 777,
    )


def _summarize_paired_h2h(
    *,
    subject: PolicySubject,
    p0_outcomes: np.ndarray,
    p1_outcomes: np.ndarray,
    p0_rounds: np.ndarray,
    p1_rounds: np.ndarray,
    mem_p0: np.ndarray,
    mem_p1: np.ndarray,
    p0_smfc: np.ndarray,
    p1_smfc: np.ndarray,
    p0_gz: np.ndarray,
    p1_gz: np.ndarray,
    p0_v5_farm: Optional[np.ndarray],
    p1_v5_farm: Optional[np.ndarray],
    p0_opp_farm: Optional[np.ndarray],
    p1_opp_farm: Optional[np.ndarray],
    n_boot: int,
    boot_seed: int,
) -> Dict[str, Any]:
    s0 = np.where(p0_outcomes > 0, 1.0, np.where(p0_outcomes < 0, 0.0, 0.5))
    s1 = np.where(p1_outcomes > 0, 1.0, np.where(p1_outcomes < 0, 0.0, 0.5))
    all_o = np.concatenate((p0_outcomes, p1_outcomes))
    all_r = np.concatenate((p0_rounds, p1_rounds)).astype(np.float64)
    all_m = np.concatenate((mem_p0, mem_p1))
    all_smfc = np.concatenate((p0_smfc, p1_smfc)).astype(np.float64)
    all_gz = np.concatenate((p0_gz, p1_gz)).astype(np.float64)

    wins = int((all_o > 0).sum())
    draws = int((all_o == 0).sum())
    losses = int((all_o < 0).sum())
    comp = wins + draws + losses

    wr, w_lo, w_hi = wilson_ci(wins + 0.5 * draws, comp)
    p_lo, p_hi, n_pairs = paired_bootstrap_ci(s0, s1, n_boot=n_boot, seed=boot_seed)

    e0 = float(s0.sum())
    e1 = float(s1.sum())
    n0 = int(s0.size)
    n1 = int(s1.size)
    wr0 = e0 / max(n0, 1)
    wr1 = e1 / max(n1, 1)
    skew_pp = 100.0 * (wr0 - wr1)
    skew_z = two_proportion_z(e0, n0, e1, n1)

    res: Dict[str, Any] = {
        "seat": "mirrored_paired",
        "games": int(comp),
        "n_pairs": int(n_pairs),
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "wdl": f"{wins}-{draws}-{losses}",
        "score_pct": round(100.0 * wr, 2),
        "paired_ci95_pct": [round(100.0 * p_lo, 2), round(100.0 * p_hi, 2)],
        "wilson_ci95_pct": [round(100.0 * w_lo, 2), round(100.0 * w_hi, 2)],
        "as_p0_wr_pct": round(100.0 * wr0, 2),
        "as_p1_wr_pct": round(100.0 * wr1, 2),
        "seat_skew_pp": round(float(skew_pp), 2),
        "seat_skew_z": round(float(skew_z), 3),
        "avg_round": round(float(all_r.mean()) if comp > 0 else 0.0, 2),
        "r18_pct": round(100.0 * float((all_r >= 18.0).mean()) if comp > 0 else 0.0, 2),
        "r20_pct": round(100.0 * float((all_r >= 20.0).mean()) if comp > 0 else 0.0, 2),
        "r25_pct": round(100.0 * float((all_r >= 25.0).mean()) if comp > 0 else 0.0, 2),
        "smfc_per_g": round(float(all_smfc.mean()) if comp > 0 else 0.0, 3),
        "smfc_games_pct": round(100.0 * float((all_smfc > 0).mean()) if comp > 0 else 0.0, 1),
        "gz_per_g": round(float(all_gz.mean()) if comp > 0 else 0.0, 3),
        "gz_games_pct": round(100.0 * float((all_gz > 0).mean()) if comp > 0 else 0.0, 1),
    }
    if p0_v5_farm is not None and p1_v5_farm is not None:
        all_f5 = np.concatenate((p0_v5_farm, p1_v5_farm))
        res["v5_farm_pct"] = round(100.0 * float(all_f5.mean()) if comp > 0 else 0.0, 1)
    if p0_opp_farm is not None and p1_opp_farm is not None:
        all_fo = np.concatenate((p0_opp_farm, p1_opp_farm))
        res["opp_farm_pct"] = round(100.0 * float(all_fo.mean()) if comp > 0 else 0.0, 1)

    pm = summarize_ensemble_members(
        subject,
        all_m,
        all_o,
        rounds=all_r.astype(np.int32),
        extra_per_game={"smfc_per_g": all_smfc, "gz_per_g": all_gz},
    )
    if pm is not None:
        res["per_member"] = pm
    return res


def run_suite_v4_heldout(
    subject: PolicySubject,
    v4_opponents: List[Dict[str, Any]],
    *,
    data_dir: str,
    n_games: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    v5_s2r_mask: Optional[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
    n_boot: int,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    n_pairs = max(1, (int(n_games) + 1) // 2)
    matches: Dict[str, Any] = {}
    ho3_scores: List[float] = []
    ho3_skews: List[float] = []

    for idx, opp in enumerate(v4_opponents):
        res = _eval_subject_vs_v4_paired(
            subject,
            opp["model"],
            data_dir=data_dir,
            map_path=OFFSIDE_MAP,
            n_pairs=n_pairs,
            batch_size=batch_size,
            frame_skip=frame_skip,
            max_ticks=max_ticks,
            greedy=greedy,
            v5_s2r_mask=v5_s2r_mask,
            v4_s2r_mask=opp["s2r_mask"],
            device=device,
            amp_dtype=amp_dtype,
            seed=int(seed) + 40000 + idx * 101,
            n_boot=n_boot,
            fork_snaps=None,
        )
        res["v4_path"] = opp["path"]
        res["is_canary"] = bool(opp["is_canary"])
        matches[opp["label"]] = res
        if not opp["is_canary"]:
            ho3_scores.append(float(res["score_pct"]))
            ho3_skews.append(float(res["seat_skew_pp"]))
        _log(
            f"[v4_heldout|{opp['label']}] {subject.label}: {res['wdl']} | {res['score_pct']:.2f}% "
            f"paired95=[{res['paired_ci95_pct'][0]:.1f}, {res['paired_ci95_pct'][1]:.1f}] | "
            f"P0={res['as_p0_wr_pct']:.1f}% P1={res['as_p1_wr_pct']:.1f}% skew={res['seat_skew_pp']:+.1f}pp"
        )

    canary_res = next((v for v in matches.values() if v.get("is_canary")), None)
    return {
        "suite": "v4_heldout",
        "seat": "mirrored_paired",
        "games_per_opponent": 2 * n_pairs,
        "ho3_mean_score_pct": round(float(np.mean(ho3_scores)), 2) if ho3_scores else 0.0,
        "ho3_mean_abs_seat_skew_pp": round(float(np.mean(np.abs(ho3_skews))), 2) if ho3_skews else 0.0,
        "baked_w_score_pct": canary_res["score_pct"] if canary_res else None,
        "matches": matches,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# Suite 5: Held-Out R16-R28 Late-Game Forks (V4 c3_t256_fork25 + V5 v5_randlock_anchor)
# =============================================================================

def select_stratified_fork_snaps(
    archive_path: str,
    n_snaps: int,
    seed: Optional[int] = None,
) -> Tuple[List[Any], List[Dict[str, Any]]]:
    """
    Deterministically samples `n_snaps` stratified across R16-18, R19-21, R22-24, R25-28.

    When `swapped_twin=True` exact mirror records exist in the archive's `records_meta`
    (paired by `(source_episode_id, round, tick)`), selects `n_snaps // 2` stratified base
    (`swapped_twin=False`) snapshots and includes each base's exact matched `swapped_twin=True`
    mirror immediately adjacent `[base_0, twin_0, base_1, twin_1, ...]`. This guarantees exact
    `0.000000` P0/P1 starting-state balance inside BOTH seat halves (`subj=P0` and `subj=P1`)
    so `seat_skew_pp` remains a true seat-asymmetry bug canary.
    """
    snaps, hdr = load_fork_archive(archive_path, expected_sim_hash=None)
    records_meta = hdr.get("records_meta", [])
    strata_defs = [("R16-18", 16, 18), ("R19-21", 19, 21), ("R22-24", 22, 24), ("R25-28", 25, 28)]
    n_req = max(1, int(n_snaps))
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF) if seed is not None else None

    def _pair_key(idx: int) -> Optional[Tuple[Any, int, int]]:
        if idx >= len(records_meta):
            return None
        m = records_meta[idx]
        src_ep = m.get("source_episode_id")
        if src_ep is None:
            return None
        rnd = int(m.get("round", snaps[idx].round))
        tck = int(m.get("tick", snaps[idx].tick))
        return (src_ep, rnd, tck)

    def _choose_without_replacement(pool: Sequence[Any], want: int) -> List[Any]:
        if want <= 0 or not pool:
            return []
        if want <= len(pool):
            if rng is not None:
                order = rng.permutation(len(pool))
                return [pool[int(order[k])] for k in range(want)]
            step = len(pool) / float(want)
            return [pool[min(len(pool) - 1, int(k * step))] for k in range(want)]
        # Only if caller requests more than available in pool, cycle deterministically
        base_order = list(rng.permutation(len(pool))) if rng is not None else list(range(len(pool)))
        return [pool[int(base_order[k % len(pool)])] for k in range(want)]

    # Build exact 1-to-1 base -> swapped_twin index map when mirrors exist in records_meta
    twin_buckets: Dict[Tuple[Any, int, int], List[int]] = collections.defaultdict(list)
    for i in range(min(len(snaps), len(records_meta))):
        if bool(records_meta[i].get("swapped_twin", False)):
            pk = _pair_key(i)
            if pk is not None:
                twin_buckets[pk].append(i)

    paired_strata_pools: List[Tuple[str, List[Tuple[int, int]]]] = []
    unpaired_base_by_stratum: Dict[str, List[int]] = {}
    for s_name, r_lo, r_hi in strata_defs:
        pairs_in_stratum: List[Tuple[int, int]] = []
        unpaired_in_stratum: List[int] = []
        for i, sn in enumerate(snaps):
            if not (r_lo <= int(sn.round) <= r_hi):
                continue
            is_twin = i < len(records_meta) and bool(records_meta[i].get("swapped_twin", False))
            if is_twin:
                continue
            pk = _pair_key(i)
            if pk is not None and twin_buckets.get(pk):
                t_idx = twin_buckets[pk].pop(0)
                if int(snaps[t_idx].round) == int(sn.round):
                    pairs_in_stratum.append((i, t_idx))
                    continue
            unpaired_in_stratum.append(i)
        if pairs_in_stratum:
            paired_strata_pools.append((s_name, pairs_in_stratum))
        unpaired_base_by_stratum[s_name] = unpaired_in_stratum

    # Mirror-balanced selection path when matched base+twin pairs exist and n_req >= 2
    if paired_strata_pools and n_req >= 2:
        n_pairs_req = n_req // 2
        odd_extra = n_req % 2
        n_strata = len(paired_strata_pools)

        if n_pairs_req < n_strata:
            quotas = [1 if i < n_pairs_req else 0 for i in range(n_strata)]
        else:
            base_q, rem = divmod(n_pairs_req, n_strata)
            quotas = [base_q + (1 if i < rem else 0) for i in range(n_strata)]

        # Cap at stratum capacity and redistribute shortfall to strata with spare pairs
        caps = [len(pp) for _, pp in paired_strata_pools]
        if sum(caps) >= n_pairs_req:
            deficit = 0
            for i in range(n_strata):
                if quotas[i] > caps[i]:
                    deficit += quotas[i] - caps[i]
                    quotas[i] = caps[i]
            while deficit > 0:
                progressed = False
                for i in range(n_strata):
                    if deficit > 0 and quotas[i] < caps[i]:
                        quotas[i] += 1
                        deficit -= 1
                        progressed = True
                if not progressed:
                    break

        selected_snaps: List[Any] = []
        selected_meta: List[Dict[str, Any]] = []
        used_indices: set[int] = set()
        pair_id = 0

        for (s_name, pair_pool), want in zip(paired_strata_pools, quotas):
            chosen_pairs = _choose_without_replacement(pair_pool, want)
            for b_idx, t_idx in chosen_pairs:
                rm_b = records_meta[b_idx] if b_idx < len(records_meta) else {}
                rm_t = records_meta[t_idx] if t_idx < len(records_meta) else {}
                selected_snaps.append(snaps[b_idx])
                selected_meta.append(
                    {
                        "archive_idx": int(b_idx),
                        "twin_archive_idx": int(t_idx),
                        "mirror_pair_id": int(pair_id),
                        "round": int(snaps[b_idx].round),
                        "tick": int(snaps[b_idx].tick),
                        "stratum": s_name,
                        "swapped_twin": False,
                        "source_episode_id": rm_b.get("source_episode_id"),
                    }
                )
                selected_snaps.append(snaps[t_idx])
                selected_meta.append(
                    {
                        "archive_idx": int(t_idx),
                        "twin_archive_idx": int(b_idx),
                        "mirror_pair_id": int(pair_id),
                        "round": int(snaps[t_idx].round),
                        "tick": int(snaps[t_idx].tick),
                        "stratum": s_name,
                        "swapped_twin": True,
                        "source_episode_id": rm_t.get("source_episode_id"),
                    }
                )
                used_indices.add(b_idx)
                used_indices.add(t_idx)
                pair_id += 1

        if odd_extra:
            # Pick one unused base snapshot from the stratum with fewest selected snaps (fallback to first available)
            extra_candidates: List[Tuple[str, int]] = []
            for s_name, pair_pool in paired_strata_pools:
                for b_idx, _ in pair_pool:
                    if b_idx not in used_indices:
                        extra_candidates.append((s_name, b_idx))
                        break
                if extra_candidates:
                    break
            if not extra_candidates:
                for s_name, _, _ in strata_defs:
                    for b_idx in unpaired_base_by_stratum.get(s_name, []):
                        if b_idx not in used_indices:
                            extra_candidates.append((s_name, b_idx))
                            break
                    if extra_candidates:
                        break
            if not extra_candidates:
                s_name, pair_pool = paired_strata_pools[0]
                extra_candidates.append((s_name, pair_pool[0][0]))
            ex_stratum, ex_idx = extra_candidates[0]
            rm_ex = records_meta[ex_idx] if ex_idx < len(records_meta) else {}
            selected_snaps.append(snaps[ex_idx])
            selected_meta.append(
                {
                    "archive_idx": int(ex_idx),
                    "twin_archive_idx": None,
                    "mirror_pair_id": None,
                    "round": int(snaps[ex_idx].round),
                    "tick": int(snaps[ex_idx].tick),
                    "stratum": ex_stratum,
                    "swapped_twin": False,
                    "source_episode_id": rm_ex.get("source_episode_id"),
                }
            )

        return selected_snaps, selected_meta

    # Fallback path: archive without swapped_twin mirrors (or n_snaps == 1)
    strata_pools: List[Tuple[str, List[int]]] = []
    for s_name, r_lo, r_hi in strata_defs:
        base_idxs = [
            i
            for i, sn in enumerate(snaps)
            if r_lo <= int(sn.round) <= r_hi
            and (i >= len(records_meta) or not records_meta[i].get("swapped_twin", False))
        ]
        if not base_idxs:
            base_idxs = [i for i, sn in enumerate(snaps) if r_lo <= int(sn.round) <= r_hi]
        if base_idxs:
            strata_pools.append((s_name, base_idxs))

    if not strata_pools:
        raise RuntimeError(f"No R16-R28 snapshots found in {archive_path}")

    selected_snaps = []
    selected_meta = []

    if n_req < len(strata_pools):
        for k in range(n_req):
            s_name, pool = strata_pools[k % len(strata_pools)]
            idx = _choose_without_replacement(pool, 1)[0]
            rm_i = records_meta[idx] if idx < len(records_meta) else {}
            selected_snaps.append(snaps[idx])
            selected_meta.append(
                {
                    "archive_idx": int(idx),
                    "round": int(snaps[idx].round),
                    "stratum": s_name,
                    "swapped_twin": bool(rm_i.get("swapped_twin", False)),
                }
            )
        return selected_snaps, selected_meta

    base_q, rem = divmod(n_req, len(strata_pools))
    for s_i, (s_name, pool) in enumerate(strata_pools):
        want = base_q + (1 if s_i < rem else 0)
        if len(pool) < want:
            r_lo, r_hi = strata_defs[s_i][1], strata_defs[s_i][2]
            extra = [i for i, sn in enumerate(snaps) if r_lo <= int(sn.round) <= r_hi and i not in set(pool)]
            pool = pool + extra
        chosen = _choose_without_replacement(pool, want)
        for idx in chosen:
            rm_i = records_meta[idx] if idx < len(records_meta) else {}
            selected_snaps.append(snaps[idx])
            selected_meta.append(
                {
                    "archive_idx": int(idx),
                    "round": int(snaps[idx].round),
                    "stratum": s_name,
                    "swapped_twin": bool(rm_i.get("swapped_twin", False)),
                }
            )
    return selected_snaps, selected_meta


@torch.no_grad()
def _eval_subject_vs_v5_forks_paired(
    subject: PolicySubject,
    opp_subject: PolicySubject,
    *,
    snaps: List[Any],
    data_dir: str,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    sim2real_mask: Optional[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
    n_boot: int,
) -> Dict[str, Any]:
    """True paired-snapshot mirror-balanced V5-vs-V5 fork evaluator."""
    n_snaps = len(snaps)
    eff_batch = max(1, min(int(batch_size), n_snaps))
    arches = {m.model.spatial_arch for m in subject.members} | {m.model.spatial_arch for m in opp_subject.members}
    place_mode = "oracle_ptr" if arches == {"oracle_ptr"} else "resunet_micro"

    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)

    p0_outcomes = np.zeros((n_snaps,), dtype=np.int32)
    p1_outcomes = np.zeros((n_snaps,), dtype=np.int32)
    p0_rounds = np.zeros((n_snaps,), dtype=np.int32)
    p1_rounds = np.zeros((n_snaps,), dtype=np.int32)
    p0_smfc = np.zeros((n_snaps,), dtype=np.int32)
    p1_smfc = np.zeros((n_snaps,), dtype=np.int32)
    p0_gz = np.zeros((n_snaps,), dtype=np.int32)
    p1_gz = np.zeros((n_snaps,), dtype=np.int32)

    rng_ens = np.random.default_rng((int(seed) ^ 0xF02C5555) & 0xFFFFFFFF)
    mem_p0 = subject.sample_member_indices(n_snaps, rng_ens)
    mem_p1 = subject.sample_member_indices(n_snaps, rng_ens)

    max_steps = (max_ticks // max(frame_skip, 1)) + 16
    pair_env_seed = (int(seed) * 1000003 + 29) & 0xFFFFFFFFFFFFFFFF

    for subj_is_p0 in (True, False):
        mem_half = mem_p0 if subj_is_p0 else mem_p1
        out_arr = p0_outcomes if subj_is_p0 else p1_outcomes
        rnd_arr = p0_rounds if subj_is_p0 else p1_rounds
        smfc_arr = p0_smfc if subj_is_p0 else p1_smfc
        gz_arr = p0_gz if subj_is_p0 else p1_gz

        env = btdb_env.VecOffsideEnv(
            data_dir, eff_batch, frame_skip, max_ticks, 0, 0.0, False, [OFFSIDE_MAP], 0, True, False, pair_env_seed
        )
        if subject.all_disable_reserve and opp_subject.all_disable_reserve:
            env.set_disable_reserve(True)
        if subject.all_wait1_only and opp_subject.all_wait1_only:
            env.set_wait1_only(True)

        ctx_sub = SubjectBatchContext(subject, env, place_mode, device, amp_dtype, bm64, bm24, bm16)
        ctx_opp = SubjectBatchContext(opp_subject, env, place_mode, device, amp_dtype, bm64, bm24, bm16)

        obs0_np = np.empty((eff_batch, V5_OBS_DIM), dtype=np.uint16)
        tm0_np = np.empty((eff_batch, V5_NUM_TYPES), dtype=np.bool_)
        pm0_np = np.empty((eff_batch, V5_NUM_PTR_TYPES), dtype=np.uint32)
        obs1_np = np.empty((eff_batch, V5_OBS_DIM), dtype=np.uint16)
        tm1_np = np.empty((eff_batch, V5_NUM_TYPES), dtype=np.bool_)
        pm1_np = np.empty((eff_batch, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand0_np = np.empty((eff_batch, 3, 2), dtype=np.uint64) if place_mode == "oracle_ptr" else None
        cand1_np = np.empty((eff_batch, 3, 2), dtype=np.uint64) if place_mode == "oracle_ptr" else None
        cb0_np = np.empty((eff_batch, 3, SPATIAL_WORDS), dtype=np.uint64) if place_mode == "resunet_micro" else None
        cb1_np = np.empty((eff_batch, 3, SPATIAL_WORDS), dtype=np.uint64) if place_mode == "resunet_micro" else None

        rew_np = np.empty((eff_batch,), dtype=np.float32)
        done_np = np.empty((eff_batch,), dtype=np.float32)
        rnd_np = np.empty((eff_batch,), dtype=np.int32)
        win_np = np.empty((eff_batch,), dtype=np.int32)
        aw0_np = np.ones((eff_batch,), dtype=np.uint8)
        dt0_np = np.ones((eff_batch,), dtype=np.uint8)
        aw1_np = np.ones((eff_batch,), dtype=np.uint8)
        dt1_np = np.ones((eff_batch,), dtype=np.uint8)
        mids_np = np.empty((eff_batch,), dtype=np.int64)

        cursor = 0
        while cursor < n_snaps:
            take = min(eff_batch, n_snaps - cursor)
            slot_mem = np.zeros((eff_batch,), dtype=np.int32)
            slot_mem[:take] = mem_half[cursor : cursor + take]
            opp_slot_mem = np.zeros((eff_batch,), dtype=np.int32)
            st_sub = ctx_sub.init_batch_state(slot_mem)
            st_opp = ctx_opp.init_batch_state(opp_slot_mem)

            env.reset_v5_into_bf16(
                obs0_np,
                tm0_np,
                pm0_np,
                place_mode=place_mode,
                cand_bits_p0=cand0_np,
                coarse_bits_p0=cb0_np,
                obs_p1=obs1_np,
                type_mask_p1=tm1_np,
                ptr_mask_p1=pm1_np,
                cand_bits_p1=cand1_np,
                coarse_bits_p1=cb1_np,
                map_ids=mids_np,
            )
            for i in range(take):
                env.restore_env(i, snaps[cursor + i])
            env.extract_obs_v5_into_bf16(
                obs0_np,
                tm0_np,
                pm0_np,
                place_mode=place_mode,
                cand_bits_p0=cand0_np,
                coarse_bits_p0=cb0_np,
                obs_p1=obs1_np,
                type_mask_p1=tm1_np,
                ptr_mask_p1=pm1_np,
                cand_bits_p1=cand1_np,
                coarse_bits_p1=cb1_np,
                map_ids=mids_np,
            )
            aw0_np.fill(1)
            aw1_np.fill(1)

            finished = np.zeros(eff_batch, dtype=bool)
            if take < eff_batch:
                finished[take:] = True
            smfc_b = np.zeros(eff_batch, dtype=np.int32)
            gz_b = np.zeros(eff_batch, dtype=np.int32)

            for _ in range(max_steps):
                if finished.all():
                    break
                o0_priv = torch.from_numpy(obs0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o1_priv = torch.from_numpy(obs1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o0_act = apply_v5_sim2real(o0_priv, sim2real_mask)
                o1_act = apply_v5_sim2real(o1_priv, sim2real_mask)
                tm0_g = torch.from_numpy(tm0_np).to(device, non_blocking=True)
                tm1_g = torch.from_numpy(tm1_np).to(device, non_blocking=True)
                pm0_g = torch.from_numpy(pm0_np.view(np.int32)).to(device, non_blocking=True)
                pm1_g = torch.from_numpy(pm1_np.view(np.int32)).to(device, non_blocking=True)
                pb0_src = cand0_np if place_mode == "oracle_ptr" else cb0_np
                pb1_src = cand1_np if place_mode == "oracle_ptr" else cb1_np
                pb0_g = torch.from_numpy(pb0_src.view(np.int64)).to(device, non_blocking=True)
                pb1_g = torch.from_numpy(pb1_src.view(np.int64)).to(device, non_blocking=True)
                mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
                aw0_bool = aw0_np > 0
                aw1_bool = aw1_np > 0
                aw0_g = torch.from_numpy(aw0_bool).to(device, non_blocking=True)
                aw1_g = torch.from_numpy(aw1_bool).to(device, non_blocking=True)

                if subj_is_p0:
                    at0, a10, a20 = ctx_sub.act(
                        st_sub, env, 0, o0_priv, o0_act, tm0_g, pm0_g, pb0_g, mi_g, mids_np, aw0_bool, aw0_g, greedy
                    )
                    at1, a11, a21 = ctx_opp.act(
                        st_opp, env, 1, o1_priv, o1_act, tm1_g, pm1_g, pb1_g, mi_g, mids_np, aw1_bool, aw1_g, greedy
                    )
                    at_sub, a1_sub, aw_sub_b, obs_sub_u16 = at0, a10, aw0_bool, obs0_np
                else:
                    at0, a10, a20 = ctx_opp.act(
                        st_opp, env, 0, o0_priv, o0_act, tm0_g, pm0_g, pb0_g, mi_g, mids_np, aw0_bool, aw0_g, greedy
                    )
                    at1, a11, a21 = ctx_sub.act(
                        st_sub, env, 1, o1_priv, o1_act, tm1_g, pm1_g, pb1_g, mi_g, mids_np, aw1_bool, aw1_g, greedy
                    )
                    at_sub, a1_sub, aw_sub_b, obs_sub_u16 = at1, a11, aw1_bool, obs1_np

                active = ~finished
                ab_mask = active & aw_sub_b & (at_sub == ACT_ABILITY)
                if ab_mask.any():
                    tw_f = _bf16_u16_to_f32(obs_sub_u16[:, OWN_TOWERS_START:OWN_TOWERS_END]).reshape(
                        eff_batch, NUM_TOWER_SLOTS, TOWER_FEAT_DIM
                    )
                    for i in np.flatnonzero(ab_mask):
                        sl = int(a1_sub[i])
                        if 0 <= sl < NUM_TOWER_SLOTS and tw_f[i, sl, 0] > 0.5:
                            if tw_f[i, sl, 1] > 0.5:
                                smfc_b[i] += 1
                            elif tw_f[i, sl, 3] > 0.5:
                                gz_b[i] += 1

                env.step_v5_into_bf16(
                    at0,
                    a10,
                    a20,
                    at1,
                    a11,
                    a21,
                    obs0_np,
                    tm0_np,
                    pm0_np,
                    rew_np,
                    done_np,
                    rnd_np,
                    win_np,
                    aw0_np,
                    dt0_np,
                    place_mode=place_mode,
                    cand_bits_p0=cand0_np,
                    coarse_bits_p0=cb0_np,
                    obs_p1=obs1_np,
                    type_mask_p1=tm1_np,
                    ptr_mask_p1=pm1_np,
                    cand_bits_p1=cand1_np,
                    coarse_bits_p1=cb1_np,
                    awake_p1=aw1_np,
                    dt_p1=dt1_np,
                    map_ids=mids_np,
                )

                done_mask = done_np > 0.5
                if done_mask.any():
                    just_done = done_mask & (~finished)
                    for i in np.flatnonzero(just_done):
                        finished[i] = True
                        g_idx = cursor + i
                        wc = int(win_np[i])
                        out_arr[g_idx] = wc if subj_is_p0 else -wc
                        rnd_arr[g_idx] = int(rnd_np[i])
                        smfc_arr[g_idx] = int(smfc_b[i])
                        gz_arr[g_idx] = int(gz_b[i])
                    ctx_sub.reset_done_hidden(st_sub, done_mask)
                    ctx_opp.reset_done_hidden(st_opp, done_mask)

            cursor += take

    return _summarize_paired_h2h(
        subject=subject,
        p0_outcomes=p0_outcomes,
        p1_outcomes=p1_outcomes,
        p0_rounds=p0_rounds,
        p1_rounds=p1_rounds,
        mem_p0=mem_p0,
        mem_p1=mem_p1,
        p0_smfc=p0_smfc,
        p1_smfc=p1_smfc,
        p0_gz=p0_gz,
        p1_gz=p1_gz,
        p0_v5_farm=None,
        p1_v5_farm=None,
        p0_opp_farm=None,
        p1_opp_farm=None,
        n_boot=n_boot,
        boot_seed=int(seed) + 888,
    )


def run_suite_forks(
    subject: PolicySubject,
    *,
    snaps: List[Any],
    snap_meta: List[Dict[str, Any]],
    archive_path: str,
    fork_v4_opp: Dict[str, Any],
    fork_v5_opp: PolicySubject,
    data_dir: str,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    v5_s2r_mask: Optional[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
    n_boot: int,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    res_v4 = _eval_subject_vs_v4_paired(
        subject,
        fork_v4_opp["model"],
        data_dir=data_dir,
        map_path=OFFSIDE_MAP,
        n_pairs=len(snaps),
        batch_size=batch_size,
        frame_skip=frame_skip,
        max_ticks=max_ticks,
        greedy=greedy,
        v5_s2r_mask=v5_s2r_mask,
        v4_s2r_mask=fork_v4_opp["s2r_mask"],
        device=device,
        amp_dtype=amp_dtype,
        seed=int(seed) + 50000,
        n_boot=n_boot,
        fork_snaps=snaps,
    )
    res_v4["opp_arch"] = "v4_spatial"
    res_v4["opp_path"] = fork_v4_opp["path"]

    res_v5 = _eval_subject_vs_v5_forks_paired(
        subject,
        fork_v5_opp,
        snaps=snaps,
        data_dir=data_dir,
        batch_size=batch_size,
        frame_skip=frame_skip,
        max_ticks=max_ticks,
        greedy=greedy,
        sim2real_mask=v5_s2r_mask,
        device=device,
        amp_dtype=amp_dtype,
        seed=int(seed) + 50500,
        n_boot=n_boot,
    )
    res_v5["opp_arch"] = "v5"
    res_v5["opp_path"] = fork_v5_opp.members[0].meta["path"]

    _log(
        f"[forks|c3_t256_fork25] {subject.label}: {res_v4['wdl']} | {res_v4['score_pct']:.2f}% "
        f"paired95=[{res_v4['paired_ci95_pct'][0]:.1f}, {res_v4['paired_ci95_pct'][1]:.1f}] "
        f"skew={res_v4['seat_skew_pp']:+.1f}pp | AvgR={res_v4['avg_round']:.2f} R25+={res_v4['r25_pct']:.1f}% "
        f"SMFC/g={res_v4['smfc_per_g']:.2f} GZ/g={res_v4['gz_per_g']:.2f}"
    )
    _log(
        f"[forks|v5_randlock_anchor] {subject.label}: {res_v5['wdl']} | {res_v5['score_pct']:.2f}% "
        f"paired95=[{res_v5['paired_ci95_pct'][0]:.1f}, {res_v5['paired_ci95_pct'][1]:.1f}] "
        f"skew={res_v5['seat_skew_pp']:+.1f}pp | AvgR={res_v5['avg_round']:.2f} R25+={res_v5['r25_pct']:.1f}% "
        f"SMFC/g={res_v5['smfc_per_g']:.2f} GZ/g={res_v5['gz_per_g']:.2f}"
    )

    return {
        "suite": "forks",
        "seat": "mirrored_paired",
        "archive": archive_path,
        "n_snaps": len(snaps),
        "games_per_opponent": 2 * len(snaps),
        "mirror_balanced_pairs": sum(1 for m in snap_meta if m.get("swapped_twin", False)),
        "stratum_counts": dict(collections.Counter(m["stratum"] for m in snap_meta)),
        "opponents": {
            "c3_t256_fork25": res_v4,
            "v5_randlock_anchor": res_v5,
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# Publication-Ready Markdown Renderer (NEVER Mentions Raw SPS)
# =============================================================================

def render_markdown_report(report: Dict[str, Any]) -> str:
    env_m = report["env"]
    cfg = report["config"]
    subjects = report["subjects"]
    suites_run: List[str] = list(cfg["suites"])

    lines: List[str] = []
    lines.append("# Unified Multi-Map V5 Acceptance Report")
    lines.append("")
    lines.append(
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}` | **Elapsed:** `{report['elapsed_s']:.1f}s` | "
        f"**Device:** `{env_m['device']}` (`{env_m['dtype']}`)"
    )
    lines.append(
        f"- **Sim Provenance:** `offside_sim_hash={env_m['offside_sim_hash']}` | "
        f"`SIM_PHYSICS_VERSION={env_m['sim_physics_version']}` | "
        f"`V5_MASK_VERSION={env_m['mask_version']}` | `V5_OBS_DIM={env_m['v5_obs_dim']}`"
    )
    lines.append(
        f"- **Eval Config:** `suites={','.join(suites_run)}` | `sim2real={cfg['sim2real']}` | "
        f"`greedy={cfg['greedy']}` | `seed={cfg['seed']}` | `boot_resamples={cfg['boot_resamples']}`"
    )
    lines.append("")

    # Subject manifest
    lines.append("## Evaluated Policies & Ensembles")
    lines.append("")
    lines.append("| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |")
    lines.append("| :--- | :--- | :---: | :--- |")
    for sub in subjects:
        m = sub["meta"]
        if m["is_ensemble"]:
            m_desc = ", ".join(
                f"`{mem['name']}`={mem['weight_pct']:.2f}% (obs={mem['obs_dim']}, ep_lk={mem['has_ep_locked_feature']})"
                for mem in m["members"]
            )
            lines.append(
                f"| **`{m['label']}`** | True-Sampled Ensemble (`eff_supp={m['eff_support']:.3f}`) | "
                f"{m['num_active_members']} members | {m_desc} |"
            )
        else:
            lines.append(
                f"| **`{m['label']}`** | Single Checkpoint | "
                f"`{m['spatial_arch']}` / `{m['obs_dim']}` (`{m['has_ep_locked_feature']}`) | "
                f"upd={m['update']}, `dis_res={m['disable_reserve']}`, path=`{m['path']}` |"
            )
    lines.append("")

    # Suite 1: OOD9
    if "ood9" in suites_run:
        lines.append("## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)")
        lines.append("")
        lines.append(
            "| Subject | OOD9 `W-D-L` \\| WR% [Wilson 95% CI] / [Boot 95% CI] | "
            "OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for sub in subjects:
            o = sub["suites"]["ood9"]
            o9, o8, o7 = o["ood9"], o["ood8"], o["ood7"]
            br = o["per_map"]["battle_river"]
            bc = o["per_map"]["bloon_circles"]
            lines.append(
                f"| `{sub['meta']['label']}` | `{o9['wdl']}` \\| **{o9['wr_pct']:.2f}%** "
                f"[{o9['wilson_ci95_pct'][0]:.1f}, {o9['wilson_ci95_pct'][1]:.1f}] / "
                f"[{o9['boot_ci95_pct'][0]:.1f}, {o9['boot_ci95_pct'][1]:.1f}] | "
                f"**{o8['wr_pct']:.2f}%** [{o8['wilson_ci95_pct'][0]:.1f}, {o8['wilson_ci95_pct'][1]:.1f}] | "
                f"**{o7['wr_pct']:.2f}%** [{o7['wilson_ci95_pct'][0]:.1f}, {o7['wilson_ci95_pct'][1]:.1f}] | "
                f"`{br['gm']['wr_pct']:.0f}/{br['pf']['wr_pct']:.0f}` ({br['combined']['wr_pct']:.1f}%) | "
                f"`{bc['gm']['wr_pct']:.0f}/{bc['pf']['wr_pct']:.0f}` ({bc['combined']['wr_pct']:.1f}%) |"
            )
        lines.append("")

        lines.append("### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)")
        lines.append("")
        hdr = "| Held-Out Map | " + " | ".join(f"`{s['meta']['label']}`" for s in subjects) + " |"
        sep = "| :--- | " + " | ".join([":---:"] * len(subjects)) + " |"
        lines.append(hdr)
        lines.append(sep)
        for minfo in OOD9_MAPS:
            slug = minfo["slug"]
            cells = []
            for sub in subjects:
                pm = sub["suites"]["ood9"]["per_map"][slug]
                cells.append(f"`{pm['gm']['wr_pct']:.0f} / {pm['pf']['wr_pct']:.0f}` ({pm['combined']['wdl']})")
            lines.append(f"| `{slug}` | " + " | ".join(cells) + " |")
        lines.append("")

    # Optional OOD_EXT (15 strictly unseen extended maps = OOD_EXT15)
    if "ood_ext" in suites_run:
        lines.append("## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)")
        lines.append("")
        lines.append("| Subject | `OOD_EXT15` `W-D-L` \\| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |")
        lines.append("| :--- | :---: | ---: | ---: |")
        for sub in subjects:
            oe = sub["suites"]["ood_ext"]
            t = oe.get("ood_ext15") or oe["total"]
            lines.append(
                f"| `{sub['meta']['label']}` | `{t['wdl']}` \\| **{t['wr_pct']:.2f}%** "
                f"[{t['wilson_ci95_pct'][0]:.1f}, {t['wilson_ci95_pct'][1]:.1f}] / "
                f"[{t['boot_ci95_pct'][0]:.1f}, {t['boot_ci95_pct'][1]:.1f}] | "
                f"{oe['by_bot']['Grandmaster']['wr_pct']:.2f}% | {oe['by_bot']['ProFarm']['wr_pct']:.2f}% |"
            )
        lines.append("")

        lines.append("### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)")
        lines.append("")
        hdr = "| Held-Out Map | " + " | ".join(f"`{s['meta']['label']}`" for s in subjects) + " |"
        sep = "| :--- | " + " | ".join([":---:"] * len(subjects)) + " |"
        lines.append(hdr)
        lines.append(sep)
        for minfo in OOD_EXT_MAPS:
            slug = minfo["slug"]
            cells = []
            for sub in subjects:
                pm = sub["suites"]["ood_ext"]["per_map"][slug]
                cells.append(f"`{pm['gm']['wr_pct']:.0f} / {pm['pf']['wr_pct']:.0f}` ({pm['combined']['wdl']})")
            lines.append(f"| `{slug}` | " + " | ".join(cells) + " |")
        lines.append("")

    # Consolidated Held-Out Splits Summary (OOD9, OOD8, OOD7, battle_river, bloon_circles, battle_park, OOD_EXT15, OOD25)
    has_any_ood_splits = any(
        any(k in s.get("suites", {}) for k in ("ood9", "ood_ext", "ood25", "dfa_ref"))
        for s in subjects
    )
    if has_any_ood_splits:
        lines.append("## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)")
        lines.append("")
        lines.append(
            "| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        def _fmt_split(rec: Optional[Dict[str, Any]]) -> str:
            if not rec:
                return "—"
            ci = rec.get("wilson_ci95_pct")
            ci_s = f" [{ci[0]:.1f}, {ci[1]:.1f}]" if ci else ""
            return f"**{rec['wr_pct']:.2f}%** (`{rec['wdl']}`){ci_s}"

        for sub in subjects:
            sp = sub.get("ood_splits_summary") or build_ood_splits_summary(sub.get("suites", {}))
            lines.append(
                f"| `{sub['meta']['label']}` | "
                f"{_fmt_split(sp.get('OOD9'))} | "
                f"{_fmt_split(sp.get('OOD8'))} | "
                f"{_fmt_split(sp.get('OOD7'))} | "
                f"{_fmt_split(sp.get('battle_river'))} | "
                f"{_fmt_split(sp.get('bloon_circles'))} | "
                f"{_fmt_split(sp.get('battle_park'))} | "
                f"{_fmt_split(sp.get('OOD_EXT15'))} | "
                f"{_fmt_split(sp.get('OOD25'))} |"
            )
        lines.append("")

        if "ood25" in suites_run and ("ood9" not in suites_run or "ood_ext" not in suites_run):
            lines.append("### Full Per-Map `OOD25` Breakdown (`GM% / PF%` | Combined `W-D-L`)")
            lines.append("")
            hdr = "| Held-Out Map | " + " | ".join(f"`{s['meta']['label']}`" for s in subjects) + " |"
            sep = "| :--- | " + " | ".join([":---:"] * len(subjects)) + " |"
            lines.append(hdr)
            lines.append(sep)
            for minfo in OOD25_MAPS:
                slug = minfo["slug"]
                cells = []
                for sub in subjects:
                    pm = sub["suites"]["ood25"]["per_map"][slug]
                    cells.append(f"`{pm['gm']['wr_pct']:.0f} / {pm['pf']['wr_pct']:.0f}` ({pm['combined']['wdl']})")
                lines.append(f"| `{slug}` | " + " | ".join(cells) + " |")
            lines.append("")

    # Optional TRAIN_R14 (16 canonical in-pool maps)
    if "train_r14" in suites_run:
        lines.append("## 1d. In-Pool `TRAIN_R14` 16-Map Suite (`Grandmaster` + `ProFarm`, `seat=P0`)")
        lines.append("")
        lines.append("| Subject | `TRAIN_R14` `W-D-L` \\| WR% [Wilson 95% CI] | Worst Map | 3-0+/g | 4-2 BRF/g | Ace% | GZ/g | SMFC/g |")
        lines.append("| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |")
        for sub in subjects:
            tr = sub["suites"]["train_r14"]
            t = tr["total"]
            lines.append(
                f"| `{sub['meta']['label']}` | `{t['wdl']}` \\| **{t['wr_pct']:.2f}%** "
                f"[{t['wilson_ci95_pct'][0]:.1f}, {t['wilson_ci95_pct'][1]:.1f}] | "
                f"`{tr['worst_map']}` ({tr['worst_map_wr_pct']:.1f}%) | "
                f"{t.get('peak_30_plus', 0.0):.2f} | {t.get('peak_42_brf', 0.0):.2f} | "
                f"{t.get('ace_pct', 0.0):.1f}% | {t.get('gz_per_game', 0.0):.2f} | {t.get('smfc_per_game', 0.0):.2f} |"
            )
        lines.append("")

    # Suite 2: Native Rust DfaReferenceBot (seat=P0)
    if "dfa_ref" in suites_run:
        lines.append("## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)")
        lines.append("")
        lines.append(
            "_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. "
            "`offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._"
        )
        lines.append("")
        lines.append(
            "| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | "
            "AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |"
        )
        lines.append("| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for sub in subjects:
            dr = sub["suites"]["dfa_ref"]["per_map"]
            for minfo in DFA_REF_MAPS:
                slug = minfo["slug"]
                c = dr[slug]
                pool_tag = "in-pool" if c["in_pool"] else "**HELD-OUT**"
                lines.append(
                    f"| `{sub['meta']['label']}` | `{slug}` ({pool_tag}) | `P0` | `{c['wdl']}` | "
                    f"**{c['wr_pct']:.2f}%** [{c['wilson_ci95_pct'][0]:.1f}, {c['wilson_ci95_pct'][1]:.1f}] | "
                    f"{c['avg_round']:.2f} | {c['r18_pct']:.1f}% | {c['r20_pct']:.1f}% | "
                    f"{c['farm_pct']:.1f}% | {c['max_20']:.2f} | {c['upg_farm_p1']:.2f} |"
                )
        lines.append("")

    # Suite 3: 10-Bot Gauntlet
    if "gauntlet" in suites_run:
        lines.append("## 3. Offside 10-Bot Gauntlet (`seat=P0`)")
        lines.append("")
        lines.append(
            "| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | "
            "AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |"
        )
        lines.append("| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |")
        for sub in subjects:
            g = sub["suites"]["gauntlet"]
            lines.append(
                f"| `{sub['meta']['label']}` | **{g['macro_wr_pct']:.2f}%** | `{g['wdl']}` | "
                f"[{g['wilson_ci95_pct'][0]:.1f}, {g['wilson_ci95_pct'][1]:.1f}] | "
                f"`{g['worst_bot']}` ({g['worst_bot_wr_pct']:.1f}%) | "
                f"{g['avg_round']:.2f} | {g['r18_pct']:.1f}% | {g['farm_pct']:.1f}% | "
                f"{g['max_20']:.3f} | {g['upg_farm_p1']:.3f} |"
            )
        lines.append("")

    # Suite 4: Strictly Held-Out 3-V4 + baked_W Canary
    if "v4_heldout" in suites_run:
        lines.append("## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)")
        lines.append("")
        lines.append(
            "| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |"
        )
        lines.append("| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |")
        for sub in subjects:
            vh = sub["suites"]["v4_heldout"]
            for opp_lb, r in vh["matches"].items():
                tag = f"`{opp_lb}` _(canary)_" if r.get("is_canary") else f"`{opp_lb}`"
                lines.append(
                    f"| `{sub['meta']['label']}` | {tag} | `{r['wdl']}` | **{r['score_pct']:.2f}%** | "
                    f"[{r['paired_ci95_pct'][0]:.1f}, {r['paired_ci95_pct'][1]:.1f}] | "
                    f"{r['as_p0_wr_pct']:.1f}% / {r['as_p1_wr_pct']:.1f}% | "
                    f"`{r['seat_skew_pp']:+.1f}pp` (`{r['seat_skew_z']:+.2f}`) | {r['avg_round']:.2f} |"
                )
            lines.append(
                f"| **`{sub['meta']['label']}` (3-HO V4 Mean)** | _3 held-out V4s_ | — | "
                f"**{vh['ho3_mean_score_pct']:.2f}%** | — | — | "
                f"mean \\|skew\\|=`{vh['ho3_mean_abs_seat_skew_pp']:.2f}pp` | — |"
            )
        lines.append("")

    # Suite 5: Held-Out R16-R28 Forks
    if "forks" in suites_run:
        lines.append("## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)")
        lines.append("")
        lines.append(
            "| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | "
            "`seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |"
        )
        lines.append("| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |")
        for sub in subjects:
            fk = sub["suites"]["forks"]["opponents"]
            for opp_lb, r in fk.items():
                lines.append(
                    f"| `{sub['meta']['label']}` | `{opp_lb}` | `{r['wdl']}` | **{r['score_pct']:.2f}%** | "
                    f"[{r['paired_ci95_pct'][0]:.1f}, {r['paired_ci95_pct'][1]:.1f}] | "
                    f"`{r['seat_skew_pp']:+.1f}pp` | {r['avg_round']:.2f} | {r['r25_pct']:.1f}% | "
                    f"{r['smfc_per_g']:.2f} | {r['gz_per_g']:.2f} |"
                )
        lines.append("")

    # Per-Member Breakdown for True-Sampled Ensembles
    ens_subjects = [s for s in subjects if s["meta"].get("is_ensemble")]
    if ens_subjects:
        lines.append("## 6. True-Sampled Ensemble Per-Member Breakdown")
        lines.append("")
        for sub in ens_subjects:
            elabel = sub["meta"]["label"]
            lines.append(f"### Ensemble `{elabel}` (`eff_support={sub['meta']['eff_support']:.3f}`)")
            lines.append("")
            lines.append("| Suite / Match | Member | Target Wt | Sampled N (Emp Wt) | `W-D-L` | Member WR% [Wilson 95% CI] |")
            lines.append("| :--- | :--- | ---: | :---: | :---: | :---: |")

            def _emit_pm(tag_s: str, pm_dict: Optional[Dict[str, Any]]) -> None:
                if not pm_dict:
                    return
                for mname, mv in pm_dict.items():
                    if mname.startswith("_"):
                        continue
                    wr_s = (
                        f"{mv['wr_pct']:.2f}% [{mv['wilson_ci95_pct'][0]:.1f}, {mv['wilson_ci95_pct'][1]:.1f}]"
                        if mv["wr_pct"] is not None
                        else "n/a"
                    )
                    lines.append(
                        f"| `{tag_s}` | `{mname}` | {100.0 * mv['target_weight']:.2f}% | "
                        f"{mv['sampled_games']} ({100.0 * mv['empirical_weight']:.1f}%) | "
                        f"`{mv['wdl']}` | {wr_s} |"
                    )

            emitted_names = list(suites_run)
            if "ood25" in sub["suites"] and "ood25" not in emitted_names:
                emitted_names.append("ood25")
            for sname in emitted_names:
                sdata = sub["suites"][sname]
                if sname in ("ood9", "ood_ext", "ood25", "train_r14", "gauntlet"):
                    _emit_pm(sname, sdata.get("per_member"))
                elif sname == "dfa_ref":
                    for mslug, md in sdata["per_map"].items():
                        _emit_pm(f"dfa_ref:{mslug}", md.get("per_member"))
                elif sname == "v4_heldout":
                    for olb, od in sdata["matches"].items():
                        _emit_pm(f"v4:{olb}", od.get("per_member"))
                elif sname == "forks":
                    for olb, od in sdata["opponents"].items():
                        _emit_pm(f"forks:{olb}", od.get("per_member"))
            lines.append("")

    return "\n".join(lines) + "\n"


# =============================================================================
# CLI Entrypoint
# =============================================================================

def parse_suites(raw: str) -> List[str]:
    out: List[str] = []
    seen = set()
    for tok in raw.split(","):
        t = tok.strip().lower()
        if not t:
            continue
        if t == "all":
            for s in DEFAULT_SUITES:
                if s not in seen:
                    seen.add(s)
                    out.append(s)
        else:
            if t not in ALL_VALID_SUITES:
                raise ValueError(f"Unknown suite '{t}'. Valid: all, {', '.join(ALL_VALID_SUITES)}")
            if t not in seen:
                seen.add(t)
                out.append(t)
    if not out:
        raise ValueError("No evaluation suites selected.")
    return out


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Unified Multi-Map V5 Acceptance Suite (single checkpoints + true game-sampled ensembles)."
    )
    p.add_argument(
        "--ckpts",
        nargs="*",
        default=[],
        help="Single V5 checkpoints (`label=path.pt` or `path.pt`, optional `:z` suffix; supports 1102 and 1103 obs_dim).",
    )
    p.add_argument(
        "--ensemble-json",
        type=str,
        default="",
        help="Payoff JSON (`payoff_*_deploy_minimax.json`) for true game-by-game ensemble sampling.",
    )
    p.add_argument("--ensemble-label", type=str, default="deploy_minimax", help="Display label for --ensemble-json.")
    p.add_argument(
        "--ensemble-view",
        type=str,
        default="auto",
        choices=("auto", "deploy_minimax", "nash"),
        help="Which weight block to read from --ensemble-json (default: auto -> deploy_minimax if present else nash).",
    )
    p.add_argument("--ensemble-min-weight", type=float, default=1e-6, help="Drop ensemble members below this weight.")
    p.add_argument(
        "--suites",
        type=str,
        default="all",
        help="Comma-separated suites: `all` (ood9,dfa_ref,gauntlet,v4_heldout,forks) or subset (+ optional `ood_ext`, `ood25`, `train_r14`).",
    )
    p.add_argument(
        "--games",
        type=int,
        default=0,
        help="Optional global game-count override for every sub-eval (0 = use canonical production defaults).",
    )
    p.add_argument(
        "--ood-games-per-map",
        "--ood-games",
        dest="ood_games_per_map",
        type=int,
        default=50,
        help="Games/map/bot for OOD9, OOD_EXT, OOD25 & TRAIN_R14 (default: 50).",
    )
    p.add_argument("--dfa-offside-games", type=int, default=400, help="Games on offside for dfa_ref (default: 400).")
    p.add_argument("--dfa-map-games", type=int, default=100, help="Games/map on secondary dfa_ref maps (default: 100).")
    p.add_argument("--gauntlet-games-per-bot", type=int, default=200, help="Games/bot for 10-Bot Gauntlet (default: 200).")
    p.add_argument("--v4-games", type=int, default=400, help="Mirrored games/opponent for v4_heldout (default: 400).")
    p.add_argument("--fork-games", type=int, default=400, help="Mirrored games/opponent for forks (default: 400).")
    p.add_argument("--fork-archive", type=str, default=DEFAULT_FORK_ARCHIVE)
    p.add_argument("--fork-v4-ckpt", type=str, default=DEFAULT_FORK_V4_CKPT)
    p.add_argument("--fork-v5-ckpt", type=str, default=DEFAULT_FORK_V5_CKPT)
    p.add_argument("--batch-size", type=int, default=128, help="Concurrent VecOffsideEnv batch size (default: 128).")
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--strategy-z", type=str, default="", choices=("", "uncond", "rush", "farm", "macro", "zero"))
    p.add_argument("--no-sim2real", action="store_true", help="Disable sim2real obs mask (default: sim2real=True).")
    p.add_argument(
        "--per-ckpt-v4-sim2real",
        action="store_true",
        help="Match each V4 opponent's sim2real mask to its saved checkpoint metadata.",
    )
    p.add_argument("--greedy", action="store_true")
    p.add_argument(
        "--no-multimap-batch",
        action="store_true",
        help="Disable multi-map VecOffsideEnv batching in OOD/TRAIN_R14 suites (debug/parity mode).",
    )
    p.add_argument(
        "--no-cuda-graph",
        action="store_true",
        help="Disable static CUDA Graph inference in bot evaluators (debug/parity mode).",
    )
    p.add_argument("--strict-sim-hash", action="store_true", help="Reject checkpoints with mismatched sim_hash.")
    p.add_argument("--boot-resamples", type=int, default=5000)
    p.add_argument("--seed", type=int, default=202614)
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--out-json", type=str, default="")
    p.add_argument("--out-md", type=str, default="")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not args.ckpts and not args.ensemble_json:
        raise SystemExit("Error: provide at least one --ckpts entry and/or --ensemble-json.")

    suites = parse_suites(args.suites)
    sim2real = not bool(args.no_sim2real)
    use_cuda_graph = not bool(args.no_cuda_graph)
    use_multimap_batch = not bool(args.no_multimap_batch)
    allow_hash_mismatch = not bool(args.strict_sim_hash)

    # Resolve per-suite game counts (honoring global --games override when > 0)
    g_ov = int(args.games)
    ood_g = g_ov if g_ov > 0 else int(args.ood_games_per_map)
    dfa_off_g = g_ov if g_ov > 0 else int(args.dfa_offside_games)
    dfa_sec_g = g_ov if g_ov > 0 else int(args.dfa_map_games)
    gaunt_g = g_ov if g_ov > 0 else int(args.gauntlet_games_per_bot)
    v4_g = max(2, g_ov if g_ov % 2 == 0 else g_ov + 1) if g_ov > 0 else int(args.v4_games)
    fork_g = max(2, g_ov if g_ov % 2 == 0 else g_ov + 1) if g_ov > 0 else int(args.fork_games)

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = torch.device("cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    offside_sim_hash = str(btdb_env.sim_hash(args.data_dir, [OFFSIDE_MAP]))
    sim_phys_ver = str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown"))
    mask_ver = str(getattr(btdb_env, "V5_MASK_VERSION", "unknown"))
    v5_s2r_mask = build_v5_sim2real_mask(int(V5_OBS_DIM), device, amp_dtype) if sim2real else None
    v4_s2r_default = build_v4_sim2real_mask(int(V4_OBS_DIM), device, amp_dtype) if sim2real else None

    t0 = time.perf_counter()
    model_cache: Dict[str, Tuple[Any, Dict[str, Any]]] = {}
    subjects: List[PolicySubject] = []

    for raw_spec in args.ckpts:
        label, path, z_role = parse_labeled_ckpt_spec(raw_spec, default_z=args.strategy_z)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        ck_key = f"{path.resolve()}|{z_role}"
        if ck_key in model_cache:
            model, meta = model_cache[ck_key]
            meta = dict(meta)
        else:
            model, meta = _load_v5_for_eval(
                path,
                device,
                amp_dtype,
                strategy_z=z_role,
                expected_sim_hash=offside_sim_hash,
                allow_hash_mismatch=allow_hash_mismatch,
            )
            model_cache[ck_key] = (model, meta)
            meta = dict(meta)
        meta["label"] = label
        subjects.append(
            PolicySubject(
                label=label,
                is_ensemble=False,
                members=[PolicyMember(name=label, weight=1.0, model=model, meta=meta)],
                eff_support=1.0,
            )
        )
        _log(
            f"Loaded ckpt '{label}': arch={meta['spatial_arch']} obs_dim={meta['obs_dim']} "
            f"ep_locked={meta['has_ep_locked_feature']} upd={meta['update']} dis_res={meta['disable_reserve']}"
        )

    if args.ensemble_json:
        ens_path = _resolve_repo_path(args.ensemble_json)
        if not ens_path.exists():
            raise FileNotFoundError(f"Ensemble JSON not found: {ens_path}")
        ens_subj = load_ensemble_from_payoff_json(
            ens_path,
            label=args.ensemble_label,
            view=args.ensemble_view,
            min_weight=float(args.ensemble_min_weight),
            device=device,
            amp_dtype=amp_dtype,
            expected_sim_hash=offside_sim_hash,
            allow_hash_mismatch=allow_hash_mismatch,
            model_cache=model_cache,
            default_z=args.strategy_z,
        )
        subjects.append(ens_subj)
        _log(
            f"Loaded ensemble '{ens_subj.label}' (view={ens_subj.ensemble_view}, eff_supp={ens_subj.eff_support:.3f}): "
            + ", ".join(f"{m.name}={100.0 * m.weight:.2f}%" for m in ens_subj.members)
        )

    # Pre-load shared opponent models only for requested suites
    v4_opponents: List[Dict[str, Any]] = []
    if "v4_heldout" in suites:
        for spec in DEFAULT_V4_HELDOUT:
            vp = _resolve_repo_path(spec["path"])
            if not vp.exists():
                raise FileNotFoundError(f"Missing V4 held-out opponent checkpoint: {vp}")
            v4_m, v4_ck = load_spatial_model(
                str(vp), device, expected_sim_hash=offside_sim_hash, allow_hash_mismatch=True
            )
            v4_m = v4_m.to(device=device, dtype=amp_dtype).eval()
            if device.type == "cuda":
                v4_m.gru.flatten_parameters()
            if args.per_ckpt_v4_sim2real:
                s2r_i = (
                    build_v4_sim2real_mask(int(V4_OBS_DIM), device, amp_dtype)
                    if bool(v4_ck.get("sim2real", False))
                    else None
                )
            else:
                s2r_i = v4_s2r_default
            v4_opponents.append(
                {
                    "label": spec["label"],
                    "path": str(vp),
                    "is_canary": bool(spec["is_canary"]),
                    "model": v4_m,
                    "s2r_mask": s2r_i,
                }
            )

    fork_snaps: List[Any] = []
    fork_snap_meta: List[Dict[str, Any]] = []
    fork_v4_opp: Optional[Dict[str, Any]] = None
    fork_v5_opp: Optional[PolicySubject] = None
    if "forks" in suites:
        arch_p = _resolve_repo_path(args.fork_archive)
        if not arch_p.exists():
            raise FileNotFoundError(f"Fork archive not found: {arch_p}")
        fork_snaps, fork_snap_meta = select_stratified_fork_snaps(
            str(arch_p), n_snaps=max(1, fork_g // 2), seed=int(args.seed)
        )
        fv4_p = _resolve_repo_path(args.fork_v4_ckpt)
        if not fv4_p.exists():
            raise FileNotFoundError(f"Fork V4 opponent not found: {fv4_p}")
        fv4_m, fv4_ck = load_spatial_model(
            str(fv4_p), device, expected_sim_hash=offside_sim_hash, allow_hash_mismatch=True
        )
        fv4_m = fv4_m.to(device=device, dtype=amp_dtype).eval()
        if device.type == "cuda":
            fv4_m.gru.flatten_parameters()
        fv4_s2r = (
            (build_v4_sim2real_mask(int(V4_OBS_DIM), device, amp_dtype) if bool(fv4_ck.get("sim2real", False)) else None)
            if args.per_ckpt_v4_sim2real
            else v4_s2r_default
        )
        fork_v4_opp = {"label": "c3_t256_fork25", "path": str(fv4_p), "model": fv4_m, "s2r_mask": fv4_s2r}

        fv5_p = _resolve_repo_path(args.fork_v5_ckpt)
        if not fv5_p.exists():
            raise FileNotFoundError(f"Fork V5 opponent not found: {fv5_p}")
        fv5_m, fv5_meta = _load_v5_for_eval(
            fv5_p, device, amp_dtype, expected_sim_hash=offside_sim_hash, allow_hash_mismatch=True
        )
        fv5_meta["label"] = "v5_randlock_anchor"
        fork_v5_opp = PolicySubject(
            label="v5_randlock_anchor",
            is_ensemble=False,
            members=[PolicyMember(name="v5_randlock_anchor", weight=1.0, model=fv5_m, meta=fv5_meta)],
        )

    # Execute requested suites for each subject
    subject_reports: List[Dict[str, Any]] = []
    for s_idx, subj in enumerate(subjects):
        _log(f"=== Evaluating Subject {s_idx + 1}/{len(subjects)}: {subj.label} ===")
        suite_results: Dict[str, Any] = {}
        ood_raw_cache: Dict[str, Dict[str, Any]] = {}

        if "ood9" in suites:
            suite_results["ood9"] = run_suite_ood(
                subj,
                maps_spec=OOD9_MAPS,
                suite_name="ood9",
                data_dir=args.data_dir,
                games_per_map=ood_g,
                batch_size=args.batch_size,
                frame_skip=args.frame_skip,
                max_ticks=args.max_ticks,
                greedy=args.greedy,
                sim2real_mask=v5_s2r_mask,
                device=device,
                amp_dtype=amp_dtype,
                seed=int(args.seed),
                n_boot=int(args.boot_resamples),
                reuse_raw_by_map=ood_raw_cache,
                use_cuda_graph=use_cuda_graph,
                use_multimap_batch=use_multimap_batch,
            )

        if "ood_ext" in suites:
            suite_results["ood_ext"] = run_suite_ood(
                subj,
                maps_spec=OOD_EXT_MAPS,
                suite_name="ood_ext",
                data_dir=args.data_dir,
                games_per_map=ood_g,
                batch_size=args.batch_size,
                frame_skip=args.frame_skip,
                max_ticks=args.max_ticks,
                greedy=args.greedy,
                sim2real_mask=v5_s2r_mask,
                device=device,
                amp_dtype=amp_dtype,
                seed=int(args.seed) + 500,
                n_boot=int(args.boot_resamples),
                reuse_raw_by_map=ood_raw_cache,
                use_cuda_graph=use_cuda_graph,
                use_multimap_batch=use_multimap_batch,
            )

        if "ood25" in suites or ("ood9" in suites and "ood_ext" in suites):
            suite_results["ood25"] = run_suite_ood(
                subj,
                maps_spec=OOD25_MAPS,
                suite_name="ood25",
                data_dir=args.data_dir,
                games_per_map=ood_g,
                batch_size=args.batch_size,
                frame_skip=args.frame_skip,
                max_ticks=args.max_ticks,
                greedy=args.greedy,
                sim2real_mask=v5_s2r_mask,
                device=device,
                amp_dtype=amp_dtype,
                seed=int(args.seed) + 900,
                n_boot=int(args.boot_resamples),
                reuse_raw_by_map=ood_raw_cache,
                use_cuda_graph=use_cuda_graph,
                use_multimap_batch=use_multimap_batch,
            )

        if "train_r14" in suites:
            suite_results["train_r14"] = run_suite_ood(
                subj,
                maps_spec=TRAIN_R14_MAPS,
                suite_name="train_r14",
                data_dir=args.data_dir,
                games_per_map=ood_g,
                batch_size=args.batch_size,
                frame_skip=args.frame_skip,
                max_ticks=args.max_ticks,
                greedy=args.greedy,
                sim2real_mask=v5_s2r_mask,
                device=device,
                amp_dtype=amp_dtype,
                seed=int(args.seed) + 1200,
                n_boot=int(args.boot_resamples),
                reuse_raw_by_map=None,
                use_cuda_graph=use_cuda_graph,
                use_multimap_batch=use_multimap_batch,
            )

        if "dfa_ref" in suites:
            suite_results["dfa_ref"] = run_suite_dfa_ref(
                subj,
                data_dir=args.data_dir,
                offside_games=dfa_off_g,
                secondary_games=dfa_sec_g,
                batch_size=args.batch_size,
                frame_skip=args.frame_skip,
                max_ticks=args.max_ticks,
                greedy=args.greedy,
                sim2real_mask=v5_s2r_mask,
                device=device,
                amp_dtype=amp_dtype,
                seed=int(args.seed),
                n_boot=int(args.boot_resamples),
                use_cuda_graph=use_cuda_graph,
            )

        if "gauntlet" in suites:
            suite_results["gauntlet"] = run_suite_gauntlet(
                subj,
                data_dir=args.data_dir,
                games_per_bot=gaunt_g,
                batch_size=args.batch_size,
                frame_skip=args.frame_skip,
                max_ticks=args.max_ticks,
                greedy=args.greedy,
                sim2real_mask=v5_s2r_mask,
                device=device,
                amp_dtype=amp_dtype,
                seed=int(args.seed),
                n_boot=int(args.boot_resamples),
                use_cuda_graph=use_cuda_graph,
            )

        if "v4_heldout" in suites:
            suite_results["v4_heldout"] = run_suite_v4_heldout(
                subj,
                v4_opponents,
                data_dir=args.data_dir,
                n_games=v4_g,
                batch_size=args.batch_size,
                frame_skip=args.frame_skip,
                max_ticks=args.max_ticks,
                greedy=args.greedy,
                v5_s2r_mask=v5_s2r_mask,
                device=device,
                amp_dtype=amp_dtype,
                seed=int(args.seed),
                n_boot=int(args.boot_resamples),
            )

        if "forks" in suites:
            assert fork_v4_opp is not None and fork_v5_opp is not None
            suite_results["forks"] = run_suite_forks(
                subj,
                snaps=fork_snaps,
                snap_meta=fork_snap_meta,
                archive_path=str(args.fork_archive),
                fork_v4_opp=fork_v4_opp,
                fork_v5_opp=fork_v5_opp,
                data_dir=args.data_dir,
                batch_size=args.batch_size,
                frame_skip=args.frame_skip,
                max_ticks=args.max_ticks,
                greedy=args.greedy,
                v5_s2r_mask=v5_s2r_mask,
                device=device,
                amp_dtype=amp_dtype,
                seed=int(args.seed),
                n_boot=int(args.boot_resamples),
            )

        subject_reports.append(
            {
                "meta": subj.to_meta_dict(),
                "ood_splits_summary": build_ood_splits_summary(suite_results),
                "suites": suite_results,
            }
        )

    elapsed = round(time.perf_counter() - t0, 2)
    report: Dict[str, Any] = {
        "schema": "v5_r14_multimap_acceptance_v1",
        "timestamp_utc": _utc_now(),
        "elapsed_s": elapsed,
        "env": {
            "offside_sim_hash": offside_sim_hash,
            "sim_physics_version": sim_phys_ver,
            "mask_version": mask_ver,
            "v5_obs_dim": int(V5_OBS_DIM),
            "v5_num_types": int(V5_NUM_TYPES),
            "device": str(device),
            "dtype": str(amp_dtype),
        },
        "config": {
            "suites": suites,
            "games_override": g_ov,
            "ood_games_per_map": ood_g,
            "dfa_offside_games": dfa_off_g,
            "dfa_map_games": dfa_sec_g,
            "gauntlet_games_per_bot": gaunt_g,
            "v4_games": v4_g,
            "fork_games": fork_g,
            "batch_size": int(args.batch_size),
            "frame_skip": int(args.frame_skip),
            "max_ticks": int(args.max_ticks),
            "sim2real": sim2real,
            "greedy": bool(args.greedy),
            "use_cuda_graph": bool(use_cuda_graph),
            "use_multimap_batch": bool(use_multimap_batch),
            "seed": int(args.seed),
            "boot_resamples": int(args.boot_resamples),
        },
        "subjects": subject_reports,
    }

    md = render_markdown_report(report)
    if args.out_json:
        p_j = Path(args.out_json)
        p_j.parent.mkdir(parents=True, exist_ok=True)
        p_j.write_text(json.dumps(report, indent=2), encoding="utf-8")
        _log(f"[SAVED] JSON -> {p_j}")
    if args.out_md:
        p_m = Path(args.out_md)
        p_m.parent.mkdir(parents=True, exist_ok=True)
        p_m.write_text(md, encoding="utf-8")
        _log(f"[SAVED] Markdown -> {p_m}")
    if not args.out_md:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
