"""
Priority #4 — `RandLock U[14..26] (+Blimps)` Optional Curriculum Module (`rl/rand_lock.py`).

Clean, reusable NumPy/PyTorch controller for randomized mid/late-game send locking:
  - Dynamically derives ALL 9 locked sends by name from `data/sends.toml` + action-name list
    (works for BOTH V4 `46`-type and V5 `52`-type; zero hardcoded magic IDs!):
      SpacedLeads, CamoLeads, GroupedZebras, RegrowRainbows, CamoRegrowRainbows,
      GroupedRainbows, Moab, FastCooldownCeramic, Bfb.
  - Samples per-episode unlock round uniformly from `U[14..26]` inclusive when locked.
  - Smooth probability schedule `prob(upd)` annealing `1.0 -> 0.0` with a hard guarantee
    of `>= 400` completely unlocked full-rules updates at the end (`total_updates - anneal_end >= 400`).
  - Exposes `ep_locked_feature(cur_rounds)` (`1.0` while `ep_locked && cur_round < unlock_round`,
    else `0.0`) ready to feed into actor/critic observations with zero distribution cliff!
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


# Exact 9 sends specified by Priority #4 (`RandLock U[14..26] (+Blimps)`).
RAND_LOCK_SEND_NAMES: Tuple[str, ...] = (
    "SpacedLeads",
    "CamoLeads",
    "GroupedZebras",
    "RegrowRainbows",
    "CamoRegrowRainbows",
    "GroupedRainbows",
    "Moab",
    "FastCooldownCeramic",
    "Bfb",
)

MIN_FINAL_UNLOCKED_UPDATES: int = 400


def _strip_send_prefix(name: str) -> str:
    s = str(name).strip()
    return s[4:] if s.startswith("Send") else s


def parse_sends_toml(data_dir: Union[str, Path] = "data") -> List[str]:
    """
    Parses all `[[sends]]` block names from `data/sends.toml` in exact `send_idx` order.
    Returns bare send names (e.g. `['GroupedReds', ..., 'GroupedRainbows']`).
    """
    sends_toml_path = Path(data_dir) / "sends.toml"
    if not sends_toml_path.exists():
        raise FileNotFoundError(f"Missing sends config: {sends_toml_path}")
    raw_names: List[str] = []
    in_send = False
    for raw_line in sends_toml_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line == "[[sends]]":
            in_send = True
            continue
        if line.startswith("["):
            in_send = False
            continue
        if in_send:
            m = re.match(r'^name\s*=\s*"([^"]+)"\s*$', line)
            if m:
                raw_names.append(m.group(1))
                in_send = False
    if not raw_names:
        raise ValueError(f"No [[sends]] entries parsed from {sends_toml_path}")
    return raw_names


def build_default_action_names(arch: str, data_dir: Union[str, Path] = "data") -> List[str]:
    """
    Builds canonical action-name lists for V4 (`46`-type) or V5 (`52`-type),
    cross-checking against `btdb_env` if installed.
    """
    arch_norm = str(arch).strip().lower()
    toml_bare = parse_sends_toml(data_dir)
    toml_prefixed = [f"Send{nm}" for nm in toml_bare]

    if arch_norm == "v5":
        try:
            import btdb_env  # type: ignore

            if hasattr(btdb_env, "V5_ACTION_NAMES"):
                v5_names = [str(n) for n in btdb_env.V5_ACTION_NAMES]
                env_sends = [n for n in v5_names if n.startswith("Send")]
                if env_sends != toml_prefixed:
                    raise RuntimeError(
                        f"Send ordering mismatch between sends.toml and btdb_env.V5_ACTION_NAMES: "
                        f"toml={toml_prefixed} vs env={env_sends}"
                    )
                return v5_names
        except ImportError:
            pass
        # Canonical V5 prefix (28 non-send actions) + 24 sends = 52
        v5_prefix = [
            "Wait1", "Wait4", "Wait12",
            "PlaceDart", "PlaceFarm", "PlaceAce",
            "UpgradeP1", "UpgradeP2", "Sell",
            "SetTargetFirst", "SetTargetLast", "SetTargetStrong", "SetTargetClose",
            "SetAceCircle", "SetAceFigInf", "SetAceFig8",
            "Ability", "CollectBank",
            "ReserveUpgradeP1", "ReserveUpgradeP2",
            "ReservePlaceDart", "ReservePlaceFarm", "ReservePlaceAce", "CancelReserve",
            "TowerBoost", "BloonBoost",
            "PlaceSpikesSentExit", "PlaceSpikesAiExit",
        ]
        return v5_prefix + toml_prefixed

    if arch_norm == "v4":
        # Canonical V4 46-type spatial layout:
        #   0..17  : non-send actions
        #   18..40 : sends 0..22 from sends.toml
        #   41..44 : SpikesGoal, SpikesMid, SellAce, ToggleDartTarget
        #   45     : send 23 (GroupedRainbows) appended to preserve indices 0..44
        if len(toml_prefixed) != 24:
            raise ValueError(f"Expected 24 sends in sends.toml for V4 46-type layout, got {len(toml_prefixed)}")
        v4_prefix = [
            "Noop", "PlaceDart", "PlaceFarm", "PlaceAce",
            "UpgDartP1", "UpgDartP2", "UpgFarmP1", "UpgFarmP2",
            "UpgAceP1", "UpgAceP2", "SellFarm", "SellDart",
            "CycleAcePath", "ActSMFC", "ActGZ", "CollectBank",
            "TowerBoost", "BloonBoost",
        ]
        v4_mid = ["SpikesGoal", "SpikesMid", "SellAce", "ToggleDartTarget"]
        names = v4_prefix + toml_prefixed[:23] + v4_mid + [toml_prefixed[23]]
        assert len(names) == 46
        return names

    raise ValueError(f"Unsupported arch '{arch}'; expected 'v4' or 'v5'")


def resolve_rand_lock_action_indices(
    arch: str = "v5",
    *,
    data_dir: Union[str, Path] = "data",
    action_names: Optional[Sequence[str]] = None,
    send_names: Sequence[str] = RAND_LOCK_SEND_NAMES,
) -> Tuple[np.ndarray, List[int], List[Tuple[str, int, int]]]:
    """
    Dynamically derives action-type indices AND `data/sends.toml` send indices for
    all requested `send_names` (defaults to all 9 `RandLock (+Blimps)` sends).

    Never hardcodes magic action IDs: resolves strictly by matching send names
    against `data/sends.toml` and `action_names` (V4 46-type or V5 52-type).

    Returns:
      - `action_indices`: sorted `np.ndarray[int64]` of action-type indices
      - `send_indices`: matching `List[int]` of `data/sends.toml` send indices (`0..23`)
      - `resolved`: `List[Tuple[bare_name, action_idx, send_idx]]` sorted by `action_idx`
    """
    toml_bare = parse_sends_toml(data_dir)
    toml_to_send_idx = {nm: idx for idx, nm in enumerate(toml_bare)}

    act_names = list(action_names) if action_names is not None else build_default_action_names(arch, data_dir=data_dir)

    # Build lookup from bare send name -> action index using action_names
    bare_to_act_idx: Dict[str, int] = {}
    for act_idx, aname in enumerate(act_names):
        s_aname = str(aname).strip()
        if s_aname.startswith("Send"):
            bare = _strip_send_prefix(s_aname)
            if bare in toml_to_send_idx:
                bare_to_act_idx[bare] = act_idx
        elif s_aname in toml_to_send_idx:
            bare_to_act_idx[s_aname] = act_idx

    # Cross-check: every sends.toml send should be present in action_names if using standard lists
    resolved: List[Tuple[str, int, int]] = []
    seen: set[str] = set()
    for raw_req in send_names:
        bare = _strip_send_prefix(raw_req)
        if bare in seen:
            continue
        seen.add(bare)
        if bare not in toml_to_send_idx:
            raise KeyError(
                f"RandLock send '{raw_req}' (bare='{bare}') not found in {Path(data_dir) / 'sends.toml'}: "
                f"{sorted(toml_to_send_idx)}"
            )
        if bare not in bare_to_act_idx:
            raise KeyError(
                f"RandLock send '{raw_req}' (bare='{bare}') not found in action_names for arch='{arch}'"
            )
        resolved.append((bare, int(bare_to_act_idx[bare]), int(toml_to_send_idx[bare])))

    resolved.sort(key=lambda t: t[1])
    action_indices = np.asarray([t[1] for t in resolved], dtype=np.int64)
    send_indices = [t[2] for t in resolved]
    return action_indices, send_indices, resolved


class RandLockController:
    """
    Reusable NumPy/PyTorch controller for Priority #4 `RandLock U[14..26] (+Blimps)`.

    Key invariants:
      - All 9 rush+blimp sends derived dynamically by name from `data/sends.toml` + `action_names`.
      - Per-episode unlock round sampled uniformly from `U[min_round..max_round]` inclusive
        (default `U[14..26]`).
      - Smooth annealing schedule (`cosine` or `linear`) from `prob_start` (default `1.0`)
        to `prob_end` (default `0.0`) over `[anneal_start, anneal_end]`.
      - Hard guarantee of `>= 400` completely unlocked full-rules updates at the end:
        `assert total_updates - anneal_end >= 400`.
      - `ep_locked_feature(cur_rounds)` returns `1.0` while `ep_locked && cur_round < unlock_round`,
        else `0.0`, ready to concatenate into actor/critic obs so there is zero distribution cliff.
    """

    def __init__(
        self,
        num_envs: int,
        *,
        arch: str = "v5",
        total_updates: int = 1000,
        anneal_start: int = 0,
        anneal_end: int = 600,
        prob_start: float = 1.0,
        prob_end: float = 0.0,
        min_round: int = 14,
        max_round: int = 26,
        schedule: str = "cosine",
        min_final_unlocked_updates: int = MIN_FINAL_UNLOCKED_UPDATES,
        data_dir: Union[str, Path] = "data",
        action_names: Optional[Sequence[str]] = None,
        send_names: Sequence[str] = RAND_LOCK_SEND_NAMES,
        seed: int = 0,
    ) -> None:
        if int(num_envs) <= 0:
            raise ValueError(f"num_envs must be positive, got {num_envs}")
        if int(min_round) <= 0 or int(max_round) < int(min_round):
            raise ValueError(f"Invalid unlock round range [{min_round}, {max_round}]")
        if int(anneal_start) < 0 or int(anneal_end) < int(anneal_start):
            raise ValueError(f"Invalid anneal window [{anneal_start}, {anneal_end}]")
        if not (0.0 <= float(prob_start) <= 1.0) or not (0.0 <= float(prob_end) <= 1.0):
            raise ValueError(f"prob_start/prob_end must lie in [0, 1], got {prob_start}, {prob_end}")
        if str(schedule).lower() not in ("cosine", "linear"):
            raise ValueError(f"Unsupported schedule '{schedule}'; expected 'cosine' or 'linear'")

        # Enforce requested final unlocked full-rules tail (default MIN_FINAL_UNLOCKED_UPDATES = 400).
        if int(min_final_unlocked_updates) < 0:
            raise ValueError(
                f"min_final_unlocked_updates must be >= 0, got {min_final_unlocked_updates}"
            )
        req_unlocked = int(min_final_unlocked_updates)
        final_unlocked = int(total_updates) - int(anneal_end)
        if final_unlocked < req_unlocked:
            raise ValueError(
                f"RandLock requires >= {req_unlocked} final unlocked full-rules updates, "
                f"but total_updates ({total_updates}) - anneal_end ({anneal_end}) = {final_unlocked} < {req_unlocked}"
            )
        if float(prob_end) != 0.0:
            raise ValueError(
                f"RandLock requires prob_end == 0.0 for the final >= {req_unlocked} unlocked updates, "
                f"got prob_end={prob_end}"
            )

        self.num_envs = int(num_envs)
        self.arch = str(arch).strip().lower()
        self.total_updates = int(total_updates)
        self.anneal_start = int(anneal_start)
        self.anneal_end = int(anneal_end)
        self.prob_start = float(prob_start)
        self.prob_end = float(prob_end)
        self.min_round = int(min_round)
        self.max_round = int(max_round)
        self.schedule = str(schedule).lower()
        self.min_final_unlocked_updates = req_unlocked

        self.action_indices, self.send_indices, self.resolved_sends = resolve_rand_lock_action_indices(
            self.arch,
            data_dir=data_dir,
            action_names=action_names,
            send_names=send_names,
        )
        self._action_indices_torch_cache: Dict[str, Any] = {}

        self.rng = np.random.default_rng(int(seed))
        self.ep_locked = np.zeros((self.num_envs,), dtype=np.bool_)
        self.unlock_round = np.zeros((self.num_envs,), dtype=np.int32)
        self.reset_episodes(env_indices=None, upd=0)

    def prob(self, upd: int) -> float:
        """
        Smooth probability schedule `prob(upd)` annealing `prob_start -> 0.0` over
        `[anneal_start, anneal_end]`, strictly `0.0` for all `upd >= anneal_end`.
        """
        u = int(upd)
        if u < self.anneal_start:
            return self.prob_start
        if u >= self.anneal_end:
            return 0.0
        span = max(1, self.anneal_end - self.anneal_start)
        t = float(u - self.anneal_start) / float(span)  # in [0, 1)
        if self.schedule == "cosine":
            # Smooth cosine decay: 1.0 at t=0, 0.0 at t=1
            frac = 0.5 * (1.0 + math.cos(math.pi * t))
            return float(max(0.0, min(1.0, self.prob_end + (self.prob_start - self.prob_end) * frac)))
        # Linear decay
        return float(max(0.0, min(1.0, self.prob_start + (self.prob_end - self.prob_start) * t)))

    def reset_episodes(
        self,
        env_indices: Optional[Union[Sequence[int], np.ndarray]] = None,
        *,
        upd: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Resamples `ep_locked` and per-episode `unlock_round ~ U[min_round..max_round]`
        inclusive for the specified `env_indices` (or all envs when `None`).
        """
        p = self.prob(upd)
        if env_indices is None:
            idx = np.arange(self.num_envs, dtype=np.int64)
        else:
            idx = np.asarray(env_indices, dtype=np.int64).reshape(-1)
        m = int(idx.size)
        if m == 0:
            return self.ep_locked, self.unlock_round

        if p <= 0.0:
            locked_new = np.zeros((m,), dtype=np.bool_)
        elif p >= 1.0:
            locked_new = np.ones((m,), dtype=np.bool_)
        else:
            locked_new = self.rng.random(m) < p

        # Uniform integer in [min_round, max_round] inclusive
        sampled_rounds = self.rng.integers(self.min_round, self.max_round + 1, size=m, dtype=np.int32)
        unlock_new = np.where(locked_new, sampled_rounds, np.int32(0))

        self.ep_locked[idx] = locked_new
        self.unlock_round[idx] = unlock_new
        return self.ep_locked, self.unlock_round

    def _select_state(self, env_indices: Optional[Union[Sequence[int], np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
        if env_indices is None:
            return self.ep_locked, self.unlock_round
        idx = np.asarray(env_indices, dtype=np.int64).reshape(-1)
        return self.ep_locked[idx], self.unlock_round[idx]

    def is_locked_now(
        self,
        cur_rounds: Any,
        env_indices: Optional[Union[Sequence[int], np.ndarray]] = None,
    ) -> np.ndarray:
        """
        Returns boolean mask (`shape (M,)`) that is `True` iff `ep_locked && cur_round < unlock_round`.
        Accepts NumPy arrays, Python sequences, or PyTorch tensors.
        """
        if torch is not None and isinstance(cur_rounds, torch.Tensor):
            r_np = cur_rounds.detach().cpu().numpy().astype(np.int32, copy=False)
        else:
            r_np = np.asarray(cur_rounds, dtype=np.int32)
        ep_l, unl_r = self._select_state(env_indices)
        if r_np.shape != ep_l.shape:
            raise ValueError(f"cur_rounds shape {r_np.shape} != state shape {ep_l.shape}")
        return np.asarray(ep_l & (r_np < unl_r), dtype=np.bool_)

    def ep_locked_feature(
        self,
        cur_rounds: Any,
        env_indices: Optional[Union[Sequence[int], np.ndarray]] = None,
    ) -> Any:
        """
        Returns float32 observation feature (`1.0` while `ep_locked && cur_round < unlock_round`,
        else `0.0`). Preserves tensor type/device if `cur_rounds` is a `torch.Tensor`,
        otherwise returns a `np.ndarray[float32]`.
        """
        active = self.is_locked_now(cur_rounds, env_indices=env_indices)
        feat_np = active.astype(np.float32)
        if torch is not None and isinstance(cur_rounds, torch.Tensor):
            return torch.from_numpy(feat_np).to(device=cur_rounds.device, dtype=torch.float32)
        return feat_np

    def apply_mask_inplace(
        self,
        type_mask: Any,
        cur_rounds: Any,
        *,
        env_indices: Optional[Union[Sequence[int], np.ndarray]] = None,
        type_mask_p1: Optional[Any] = None,
        ext_indices: Optional[Union[Sequence[int], np.ndarray]] = None,
    ) -> int:
        """
        Masks all 9 derived locked sends to `False` in `type_mask` (and optional external P1
        `type_mask_p1` at `ext_indices`) wherever `ep_locked && cur_round < unlock_round`.
        Works transparently on both NumPy boolean arrays and PyTorch boolean tensors!
        Returns the number of currently locked P0 rows.
        """
        if self.action_indices.size == 0:
            return 0
        lock_now = self.is_locked_now(cur_rounds, env_indices=env_indices)
        rows0 = np.flatnonzero(lock_now)
        if rows0.size == 0:
            return 0

        if torch is not None and isinstance(type_mask, torch.Tensor):
            dev = type_mask.device
            dev_key = str(dev)
            if dev_key not in self._action_indices_torch_cache:
                self._action_indices_torch_cache[dev_key] = torch.from_numpy(self.action_indices).to(dev)
            act_t = self._action_indices_torch_cache[dev_key]
            rows0_t = torch.from_numpy(rows0).to(dev)
            type_mask[rows0_t[:, None], act_t[None, :]] = False
            if type_mask_p1 is not None and ext_indices is not None:
                ext_np = np.asarray(ext_indices, dtype=np.int64).reshape(-1)
                if ext_np.size > 0:
                    rows1 = np.flatnonzero(lock_now[ext_np])
                    if rows1.size > 0:
                        rows1_t = torch.from_numpy(rows1).to(type_mask_p1.device)
                        act_t1 = act_t.to(type_mask_p1.device)
                        type_mask_p1[rows1_t[:, None], act_t1[None, :]] = False
        else:
            type_mask[rows0[:, None], self.action_indices[None, :]] = False
            if type_mask_p1 is not None and ext_indices is not None:
                ext_np = np.asarray(ext_indices, dtype=np.int64).reshape(-1)
                if ext_np.size > 0:
                    rows1 = np.flatnonzero(lock_now[ext_np])
                    if rows1.size > 0:
                        type_mask_p1[rows1[:, None], self.action_indices[None, :]] = False

        return int(rows0.size)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "arch": self.arch,
            "num_envs": self.num_envs,
            "total_updates": self.total_updates,
            "anneal_start": self.anneal_start,
            "anneal_end": self.anneal_end,
            "prob_start": self.prob_start,
            "prob_end": self.prob_end,
            "min_round": self.min_round,
            "max_round": self.max_round,
            "schedule": self.schedule,
            "ep_locked": self.ep_locked.tolist(),
            "unlock_round": self.unlock_round.tolist(),
            "action_indices": self.action_indices.tolist(),
            "send_indices": list(self.send_indices),
            "resolved_sends": list(self.resolved_sends),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        ep_l = np.asarray(state["ep_locked"], dtype=np.bool_)
        unl_r = np.asarray(state["unlock_round"], dtype=np.int32)
        if ep_l.shape != (self.num_envs,) or unl_r.shape != (self.num_envs,):
            raise ValueError(
                f"State shape mismatch: got ({ep_l.shape}, {unl_r.shape}), expected ({self.num_envs},)"
            )
        self.ep_locked[:] = ep_l
        self.unlock_round[:] = unl_r
