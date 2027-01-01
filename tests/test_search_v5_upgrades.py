"""
CPU-only unit tests for Search v5 Reviewer #1 + Reviewer #2 Code Upgrades.

Covers:
  1. `reset_critic_farm_inc_res_only`: exact 0.00e+00 actor diff, `critic_farm_inc_res` zeroed,
     `critic_tower_pool_res` & `critic_enc_farm` untouched, plus real `main_s16_search_v4.pt`
     verification (`gz_03_to_04` critic flips positive & `brf_30_to_40` stays positive).
  2. `lift_ace_p2_ptr_crater_init`: no-op when `delta_logits <= 0`, exact ~+22.0 lift on Ace
     UpgradeP2 on real `main_s16_search_v4.pt`, `< 1e-4` leak across all 13 other verbs and
     exact 0.0 diff on all non-Ace towers.
  3. Round-aware `select_gumbel_topk_candidates` across `rounds=None`, `r <= 15`, `16..23`, `>= 24`.
  4. Two-Level Completed-Q & Pointer-Alternative Probing:
     - Exact A/A null property (`KL < 1e-6` on BOTH Head-1 and Head-2 when all Q equal)
     - Positive Head-2 probability lift when alt pointer slot beats primary slot
     - Single visit weight `R_i` Head-1 deduplication (NOT `2 * R_i`)
  5. Head-2 Soft-KL distillation gradient flow into `ptr_query_ace` and `ptr_kl_after < ptr_kl_before`.
  6. `concat_search_datasets` SP + PFSP round-trip + opponent mask forwarding + distillation.
  7. Conservative backward-compatible CLI defaults in `rl.train_v5.parse_args`.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.counterfactual_search import (
    HIGH_LEVERAGE_ROUNDS,
    SearchRoot,
    build_distill_optimizer,
    compute_completed_q_policy_target,
    compute_search_distill_loss,
    compute_soft_kl_distill_loss,
    concat_search_datasets,
    distill_search_targets,
    run_counterfactual_search,
    select_gumbel_topk_candidates,
)
from rl.decoupled_tower_encoder import (
    lift_ace_p2_ptr_crater_init,
    reset_critic_farm_inc_res_only,
)
from rl.train_v5 import (
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_FEAT_DIM,
    V5_ORACLE_K_DEFAULT,
    V5DFAGruPolicy,
    _is_critic_param,
    build_pfsp_slot_tmask_and,
    compute_nash_adapt_probs,
    load_v5_model,
    parse_args,
    select_startup_pfsp_k_slots,
)

MAIN_S16_CKPT = REPO_ROOT / "checkpoints_phase2_v4" / "main_s16_search_v4.pt"
LONG4_ARCHIVE = REPO_ROOT / "data" / "fork_archives" / "multimap_long4_brf_gz_ready_train.btdbarch"


def _set_own_tower(
    obs: torch.Tensor,
    row: int,
    slot: int,
    *,
    kind: str,
    p1: int,
    p2: int,
    x: float = 0.5,
    y: float = 0.5,
    ab_ready: float = 0.0,
) -> None:
    base = OWN_TOWERS_START + slot * TOWER_FEAT_DIM
    obs[row, base : base + TOWER_FEAT_DIM] = 0.0
    obs[row, base + 0] = 1.0
    if kind == "dart":
        obs[row, base + 1] = 1.0
    elif kind == "farm":
        obs[row, base + 2] = 1.0
    elif kind == "ace":
        obs[row, base + 3] = 1.0
    else:
        raise ValueError(f"Unknown tower kind: {kind}")
    obs[row, base + 4] = float(x)
    obs[row, base + 5] = float(y)
    obs[row, base + 6] = float(p1) * 0.25
    obs[row, base + 7] = float(p2) * 0.25
    obs[row, base + 8] = float(ab_ready)
    if kind == "ace":
        obs[row, base + 9] = float(x)
        obs[row, base + 10] = float(y)
        obs[row, base + 11] = 0.0


class _MockPointerVecEnv:
    """
    Pure-CPU mock VecOffsideEnv with multi-tower UpgradeP1 & UpgradeP2 legal slots:
      - slot 0: Dart 2-2 (legal for P1 and P2)
      - slot 1: Farm 3-0 (legal for P1 -> BRF 4-0)
      - slot 2: Farm 4-0 (legal for P2 -> BRF 4-1)
      - slot 3: Ace  0-3 (legal for P2 -> GZ 0-4)
    Supports both `(act_type, arg1)` outcome maps and opponent action recording.
    """

    def __init__(
        self,
        num_envs: int,
        num_maps: int = 2,
        constant_outcome: Optional[int] = None,
        action_arg_win_map: Optional[Dict[Tuple[int, int], int]] = None,
        default_outcome: int = 0,
        seed: int = 123,
    ):
        self.num_envs = int(num_envs)
        self.num_maps = int(num_maps)
        self.oracle_k = V5_ORACLE_K_DEFAULT
        self.oracle_feat_dim = V5_ORACLE_FEAT_DIM
        self.constant_outcome = constant_outcome
        self.action_arg_win_map = dict(action_arg_win_map) if action_arg_win_map is not None else {}
        self.default_outcome = int(default_outcome)

        rng = np.random.default_rng(seed)
        self._cand_feats = rng.uniform(0.0, 1.0, size=(self.num_maps, 3, self.oracle_k, self.oracle_feat_dim)).astype(
            np.float32
        )
        self._cand_feats[:, :, :32, 0] = 1.0
        self._cand_feats[:, :, 32:, 0] = 0.0
        self._cand_xy = rng.uniform(40.0, 760.0, size=(self.num_maps, 3, self.oracle_k, 2)).astype(np.float32)

        self._map_ids = np.zeros((self.num_envs,), dtype=np.int64)
        self._first_at = np.full((self.num_envs,), -1, dtype=np.int64)
        self._first_a1 = np.full((self.num_envs,), -1, dtype=np.int64)
        self._root_obs_f32 = np.zeros((self.num_envs, V5_OBS_DIM), dtype=np.float32)
        self.recorded_p1_actions: list[np.ndarray] = []

    def set_disable_reserve(self, flag: bool) -> None:
        self.disable_reserve = bool(flag)

    def set_wait1_only(self, flag: bool) -> None:
        self.wait1_only = bool(flag)

    def set_forbid_subbrf_farm_p2(self, flag: bool) -> None:
        self.forbid_subbrf_farm_p2 = bool(flag)

    def v5_oracle_table(self, k: int) -> Tuple[np.ndarray, np.ndarray]:
        assert int(k) == self.oracle_k
        return self._cand_feats.copy(), self._cand_xy.copy()

    def restore_groups_from_snapshots(self, snapshots: Sequence[Any], group_size: int) -> None:
        B = len(snapshots)
        assert B * int(group_size) == self.num_envs
        self._first_at.fill(-1)
        self._first_a1.fill(-1)
        for b, snap in enumerate(snapshots):
            lo = b * int(group_size)
            hi = lo + int(group_size)
            mid = int(snap.get("map_id", 0)) if isinstance(snap, dict) else 0
            self._map_ids[lo:hi] = mid % self.num_maps
            obs_row = torch.zeros((1, V5_OBS_DIM), dtype=torch.float32)
            obs_row[0, 0] = 24.0 / 35.0
            obs_row[0, 7] = math.log(18001.0) / 12.0
            _set_own_tower(obs_row, 0, 0, kind="dart", p1=2, p2=2, x=0.35, y=0.45)
            _set_own_tower(obs_row, 0, 1, kind="farm", p1=3, p2=0, x=0.20, y=0.20)
            _set_own_tower(obs_row, 0, 2, kind="farm", p1=4, p2=0, x=0.25, y=0.25)
            _set_own_tower(obs_row, 0, 3, kind="ace", p1=0, p2=3, x=0.55, y=0.50)
            self._root_obs_f32[lo:hi] = obs_row[0].numpy()

    def _write_obs(
        self,
        obs_np: np.ndarray,
        tm_np: np.ndarray,
        pm_np: np.ndarray,
        cand_bits: Optional[np.ndarray],
        map_ids: Optional[np.ndarray],
    ) -> None:
        obs_np[:] = torch.from_numpy(self._root_obs_f32).to(torch.bfloat16).view(torch.uint16).numpy()
        tm_np.fill(False)
        tm_np[:, [0, 3, 4, 5, 6, 7, 8, 28, 29, 30, 31]] = True
        pm_np.fill(0)
        # UpgradeP1 (verb 0): slots 0 (Dart 2-2) and 1 (Farm 3-0)
        pm_np[:, 0] = np.uint32((1 << 0) | (1 << 1))
        # UpgradeP2 (verb 1): slots 0 (Dart 2-2), 2 (Farm 4-0), 3 (Ace 0-3)
        pm_np[:, 1] = np.uint32((1 << 0) | (1 << 2) | (1 << 3))
        # Sell (verb 2): slots 0..3
        pm_np[:, 2] = np.uint32(0xF)
        if cand_bits is not None:
            cand_bits.fill(0)
            cand_bits[:, :, 0] = np.uint64(0xFFFFFFFF)
        if map_ids is not None:
            map_ids[:] = self._map_ids

    def extract_obs_v5_into_bf16(
        self,
        obs0_np: np.ndarray,
        tm0_np: np.ndarray,
        pm0_np: np.ndarray,
        place_mode: str = "oracle_ptr",
        cand_bits_p0: Optional[np.ndarray] = None,
        obs_p1: Optional[np.ndarray] = None,
        type_mask_p1: Optional[np.ndarray] = None,
        ptr_mask_p1: Optional[np.ndarray] = None,
        cand_bits_p1: Optional[np.ndarray] = None,
        map_ids: Optional[np.ndarray] = None,
    ) -> None:
        del place_mode
        self._write_obs(obs0_np, tm0_np, pm0_np, cand_bits_p0, map_ids)
        if obs_p1 is not None and type_mask_p1 is not None and ptr_mask_p1 is not None:
            self._write_obs(obs_p1, type_mask_p1, ptr_mask_p1, cand_bits_p1, None)

    def step_v5_into_bf16(
        self,
        at0_np: np.ndarray,
        a10_np: np.ndarray,
        a20_np: np.ndarray,
        at1_np: Optional[np.ndarray],
        a11_np: Optional[np.ndarray],
        a21_np: Optional[np.ndarray],
        obs0_np: np.ndarray,
        tm0_np: np.ndarray,
        pm0_np: np.ndarray,
        rew_np: np.ndarray,
        done_np: np.ndarray,
        rnd_np: np.ndarray,
        win_np: np.ndarray,
        aw0_np: np.ndarray,
        dt0_np: np.ndarray,
        place_mode: str = "oracle_ptr",
        cand_bits_p0: Optional[np.ndarray] = None,
        obs_p1: Optional[np.ndarray] = None,
        type_mask_p1: Optional[np.ndarray] = None,
        ptr_mask_p1: Optional[np.ndarray] = None,
        cand_bits_p1: Optional[np.ndarray] = None,
        awake_p1: Optional[np.ndarray] = None,
        dt_p1: Optional[np.ndarray] = None,
        map_ids: Optional[np.ndarray] = None,
    ) -> None:
        del a20_np, a11_np, a21_np, place_mode
        if at1_np is not None:
            self.recorded_p1_actions.append(at1_np.copy())
        first_m = self._first_at < 0
        self._first_at[first_m] = at0_np[first_m]
        self._first_a1[first_m] = a10_np[first_m]
        dt0_np[:] = 1
        aw0_np[:] = 1
        if dt_p1 is not None:
            dt_p1[:] = 1
        if awake_p1 is not None:
            awake_p1[:] = 1
        rew_np.fill(0.0)
        rnd_np[:] = 24
        done_np.fill(1.0)
        if self.constant_outcome is not None:
            win_np.fill(int(self.constant_outcome))
        else:
            for i in range(self.num_envs):
                key = (int(self._first_at[i]), int(self._first_a1[i]))
                win_np[i] = int(self.action_arg_win_map.get(key, self.default_outcome))
        self._write_obs(obs0_np, tm0_np, pm0_np, cand_bits_p0, map_ids)
        if obs_p1 is not None and type_mask_p1 is not None and ptr_mask_p1 is not None:
            self._write_obs(obs_p1, type_mask_p1, ptr_mask_p1, cand_bits_p1, None)


def _make_root(
    gru_dim: int = 32,
    z_dim: int = 4,
    round_num: int = 24,
    map_id: int = 0,
    is_selfplay: bool = True,
    opp_league_idx: int = -1,
    opp_slot_idx: int = -1,
) -> SearchRoot:
    return SearchRoot(
        snapshot={"map_id": map_id},
        h_p0=torch.zeros(gru_dim, dtype=torch.float32),
        hc_p0=torch.zeros(gru_dim, dtype=torch.float32),
        h_p1=torch.zeros(gru_dim, dtype=torch.float32),
        z_p0=torch.zeros(z_dim, dtype=torch.float32) if z_dim > 0 else None,
        round=round_num,
        map_id=map_id,
        trigger_reason="entropy",
        is_selfplay=is_selfplay,
        tick=100,
        z_p1=torch.zeros(z_dim, dtype=torch.float32) if z_dim > 0 else None,
        opp_league_idx=opp_league_idx,
        opp_slot_idx=opp_slot_idx,
    )


class TestSurgicalWarmStartResets(unittest.TestCase):
    """Tests `reset_critic_farm_inc_res_only` and `lift_ace_p2_ptr_crater_init`."""

    def test_reset_critic_farm_inc_res_only_synthetic(self) -> None:
        torch.manual_seed(11)
        model = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM,
            map_summary_dim=48,
            tower_encoder_mode="decoupled_v1",
            decoupled_ptr_query=True,
            legal_target_cond=True,
            hidden=64,
            gru_dim=32,
            ptr_dim=16,
        )
        with torch.no_grad():
            for p in model.critic_farm_inc_res.parameters():
                p.normal_(0.0, 0.5)
            for p in model.critic_tower_pool_res.parameters():
                p.normal_(0.0, 0.5)
            model.critic_enc_farm.weight.normal_(0.0, 0.5)

        actor_before = {n: p.detach().clone() for n, p in model.named_parameters() if not _is_critic_param(n)}
        pool_before = {n: p.detach().clone() for n, p in model.critic_tower_pool_res.named_parameters()}
        enc_farm_before = model.critic_enc_farm.weight.detach().clone()

        reset_critic_farm_inc_res_only(model)

        # 1. Exact 0.00e+00 actor diff
        for n, p in model.named_parameters():
            if not _is_critic_param(n):
                diff = (p.detach() - actor_before[n]).abs().max().item()
                self.assertEqual(diff, 0.0, f"Actor param {n} mutated by {diff}")

        # 2. critic_farm_inc_res zero-output
        self.assertTrue(torch.all(model.critic_farm_inc_res.fc2.weight == 0.0))
        self.assertTrue(torch.all(model.critic_farm_inc_res.fc2.bias == 0.0))
        out_inc = model.critic_farm_inc_res(torch.randn(4, 32))
        self.assertEqual(float(out_inc.abs().max().item()), 0.0)

        # 3. critic_tower_pool_res & critic_enc_farm strictly untouched
        for n, p in model.critic_tower_pool_res.named_parameters():
            self.assertTrue(torch.equal(p.detach(), pool_before[n]), f"critic_tower_pool_res.{n} mutated!")
        self.assertTrue(torch.equal(model.critic_enc_farm.weight.detach(), enc_farm_before))

    @unittest.skipUnless(MAIN_S16_CKPT.is_file(), "main_s16_search_v4.pt not available")
    def test_reset_critic_farm_inc_res_only_on_real_main_s16(self) -> None:
        model, _ = load_v5_model(str(MAIN_S16_CKPT), torch.device("cpu"), allow_hash_mismatch=True)
        model.eval()
        actor_before = {n: p.detach().clone() for n, p in model.named_parameters() if not _is_critic_param(n)}
        pool_before = {n: p.detach().clone() for n, p in model.critic_tower_pool_res.named_parameters()}
        enc_farm_before = model.critic_enc_farm.weight.detach().clone()

        reset_critic_farm_inc_res_only(model)

        for n, p in model.named_parameters():
            if not _is_critic_param(n):
                self.assertEqual((p.detach() - actor_before[n]).abs().max().item(), 0.0)
        for n, p in model.critic_tower_pool_res.named_parameters():
            self.assertTrue(torch.equal(p.detach(), pool_before[n]))
        self.assertTrue(torch.equal(model.critic_enc_farm.weight.detach(), enc_farm_before))

        # Verify on real Mondrian cash-ready states (if archive + btdb_env available)
        if LONG4_ARCHIVE.is_file():
            import btdb_env
            from rl.cand_map_summary import build_cand_map_summary
            from scripts.build_fork_archive import load_fork_archive
            from scripts.probe_stage10_critic_dv import (
                _get_cash_from_obs,
                _recompute_own_farm_econ_tail,
                _set_cash_in_obs,
            )

            # Reload a fresh un-reset copy to verify BEFORE -> AFTER sign flip
            model_before, _ = load_v5_model(str(MAIN_S16_CKPT), torch.device("cpu"), allow_hash_mismatch=True)
            model_before.eval()

            env = btdb_env.VecOffsideEnv(
                "data", 1, 6, 42000, 17, 0.0, False, ["data/maps/mondrian.toml"], 0, True, False, 216630
            )
            snaps, _ = load_fork_archive(str(LONG4_ARCHIVE))
            mondrian_snaps = [s for s in snaps if str(getattr(s, "map_slug", "")) == "mondrian"]
            cf_np, _ = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
            ms_m = build_cand_map_summary(torch.from_numpy(cf_np).float())[0:1]

            obs_u16 = np.empty((1, V5_OBS_DIM), dtype=np.uint16)
            tm = np.empty((1, V5_NUM_TYPES), dtype=np.bool_)
            pm = np.empty((1, V5_NUM_PTR_TYPES), dtype=np.uint32)
            cb = np.empty((1, 3, 2), dtype=np.uint64)
            mids = np.empty((1,), dtype=np.int64)
            bits24 = np.uint32(1) << np.arange(24, dtype=np.uint32)

            gz_pre, gz_net = [], []
            brf_pre, brf_net = [], []
            for sn in mondrian_snaps:
                env.restore_env(0, sn)
                env.extract_obs_v5_into_bf16(obs_u16, tm, pm, place_mode="oracle_ptr", cand_bits_p0=cb, map_ids=mids)
                o = ((obs_u16[0].astype(np.uint32) << np.uint32(16)).view(np.float32)).copy()
                tw = o[OWN_TOWERS_START : OWN_TOWERS_START + 24 * TOWER_FEAT_DIM].reshape(24, TOWER_FEAT_DIM)
                pres = tw[:, 0] > 0.5
                p1 = np.rint(tw[:, 6] * 4.0).astype(np.int32)
                p2 = np.rint(tw[:, 7] * 4.0).astype(np.int32)
                pm_p1_b = (pm[0, 0] & bits24) != 0
                pm_p2_b = (pm[0, 1] & bits24) != 0
                ace03 = np.flatnonzero(pres & (tw[:, 3] > 0.5) & (p2 == 3) & pm_p2_b & bool(tm[0, 7]))
                farm30 = np.flatnonzero(pres & (tw[:, 2] > 0.5) & (p1 == 3) & pm_p1_b & bool(tm[0, 6]))
                if ace03.size > 0:
                    sl = int(ace03[0])
                    op, on = o.copy(), o.copy()
                    c_pre = max(_get_cash_from_obs(op), 14250.0)
                    _set_cash_in_obs(op, c_pre)
                    _set_cash_in_obs(on, max(0.0, c_pre - 14000.0))
                    on[OWN_TOWERS_START + sl * TOWER_FEAT_DIM + 7] = 1.0
                    gz_pre.append(op)
                    gz_net.append(on)
                if farm30.size > 0 and len(brf_pre) < 100:
                    sl = int(farm30[0])
                    op, on = o.copy(), o.copy()
                    c_pre = max(_get_cash_from_obs(op), 12750.0)
                    _set_cash_in_obs(op, c_pre)
                    _set_cash_in_obs(on, max(0.0, c_pre - 12500.0))
                    on[OWN_TOWERS_START + sl * TOWER_FEAT_DIM + 6] = 1.0
                    _recompute_own_farm_econ_tail(op)
                    _recompute_own_farm_econ_tail(on)
                    brf_pre.append(op)
                    brf_net.append(on)

            with torch.no_grad():
                self.assertGreater(len(gz_pre), 0, "Expected >=1 cash-ready GZ 0-3 Mondrian snapshot")
                gp = torch.from_numpy(np.stack(gz_pre))
                gn = torch.from_numpy(np.stack(gz_net))
                hc_g = model.init_critic_hidden(gp.shape[0], torch.device("cpu"))
                vp_b = model_before.value_from_raw(model_before.forward_critic_step(gp, hc_g, map_summary=ms_m.expand(gp.shape[0], -1))[0])
                vn_b = model_before.value_from_raw(model_before.forward_critic_step(gn, hc_g, map_summary=ms_m.expand(gn.shape[0], -1))[0])
                dv_gz_before = float((vn_b - vp_b).mean().item())
                vp_a = model.value_from_raw(model.forward_critic_step(gp, hc_g, map_summary=ms_m.expand(gp.shape[0], -1))[0])
                vn_a = model.value_from_raw(model.forward_critic_step(gn, hc_g, map_summary=ms_m.expand(gn.shape[0], -1))[0])
                dv_gz_after = float((vn_a - vp_a).mean().item())
                self.assertLess(dv_gz_before, 0.0, f"Expected pre-reset gz_03_to_04 dV_net < 0, got {dv_gz_before:+.5f}")
                self.assertGreater(dv_gz_after, 0.0, f"Expected post-reset gz_03_to_04 dV_net > 0, got {dv_gz_after:+.5f}")

                self.assertGreater(len(brf_pre), 0, "Expected >=1 cash-ready BRF 3-0 Mondrian snapshot")
                bp = torch.from_numpy(np.stack(brf_pre))
                bn = torch.from_numpy(np.stack(brf_net))
                hc_b = model.init_critic_hidden(bp.shape[0], torch.device("cpu"))
                vp_brf = model.value_from_raw(model.forward_critic_step(bp, hc_b, map_summary=ms_m.expand(bp.shape[0], -1))[0])
                vn_brf = model.value_from_raw(model.forward_critic_step(bn, hc_b, map_summary=ms_m.expand(bn.shape[0], -1))[0])
                dv_brf = float((vn_brf - vp_brf).mean().item())
                self.assertGreater(dv_brf, 0.01, f"Expected brf_30_to_40 dV_net > +0.01 preserved after reset, got {dv_brf:+.5f}")

    @unittest.skipUnless(MAIN_S16_CKPT.is_file(), "main_s16_search_v4.pt not available")
    def test_lift_ace_p2_ptr_crater_init_on_real_main_s16(self) -> None:
        model, _ = load_v5_model(str(MAIN_S16_CKPT), torch.device("cpu"), allow_hash_mismatch=True)
        model.eval()

        # 1. No-op check when delta_logits <= 0
        w_snap = model.ptr_query_ace.weight.detach().clone()
        diag0 = lift_ace_p2_ptr_crater_init(model, delta_logits=0.0)
        self.assertEqual(diag0["applied"], 0.0)
        self.assertTrue(torch.equal(model.ptr_query_ace.weight.detach(), w_snap))

        # 2. Construct multi-tower obs containing Dart(2-3), Farm(3-0, 4-0), Ace(0-3, 0-0, 0-2)
        obs = torch.zeros((1, V5_OBS_DIM), dtype=torch.float32)
        _set_own_tower(obs, 0, 0, kind="dart", p1=2, p2=3, x=0.4, y=0.5)
        _set_own_tower(obs, 0, 1, kind="farm", p1=3, p2=0, x=0.2, y=0.2)
        _set_own_tower(obs, 0, 2, kind="farm", p1=4, p2=0, x=0.3, y=0.2)
        _set_own_tower(obs, 0, 3, kind="ace", p1=0, p2=3, x=0.5, y=0.5)
        _set_own_tower(obs, 0, 4, kind="ace", p1=0, p2=0, x=0.5, y=0.5)
        _set_own_tower(obs, 0, 5, kind="ace", p1=0, p2=2, x=0.5, y=0.5)
        torch.manual_seed(5)
        h = torch.randn((1, model.gru_dim), dtype=torch.float32)

        with torch.no_grad():
            before_by_v = [
                model.tower_ptr_logits(h, obs, torch.tensor([v], dtype=torch.long))[0].clone()
                for v in range(V5_NUM_PTR_TYPES)
            ]

        diag = lift_ace_p2_ptr_crater_init(model, delta_logits=22.0)
        self.assertEqual(diag["applied"], 1.0)
        self.assertLess(diag["max_off_verb_leak"], 1e-4)
        self.assertAlmostEqual(diag["verb1_proj"], 1.0, places=4)

        with torch.no_grad():
            after_by_v = [
                model.tower_ptr_logits(h, obs, torch.tensor([v], dtype=torch.long))[0].clone()
                for v in range(V5_NUM_PTR_TYPES)
            ]

        # Ace 0-3 (slot 3) on verb=1 (UpgradeP2) lifts by ~+22.0
        ace03_lift = float((after_by_v[1][3] - before_by_v[1][3]).item())
        self.assertGreater(ace03_lift, 16.0, f"Expected Ace 0-3 lift ~+22.0, got {ace03_lift:+.4f}")
        self.assertLess(ace03_lift, 28.0, f"Expected Ace 0-3 lift ~+22.0, got {ace03_lift:+.4f}")

        # Exact 0.0 diff on ALL non-Ace towers (slots 0, 1, 2) across ALL 14 verbs
        for v in range(V5_NUM_PTR_TYPES):
            non_ace_diff = (after_by_v[v][:3] - before_by_v[v][:3]).abs().max().item()
            self.assertLess(non_ace_diff, 1e-5, f"Non-Ace tower leaked on verb {v}: {non_ace_diff}")

        # < 1e-4 diff across ALL 13 other verbs (v != 1) even on Ace slots!
        max_other_verb_diff = max(
            (after_by_v[v] - before_by_v[v]).abs().max().item()
            for v in range(V5_NUM_PTR_TYPES)
            if v != 1
        )
        self.assertLess(max_other_verb_diff, 1e-4, f"Off-verb leak exceeded 1e-4: {max_other_verb_diff}")


class TestRoundAwareMacroProbe(unittest.TestCase):
    """Tests round-aware `select_gumbel_topk_candidates`."""

    def _make_logits_favoring_sends(self, B: int, A: int = V5_NUM_TYPES) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = torch.full((B, A), -20.0)
        # Put high logits on Wait(0) and BloonSends(28..35) so macro verbs 4,5,6,7 are NOT in Gumbel top-K naturally
        logits[:, 0] = 20.0
        logits[:, 28:36] = 10.0
        mask = torch.zeros((B, A), dtype=torch.bool)
        mask[:, [0, 3, 4, 5, 6, 7, 28, 29, 30, 31, 32, 33, 34, 35]] = True
        return logits, mask

    def test_rounds_regimes_and_rank0_preserved(self) -> None:
        logits, mask = self._make_logits_favoring_sends(B=4)
        gen = torch.Generator().manual_seed(42)

        # r <= 15 -> injects 4 (PlaceFarm)
        ct_early, cv_early = select_gumbel_topk_candidates(
            logits[:1], mask[:1], K=6, force_macro_probe=True, generator=gen, rounds=[10]
        )
        self.assertEqual(int(ct_early[0, 0].item()), 0)  # rank-0 preserved
        self.assertIn(4, ct_early[0][cv_early[0]].tolist())

        # 16 <= r <= 23 with K=6 and both 6 & 7 legal and absent -> injects BOTH 6 and 7!
        ct_mid, cv_mid = select_gumbel_topk_candidates(
            logits[:1], mask[:1], K=6, force_macro_probe=True, generator=gen, rounds=[19]
        )
        self.assertEqual(int(ct_mid[0, 0].item()), 0)
        mid_set = set(ct_mid[0][cv_mid[0]].tolist())
        self.assertIn(6, mid_set)
        self.assertIn(7, mid_set)

        # 16 <= r <= 23 with K=4 -> injects 1 (6)
        ct_mid4, cv_mid4 = select_gumbel_topk_candidates(
            logits[:1], mask[:1], K=4, force_macro_probe=True, generator=gen, rounds=[19]
        )
        self.assertEqual(int(ct_mid4[0, 0].item()), 0)
        self.assertIn(6, ct_mid4[0][cv_mid4[0]].tolist())

        # r >= 24 with K=6 -> injects 1 from (6, 4) and 1 from (7, 5) -> both 6 and 7
        ct_late, cv_late = select_gumbel_topk_candidates(
            logits[:1], mask[:1], K=6, force_macro_probe=True, generator=gen, rounds=[26]
        )
        self.assertEqual(int(ct_late[0, 0].item()), 0)
        late_set = set(ct_late[0][cv_late[0]].tolist())
        self.assertIn(6, late_set)
        self.assertIn(7, late_set)

        # r >= 24 when 6 is illegal and 7 is illegal -> falls back to 4 (group 1) and 5 (group 2)!
        mask_no67 = mask[:1].clone()
        mask_no67[:, 6] = False
        mask_no67[:, 7] = False
        ct_late_fb, cv_late_fb = select_gumbel_topk_candidates(
            logits[:1], mask_no67, K=6, force_macro_probe=True, generator=gen, rounds=[26]
        )
        late_fb_set = set(ct_late_fb[0][cv_late_fb[0]].tolist())
        self.assertIn(4, late_fb_set)
        self.assertIn(5, late_fb_set)

        # rounds=None -> priority (4, 6, 7, 5, ...) injects 4
        ct_none, cv_none = select_gumbel_topk_candidates(
            logits[:1], mask[:1], K=6, force_macro_probe=True, generator=gen, rounds=None
        )
        self.assertEqual(int(ct_none[0, 0].item()), 0)
        self.assertIn(4, ct_none[0][cv_none[0]].tolist())

    def test_search_v6_high_leverage_rounds_expansion(self) -> None:
        for r in (1, 3, 5, 8, 11, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23):
            self.assertIn(r, HIGH_LEVERAGE_ROUNDS, f"Expected R{r} in HIGH_LEVERAGE_ROUNDS")

    def test_search_v6_unshadowed_r20_place_farm_and_ace_probes(self) -> None:
        logits, mask = self._make_logits_favoring_sends(B=1)

        # r=19 (r < 20): strictly NO change when n_farms=1, n_aces=0!
        # With same seed, results with (n_farms=[1], n_aces=[0]) must be bit-identical to (None, None).
        ct_r19_base, cv_r19_base = select_gumbel_topk_candidates(
            logits, mask, K=8, force_macro_probe=True, generator=torch.Generator().manual_seed(123), rounds=[19]
        )
        ct_r19_v6, cv_r19_v6 = select_gumbel_topk_candidates(
            logits,
            mask,
            K=8,
            force_macro_probe=True,
            generator=torch.Generator().manual_seed(123),
            rounds=[19],
            n_farms=[1],
            n_aces=[0],
        )
        self.assertTrue(torch.equal(ct_r19_base, ct_r19_v6), "r < 20 must be 100% untouched by R20+ probes")
        self.assertTrue(torch.equal(cv_r19_base, cv_r19_v6))
        self.assertNotIn(4, ct_r19_v6[0][cv_r19_v6[0]].tolist())
        self.assertNotIn(5, ct_r19_v6[0][cv_r19_v6[0]].tolist())

        # Also check r=14 (pre-R20 Offside) is bit-identical
        ct_r14_base, _ = select_gumbel_topk_candidates(
            logits, mask, K=8, force_macro_probe=True, generator=torch.Generator().manual_seed(123), rounds=[14]
        )
        ct_r14_v6, _ = select_gumbel_topk_candidates(
            logits,
            mask,
            K=8,
            force_macro_probe=True,
            generator=torch.Generator().manual_seed(123),
            rounds=[14],
            n_farms=[0],
            n_aces=[0],
        )
        self.assertTrue(torch.equal(ct_r14_base, ct_r14_v6))

        # r=20 and r=25 with K=8, n_farms=2 (<4), n_aces=0 (==0), 6 & 7 legal:
        # Must inject 4 AND 5 alongside 6 & 7 without overwriting rank-0 or 6/7!
        for r_test in (20, 21, 25):
            ct_r, cv_r = select_gumbel_topk_candidates(
                logits,
                mask,
                K=8,
                force_macro_probe=True,
                generator=torch.Generator().manual_seed(99),
                rounds=[r_test],
                n_farms=torch.tensor([2]),
                n_aces=torch.tensor([0]),
            )
            self.assertEqual(int(ct_r[0, 0].item()), 0, f"Rank-0 overwritten at R{r_test}")
            chosen_set = set(ct_r[0][cv_r[0]].tolist())
            for req_a in (4, 5, 6, 7):
                self.assertIn(req_a, chosen_set, f"Missing unshadowed macro verb {req_a} at R{r_test}")

        # r=22 when n_farms=4 (>=4) and n_aces=1 (>0): neither 4 nor 5 injected!
        ct_full, cv_full = select_gumbel_topk_candidates(
            logits,
            mask,
            K=8,
            force_macro_probe=True,
            generator=torch.Generator().manual_seed(99),
            rounds=[22],
            n_farms=[4],
            n_aces=[1],
        )
        full_set = set(ct_full[0][cv_full[0]].tolist())
        self.assertIn(6, full_set)
        self.assertIn(7, full_set)
        self.assertNotIn(4, full_set)
        self.assertNotIn(5, full_set)


class TestTwoLevelCompletedQAndPointerDistill(unittest.TestCase):
    """Tests Two-Level Completed-Q A/A null, signal lift, single-weight dedup, Head-2 grad, and concat."""

    def _build_small_decoupled_model(self, seed: int = 7) -> V5DFAGruPolicy:
        torch.manual_seed(seed)
        return V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM,
            map_summary_dim=48,
            tower_encoder_mode="decoupled_v1",
            decoupled_ptr_query=True,
            legal_target_cond=True,
            hidden=64,
            gru_dim=32,
            ptr_dim=16,
        )

    def test_two_level_completed_q_exact_aa_null_head1_and_head2(self) -> None:
        model = self._build_small_decoupled_model(seed=101)
        with torch.no_grad():
            # Force critic root value = exact 0.5 matching constant draw outcome (0)
            model.critic_head[2].weight.zero_()
            model.critic_head[2].bias.zero_()

        roots = [_make_root(gru_dim=32, round_num=24, map_id=0), _make_root(gru_dim=32, round_num=25, map_id=1)]
        mock_env = _MockPointerVecEnv(num_envs=2 * 8 * 4, num_maps=2, constant_outcome=0)
        ds = run_counterfactual_search(
            roots,
            model,
            K=8,
            R=4,
            H=2,
            min_rollouts=4,
            search_env=mock_env,
            c_scale=0.4,
            c_scale_ptr=0.6,
            probe_ptr_alternatives=True,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            seed=77,
        )
        self.assertGreater(ds["stats"]["n_ptr_targets"], 0)
        self.assertTrue(bool(ds["ptr_has_target"].all().item()))

        # Head-1 A/A null check: KL(pi_search_type || pi_prior_type) < 1e-6
        kl_h1_diff = (ds["pi_search_type"] - ds["pi_prior_type"]).abs().max().item()
        self.assertLess(kl_h1_diff, 1e-5)

        # Head-2 A/A null check: recompute prior pointer distribution and check KL < 1e-6
        with torch.no_grad():
            _, h_out, _ = model.forward_actor_step(
                ds["obs_actor"], ds["h_init"], z=ds["z"], map_summary=ds["map_summary"], ptr_mask=ds["ptr_mask_p12"]
            )
            for v in (0, 1):
                p_logits = model.tower_ptr_logits(h_out, ds["obs_actor"], torch.full((2,), v, dtype=torch.long))
                kl_ptr, m_ptr = compute_soft_kl_distill_loss(
                    p_logits, ds["pi_search_ptr"][:, v], ds["ptr_masks_p12"][:, v]
                )
                self.assertLess(float(m_ptr["kl_raw"]), 1e-6, f"Head-2 A/A null failed on verb {v}: KL={m_ptr['kl_raw']}")

    def test_pointer_alt_signal_lift_and_single_visit_weight_dedup(self) -> None:
        model = self._build_small_decoupled_model(seed=202)
        with torch.no_grad():
            # Make slot 3 (Ace 0-3) strictly LOWER logit than slot 0/2 initially so probing must inject it as alt!
            model.ptr_query_ace.weight.zero_()
            model.ptr_query_ace.bias.fill_(-2.0)

        roots = [_make_root(gru_dim=32, round_num=24, map_id=0)]
        # Only (UpgradeP2=7, slot=3 Ace 0-3) wins (+1); everything else loses (-1)!
        mock_env = _MockPointerVecEnv(
            num_envs=1 * 8 * 4,
            num_maps=2,
            action_arg_win_map={(7, 3): 1},
            default_outcome=-1,
        )
        ds = run_counterfactual_search(
            roots,
            model,
            K=8,
            R=4,
            H=2,
            min_rollouts=4,
            search_env=mock_env,
            c_scale=0.4,
            c_scale_ptr=0.6,
            probe_ptr_alternatives=True,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            seed=88,
        )
        self.assertTrue(bool(ds["ptr_has_target"][0, 1].item()))
        # Verify illegal slots have strictly 0.0 mass
        self.assertTrue(torch.all(ds["pi_search_ptr"][0, 1][~ds["ptr_masks_p12"][0, 1]] == 0.0))

        # Verify slot 3 (Ace 0-3) gained strong probability mass over prior!
        with torch.no_grad():
            t_logits, h_out, _ = model.forward_actor_step(
                ds["obs_actor"], ds["h_init"], z=ds["z"], map_summary=ds["map_summary"], ptr_mask=ds["ptr_mask_p12"]
            )
            p2_logits = model.tower_ptr_logits(h_out, ds["obs_actor"], torch.tensor([1], dtype=torch.long))
            p2_prior = F.softmax(p2_logits.masked_fill(~ds["ptr_masks_p12"][:, 1], float("-inf")), dim=-1)
        self.assertGreater(
            float(ds["pi_search_ptr"][0, 1, 3].item()),
            float(p2_prior[0, 1 * 0 + 3].item()) + 0.15,
            "Expected Ace 0-3 slot to gain strong probability mass under Two-Level Completed-Q",
        )

        # Verify single-weight R_i Head-1 deduplication (NOT 2*R_i!)
        ct = ds["cand_types"][0]
        cv = ds["cand_valid"][0]
        qh = ds["q_hat"][0]
        # Build manual deduplicated candidates
        seen_verbs: set[int] = set()
        dedup_ct, dedup_cv, dedup_qh = [], [], []
        for k in range(ct.shape[0]):
            if not bool(cv[k]):
                continue
            a = int(ct[k].item())
            if a in (6, 7) and a in seen_verbs:
                continue
            seen_verbs.add(a)
            dedup_ct.append(a)
            dedup_cv.append(True)
            if a in (6, 7) and bool(ds["ptr_has_target"][0, a - 6].item()):
                # Expected q_verb_eff = cq_ptr["v_target"][0]
                v_i = a - 6
                idx_v = [j for j in range(ct.shape[0]) if bool(cv[j]) and int(ct[j].item()) == a]
                pl_v = model.tower_ptr_logits(h_out, ds["obs_actor"], torch.tensor([v_i], dtype=torch.long))
                cq_p = compute_completed_q_policy_target(
                    pl_v,
                    ds["ptr_masks_p12"][:, v_i],
                    ds["cand_arg1"][:, idx_v],
                    torch.ones((1, len(idx_v)), dtype=torch.bool),
                    ds["q_hat"][:, idx_v],
                    ds["root_val"],
                    visit_counts=4.0,
                    c_visit=50.0,
                    c_scale=0.6,
                )
                dedup_qh.append(float(cq_p["v_target"][0].item()))
            else:
                dedup_qh.append(float(qh[k].item()))
        cq_h1_check = compute_completed_q_policy_target(
            t_logits,
            ds["type_mask"],
            torch.tensor([dedup_ct], dtype=torch.long),
            torch.tensor([dedup_cv], dtype=torch.bool),
            torch.tensor([dedup_qh], dtype=torch.float32),
            ds["root_val"],
            visit_counts=4.0,
            c_visit=50.0,
            c_scale=0.4,
        )
        # Visit count on verb 7 MUST be 4.0 (single R_i), NOT 8.0 (2*R_i)!
        self.assertAlmostEqual(float(cq_h1_check["visit_counts"][0, 7].item()), 4.0, places=5)
        self.assertLess(
            float((cq_h1_check["pi_improved"] - ds["pi_search_type"]).abs().max().item()),
            1e-5,
            "Head-1 pi_search_type did not match single-weight deduplicated Completed-Q!",
        )

        # Verify Head-2 gradient flows directly into ptr_query_ace AND ptr_kl drops!
        model.zero_grad(set_to_none=True)
        loss, m_loss = compute_search_distill_loss(model, ds, ptr_kl_weight=1.0)
        self.assertGreater(m_loss["ptr_kl_loss"], 0.0)
        self.assertGreater(int(m_loss["n_ptr_targets"]), 0)
        loss.backward()
        self.assertIsNotNone(model.ptr_query_ace.weight.grad)
        ace_grad_norm = float(model.ptr_query_ace.weight.grad.norm().item())
        self.assertGreater(ace_grad_norm, 1e-6, "Expected non-zero gradient flowing into ptr_query_ace.weight")

        ace_w_before = model.ptr_query_ace.weight.detach().clone()
        opt_d = build_distill_optimizer(model, actor_lr=2e-3, critic_lr=2e-3)
        dres = distill_search_targets(model, dataset=ds, steps=4, distill_optimizer=opt_d, ptr_kl_weight=1.0)
        self.assertGreater(dres["n_ptr_targets"], 0)
        self.assertLess(dres["ptr_kl_after"], dres["ptr_kl_before"])
        self.assertLess(dres["kl_after"], dres["kl_before"])
        self.assertGreater(float((model.ptr_query_ace.weight.detach() - ace_w_before).abs().max().item()), 1e-5)

    def test_two_level_completed_q_exact_aa_null_with_r20_unshadowed_probes(self) -> None:
        """Verifies exact <1e-6 A/A null on Head-1 and Head-2 when R20+ PlaceFarm(4) & PlaceAce(5) probes fire."""
        model = self._build_small_decoupled_model(seed=109)
        with torch.no_grad():
            model.critic_head[2].weight.zero_()
            model.critic_head[2].bias.zero_()

        class _NoAceLowFarmMockEnv(_MockPointerVecEnv):
            def restore_groups_from_snapshots(self, snapshots: Sequence[Any], group_size: int) -> None:
                super().restore_groups_from_snapshots(snapshots, group_size)
                # Remove Ace (slot 3) so n_farms=2 (<4) and n_aces=0 (==0), triggering BOTH R20+ probes!
                for b in range(len(snapshots)):
                    lo = b * int(group_size)
                    hi = lo + int(group_size)
                    base3 = OWN_TOWERS_START + 3 * TOWER_FEAT_DIM
                    self._root_obs_f32[lo:hi, base3 : base3 + TOWER_FEAT_DIM] = 0.0

        roots = [_make_root(gru_dim=32, round_num=21, map_id=0), _make_root(gru_dim=32, round_num=25, map_id=1)]
        mock_env = _NoAceLowFarmMockEnv(num_envs=2 * 8 * 4, num_maps=2, constant_outcome=0)
        ds = run_counterfactual_search(
            roots,
            model,
            K=8,
            R=4,
            H=2,
            min_rollouts=4,
            search_env=mock_env,
            c_scale=0.5,
            c_scale_ptr=0.8,
            force_macro_probe=True,
            probe_ptr_alternatives=True,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            seed=79,
        )
        # Verify BOTH PlaceFarm(4) and PlaceAce(5) were actively probed into candidates on both roots
        for b in range(2):
            cset = set(ds["cand_types"][b][ds["cand_valid"][b]].tolist())
            self.assertIn(4, cset)
            self.assertIn(5, cset)
            self.assertIn(6, cset)
            self.assertIn(7, cset)

        # Head-1 exact A/A null
        kl_h1_val, m_h1 = compute_soft_kl_distill_loss(
            ds["pi_prior_type"].clamp_min(1e-12).log(), ds["pi_search_type"], ds["type_mask"]
        )
        self.assertLess(float(m_h1["kl_raw"]), 1e-6, f"Head-1 A/A null failed with R20+ probes: KL={m_h1['kl_raw']}")
        self.assertLess(float((ds["pi_search_type"] - ds["pi_prior_type"]).abs().max().item()), 1e-5)

        # Head-2 exact A/A null
        with torch.no_grad():
            _, h_out, _ = model.forward_actor_step(
                ds["obs_actor"], ds["h_init"], z=ds["z"], map_summary=ds["map_summary"], ptr_mask=ds["ptr_mask_p12"]
            )
            for v in (0, 1):
                if bool(ds["ptr_has_target"][:, v].any().item()):
                    p_logits = model.tower_ptr_logits(h_out, ds["obs_actor"], torch.full((2,), v, dtype=torch.long))
                    _, m_ptr = compute_soft_kl_distill_loss(
                        p_logits, ds["pi_search_ptr"][:, v], ds["ptr_masks_p12"][:, v]
                    )
                    self.assertLess(float(m_ptr["kl_raw"]), 1e-6, f"Head-2 A/A null failed on verb {v}: KL={m_ptr['kl_raw']}")

    def test_concat_search_datasets_sp_and_pfsp_roundtrip(self) -> None:
        model = self._build_small_decoupled_model(seed=303)
        opp_model = self._build_small_decoupled_model(seed=404)

        sp_roots = [_make_root(gru_dim=32, round_num=24, map_id=0, is_selfplay=True) for _ in range(2)]
        pf_roots = [
            _make_root(gru_dim=32, round_num=25, map_id=1, is_selfplay=False, opp_league_idx=0, opp_slot_idx=1)
            for _ in range(2)
        ]

        env_sp = _MockPointerVecEnv(num_envs=2 * 6 * 2, num_maps=2, action_arg_win_map={(7, 3): 1}, default_outcome=-1)
        env_pf = _MockPointerVecEnv(num_envs=2 * 6 * 2, num_maps=2, action_arg_win_map={(6, 1): 1}, default_outcome=-1)
        opp_tmask_and = build_pfsp_slot_tmask_and(forbid_farm=True, disable_reserve=True, wait1_only=True, device=torch.device("cpu"))

        ds_sp = run_counterfactual_search(
            sp_roots,
            model,
            K=6,
            R=2,
            H=2,
            min_rollouts=2,
            search_env=env_sp,
            probe_ptr_alternatives=True,
            require_selfplay_roots=True,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            seed=11,
        )
        ds_pf = run_counterfactual_search(
            pf_roots,
            model,
            opp_model=opp_model,
            K=6,
            R=2,
            H=2,
            min_rollouts=2,
            search_env=env_pf,
            probe_ptr_alternatives=True,
            require_selfplay_roots=False,
            opp_tmask_and=opp_tmask_and,
            opp_forbid_subbrf_farm_p2=True,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            seed=12,
        )
        # Verify opp_tmask_and blocked PlaceFarm (4) on P1 opponent steps
        for p1_acts in env_pf.recorded_p1_actions:
            self.assertFalse(bool((p1_acts == 4).any()), "opp_tmask_and failed to block PlaceFarm(4) on PFSP opp")

        merged = concat_search_datasets([ds_sp, ds_pf])
        self.assertEqual(tuple(merged["obs_actor"].shape), (4, V5_OBS_DIM))
        self.assertEqual(tuple(merged["h_init"].shape), (1, 4, 32))
        self.assertEqual(tuple(merged["hc_init"].shape), (1, 4, 32))
        self.assertEqual(tuple(merged["ptr_has_target"].shape), (4, 2))
        self.assertEqual(tuple(merged["pi_search_ptr"].shape), (4, 2, 24))
        self.assertEqual(merged["stats"]["B"], 4)
        self.assertEqual(
            merged["stats"]["n_ptr_targets"],
            ds_sp["stats"]["n_ptr_targets"] + ds_pf["stats"]["n_ptr_targets"],
        )

        opt_d = build_distill_optimizer(model, actor_lr=1e-3, critic_lr=1e-3)
        dres = distill_search_targets(model, dataset=merged, steps=3, distill_optimizer=opt_d, ptr_kl_weight=1.0)
        self.assertLess(dres["kl_after"], dres["kl_before"])
        self.assertLess(dres["ptr_kl_after"], dres["ptr_kl_before"])


class TestTrainV5SearchV5CLIDefaults(unittest.TestCase):
    """Ensures 100% backward-compatible conservative defaults for all new Search v5 CLI flags."""

    def test_conservative_defaults_and_override_parsing(self) -> None:
        ns_def = parse_args([])
        self.assertFalse(ns_def.reset_critic_farm_inc_res_only)
        self.assertEqual(ns_def.reset_ace_p2_crater_lift, 0.0)
        self.assertEqual(ns_def.pfsp_long4_slots, 0)
        self.assertEqual(ns_def.pfsp_init_weights_json, "")
        self.assertEqual(ns_def.search_pfsp_roots, 0)
        self.assertEqual(ns_def.search_pfsp_offside_roots, 0)
        self.assertEqual(ns_def.search_pfsp_long4_roots, 0)
        self.assertEqual(ns_def.search_max_per_map, 2)
        self.assertAlmostEqual(ns_def.search_c_scale, 0.1)
        self.assertAlmostEqual(ns_def.search_ptr_c_scale, -1.0)
        self.assertAlmostEqual(ns_def.search_ptr_kl_weight, 1.0)
        self.assertFalse(ns_def.search_probe_ptr)
        self.assertFalse(ns_def.pfsp_regime_scoped)
        self.assertAlmostEqual(ns_def.search_distill_actor_lr, -1.0)
        self.assertAlmostEqual(ns_def.search_distill_critic_lr, -1.0)

        ns_v5 = parse_args([
            "--reset-critic-farm-inc-res-only",
            "--reset-ace-p2-crater-lift", "22.0",
            "--pfsp-long4-slots", "2",
            "--pfsp-regime-scoped",
            "--search-pfsp-roots", "12",
            "--search-pfsp-offside-roots", "4",
            "--search-pfsp-long4-roots", "4",
            "--search-max-per-map", "3",
            "--search-c-scale", "0.4",
            "--search-ptr-c-scale", "0.6",
            "--search-ptr-kl-weight", "1.5",
            "--search-probe-ptr",
            "--search-distill-actor-lr", "1.5e-4",
            "--search-distill-critic-lr", "2.5e-4",
        ])
        self.assertTrue(ns_v5.reset_critic_farm_inc_res_only)
        self.assertAlmostEqual(ns_v5.reset_ace_p2_crater_lift, 22.0)
        self.assertEqual(ns_v5.pfsp_long4_slots, 2)
        self.assertTrue(ns_v5.pfsp_regime_scoped)
        self.assertEqual(ns_v5.search_pfsp_roots, 12)
        self.assertEqual(ns_v5.search_pfsp_offside_roots, 4)
        self.assertEqual(ns_v5.search_pfsp_long4_roots, 4)
        self.assertEqual(ns_v5.search_max_per_map, 3)
        self.assertAlmostEqual(ns_v5.search_c_scale, 0.4)
        self.assertAlmostEqual(ns_v5.search_ptr_c_scale, 0.6)
        self.assertAlmostEqual(ns_v5.search_ptr_kl_weight, 1.5)
        self.assertTrue(ns_v5.search_probe_ptr)
        self.assertAlmostEqual(ns_v5.search_distill_actor_lr, 1.5e-4)
        self.assertAlmostEqual(ns_v5.search_distill_critic_lr, 2.5e-4)


class TestSearchV7Upgrades(unittest.TestCase):
    """Tests Search v7 surgical upgrades: regime-scoped PFSP, startup guard, and R12+ Bank/BIA ptr probe."""

    def test_compute_nash_adapt_probs_active_mask_exact_zero_and_legacy_parity(self) -> None:
        base = np.array([0.30, 0.0, 0.25, 0.0, 0.25, 0.20, 0.0], dtype=np.float64)
        ema = np.array([0.45, 0.10, 0.72, 0.05, 0.95, 0.60, 0.20], dtype=np.float64)
        games = np.array([5.0, 0.0, 40.0, 0.0, 80.0, 10.0, 0.0], dtype=np.float64)
        mask = base > 0.0

        # 1. Legacy active_mask=None parity: masked 0-weight opps get lifted by min_floor/min_games_explore
        p_legacy = compute_nash_adapt_probs(
            base, ema, games, single_cap=0.30, min_floor=0.015, min_games_explore=25
        )
        self.assertTrue(np.all(p_legacy > 0.0))
        p_all_true = compute_nash_adapt_probs(
            base, ema, games, single_cap=0.30, min_floor=0.015, min_games_explore=25, active_mask=np.ones(7, dtype=bool)
        )
        self.assertTrue(np.allclose(p_legacy, p_all_true, atol=1e-15))

        # 2. active_mask enforces exact 0.000000 on masked entries even with min_floor=0.015 & min_games_explore=25
        for csev in (False, True):
            p_scoped = compute_nash_adapt_probs(
                base,
                ema,
                games,
                single_cap=0.30,
                min_floor=0.015,
                min_games_explore=25,
                continuous_severity=csev,
                active_mask=mask,
            )
            self.assertTrue(np.isfinite(p_scoped).all())
            self.assertTrue(np.all(p_scoped[~mask] == 0.0), f"Masked opp leaked non-zero prob: {p_scoped}")
            self.assertAlmostEqual(float(p_scoped[mask].sum()), 1.0, places=12)
            self.assertAlmostEqual(float(p_scoped.sum()), 1.0, places=12)
            self.assertLessEqual(float(p_scoped[mask].max()), 0.30 + 1e-12)
            self.assertGreaterEqual(float(p_scoped[mask].min()), 0.015 - 1e-12)
            # Matches direct call on active slice identically
            p_direct = compute_nash_adapt_probs(
                base[mask],
                ema[mask],
                games[mask],
                single_cap=0.30,
                min_floor=0.015,
                min_games_explore=25,
                continuous_severity=csev,
            )
            self.assertTrue(np.allclose(p_scoped[mask], p_direct, atol=1e-15))

        # 3. Single active opponent edge case
        mask1 = np.array([False, False, True, False, False, False, False], dtype=bool)
        p_one = compute_nash_adapt_probs(
            base, ema, games, min_floor=0.015, min_games_explore=25, active_mask=mask1
        )
        self.assertEqual(float(p_one[2]), 1.0)
        self.assertTrue(np.all(p_one[~mask1] == 0.0))

        # 4. Works cleanly with ema_offside_wrs & games_offside
        p_off = compute_nash_adapt_probs(
            base,
            ema,
            games,
            ema_offside_wrs=np.array([0.40, 0.0, 0.50, 0.0, 0.90, 0.55, 0.0]),
            games_offside=np.array([15.0, 0.0, 20.0, 0.0, 30.0, 12.0, 0.0]),
            min_floor=0.015,
            min_games_explore=25,
            active_mask=mask,
        )
        self.assertTrue(np.all(p_off[~mask] == 0.0))
        self.assertAlmostEqual(float(p_off.sum()), 1.0, places=12)

    def test_select_startup_pfsp_k_slots_never_picks_zero_prob_opp(self) -> None:
        # K_act = 2 < k_sim = 5: must NEVER pick any 0.0-prob index!
        probs = np.array([0.0, 0.70, 0.0, 0.30, 0.0, 0.0], dtype=np.float64)
        for seed in range(10):
            chosen = select_startup_pfsp_k_slots(probs, k_sim=5, rng=np.random.default_rng(seed))
            self.assertEqual(len(chosen), 5)
            self.assertTrue(all(idx in (1, 3) for idx in chosen), f"Picked masked opp: {chosen}")
            self.assertIn(1, chosen)
            self.assertIn(3, chosen)

        # K_act = 1 < k_sim = 3
        probs1 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
        chosen1 = select_startup_pfsp_k_slots(probs1, k_sim=3, rng=np.random.default_rng(0))
        self.assertEqual(chosen1, [2, 2, 2])

        # K_act = 3 >= k_sim = 2
        probs3 = np.array([0.0, 0.20, 0.50, 0.0, 0.30, 0.0], dtype=np.float64)
        chosen3 = select_startup_pfsp_k_slots(probs3, k_sim=2, rng=np.random.default_rng(0))
        self.assertEqual(chosen3, [2, 4])

    def test_probe_ptr_alternatives_bank_bia_r12_gate_and_aa_null(self) -> None:
        torch.manual_seed(77)
        model = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM,
            map_summary_dim=48,
            tower_encoder_mode="decoupled_v1",
            decoupled_ptr_query=True,
            legal_target_cond=True,
            hidden=64,
            gru_dim=32,
            ptr_dim=16,
        )
        with torch.no_grad():
            model.critic_head[2].weight.zero_()
            model.critic_head[2].bias.zero_()
            # Make Dart towers have much higher UpgradeP2 pointer logit than Farm towers
            # so Farm 2-x is NEVER the primary or 2nd-highest-logit fallback unless bank_2x fires!
            model.ptr_query_dart.weight.zero_()
            model.ptr_query_dart.bias.fill_(3.0)
            model.ptr_query_farm.weight.zero_()
            model.ptr_query_farm.bias.fill_(-3.0)

        class _BankLadderMockEnv(_MockPointerVecEnv):
            """
            Tower layout (no Ace, no 4-x BRF):
              - slot 0: Dart 2-2 (x=0.35, y=0.45)  [Dart, high logit]
              - slot 1: Dart 2-1 (x=0.65, y=0.55)  [Dart, high logit]
              - slot 2: Farm 0-0
              - slot 3: Farm 1-0
              - slot 4: Farm 3-0 (dead P2 branch for Bank)
              - slot 5: optional Farm 2-0 (when include_farm20=True)
            """

            def __init__(self, num_envs: int, include_farm20: bool = True, round_num: int = 12):
                super().__init__(num_envs=num_envs, num_maps=2, constant_outcome=0)
                self.include_farm20 = bool(include_farm20)
                self.round_num = int(round_num)

            def restore_groups_from_snapshots(self, snapshots: Sequence[Any], group_size: int) -> None:
                B = len(snapshots)
                assert B * int(group_size) == self.num_envs
                self._first_at.fill(-1)
                self._first_a1.fill(-1)
                for b, snap in enumerate(snapshots):
                    lo = b * int(group_size)
                    hi = lo + int(group_size)
                    mid = int(snap.get("map_id", 0)) if isinstance(snap, dict) else 0
                    self._map_ids[lo:hi] = mid % self.num_maps
                    obs_row = torch.zeros((1, V5_OBS_DIM), dtype=torch.float32)
                    obs_row[0, 0] = float(self.round_num) / 35.0
                    obs_row[0, 7] = math.log(8001.0) / 12.0
                    _set_own_tower(obs_row, 0, 0, kind="dart", p1=2, p2=2, x=0.35, y=0.45)
                    _set_own_tower(obs_row, 0, 1, kind="dart", p1=2, p2=1, x=0.65, y=0.55)
                    _set_own_tower(obs_row, 0, 2, kind="farm", p1=0, p2=0, x=0.15, y=0.20)
                    _set_own_tower(obs_row, 0, 3, kind="farm", p1=1, p2=0, x=0.20, y=0.20)
                    _set_own_tower(obs_row, 0, 4, kind="farm", p1=3, p2=0, x=0.25, y=0.20)
                    if self.include_farm20:
                        _set_own_tower(obs_row, 0, 5, kind="farm", p1=2, p2=0, x=0.30, y=0.20)
                    self._root_obs_f32[lo:hi] = obs_row[0].numpy()

            def _write_obs(self, obs_np, tm_np, pm_np, cand_bits, map_ids) -> None:
                super()._write_obs(obs_np, tm_np, pm_np, cand_bits, map_ids)
                p2_mask = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)
                if self.include_farm20:
                    p2_mask |= (1 << 5)
                pm_np[:, 1] = np.uint32(p2_mask)

        def _p2_probed_slots(ds: Dict[str, Any]) -> set[int]:
            ct = ds["cand_types"][0]
            cv = ds["cand_valid"][0]
            ca1 = ds["cand_arg1"][0]
            return {int(ca1[k].item()) for k in range(ct.shape[0]) if bool(cv[k]) and int(ct[k].item()) == 7}

        # Case A: round=12 with Farm 2-0 (slot 5) -> MUST probe slot 5 (2-0 Farm) alongside primary Dart!
        env_r12 = _BankLadderMockEnv(num_envs=1 * 8 * 4, include_farm20=True, round_num=12)
        ds_r12 = run_counterfactual_search(
            [_make_root(gru_dim=32, round_num=12, map_id=0)],
            model,
            K=8,
            R=4,
            H=2,
            min_rollouts=4,
            search_env=env_r12,
            c_scale=0.6,
            c_scale_ptr=1.0,
            probe_ptr_alternatives=True,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            seed=91,
        )
        slots_r12 = _p2_probed_slots(ds_r12)
        self.assertIn(5, slots_r12, f"Expected Farm 2-0 (slot 5) probed at round=12, got {slots_r12}")
        self.assertEqual(len(slots_r12), 2)

        # Verify exact < 1e-6 A/A null on BOTH Head-1 and Head-2 when Bank/BIA probe fires!
        _, m_h1 = compute_soft_kl_distill_loss(
            ds_r12["pi_prior_type"].clamp_min(1e-12).log(), ds_r12["pi_search_type"], ds_r12["type_mask"]
        )
        self.assertLess(float(m_h1["kl_raw"]), 1e-6, f"Head-1 A/A null failed: {m_h1['kl_raw']}")
        with torch.no_grad():
            _, h_out, _ = model.forward_actor_step(
                ds_r12["obs_actor"], ds_r12["h_init"], z=ds_r12["z"], map_summary=ds_r12["map_summary"], ptr_mask=ds_r12["ptr_mask_p12"]
            )
            p2_logits = model.tower_ptr_logits(h_out, ds_r12["obs_actor"], torch.tensor([1], dtype=torch.long))
            _, m_h2 = compute_soft_kl_distill_loss(
                p2_logits, ds_r12["pi_search_ptr"][:, 1], ds_r12["ptr_masks_p12"][:, 1]
            )
            self.assertLess(float(m_h2["kl_raw"]), 1e-6, f"Head-2 A/A null failed: {m_h2['kl_raw']}")

        # Case B: round=11 (r < 12) with Farm 2-0 -> MUST NOT probe Farm 2-0; picks both Dart slots {0, 1}!
        env_r11 = _BankLadderMockEnv(num_envs=1 * 8 * 4, include_farm20=True, round_num=11)
        ds_r11 = run_counterfactual_search(
            [_make_root(gru_dim=32, round_num=11, map_id=0)],
            model,
            K=8,
            R=4,
            H=2,
            min_rollouts=4,
            search_env=env_r11,
            c_scale=0.6,
            c_scale_ptr=1.0,
            probe_ptr_alternatives=True,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            seed=91,
        )
        slots_r11 = _p2_probed_slots(ds_r11)
        self.assertEqual(slots_r11, {0, 1}, f"Expected no Bank probe at round=11 (only Darts 0,1), got {slots_r11}")

        # Case C: round=16 WITHOUT Farm 2-0 (only 0-0, 1-0, 3-0 Farms + Darts) -> MUST NOT probe 0-0/1-0/3-0!
        env_no20 = _BankLadderMockEnv(num_envs=1 * 8 * 4, include_farm20=False, round_num=16)
        ds_no20 = run_counterfactual_search(
            [_make_root(gru_dim=32, round_num=16, map_id=0)],
            model,
            K=8,
            R=4,
            H=2,
            min_rollouts=4,
            search_env=env_no20,
            c_scale=0.6,
            c_scale_ptr=1.0,
            probe_ptr_alternatives=True,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            seed=91,
        )
        slots_no20 = _p2_probed_slots(ds_no20)
        self.assertEqual(slots_no20, {0, 1}, f"Expected 0-0/1-0/3-0 Farms NOT prioritized at round=16, got {slots_no20}")


if __name__ == "__main__":
    unittest.main()
