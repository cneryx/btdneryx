"""
CPU-only unit tests for Phase-2 R6 Counterfactual Search fixes (`rl/counterfactual_search.py`).

Tests all 6 R6 fixes strictly on CPU without GPU or live `btdb_env` simulation:
  1. Completed-Q Gumbel Policy Improvement Transform (`v_mix`, monotonicity, strict legal masking, A/A null check).
  2. Soft Forward-KL Distillation (`KL(pi_improved || pi_theta)`), argmax `pl_loss` permanently removed, entropy preserved.
  3. Self-Play-Only Root Capture Guard (`is_selfplay_mask` in `ConsequentialTrigger` + `SearchRoot.is_selfplay` filter).
  4. Tick-Indexed Common Random Numbers (CRN) pairing + minimum rollout floor (`R >= 8`).
  5. Separate Distillation Optimizer / zero PPO Adam momentum-buffer contamination.
  6. `map_summary` (`map_summary_dim=48`) forwarding with real CPU `V5DFAGruPolicy(..., tower_encoder_mode="decoupled_v1")`
     plus legacy `map_summary_dim=0` backward compatibility.
"""

from __future__ import annotations

import copy
import math
import unittest
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from rl.counterfactual_search import (
    DEFAULT_C_SCALE,
    DEFAULT_C_VISIT,
    DEFAULT_SEARCH_ROLLOUTS,
    MIN_SEARCH_ROLLOUTS,
    ConsequentialTrigger,
    SearchRoot,
    build_distill_optimizer,
    build_distill_optimizers,
    compute_completed_q_policy_target,
    compute_search_distill_loss,
    compute_soft_kl_distill_loss,
    distill_search_targets,
    filter_selfplay_roots,
    run_counterfactual_search,
    tick_indexed_crn_gumbel,
    tick_indexed_crn_uniform,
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
)


class _MockVecSearchEnv:
    """
    Lightweight pure-CPU mock of `btdb_env.VecOffsideEnv` implementing the exact
    interface exercised by `run_counterfactual_search(...)` with zero GPU or Rust calls.
    """

    def __init__(
        self,
        num_envs: int,
        num_maps: int = 2,
        oracle_k: int = V5_ORACLE_K_DEFAULT,
        oracle_feat_dim: int = V5_ORACLE_FEAT_DIM,
        constant_outcome: Optional[int] = None,
        action_win_map: Optional[dict] = None,
        inject_subbrf_farm: bool = False,
        seed: int = 123,
    ):
        self.num_envs = int(num_envs)
        self.num_maps = int(num_maps)
        self.oracle_k = int(oracle_k)
        self.oracle_feat_dim = int(oracle_feat_dim)
        self.constant_outcome = constant_outcome
        self.action_win_map = dict(action_win_map) if action_win_map is not None else {}
        self.inject_subbrf_farm = bool(inject_subbrf_farm)

        rng = np.random.default_rng(seed)
        self._cand_feats = rng.uniform(0.0, 1.0, size=(self.num_maps, 3, self.oracle_k, self.oracle_feat_dim)).astype(
            np.float32
        )
        # Mark first 32 candidates valid (feature 0 == 1.0)
        self._cand_feats[:, :, :32, 0] = 1.0
        self._cand_feats[:, :, 32:, 0] = 0.0
        self._cand_xy = rng.uniform(40.0, 760.0, size=(self.num_maps, 3, self.oracle_k, 2)).astype(np.float32)

        self._map_ids = np.zeros((self.num_envs,), dtype=np.int64)
        self._step_count = np.zeros((self.num_envs,), dtype=np.int32)
        self._first_at = np.full((self.num_envs,), -1, dtype=np.int64)
        self._root_obs_f32 = np.zeros((self.num_envs, V5_OBS_DIM), dtype=np.float32)
        self.disable_reserve = True
        self.wait1_only = False
        self.forbid_subbrf_farm_p2 = False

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
        self._step_count.fill(0)
        self._first_at.fill(-1)
        for b, snap in enumerate(snapshots):
            lo = b * int(group_size)
            hi = lo + int(group_size)
            mid = int(snap.get("map_id", 0)) if isinstance(snap, dict) else 0
            obs_vec = snap.get("obs", None) if isinstance(snap, dict) else None
            self._map_ids[lo:hi] = mid % self.num_maps
            if obs_vec is not None:
                self._root_obs_f32[lo:hi] = obs_vec
            else:
                self._root_obs_f32[lo:hi] = 0.05 * (b + 1)
                self._root_obs_f32[lo:hi, 7] = 0.6  # cash >= $250
            if self.inject_subbrf_farm:
                # Place a 2-0 BananaFarm in slot 0: present=1, kind=farm(idx 2), path1=2/4=0.5, path2=0.0
                off = OWN_TOWERS_START
                self._root_obs_f32[lo:hi, off : off + TOWER_FEAT_DIM] = 0.0
                self._root_obs_f32[lo:hi, off + 0] = 1.0   # present
                self._root_obs_f32[lo:hi, off + 2] = 1.0   # farm one-hot
                self._root_obs_f32[lo:hi, off + 4] = 0.4   # x
                self._root_obs_f32[lo:hi, off + 5] = 0.4   # y
                self._root_obs_f32[lo:hi, off + 6] = 0.5   # path1 = 2 (< 4 => sub-BRF!)
                self._root_obs_f32[lo:hi, off + 7] = 0.0   # path2 = 0

    def _write_obs(
        self,
        obs_np: np.ndarray,
        tm_np: np.ndarray,
        pm_np: np.ndarray,
        cand_bits: Optional[np.ndarray],
        map_ids: Optional[np.ndarray],
    ) -> None:
        obs_bf16_u16 = (
            torch.from_numpy(self._root_obs_f32).to(torch.bfloat16).view(torch.uint16).numpy()
        )
        obs_np[:] = obs_bf16_u16
        tm_np.fill(False)
        # Legal subset: Wait(0), PlaceDart(3), PlaceFarm(4), PlaceAce(5), UpgradeP1(6), UpgradeP2(7),
        # Sell(8), BloonSends(28..35) -> 15 legal actions out of 52
        legal_cols = [0, 3, 4, 5, 6, 7, 8, 28, 29, 30, 31, 32, 33, 34, 35]
        tm_np[:, legal_cols] = True
        pm_np.fill(0)
        pm_np[:, 0] = 1  # slot 0 legal for UpgradeP1 (type 6)
        pm_np[:, 1] = 1  # slot 0 legal for UpgradeP2 (type 7)
        pm_np[:, 2] = 1  # slot 0 legal for Sell (type 8)
        if cand_bits is not None:
            cand_bits.fill(0)
            cand_bits[:, :, 0] = np.uint64(0xFFFFFFFF)  # first 32 oracle candidates legal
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
        del a10_np, a20_np, at1_np, a11_np, a21_np, place_mode
        first_mask = self._first_at < 0
        self._first_at[first_mask] = at0_np[first_mask]
        self._step_count += 1

        # Vary dt by action type to exercise tick-indexed CRN!
        dt0_np[:] = np.where(at0_np == 0, 2, 1).astype(np.uint8)
        aw0_np[:] = 1
        if dt_p1 is not None:
            dt_p1[:] = 1
        if awake_p1 is not None:
            awake_p1[:] = 1

        rew_np.fill(0.0)
        rnd_np[:] = 5
        done_np.fill(0.0)
        win_np.fill(0)

        if self.constant_outcome is not None:
            done_np.fill(1.0)
            win_np.fill(int(self.constant_outcome))
        elif self.action_win_map:
            done_np.fill(1.0)
            for i in range(self.num_envs):
                win_np[i] = int(self.action_win_map.get(int(self._first_at[i]), 0))

        self._write_obs(obs0_np, tm0_np, pm0_np, cand_bits_p0, map_ids)
        if obs_p1 is not None and type_mask_p1 is not None and ptr_mask_p1 is not None:
            self._write_obs(obs_p1, type_mask_p1, ptr_mask_p1, cand_bits_p1, None)


def _make_root(
    gru_dim: int = 32,
    z_dim: int = 4,
    map_id: int = 0,
    is_selfplay: bool = True,
    tick: int = 0,
    obs: Optional[np.ndarray] = None,
) -> SearchRoot:
    return SearchRoot(
        snapshot={"map_id": map_id, "obs": obs},
        h_p0=torch.zeros(gru_dim, dtype=torch.float32),
        hc_p0=torch.zeros(gru_dim, dtype=torch.float32),
        h_p1=torch.zeros(gru_dim, dtype=torch.float32),
        z_p0=torch.zeros(z_dim, dtype=torch.float32) if z_dim > 0 else None,
        round=5,
        map_id=map_id,
        trigger_reason="entropy",
        is_selfplay=is_selfplay,
        tick=tick,
    )


class TestCompletedQGumbelTransform(unittest.TestCase):
    """Fix 1: Completed-Q Gumbel Policy Improvement Transform."""

    def test_unvisited_actions_receive_vmix_not_zero_or_neginf(self) -> None:
        torch.manual_seed(7)
        B, A, K = 3, 20, 4
        logits = torch.randn(B, A)
        mask = torch.zeros(B, A, dtype=torch.bool)
        mask[:, :12] = True  # 12 legal actions, 8 illegal

        cand_types = torch.tensor([[0, 1, 2, 3], [2, 5, 7, 9], [1, 4, 8, 11]], dtype=torch.long)
        cand_valid = torch.ones(B, K, dtype=torch.bool)
        q_hat = torch.tensor(
            [
                [0.80, 0.60, 0.50, 0.40],
                [0.75, 0.65, 0.55, 0.45],
                [0.90, 0.70, 0.30, 0.20],
            ],
            dtype=torch.float32,
        )
        root_val = torch.tensor([0.50, 0.60, 0.45], dtype=torch.float32)
        R = 8

        out = compute_completed_q_policy_target(
            logits, mask, cand_types, cand_valid, q_hat, root_val, visit_counts=R, c_visit=50.0, c_scale=0.1
        )
        pi_prior = out["pi_prior"]
        pi_imp = out["pi_improved"]
        q_comp = out["q_completed"]
        v_mix = out["v_mix"]
        visited = out["visited_mask"]

        # Exact manual v_mix check (Gumbel MuZero Eq. 33)
        n_total = float(K * R)
        for b in range(B):
            vis_idx = cand_types[b]
            p_vis = pi_prior[b, vis_idx].sum().item()
            q_vis_mean = (pi_prior[b, vis_idx] * q_hat[b]).sum().item() / p_vis
            expected_vmix = (root_val[b].item() + n_total * q_vis_mean) / (1.0 + n_total)
            self.assertAlmostEqual(v_mix[b].item(), expected_vmix, places=5)

            # Every unvisited legal action gets exact v_mix (never 0 or -inf) and retains positive prob!
            unvisited_legal = mask[b] & (~visited[b])
            self.assertTrue(unvisited_legal.any())
            self.assertTrue(torch.allclose(q_comp[b, unvisited_legal], v_mix[b].expand_as(q_comp[b, unvisited_legal])))
            self.assertTrue((q_comp[b, unvisited_legal] > 0.1).all())
            self.assertTrue((pi_imp[b, unvisited_legal] > 0.0).all())
            # Visited actions retain their exact empirical q_hat
            self.assertTrue(torch.allclose(q_comp[b, vis_idx], q_hat[b]))

    def test_higher_q_action_monotonically_gains_probability_mass(self) -> None:
        B, A, K = 1, 16, 4
        logits = torch.zeros(B, A)
        mask = torch.zeros(B, A, dtype=torch.bool)
        mask[:, :10] = True
        cand_types = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
        cand_valid = torch.ones(B, K, dtype=torch.bool)
        root_val = torch.tensor([0.5], dtype=torch.float32)

        probs_a0: List[float] = []
        for q0 in (0.1, 0.3, 0.5, 0.7, 0.9):
            q_hat = torch.tensor([[q0, 0.5, 0.5, 0.5]], dtype=torch.float32)
            out = compute_completed_q_policy_target(
                logits, mask, cand_types, cand_valid, q_hat, root_val, visit_counts=8, c_visit=50.0, c_scale=0.1
            )
            # Check exact sigma(Q) = (c_visit + max_n) * c_scale * Q_completed
            expected_sigma = (50.0 + 8.0) * 0.1 * out["q_completed"]
            self.assertTrue(torch.allclose(out["sigma_q"], expected_sigma, atol=1e-5))
            probs_a0.append(float(out["pi_improved"][0, 0].item()))

        for prev, nxt in zip(probs_a0, probs_a0[1:]):
            self.assertGreater(nxt, prev, f"Expected strict monotonicity in pi_improved[0], got {probs_a0}")

    def test_illegal_actions_strictly_zero_probability(self) -> None:
        B, A, K = 2, 16, 4
        logits = torch.full((B, A), 50.0)  # Huge logits on illegal actions too!
        mask = torch.zeros(B, A, dtype=torch.bool)
        mask[:, [0, 3, 7, 11]] = True
        # Deliberately include an illegal action index (5) in cand_types
        cand_types = torch.tensor([[0, 3, 5, 7], [0, 5, 7, 11]], dtype=torch.long)
        cand_valid = torch.ones(B, K, dtype=torch.bool)
        q_hat = torch.tensor([[0.6, 0.8, 0.99, 0.4], [0.5, 0.99, 0.7, 0.3]], dtype=torch.float32)
        root_val = torch.tensor([0.5, 0.5], dtype=torch.float32)

        out = compute_completed_q_policy_target(
            logits, mask, cand_types, cand_valid, q_hat, root_val, visit_counts=8
        )
        pi_imp = out["pi_improved"]
        self.assertTrue(torch.all(pi_imp[~mask] == 0.0), "Illegal actions must have strictly 0.0 probability")
        self.assertTrue(torch.allclose(pi_imp.sum(dim=-1), torch.ones(B), atol=1e-6))
        # Illegal action 5 must NOT be marked visited
        self.assertFalse(bool(out["visited_mask"][:, 5].any().item()))

    def test_aa_null_check_zero_systematic_bias(self) -> None:
        torch.manual_seed(42)
        B, A, K = 4, 52, 8
        logits = torch.randn(B, A) * 2.0
        mask = torch.zeros(B, A, dtype=torch.bool)
        mask[:, :24] = True
        cand_types = torch.arange(K, dtype=torch.long).unsqueeze(0).expand(B, K)
        cand_valid = torch.ones(B, K, dtype=torch.bool)

        # Case A: Partial visited subset, constant rollout value q0 == root_val
        q0 = 0.625
        q_hat = torch.full((B, K), q0, dtype=torch.float32)
        root_val = torch.full((B,), q0, dtype=torch.float32)
        out_a = compute_completed_q_policy_target(
            logits, mask, cand_types, cand_valid, q_hat, root_val, visit_counts=8, c_visit=50.0, c_scale=0.1
        )
        max_diff_a = (out_a["pi_improved"] - out_a["pi_prior"]).abs().max().item()
        self.assertLess(max_diff_a, 1e-5, f"A/A null check failed (partial support): max_diff={max_diff_a}")

        # Case B: All legal actions visited with identical Q (even when root_val differs)
        all_legal = torch.arange(24, dtype=torch.long).unsqueeze(0).expand(B, 24)
        out_b = compute_completed_q_policy_target(
            logits,
            mask,
            all_legal,
            torch.ones(B, 24, dtype=torch.bool),
            torch.full((B, 24), 0.7),
            torch.full((B,), 0.2),
            visit_counts=8,
        )
        max_diff_b = (out_b["pi_improved"] - out_b["pi_prior"]).abs().max().item()
        self.assertLess(max_diff_b, 1e-5, f"A/A null check failed (full support): max_diff={max_diff_b}")

        # Case C: End-to-end A/A null check through run_counterfactual_search with constant outcome (draw=0.5)
        model = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM, map_summary_dim=0, tower_encoder_mode="flat", hidden=64, gru_dim=32, ptr_dim=16
        )
        with torch.no_grad():
            # Make critic return exact 0.5 (raw_v = 0.0 -> sigmoid(0.0) = 0.5) matching constant draw outcome!
            model.critic_head[2].weight.zero_()
            model.critic_head[2].bias.zero_()
        roots = [_make_root(gru_dim=32, z_dim=4) for _ in range(2)]
        mock_env = _MockVecSearchEnv(num_envs=2 * 4 * 8, constant_outcome=0)  # draw -> 0.5 everywhere
        ds = run_counterfactual_search(
            roots,
            model,
            K=4,
            R=8,
            H=2,
            search_env=mock_env,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            seed=99,
        )
        self.assertEqual(ds["stats"]["q_spread_max"], 0.0)
        end_diff = (ds["pi_search_type"] - ds["pi_prior_type"]).abs().max().item()
        self.assertLess(end_diff, 1e-5, f"End-to-end A/A null check bias detected: max_diff={end_diff}")


class TestSoftKLDistillation(unittest.TestCase):
    """Fix 2: Soft KL Distillation & Removal of Argmax pl_loss."""

    def test_zero_loss_when_policy_matches_improved_target(self) -> None:
        torch.manual_seed(11)
        B, A = 4, 24
        mask = torch.zeros(B, A, dtype=torch.bool)
        mask[:, :14] = True
        logits = torch.randn(B, A, requires_grad=True)
        with torch.no_grad():
            pi_exact = F.softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)

        for temp in (1.0, 1.5):
            loss, metrics = compute_soft_kl_distill_loss(logits, pi_exact, mask, temperature=temp, kl_weight=1.0)
            self.assertLess(float(loss.item()), 1e-5, f"Expected ~0 KL for matching dist at T={temp}, got {loss.item()}")
            self.assertGreater(metrics["policy_entropy"], 0.5)
            loss.backward()
            self.assertIsNotNone(logits.grad)
            self.assertTrue(torch.isfinite(logits.grad).all(), "Gradients must be 100% finite (no NaN on illegal slots)")
            self.assertTrue(torch.all(logits.grad[~mask] == 0.0), "Illegal actions must receive strictly zero grad")
            logits.grad.zero_()

    def test_gradient_pulls_toward_improved_and_no_argmax_collapse(self) -> None:
        torch.manual_seed(19)
        B, A = 2, 12
        mask = torch.zeros(B, A, dtype=torch.bool)
        mask[:, :8] = True
        logits = torch.nn.Parameter(torch.zeros(B, A))
        # Soft target with non-zero mass on all 8 legal actions (action 2 highest, NOT one-hot)
        pi_target = torch.zeros(B, A)
        pi_target[:, :8] = torch.tensor([0.10, 0.10, 0.35, 0.15, 0.10, 0.08, 0.07, 0.05])

        opt = torch.optim.SGD([logits], lr=2.0)
        loss0, m0 = compute_soft_kl_distill_loss(logits, pi_target, mask, kl_weight=1.0)
        for _ in range(30):
            opt.zero_grad()
            loss, _ = compute_soft_kl_distill_loss(logits, pi_target, mask, kl_weight=1.0)
            loss.backward()
            opt.step()

        loss1, m1 = compute_soft_kl_distill_loss(logits, pi_target, mask, kl_weight=1.0)
        self.assertLess(float(loss1.item()), float(loss0.item()) * 0.05)
        # Entropy must match target's non-zero entropy (no argmax collapse toward 0!)
        self.assertGreater(m1["policy_entropy"], 1.5)
        self.assertAlmostEqual(m1["policy_entropy"], m0["target_entropy"], delta=0.15)
        # Verify probability mass moved monotonically toward action 2
        with torch.no_grad():
            p_final = F.softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)
        self.assertTrue(torch.allclose(p_final[:, :8], pi_target[:, :8], atol=0.03))
        self.assertTrue(torch.all(p_final[:, 8:] == 0.0))

    def test_argmax_pl_loss_permanently_removed_in_distill_search_targets(self) -> None:
        torch.manual_seed(23)
        model = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM, map_summary_dim=0, tower_encoder_mode="flat", hidden=64, gru_dim=32, ptr_dim=16
        )
        # Snapshot placement head weights before distillation
        place_q_before = model.place_q.weight.detach().clone()
        static_mlp_before = model.oracle_static_mlp[0].weight.detach().clone()

        roots = [_make_root(gru_dim=32, z_dim=4) for _ in range(2)]
        # Make PlaceDart(3) win (+1) and other actions draw (0) so best_cand_idx >= 0!
        mock_env = _MockVecSearchEnv(num_envs=2 * 4 * 2, action_win_map={3: 1})
        ds = run_counterfactual_search(
            roots,
            model,
            K=4,
            R=2,
            H=2,
            min_rollouts=2,
            search_env=mock_env,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            seed=7,
        )
        cf_np, cxy_np = mock_env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        opt_d = build_distill_optimizer(model, actor_lr=1e-3, critic_lr=1e-3)
        res = distill_search_targets(
            model,
            dataset=ds,
            steps=3,
            place_coef=0.5,  # Deliberately non-zero legacy arg: MUST be ignored!
            oracle_cand_feats=torch.from_numpy(cf_np),
            oracle_cand_xy=torch.from_numpy(cxy_np),
            distill_optimizer=opt_d,
        )
        self.assertEqual(res["pl_loss"], 0.0)
        self.assertLess(res["kl_after"], res["kl_before"])
        self.assertGreater(res["policy_entropy_after"], 1.0)
        # Placement head weights MUST NOT be touched by argmax pl_loss!
        self.assertTrue(torch.equal(model.place_q.weight.detach(), place_q_before))
        self.assertTrue(torch.equal(model.oracle_static_mlp[0].weight.detach(), static_mlp_before))


class TestSelfPlayOnlyRootCaptureGuard(unittest.TestCase):
    """Fix 3: Self-Play-Only Root Capture Guard."""

    def test_trigger_strictly_excludes_non_selfplay_slots(self) -> None:
        N = 12
        obs = torch.zeros((N, V5_OBS_DIM), dtype=torch.float32)
        obs[:, 7] = 1.0  # cash >= $250
        logits = torch.zeros((N, V5_NUM_TYPES), dtype=torch.float32)  # max entropy -> all qualify
        tmask = torch.ones((N, V5_NUM_TYPES), dtype=torch.bool)
        rounds = np.full((N,), 5, dtype=np.int32)
        awake = np.ones((N,), dtype=np.bool_)

        sp_mask_np = np.array([True, False, False, True, False, True, False, False, False, True, False, False])
        allowed = set(np.flatnonzero(sp_mask_np).tolist())

        trig = ConsequentialTrigger(N, entropy_thresh=0.1, cooldown_steps=1)
        hits = trig.select_indices(obs, logits, tmask, rounds, awake, max_triggers=12, is_selfplay_mask=sp_mask_np)
        hit_indices = {idx for idx, _ in hits}
        self.assertEqual(hit_indices, allowed)
        self.assertTrue(hit_indices.issubset(allowed))

        # Also test torch.Tensor mask and default_selfplay_mask at init
        sp_mask_t = torch.from_numpy(sp_mask_np)
        trig2 = ConsequentialTrigger(N, entropy_thresh=0.1, cooldown_steps=1, default_selfplay_mask=sp_mask_t)
        hits2 = trig2.select_indices(obs, logits, tmask, rounds, awake, max_triggers=12)
        self.assertEqual({idx for idx, _ in hits2}, allowed)

    def test_search_filters_non_selfplay_roots_and_rejects_empty(self) -> None:
        r_sp = _make_root(gru_dim=32, z_dim=4, is_selfplay=True)
        r_bot = _make_root(gru_dim=32, z_dim=4, is_selfplay=False)
        filtered = filter_selfplay_roots([r_sp, r_bot])
        self.assertEqual(len(filtered), 1)
        self.assertTrue(filtered[0].is_selfplay)

        model = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM, map_summary_dim=0, tower_encoder_mode="flat", hidden=64, gru_dim=32, ptr_dim=16
        )
        # All non-selfplay roots -> must raise ValueError
        with self.assertRaises(ValueError):
            run_counterfactual_search(
                [r_bot],
                model,
                K=4,
                R=2,
                H=1,
                min_rollouts=2,
                search_env=_MockVecSearchEnv(num_envs=8),
                device=torch.device("cpu"),
                amp_dtype=torch.float32,
            )

        # Mixed roots -> filters down to only the 1 self-play root
        ds = run_counterfactual_search(
            [r_sp, r_bot],
            model,
            K=4,
            R=2,
            H=2,
            min_rollouts=2,
            search_env=_MockVecSearchEnv(num_envs=1 * 4 * 2),
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
        )
        self.assertEqual(ds["stats"]["B"], 1)


class TestTickIndexedCRNAndMinRollouts(unittest.TestCase):
    """Fix 4: Tick-Indexed CRN & Minimum Rollouts (R >= 8)."""

    def test_tick_indexed_crn_pairing_and_independence(self) -> None:
        # 2 roots x 2 replicas x 4 candidates (candidates share (root_id, replica_id, tick))
        root_ids = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int64)
        rep_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.int64)
        ticks = torch.full((12,), 120, dtype=torch.int64)

        g = tick_indexed_crn_gumbel(base_seed=42, root_ids=root_ids, replica_ids=rep_ids, ticks=ticks, dim=52, stream_id=1)
        # All 4 candidates of (root=0, rep=0, tick=120) must be bit-for-bit identical!
        for k in range(1, 4):
            self.assertTrue(torch.equal(g[0], g[k]), f"Candidate {k} diverged from candidate 0 on identical tick!")
        # Different replica (root=0, rep=1) must differ
        self.assertFalse(torch.allclose(g[0], g[4]))
        # Different root (root=1, rep=0) must differ
        self.assertFalse(torch.allclose(g[0], g[8]))

        # Different tick must differ
        g_next = tick_indexed_crn_gumbel(
            base_seed=42, root_ids=root_ids, replica_ids=rep_ids, ticks=ticks + 6, dim=52, stream_id=1
        )
        self.assertFalse(torch.allclose(g[0], g_next[0]))

        # Different stream_id (e.g. P0 vs P1) must differ
        g_p1 = tick_indexed_crn_gumbel(base_seed=42, root_ids=root_ids, replica_ids=rep_ids, ticks=ticks, dim=52, stream_id=4)
        self.assertFalse(torch.allclose(g[0], g_p1[0]))

        # Statistical distribution check for Gumbel(0, 1): mean ~ 0.5772, std ~ pi/sqrt(6) ~ 1.2825
        n_stat = 2000
        g_stat = tick_indexed_crn_gumbel(
            base_seed=777,
            root_ids=torch.zeros(n_stat, dtype=torch.int64),
            replica_ids=torch.arange(n_stat, dtype=torch.int64),
            ticks=torch.full((n_stat,), 60, dtype=torch.int64),
            dim=16,
            stream_id=1,
        )
        self.assertAlmostEqual(float(g_stat.mean().item()), 0.5772, delta=0.05)
        self.assertAlmostEqual(float(g_stat.std().item()), math.pi / math.sqrt(6.0), delta=0.05)

    def test_tick_indexed_crn_resyncs_across_divergent_step_counts(self) -> None:
        # Candidate A reaches tick 24 after 4 steps of dt=6; Candidate B reaches tick 24 after 1 step of dt=24.
        g_a = tick_indexed_crn_gumbel(
            base_seed=123,
            root_ids=torch.tensor([0]),
            replica_ids=torch.tensor([3]),
            ticks=torch.tensor([6 + 6 + 6 + 6]),
            dim=52,
            stream_id=1,
        )
        g_b = tick_indexed_crn_gumbel(
            base_seed=123,
            root_ids=torch.tensor([0]),
            replica_ids=torch.tensor([3]),
            ticks=torch.tensor([24]),
            dim=52,
            stream_id=1,
        )
        self.assertTrue(torch.equal(g_a, g_b))

    def test_min_rollouts_default_and_floor_enforced(self) -> None:
        self.assertGreaterEqual(MIN_SEARCH_ROLLOUTS, 8)
        self.assertGreaterEqual(DEFAULT_SEARCH_ROLLOUTS, 8)

        model = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM, map_summary_dim=0, tower_encoder_mode="flat", hidden=64, gru_dim=32, ptr_dim=16
        )
        roots = [_make_root(gru_dim=32, z_dim=4)]

        # Production floor rejects R < 8 by default
        with self.assertRaises(ValueError):
            run_counterfactual_search(
                roots,
                model,
                K=4,
                R=2,
                H=1,
                search_env=_MockVecSearchEnv(num_envs=8),
                device=torch.device("cpu"),
                amp_dtype=torch.float32,
            )

        # Default R (== 8) succeeds cleanly
        ds_default = run_counterfactual_search(
            roots,
            model,
            K=4,
            H=1,
            search_env=_MockVecSearchEnv(num_envs=1 * 4 * DEFAULT_SEARCH_ROLLOUTS),
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
        )
        self.assertGreaterEqual(ds_default["stats"]["R"], 8)

        # Explicit unit-test override min_rollouts=2 succeeds cleanly
        ds_small = run_counterfactual_search(
            roots,
            model,
            K=4,
            R=2,
            H=1,
            min_rollouts=2,
            search_env=_MockVecSearchEnv(num_envs=1 * 4 * 2),
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
        )
        self.assertEqual(ds_small["stats"]["R"], 2)


class TestSeparateDistillOptimizer(unittest.TestCase):
    """Fix 5: Separate Distillation Optimizer / Zero PPO Adam Contamination."""

    def test_distill_step_does_not_contaminate_ppo_optimizer_state(self) -> None:
        torch.manual_seed(31)
        model = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM, map_summary_dim=0, tower_encoder_mode="flat", hidden=64, gru_dim=32, ptr_dim=16
        )
        actor_params = [p for n, p in model.named_parameters() if not n.startswith("critic_")]
        critic_params = [p for n, p in model.named_parameters() if n.startswith("critic_")]
        ppo_opt_a = torch.optim.AdamW(actor_params, lr=3e-4, eps=1e-5)
        ppo_opt_c = torch.optim.AdamW(critic_params, lr=5e-4, eps=1e-5)

        # Simulate 1 PPO step so PPO AdamW state buffers (step, exp_avg, exp_avg_sq) are populated
        dummy_obs = torch.randn(2, V5_OBS_DIM)
        dummy_h = model.init_hidden(2, torch.device("cpu"))
        dummy_hc = model.init_critic_hidden(2, torch.device("cpu"))
        tl, _, _ = model.forward_actor_step(dummy_obs, dummy_h)
        rv, _ = model.forward_critic_step(dummy_obs, dummy_hc)
        (tl.pow(2).mean() + rv.pow(2).mean()).backward()
        ppo_opt_a.step()
        ppo_opt_c.step()
        ppo_opt_a.zero_grad(set_to_none=True)
        ppo_opt_c.zero_grad(set_to_none=True)

        # Snapshot PPO optimizer states
        ppo_a_state_before = copy.deepcopy(ppo_opt_a.state_dict())
        ppo_c_state_before = copy.deepcopy(ppo_opt_c.state_dict())

        roots = [_make_root(gru_dim=32, z_dim=4) for _ in range(2)]
        mock_env = _MockVecSearchEnv(num_envs=2 * 4 * 2, action_win_map={4: 1, 28: -1})
        ds = run_counterfactual_search(
            roots,
            model,
            K=4,
            R=2,
            H=2,
            min_rollouts=2,
            search_env=mock_env,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            seed=12,
        )

        # Dedicated distillation optimizer
        distill_opt = build_distill_optimizer(model, actor_lr=1e-3, critic_lr=1e-3)
        self.assertEqual(len(distill_opt.state), 0)

        # Even if ppo_opt_a/c are passed as positional args, distill_optimizer takes precedence and leaves PPO untouched!
        res = distill_search_targets(
            model,
            ppo_opt_a,
            ppo_opt_c,
            ds,
            steps=3,
            distill_optimizer=distill_opt,
        )
        self.assertLess(res["kl_after"], res["kl_before"])
        self.assertGreater(len(distill_opt.state), 0)

        # Verify PPO Adam states are BIT-FOR-BIT identical (zero contamination!)
        ppo_a_state_after = ppo_opt_a.state_dict()
        ppo_c_state_after = ppo_opt_c.state_dict()
        self.assertEqual(ppo_a_state_before["state"].keys(), ppo_a_state_after["state"].keys())
        for k in ppo_a_state_before["state"]:
            for buf_name, buf_before in ppo_a_state_before["state"][k].items():
                buf_after = ppo_a_state_after["state"][k][buf_name]
                self.assertTrue(torch.equal(buf_before, buf_after), f"PPO actor Adam state {buf_name} mutated!")
        for k in ppo_c_state_before["state"]:
            for buf_name, buf_before in ppo_c_state_before["state"][k].items():
                buf_after = ppo_c_state_after["state"][k][buf_name]
                self.assertTrue(torch.equal(buf_before, buf_after), f"PPO critic Adam state {buf_name} mutated!")

        # Also test build_distill_optimizers pair & pure step_optimizers=False evaluation
        d_opt_a, d_opt_c = build_distill_optimizers(model, actor_lr=5e-4, critic_lr=5e-4)
        self.assertEqual(len(d_opt_a.state), 0)
        self.assertEqual(len(d_opt_c.state), 0)
        w_snap = model.actor_type.weight.detach().clone()
        pure_loss, pure_metrics = compute_search_distill_loss(model, ds)
        self.assertTrue(torch.isfinite(pure_loss))
        self.assertGreaterEqual(pure_metrics["kl_loss"], 0.0)
        res_nostep = distill_search_targets(model, d_opt_a, d_opt_c, ds, step_optimizers=False)
        self.assertEqual(res_nostep["kl_before"], res_nostep["kl_after"])
        self.assertTrue(torch.equal(model.actor_type.weight.detach(), w_snap))
        self.assertEqual(len(d_opt_a.state), 0)


class TestMapSummaryAndDecoupledV1(unittest.TestCase):
    """Fix 6: `map_summary` (dim=48) forwarding with `decoupled_v1` & legacy compatibility."""

    def test_decoupled_v1_map_summary_forwarding_and_sensitivity(self) -> None:
        torch.manual_seed(55)
        model = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM,
            map_summary_dim=48,
            tower_encoder_mode="decoupled_v1",
            hidden=64,
            gru_dim=32,
            ptr_dim=16,
        )
        # CandMapSummaryResidual is zero-initialized at step 0; populate weights to verify live map sensitivity
        with torch.no_grad():
            assert model.actor_map_res is not None and model.critic_map_res is not None
            for p in model.actor_map_res.parameters():
                p.normal_(mean=0.0, std=0.5)
            for p in model.critic_map_res.parameters():
                p.normal_(mean=0.0, std=0.5)

        roots = [_make_root(gru_dim=32, z_dim=4, map_id=0), _make_root(gru_dim=32, z_dim=4, map_id=1)]
        mock_env = _MockVecSearchEnv(num_envs=2 * 4 * 2, num_maps=2, action_win_map={4: 1, 28: -1})

        # Two distinct map summary tables (M=2, D=48)
        ms_table_a = torch.full((2, 48), 0.25, dtype=torch.float32)
        ms_table_b = torch.full((2, 48), -0.75, dtype=torch.float32)
        ms_table_b[1] = 1.25

        ds_a = run_counterfactual_search(
            roots,
            model,
            K=4,
            R=2,
            H=2,
            min_rollouts=2,
            search_env=mock_env,
            map_summaries=ms_table_a,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            seed=101,
        )
        ds_b = run_counterfactual_search(
            roots,
            model,
            K=4,
            R=2,
            H=2,
            min_rollouts=2,
            search_env=mock_env,
            map_summaries=ms_table_b,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            seed=101,
        )

        self.assertIsNotNone(ds_a["map_summary"])
        self.assertEqual(tuple(ds_a["map_summary"].shape), (2, 48))
        self.assertTrue(torch.isfinite(ds_a["pi_search_type"]).all())
        self.assertTrue(torch.isfinite(ds_b["pi_search_type"]).all())

        # Changing map_summary MUST change actor logits / prior policy and critic root values!
        prior_diff = (ds_a["pi_prior_type"] - ds_b["pi_prior_type"]).abs().max().item()
        val_diff = (ds_a["root_val"] - ds_b["root_val"]).abs().max().item()
        self.assertGreater(prior_diff, 1e-4, f"Expected map_summary change to alter actor logits, got diff={prior_diff}")
        self.assertGreater(val_diff, 1e-4, f"Expected map_summary change to alter critic value, got diff={val_diff}")

        # Auto-computed map_summaries from env.v5_oracle_table when map_summaries=None also works seamlessly!
        ds_auto = run_counterfactual_search(
            roots,
            model,
            K=4,
            R=2,
            H=2,
            min_rollouts=2,
            search_env=mock_env,
            map_summaries=None,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            seed=101,
        )
        self.assertIsNotNone(ds_auto["map_summary"])
        self.assertEqual(tuple(ds_auto["map_summary"].shape), (2, 48))

        # Distillation with decoupled_v1 + map_summary=48 updates weights cleanly & reduces KL
        opt_d = build_distill_optimizer(model, actor_lr=1e-3, critic_lr=1e-3)
        actor_ms_before = [p.detach().clone() for p in model.actor_map_res.parameters()]
        dres = distill_search_targets(model, dataset=ds_b, steps=3, distill_optimizer=opt_d)
        self.assertLess(dres["kl_after"], dres["kl_before"])
        changed_ms = any(
            not torch.equal(b, p.detach())
            for b, p in zip(actor_ms_before, model.actor_map_res.parameters())
        )
        self.assertTrue(changed_ms, "Expected distillation gradients to update actor_map_res parameters")

    def test_legacy_single_map_and_forbid_subbrf_farm_p2(self) -> None:
        torch.manual_seed(61)
        model = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM,
            map_summary_dim=0,
            tower_encoder_mode="flat",
            hidden=64,
            gru_dim=32,
            ptr_dim=16,
        )
        roots = [_make_root(gru_dim=32, z_dim=4, map_id=0)]
        mock_env = _MockVecSearchEnv(
            num_envs=1 * 4 * 2,
            inject_subbrf_farm=True,
            action_win_map={4: 1},
        )
        ds = run_counterfactual_search(
            roots,
            model,
            K=4,
            R=2,
            H=2,
            min_rollouts=2,
            search_env=mock_env,
            map_summaries=None,
            forbid_subbrf_farm_p2=True,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            seed=7,
        )
        self.assertIsNone(ds["map_summary"])
        self.assertTrue(mock_env.forbid_subbrf_farm_p2)
        # UpgradeP2 (type 7) MUST be masked out on the sub-BRF 2-0 farm root!
        self.assertFalse(bool(ds["type_mask"][0, 7].item()))
        self.assertEqual(float(ds["pi_search_type"][0, 7].item()), 0.0)

        opt_d = build_distill_optimizer(model, actor_lr=1e-3, critic_lr=1e-3)
        dres = distill_search_targets(model, dataset=ds, steps=2, distill_optimizer=opt_d)
        self.assertLess(dres["kl_after"], dres["kl_before"])


if __name__ == "__main__":
    unittest.main()
