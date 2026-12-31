"""CPU-only unit tests for upgraded `rl/distill_v5.py` and `scripts/run_multimap_league.py`."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.cand_map_summary import CAND_MAP_SUMMARY_DIM, build_cand_map_summary
from rl.distill_v5 import (
    MACRO_BOOST_ACTION_TYPES,
    _build_policy_mirror,
    _load_student_with_overrides,
    _masked_ce_per_row,
    _masked_kl_forward,
    parse_args,
    run_v5_distill,
)
from rl.rand_lock import resolve_rand_lock_action_indices
from rl.train_v5 import (
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    V5_PTR_TYPE_START,
    V5DFAGruPolicy,
    _make_bit_masks_24,
    _make_bit_masks_64,
    load_v5_model,
    save_v5_checkpoint,
    unpack_u32_bits_24,
    unpack_u64_bits_128,
)
from scripts.run_multimap_league import (
    compute_main_prior_weights,
    enforce_pool_cap,
    prune_completed_cycle_artifacts,
)


def _save_tiny_decoupled_ckpt(path: Path, map_summary_dim: int = CAND_MAP_SUMMARY_DIM) -> V5DFAGruPolicy:
    torch.manual_seed(123)
    pol = V5DFAGruPolicy(
        obs_dim=V5_OBS_DIM,
        num_types=V5_NUM_TYPES,
        spatial_arch="oracle_ptr",
        z_dim=4,
        hidden=64,
        gru_dim=48,
        ptr_dim=16,
        map_summary_dim=map_summary_dim,
        tower_encoder_mode="decoupled_v1",
    )
    sim_h = str(btdb_env.sim_hash("data", ["data/maps/mondrian.toml"]))
    save_v5_checkpoint(
        str(path),
        pol,
        None,
        None,
        update=10,
        total_steps=1000,
        sim_hash=sim_h,
        extra={"sim2real": True, "wait1_only": True, "disable_reserve": True},
    )
    return pol


class TestDistillDfaRefAndLeague(unittest.TestCase):
    def test_decoupled_v1_map_summary_48_loading_and_mirror(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "tiny_decoupled.pt"
            orig = _save_tiny_decoupled_ckpt(ckpt_p, map_summary_dim=CAND_MAP_SUMMARY_DIM)
            args = parse_args(["--init-from", str(ckpt_p), "--out", str(Path(td) / "out.pt"), "--dfa-ref-teacher"])
            loaded, _ck = _load_student_with_overrides(
                ckpt_p, args, torch.device("cpu"), expected_sim_hash="", allow_hash_mismatch=True
            )
            self.assertEqual(loaded.tower_encoder_mode, "decoupled_v1")
            self.assertEqual(loaded.map_summary_dim, CAND_MAP_SUMMARY_DIM)
            mirror = _build_policy_mirror(loaded, torch.device("cpu"), torch.float32)
            self.assertEqual(mirror.tower_encoder_mode, "decoupled_v1")
            self.assertEqual(mirror.map_summary_dim, CAND_MAP_SUMMARY_DIM)

            # Verify exact forward parity with build_cand_map_summary on mondrian
            env = btdb_env.VecOffsideEnv("data", 2, 6, 20000, 5, 0.0, False, ["data/maps/mondrian.toml"], 0, True, False, 7)
            cf_np, _cxy = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
            ms = build_cand_map_summary(torch.from_numpy(cf_np).float())
            self.assertEqual(tuple(ms.shape), (1, CAND_MAP_SUMMARY_DIM))
            obs = torch.zeros((2, V5_OBS_DIM), dtype=torch.float32)
            h = loaded.init_hidden(2, torch.device("cpu"), dtype=torch.float32)
            ms_b = ms.expand(2, -1)
            with torch.no_grad():
                l1, _, _ = orig.forward_actor_step(obs, h, map_summary=ms_b)
                l2, _, _ = mirror.forward_actor_step(obs, h, map_summary=ms_b)
            self.assertTrue(torch.allclose(l1, l2, atol=1e-6))

    def test_expert_dfa_ref_v5_labels_on_mondrian(self) -> None:
        ne = 4
        env = btdb_env.VecOffsideEnv(
            "data", ne, 6, 20000, 5, 0.0, False, ["data/maps/mondrian.toml"], 0, True, False, 42
        )
        env.set_disable_reserve(True)
        env.set_wait1_only(True)
        _, rl_send_indices, _ = resolve_rand_lock_action_indices("v5", data_dir="data")
        env.set_rush_lock_filter(25, locked_send_indices=list(rl_send_indices))

        o = np.empty((ne, V5_OBS_DIM), dtype=np.uint16)
        tm = np.empty((ne, V5_NUM_TYPES), dtype=np.bool_)
        pm = np.empty((ne, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cb = np.empty((ne, 3, 2), dtype=np.uint64)
        mi = np.empty((ne,), dtype=np.int64)
        env.reset_v5_into_bf16(o, tm, pm, place_mode="oracle_ptr", cand_bits_p0=cb, map_ids=mi)

        at_buf = np.empty((ne,), dtype=np.int64)
        a1_buf = np.empty((ne,), dtype=np.int64)
        a2_buf = np.zeros((ne,), dtype=np.int64)
        rew = np.empty((ne,), dtype=np.float32)
        done = np.empty((ne,), dtype=np.float32)
        rnd = np.empty((ne,), dtype=np.int32)
        win = np.empty((ne,), dtype=np.int32)
        aw = np.ones((ne,), dtype=np.uint8)
        dt = np.ones((ne,), dtype=np.uint8)
        bm24 = _make_bit_masks_24(torch.device("cpu"))
        bm64 = _make_bit_masks_64(torch.device("cpu"))

        non_wait_cnt = 0
        for _ in range(30):
            env.expert_dfa_ref_v5_labels_into(0, at_buf, a1_buf)
            for i in range(ne):
                at_i, a1_i = int(at_buf[i]), int(a1_buf[i])
                self.assertTrue(0 <= at_i < V5_NUM_TYPES)
                self.assertTrue(bool(tm[i, at_i]), f"Illegal type {at_i} emitted")
                if at_i != 0:
                    non_wait_cnt += 1
                if V5_PTR_TYPE_START <= at_i < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES:
                    p_bits = torch.tensor([int(pm[i, at_i - V5_PTR_TYPE_START])], dtype=torch.int32)
                    p_mask = unpack_u32_bits_24(p_bits, bm24)[0]
                    self.assertTrue(0 <= a1_i < 24 and bool(p_mask[a1_i].item()))
                elif 3 <= at_i <= 5:
                    c_bits = torch.from_numpy(cb[i, at_i - 3].view(np.int64)).unsqueeze(0)
                    c_mask = unpack_u64_bits_128(c_bits, bm64)[0]
                    self.assertTrue(0 <= a1_i < 128 and bool(c_mask[a1_i].item()))
            env.step_v5_into_bf16(
                at_buf, a1_buf, a2_buf, None, None, None,
                o, tm, pm, rew, done, rnd, win, aw, dt,
                place_mode="oracle_ptr", cand_bits_p0=cb, map_ids=mi,
            )
        self.assertGreater(non_wait_cnt, 0, "Expected DfaReferenceBot to emit non-Wait1 actions on mondrian")

    def test_dual_regime_loss_and_boost_no_nan(self) -> None:
        torch.manual_seed(0)
        logits = torch.randn((4, V5_NUM_TYPES), requires_grad=True)
        mask = torch.zeros((4, V5_NUM_TYPES), dtype=torch.bool)
        mask[:, [0, 4, 5, 6, 7, 16]] = True
        targets = torch.tensor([0, 5, 6, 7], dtype=torch.int64)

        ce = _masked_ce_per_row(logits, targets, mask)
        self.assertTrue(torch.isfinite(ce).all())
        boost_t = torch.tensor(MACRO_BOOST_ACTION_TYPES, dtype=torch.int64)
        is_b = (targets.unsqueeze(1) == boost_t.unsqueeze(0)).any(dim=1)
        w = torch.where(is_b, torch.full_like(ce, 3.0), torch.ones_like(ce))
        ce_loss = (ce * w).sum() / w.sum()

        # Identical init probs -> exact 0 KL
        init_probs = torch.softmax(logits.detach().masked_fill(~mask, -1e9), dim=-1)
        kl = _masked_kl_forward(logits, init_probs, mask)
        self.assertTrue(torch.isfinite(kl).all())
        self.assertLess(float(kl.max().item()), 1e-5)

        total = ce_loss + kl.mean()
        total.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_cpu_smoke_dfa_ref_teacher_1_iter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            init_p = td_p / "init_tiny.pt"
            out_p = td_p / "out_seeded.pt"
            orig = _save_tiny_decoupled_ckpt(init_p, map_summary_dim=CAND_MAP_SUMMARY_DIM)
            orig_critic = {k: v.detach().clone() for k, v in orig.state_dict().items() if "critic" in k}
            orig_actor = {k: v.detach().clone() for k, v in orig.state_dict().items() if "critic" not in k}

            args = parse_args([
                "--dfa-ref-teacher",
                "--init-from", str(init_p),
                "--out", str(out_p),
                "--macro-map-paths", "mondrian",
                "--preserve-map-paths", "offside",
                "--opp-modes", "5",
                "--envs-per-slot", "2",
                "--rollout-steps", "8",
                "--iters", "1",
                "--epochs", "1",
                "--minibatches", "2",
                "--macro-min-round", "1",
                "--macro-nonwait-boost", "3.0",
                "--rush-lock-round", "25",
                "--preserve-kl-coef", "1.0",
                "--stu-prob-start", "0.0",
                "--stu-prob-end", "0.5",
                "--lr", "1e-3",
                "--device", "cpu",
                "--allow-hash-mismatch",
                "--log-every", "1",
            ])
            res = run_v5_distill(args)
            self.assertTrue(out_p.is_file())
            self.assertEqual(len(res["history"]), 1)
            rec = res["history"][0]
            for k in ("ce_macro", "kl_preserve", "n_macro_steps", "n_brf_labels", "n_gz_labels", "n_ace_labels", "avg_round"):
                self.assertIn(k, rec)
                self.assertTrue(np.isfinite(float(rec[k])), f"Non-finite metric {k}={rec[k]}")
            self.assertGreater(rec["n_macro_steps"], 0)
            self.assertGreater(rec["ce_macro"], 0.0)

            reloaded, ck = load_v5_model(str(out_p), torch.device("cpu"), allow_hash_mismatch=True)
            self.assertEqual(reloaded.tower_encoder_mode, "decoupled_v1")
            self.assertEqual(reloaded.map_summary_dim, CAND_MAP_SUMMARY_DIM)
            self.assertTrue(bool(ck.get("dfa_ref_teacher", False)))

            # Verify vf_coef=0.0 preserved critic bit-identically while actor updated
            new_sd = reloaded.state_dict()
            for k, v0 in orig_critic.items():
                self.assertTrue(torch.equal(v0, new_sd[k]), f"Critic weight {k} mutated under vf_coef=0.0!")
            actor_delta = sum(float((new_sd[k].float() - v0.float()).abs().sum().item()) for k, v0 in orig_actor.items())
            self.assertGreater(actor_delta, 0.0, "Actor weights did not update!")

    def test_league_prior_weights_rush_protection_and_pruning(self) -> None:
        state_p = REPO_ROOT / "logs" / "multimap_league" / "state.json"
        if state_p.is_file():
            st = json.loads(state_p.read_text(encoding="utf-8"))
            w = compute_main_prior_weights(st, cycle=4)
            self.assertAlmostEqual(sum(w.values()), 1.0, places=5)
            self.assertEqual(max(w, key=lambda k: w[k]), "audit_s3_rush_c3")
            self.assertLessEqual(w["exp_farm18_cross"], 0.03 + 1e-6)

        # Rush protection: top-2 R13 rushers (avg_round <= 15) survive pool cap eviction
        fake_st = {
            "anchors": {f"a{i}": f"/a{i}.pt" for i in range(8)},
            "main_snaps": [{"name": f"s{i}", "path": f"/s{i}.pt", "cycle": i} for i in range(1, 5)],
            "promoted_exploiters": [
                {"name": "rush_1", "path": "/r1.pt", "cycle": 1, "threat_wr": 55.0, "avg_round": 13.4},
                {"name": "rush_2", "path": "/r2.pt", "cycle": 1, "threat_wr": 54.0, "avg_round": 14.8},
                *[
                    {"name": f"late_{i}", "path": f"/l{i}.pt", "cycle": 2, "threat_wr": 80.0 + i, "avg_round": 26.0}
                    for i in range(14)
                ],
            ],
        }
        evicted = enforce_pool_cap(fake_st)
        kept = {e["name"] for e in fake_st["promoted_exploiters"]}
        self.assertEqual(len(kept), 12)  # 24 - 8 anchors - 4 snaps
        self.assertIn("rush_1", kept)
        self.assertIn("rush_2", kept)
        self.assertEqual(len(evicted), 4)

        # Pruning preserves train_metrics.jsonl and removes redundant copies
        with tempfile.TemporaryDirectory() as td:
            cd = Path(td) / "cycle_9"
            for d in ("exp_league_targets", "exp_main_target"):
                (cd / d).mkdir(parents=True)
                (cd / d / "dup.pt").write_bytes(b"1234")
            for d in ("main_unified", "exp_main", "audit_s3_rush"):
                (cd / d).mkdir(parents=True)
                (cd / d / "ckpt_u100.pt").write_bytes(b"abcd")
                (cd / d / "latest.pt").write_bytes(b"efgh")
                (cd / d / "train_metrics.jsonl").write_text("{}\n", encoding="utf-8")
            nf, nb = prune_completed_cycle_artifacts(cd)
            self.assertEqual(nf, 8)
            self.assertEqual(nb, 32)
            self.assertFalse((cd / "exp_league_targets").exists())
            self.assertFalse((cd / "exp_main_target").exists())
            for d in ("main_unified", "exp_main", "audit_s3_rush"):
                self.assertTrue((cd / d / "train_metrics.jsonl").is_file())
                self.assertFalse((cd / d / "latest.pt").exists())


if __name__ == "__main__":
    unittest.main()
