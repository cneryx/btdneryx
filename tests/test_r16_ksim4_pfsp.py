"""Unit and RTX 5070 GPU smoke tests for R16 simultaneous K_sim=4 PFSP opponent slots in rl/train_v5.py."""

from __future__ import annotations

import contextlib
import io
import re
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from rl.cand_map_summary import CAND_MAP_SUMMARY_DIM
from rl.train_v5 import (
    V5_OBS_DIM,
    V5DFAGruPolicy,
    _load_sd_inplace,
    load_v5_model,
    parse_args,
    partition_pfsp_slices,
    resolve_pfsp_k_sim,
    rotate_pfsp_slot_round_robin,
    run_v5_training,
    select_startup_pfsp_k_slots,
    select_startup_pfsp_slots,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = str(REPO_ROOT / "data")
OFFSIDE_TOML = str(REPO_ROOT / "data" / "maps" / "offside.toml")
ROADBLOCK_TOML = str(REPO_ROOT / "data" / "maps" / "roadblock.toml")


def _find_four_real_league_checkpoints() -> list[Path]:
    """Return 4 real V5 league checkpoints (preferring mixed 0-dim + 48-dim from r15_gen6/seed_pool)."""
    r15_dir = REPO_ROOT / "checkpoints_r15_gen6" / "seed_pool"
    preferred = [
        r15_dir / "r12_s1.pt",
        r15_dir / "r13_s1_gen.pt",
        r15_dir / "r14_s1_gen.pt",
        r15_dir / "r14_s2_jugg.pt",
    ]
    if all(p.is_file() for p in preferred):
        return preferred
    for cand_dir in (r15_dir, REPO_ROOT / "checkpoints_r14_gen5" / "seed_pool"):
        if cand_dir.is_dir():
            pts = sorted(cand_dir.glob("*.pt"))
            if len(pts) >= 4:
                return pts[:4]
    raise FileNotFoundError("Could not find 4 real seed_pool checkpoints in checkpoints_r15_gen6 or checkpoints_r14_gen5")


class TestR16KSim4PFSPCPU(unittest.TestCase):
    """CPU unit tests for K_sim clamping, contiguous slice partitioning, unbiased rotation, and mixed-dim safety."""

    def test_cli_default_and_resolve_pfsp_k_sim_clamping(self) -> None:
        args_default = parse_args([])
        self.assertEqual(args_default.pfsp_k_sim, 4)

        args_k2 = parse_args(["--pfsp-k-sim", "2"])
        self.assertEqual(args_k2.pfsp_k_sim, 2)

        # n_pfsp == 0 -> 0 slots
        self.assertEqual(resolve_pfsp_k_sim(4, 0), 0)
        self.assertEqual(resolve_pfsp_k_sim(2, 0), 0)
        self.assertEqual(resolve_pfsp_k_sim(1, 0), 0)

        # Standard clamping: 1 <= k_sim <= min(req, max(1, n_pfsp // 4))
        self.assertEqual(resolve_pfsp_k_sim(4, 512), 4)
        self.assertEqual(resolve_pfsp_k_sim(4, 374), 4)
        self.assertEqual(resolve_pfsp_k_sim(4, 288), 4)
        self.assertEqual(resolve_pfsp_k_sim(4, 64), 4)
        self.assertEqual(resolve_pfsp_k_sim(4, 32), 4)
        self.assertEqual(resolve_pfsp_k_sim(4, 16), 4)
        self.assertEqual(resolve_pfsp_k_sim(4, 12), 3)
        self.assertEqual(resolve_pfsp_k_sim(4, 8), 2)
        self.assertEqual(resolve_pfsp_k_sim(4, 4), 1)
        self.assertEqual(resolve_pfsp_k_sim(4, 2), 1)

        # Backward compatibility for explicit --pfsp-k-sim 2
        self.assertEqual(resolve_pfsp_k_sim(2, 6), 2)
        self.assertEqual(resolve_pfsp_k_sim(2, 2), 2)
        self.assertEqual(resolve_pfsp_k_sim(2, 1), 1)

        # Invalid k_sim < 1 rejected
        with self.assertRaises(ValueError):
            resolve_pfsp_k_sim(0, 64)
        with self.assertRaises(ValueError):
            resolve_pfsp_k_sim(-1, 64)

    def test_partition_pfsp_slices_exact_and_balanced(self) -> None:
        for n_pfsp in (32, 64, 288, 374, 512):
            for k_sim in (1, 2, 4):
                slices = partition_pfsp_slices(n_pfsp, k_sim)
                self.assertEqual(len(slices), k_sim)
                self.assertEqual(slices[0][0], 0)
                self.assertEqual(slices[-1][1], n_pfsp)
                sizes = []
                for idx, (lo, hi) in enumerate(slices):
                    self.assertGreater(hi, lo, f"Empty slice for n_pfsp={n_pfsp}, k_sim={k_sim}")
                    if idx > 0:
                        self.assertEqual(lo, slices[idx - 1][1], "Slices must be contiguous with no gaps/overlaps")
                    sz = hi - lo
                    sizes.append(sz)
                    # Even n_pfsp >= 2 * k_sim guarantees even length per slice (exact even/odd balance)
                    self.assertEqual(sz % 2, 0, f"Expected even slice size for n_pfsp={n_pfsp}, k_sim={k_sim}, got {sizes}")
                self.assertEqual(sum(sizes), n_pfsp)
                if n_pfsp % (2 * k_sim) == 0:
                    self.assertEqual(max(sizes) - min(sizes), 0)
                else:
                    self.assertLessEqual(max(sizes) - min(sizes), 2)

        # Odd n_pfsp fallback: contiguous, balanced within 1
        odd_slices = partition_pfsp_slices(37, 4)
        self.assertEqual(odd_slices, [(0, 10), (10, 19), (19, 28), (28, 37)])
        self.assertEqual(partition_pfsp_slices(0, 0), [])

    def test_startup_k_slots_distinct_and_backward_compat(self) -> None:
        probs = np.array([0.05, 0.42, 0.10, 0.25, 0.15, 0.03], dtype=np.float64)
        s_k4 = select_startup_pfsp_k_slots(probs, k_sim=4, rng=np.random.default_rng(7))
        self.assertEqual(s_k4, [1, 3, 4, 2])
        self.assertEqual(len(set(s_k4)), 4)

        # Backward-compat 2-slot helper unchanged
        s0, s1 = select_startup_pfsp_slots(probs, rng=np.random.default_rng(7))
        self.assertEqual((s0, s1), (1, 3))

        # M < K_sim covers all M distinct opponents first, then D'Hondt proportional allocation
        p2 = np.array([0.80, 0.20], dtype=np.float64)
        s_m2 = select_startup_pfsp_k_slots(p2, k_sim=4, rng=np.random.default_rng(0))
        self.assertEqual(set(s_m2), {0, 1})
        self.assertEqual(s_m2.count(0), 3)
        self.assertEqual(s_m2.count(1), 1)

        p1 = np.array([1.0], dtype=np.float64)
        self.assertEqual(select_startup_pfsp_k_slots(p1, k_sim=4), [0, 0, 0, 0])

    def test_round_robin_unbiased_sampling_over_10000_rotations(self) -> None:
        probs = np.array([0.47, 0.26, 0.14, 0.075, 0.035, 0.02], dtype=np.float64)
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=12)

        k_sim = 4
        # Include uneven slice sizes (374 -> [94, 94, 94, 92]) to verify env-weighted frequency is exact
        slices = partition_pfsp_slices(374, k_sim)
        slot_weights = np.array([hi - lo for lo, hi in slices], dtype=np.float64)
        rng = np.random.default_rng(20260417)

        slot_active = select_startup_pfsp_k_slots(probs, k_sim=k_sim, rng=rng)
        next_rot = 0
        env_counts = np.zeros_like(probs)
        n_rotations = 10_000

        for step in range(n_rotations):
            s_idx, new_idx, next_rot, changed = rotate_pfsp_slot_round_robin(slot_active, next_rot, probs, rng)
            self.assertEqual(s_idx, step % k_sim)
            self.assertEqual(changed, new_idx != slot_active[s_idx])
            slot_active[s_idx] = new_idx
            for s_i, opp_i in enumerate(slot_active):
                env_counts[opp_i] += slot_weights[s_i]

        empirical = env_counts / float(env_counts.sum())
        max_err_pp = float(np.max(np.abs(empirical - probs))) * 100.0
        self.assertLess(
            max_err_pp,
            1.0,
            f"Empirical round-robin frequency drifted by {max_err_pp:.3f} pp "
            f"(empirical={np.round(empirical, 4)}, target={probs})",
        )

    def test_mixed_0dim_48dim_load_sd_inplace_rotation_across_4_slots(self) -> None:
        dev = torch.device("cpu")
        torch.manual_seed(42)

        # Build 2 distinct legacy 0-dim policies and 2 distinct 48-dim policies (small hidden for fast CPU test)
        kw = dict(obs_dim=V5_OBS_DIM, hidden=64, gru_dim=64, ptr_dim=16, z_dim=4)
        leg_models = [V5DFAGruPolicy(map_summary_dim=0, **kw).to(dev).eval() for _ in range(2)]
        r14_models = [V5DFAGruPolicy(map_summary_dim=CAND_MAP_SUMMARY_DIM, **kw).to(dev).eval() for _ in range(2)]
        for idx, m in enumerate(r14_models):
            assert m.actor_map_res is not None and m.critic_map_res is not None
            with torch.no_grad():
                m.actor_map_res.fc2.weight.fill_(0.15 * (idx + 1))
                m.actor_map_res.fc2.bias.fill_(0.05 * (idx + 1))
                m.critic_map_res.fc2.weight.fill_(-0.12 * (idx + 1))
                m.critic_map_res.fc2.bias.fill_(-0.04 * (idx + 1))

        league_sds = [
            {k: v.clone() for k, v in leg_models[0].state_dict().items()},
            {k: v.clone() for k, v in r14_models[0].state_dict().items()},
            {k: v.clone() for k, v in leg_models[1].state_dict().items()},
            {k: v.clone() for k, v in r14_models[1].state_dict().items()},
        ]

        # Allocate 4 48-dim opponent slots
        opp_slots = [V5DFAGruPolicy(map_summary_dim=CAND_MAP_SUMMARY_DIM, **kw).to(dev).eval() for _ in range(4)]

        obs = torch.randn(4, V5_OBS_DIM)
        h = torch.randn(1, 4, 64)
        hc = torch.randn(1, 4, 64)
        ms = torch.randn(4, CAND_MAP_SUMMARY_DIM)

        # First load non-zero 48-dim weights into all 4 slots so every slot starts with non-zero map_res weights
        for s_i in range(4):
            _load_sd_inplace(opp_slots[s_i], league_sds[1 if (s_i % 2 == 0) else 3])
            assert opp_slots[s_i].actor_map_res is not None and opp_slots[s_i].critic_map_res is not None
            self.assertGreater(float(opp_slots[s_i].actor_map_res.fc2.weight.abs().max().item()), 0.1)

        # Rotate all 4 slots across mixed 0-dim and 48-dim league checkpoints
        rotation_schedule = [
            (0, 0),  # 48-dim -> 0-dim leg[0]
            (1, 2),  # 48-dim -> 0-dim leg[1]
            (2, 1),  # 48-dim -> 48-dim r14[0]
            (3, 0),  # 48-dim -> 0-dim leg[0]
            (0, 3),  # 0-dim  -> 48-dim r14[1]
            (2, 2),  # 48-dim -> 0-dim leg[1]
        ]
        for s_i, l_idx in rotation_schedule:
            _load_sd_inplace(opp_slots[s_i], league_sds[l_idx])
            m_slot = opp_slots[s_i]
            assert m_slot.actor_map_res is not None and m_slot.critic_map_res is not None
            if l_idx in (0, 2):
                # Legacy 0-dim checkpoint MUST leave exact 0.0 stale weights in actor/critic map residuals
                self.assertEqual(float(m_slot.actor_map_res.fc2.weight.abs().max().item()), 0.0)
                self.assertEqual(float(m_slot.actor_map_res.fc2.bias.abs().max().item()), 0.0)
                self.assertEqual(float(m_slot.critic_map_res.fc2.weight.abs().max().item()), 0.0)
                self.assertEqual(float(m_slot.critic_map_res.fc2.bias.abs().max().item()), 0.0)
                ref = leg_models[0 if l_idx == 0 else 1]
                with torch.no_grad():
                    tl_s, ho_s, hn_s = m_slot.forward_actor_step(obs, h, map_summary=ms)
                    rv_s, hcn_s = m_slot.forward_critic_step(obs, hc, map_summary=ms)
                    tl_r, ho_r, hn_r = ref.forward_actor_step(obs, h)
                    rv_r, hcn_r = ref.forward_critic_step(obs, hc)
                    self.assertEqual(float((tl_s - tl_r).abs().max().item()), 0.0)
                    self.assertEqual(float((ho_s - ho_r).abs().max().item()), 0.0)
                    self.assertEqual(float((hn_s - hn_r).abs().max().item()), 0.0)
                    self.assertEqual(float((rv_s - rv_r).abs().max().item()), 0.0)
                    self.assertEqual(float((hcn_s - hcn_r).abs().max().item()), 0.0)
            else:
                ref = r14_models[0 if l_idx == 1 else 1]
                with torch.no_grad():
                    tl_s, ho_s, hn_s = m_slot.forward_actor_step(obs, h, map_summary=ms)
                    rv_s, hcn_s = m_slot.forward_critic_step(obs, hc, map_summary=ms)
                    tl_r, ho_r, hn_r = ref.forward_actor_step(obs, h, map_summary=ms)
                    rv_r, hcn_r = ref.forward_critic_step(obs, hc, map_summary=ms)
                    self.assertEqual(float((tl_s - tl_r).abs().max().item()), 0.0)
                    self.assertEqual(float((ho_s - ho_r).abs().max().item()), 0.0)
                    self.assertEqual(float((hn_s - hn_r).abs().max().item()), 0.0)
                    self.assertEqual(float((rv_s - rv_r).abs().max().item()), 0.0)
                    self.assertEqual(float((hcn_s - hcn_r).abs().max().item()), 0.0)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required for RTX 5070 K_sim=4 smoke tests")
class TestR16KSim4PFSPGPUSmoke(unittest.TestCase):
    """Live RTX 5070 GPU 4-update smoke tests for K_sim=4 CUDA-Graph capture & round-robin rotation."""

    def _run_smoke(
        self,
        mode: int,
        league_frac: float,
        run_name: str,
        seed: int,
        pfsp_k_sim: int = 4,
        updates: int = 4,
    ) -> tuple[str, Path, dict]:
        ckpts = _find_four_real_league_checkpoints()
        tmpdir = tempfile.mkdtemp(prefix=f"r16_ksim4_{run_name}_")
        runs_dir = REPO_ROOT / "logs" / "runs"
        before_runs = set(runs_dir.glob(f"{run_name}_*.json")) if runs_dir.is_dir() else set()
        try:
            save_dir = Path(tmpdir) / "run_out"
            league_dir = Path(tmpdir) / "league_4"
            league_dir.mkdir(parents=True, exist_ok=True)
            for p in ckpts:
                shutil.copy2(p, league_dir / p.name)

            # Use a 48-dim checkpoint if available as init_ckpt, else first checkpoint
            init_ckpt = next((p for p in ckpts if "r14_" in p.name), ckpts[0])

            args = parse_args(
                [
                    "--data-dir",
                    DATA_DIR,
                    "--map-paths",
                    OFFSIDE_TOML,
                    ROADBLOCK_TOML,
                    "--save-dir",
                    str(save_dir),
                    "--run-name",
                    run_name,
                    "--init-ckpt",
                    str(init_ckpt),
                    "--league-dir",
                    str(league_dir),
                    "--league-frac",
                    str(league_frac),
                    "--map-summary-dim",
                    "48",
                    "--pfsp-k-sim",
                    str(pfsp_k_sim),
                    "--pfsp-switch-every",
                    "2",
                    "--num-envs",
                    "64",
                    "--rollout-steps",
                    "32",
                    "--minibatches",
                    "4",
                    "--ppo-epochs",
                    "1",
                    "--updates",
                    str(updates),
                    "--mode",
                    str(mode),
                    "--no-dual-selfplay",
                    "--sim2real",
                    "--log-every",
                    "1",
                    "--save-every",
                    "4",
                    "--allow-hash-mismatch",
                    "--seed",
                    str(seed),
                ]
            )

            buf = io.StringIO()
            capture_count = 0
            orig_cudagraph = torch.cuda.CUDAGraph

            class _CountingCUDAGraph(orig_cudagraph):
                def __init__(self, *a, **kw):
                    nonlocal capture_count
                    capture_count += 1
                    super().__init__(*a, **kw)

            with contextlib.redirect_stdout(buf):
                torch.cuda.CUDAGraph = _CountingCUDAGraph  # type: ignore[misc]
                try:
                    run_v5_training(args)
                finally:
                    torch.cuda.CUDAGraph = orig_cudagraph  # type: ignore[misc]

            stdout_text = buf.getvalue()
            latest_pt = save_dir / "latest.pt"
            self.assertTrue(latest_pt.is_file(), f"Expected latest.pt after 4 updates (stdout:\n{stdout_text})")
            ckpt = torch.load(str(latest_pt), map_location="cpu", weights_only=False)
            self.assertEqual(ckpt["update"], updates)
            self.assertEqual(ckpt["map_summary_dim"], 48)
            for k, v in ckpt["model"].items():
                self.assertTrue(torch.isfinite(v).all().item(), f"Non-finite parameter {k}")

            # Verify CUDA-Graph captured exactly 2 graphs total (g_step_main + g_pfsp_all) with ZERO recapture!
            self.assertEqual(
                capture_count,
                2,
                f"Expected exactly 2 CUDA Graphs (main + pfsp_all) with zero recapture, got {capture_count}",
            )
            return stdout_text, latest_pt, ckpt
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
            if runs_dir.is_dir():
                for fp in set(runs_dir.glob(f"{run_name}_*.json")) - before_runs:
                    try:
                        fp.unlink()
                    except OSError:
                        pass

    def test_gpu_mode28_ksim4_cuda_graph_and_rotations(self) -> None:
        stdout_text, _, _ = self._run_smoke(mode=28, league_frac=0.5, run_name="r16_ksim4_mode28_smoke", seed=1601)
        self.assertIn("[V5-PFSP] Startup K_sim=4 slots:", stdout_text)
        for s_i in range(4):
            self.assertIn(f"slot{s_i}=", stdout_text)
        self.assertIn("[V5-PFSP] Rotate@U2: slot0 ", stdout_text)
        self.assertIn("[V5-PFSP] Rotate@U4: slot1 ", stdout_text)
        # Ensure all 4 startup slots were distinct opponents with balanced even env counts
        startup_line = next(ln for ln in stdout_text.splitlines() if "[V5-PFSP] Startup K_sim=4 slots:" in ln)
        matches = re.findall(r"slot(\d+)=([^(]+)\([^)]+envs=(\d+)\)", startup_line)
        self.assertEqual(len(matches), 4, f"Expected 4 slots in startup line: {startup_line}")
        slot_ids = [int(m[0]) for m in matches]
        slot_names = [m[1] for m in matches]
        slot_envs = [int(m[2]) for m in matches]
        self.assertEqual(slot_ids, [0, 1, 2, 3])
        self.assertEqual(len(set(slot_names)), 4, f"Expected 4 distinct startup opponents, got {slot_names}")
        self.assertTrue(all(e > 0 and e % 2 == 0 for e in slot_envs), f"Expected positive even envs, got {slot_envs}")

    def test_gpu_mode0_exploiter_league_frac_1_ksim4(self) -> None:
        stdout_text, _, _ = self._run_smoke(mode=0, league_frac=1.0, run_name="r16_ksim4_mode0_smoke", seed=1602)
        self.assertIn("[V5-PFSP] Startup K_sim=4 slots:", stdout_text)
        startup_line = next(ln for ln in stdout_text.splitlines() if "[V5-PFSP] Startup K_sim=4 slots:" in ln)
        # Mode 0 with N=64 and league_frac=1.0 -> n_pfsp=64 -> 16 envs per slot across all 4 defenders!
        self.assertEqual(startup_line.count("envs=16)"), 4, f"Expected 4x16 envs in mode 0: {startup_line}")
        self.assertIn("[V5-PFSP] Rotate@U2: slot0 ", stdout_text)
        self.assertIn("[V5-PFSP] Rotate@U4: slot1 ", stdout_text)

    def test_gpu_ksim1_and_ksim2_cuda_graph_compat(self) -> None:
        for k_val in (1, 2):
            with self.subTest(pfsp_k_sim=k_val):
                stdout_text, _, _ = self._run_smoke(
                    mode=28,
                    league_frac=0.5,
                    run_name=f"r16_ksim{k_val}_smoke",
                    seed=1610 + k_val,
                    pfsp_k_sim=k_val,
                    updates=2,
                )
                self.assertIn(f"[V5-PFSP] Startup K_sim={k_val} slots:", stdout_text)
                self.assertIn("[V5-PFSP] Rotate@U2: slot0 ", stdout_text)


if __name__ == "__main__":
    unittest.main()
