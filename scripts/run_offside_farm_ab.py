"""
Offside-Only Dual-Track Farming A/B Bake-Off Orchestrator (`scripts/run_offside_farm_ab.py`).

Executes the 100% Offside-only (`data/maps/offside.toml`, `map_summary_dim=48`, `--sim2real`,
`--shaping 0.0`, `--search-every 0`, `--wait1-only`, `--disable-reserve`) Stage 1 A/B Bake-Off:
  - Track 1A: Online `DfaRef` DAgger Bootstrap -> `checkpoints_offside_farm/v5_farm_seed_d48.pt`
              + immediate Seed Gate & U0 Fast Gate evaluation.
  - Track 1B: Critic-Warmed, Annealed Forward-KL-Anchored Pure-RL PPO (`500u`, KLA 0.04->0.0 @ u300,
              200u pure-RL tail) -> `checkpoints_offside_farm/track1_ppo/`
              + fast eval on u100, u250, u300, u400, u500.
  - Track 2 : Pure-RL Control (`500u`, Deep RandLock U[20..26] No-Obs-Flag + Reverse-KL,
              200u unlocked tail) -> `checkpoints_offside_farm/track2_rlock20_26/`
              + fast eval on u100, u250, u300, u500 (with stop-gate after u250 if collapsed).
  - Full    : Official `--tier full` M1-M5 acceptance audit on selected best checkpoint(s).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env

EXPECTED_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"
PYTHON_EXE = sys.executable

CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm"
LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_ab"

OFFSIDE_MAP = "data/maps/offside.toml"
FORK_ARCHIVE_TRAIN = "data/fork_archives/offside_v2026_4_r16_28_train.btdbarch"
V4_SPARRING_POOL = "checkpoints_v5_nash_psro_r8/v4_sparring_pool"

# Verified checkpoint paths
PATH_V3_S1_U150 = REPO_ROOT / "checkpoints_r11_farm/v5_macro_farm_v3_s1/ckpt_u150.pt"
PATH_V3_S1_U300 = REPO_ROOT / "checkpoints_r11_farm/v5_macro_farm_v3_s1/ckpt_u300.pt"
WAVE_B_DIR = REPO_ROOT / "checkpoints_r17_gen8/wave_b_league"
PATH_R17_S2 = WAVE_B_DIR / "r17_s2_jugg_def.pt"
PATH_R17_S3 = WAVE_B_DIR / "r17_s3_tempo_jugg.pt"
PATH_R17_S4 = WAVE_B_DIR / "r17_s4_jugg_macro.pt"
PATH_EXP_R17A = WAVE_B_DIR / "exp_r17a_self.pt"
PATH_R16_S6 = WAVE_B_DIR / "r16_s6_counter_b.pt"
PATH_EXP_R16 = WAVE_B_DIR / "exp_r16_self.pt"
PATH_R14_S2 = WAVE_B_DIR / "r14_s2_jugg.pt"
PATH_R16_S1 = WAVE_B_DIR / "r16_s1_gen.pt"

SEED_CKPT = CKPT_ROOT / "v5_farm_seed_d48.pt"
LEAGUE_T1_DIR = CKPT_ROOT / "league_t1"
LEAGUE_T2_DIR = CKPT_ROOT / "league_t2"
T1_SAVE_DIR = CKPT_ROOT / "track1_ppo"
T2_SAVE_DIR = CKPT_ROOT / "track2_rlock20_26"


def verify_environment() -> None:
    sh = str(btdb_env.sim_hash("data", [OFFSIDE_MAP]))
    if sh != EXPECTED_SIM_HASH:
        raise RuntimeError(f"sim_hash mismatch: got {sh}, expected {EXPECTED_SIM_HASH}")
    print(f"[PREFLIGHT] sim_hash={sh} (VERIFIED)", flush=True)
    for p in (
        REPO_ROOT / OFFSIDE_MAP,
        REPO_ROOT / FORK_ARCHIVE_TRAIN,
        REPO_ROOT / V4_SPARRING_POOL,
        PATH_R17_S2,
        PATH_R17_S3,
        PATH_R17_S4,
        PATH_EXP_R17A,
        PATH_R16_S6,
        PATH_EXP_R16,
        PATH_R14_S2,
        PATH_R16_S1,
    ):
        if not p.exists():
            raise FileNotFoundError(f"Required asset missing: {p}")
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)


def run_cmd(cmd: Sequence[str], *, log_path: Optional[Path] = None, label: str = "") -> int:
    cmd_str = " ".join(str(c) for c in cmd)
    print(f"\n[RUN:{label}] {cmd_str}", flush=True)
    t0 = time.perf_counter()
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(f"\n=== [{label}] {cmd_str} ===\n")
            fh.flush()
            proc = subprocess.Popen(
                list(cmd),
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                fh.write(line)
                fh.flush()
            rc = proc.wait()
    else:
        rc = subprocess.call(list(cmd), cwd=str(REPO_ROOT))
    dt = time.perf_counter() - t0
    print(f"[DONE:{label}] rc={rc} wall={dt:.1f}s", flush=True)
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}) for {label}")
    return rc


def eval_ckpt(ckpt_path: Path, tier: str, out_stem: str) -> Dict:
    out_json = LOG_ROOT / f"{out_stem}.json"
    out_md = LOG_ROOT / f"{out_stem}.md"
    out_log = LOG_ROOT / f"{out_stem}.log"
    cmd = [
        PYTHON_EXE,
        "scripts/eval_offside_farm_suite.py",
        "--ckpt", str(ckpt_path),
        "--tier", tier,
        "--out-json", str(out_json),
        "--out-md", str(out_md),
    ]
    run_cmd(cmd, log_path=out_log, label=f"eval_{tier}_{out_stem}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def run_stage_1a(
    updates: int = 150,
    beta_end: float = 0.10,
    seed: int = 42,
    tag_suffix: str = "",
    epochs: int = 2,
    lr: float = 1e-3,
    lr_end: float = 1e-4,
    label_smooth: float = 0.03,
) -> Dict:
    opp_v5 = [str(PATH_R17_S2), str(PATH_EXP_R17A)]
    if PATH_V3_S1_U300.exists():
        opp_v5.append(str(PATH_V3_S1_U300))
    else:
        opp_v5.append(str(PATH_R16_S6))

    log_file = LOG_ROOT / f"track1a_dagger{tag_suffix}.log"
    cmd = [
        PYTHON_EXE,
        "rl/clone_v4_to_v5.py",
        "--teacher-mode", "dfa_ref",
        "--map-summary-dim", "48",
        "--map-paths", OFFSIDE_MAP,
        "--mode", "33",
        "--opp-v5-ckpts", *opp_v5,
        "--out", str(SEED_CKPT),
        "--tag", f"v5_farm_seed_d48{tag_suffix}",
        "--num-envs", "512",
        "--rollout-steps", "128",
        "--updates", str(updates),
        "--epochs", str(epochs),
        "--minibatches", "8",
        "--beta-start", "1.0",
        "--beta-end", str(beta_end),
        "--label-smooth", str(label_smooth),
        "--lr", str(lr),
        "--lr-end", str(lr_end),
        "--sim2real",
        "--wait1-only",
        "--disable-reserve",
        "--allow-hash-mismatch",
        "--log-every", "10",
        "--save-every", "50",
        "--seed", str(seed),
        "--log-file", str(log_file),
    ]
    run_cmd(cmd, label=f"track1a_dagger{tag_suffix}")
    seed_rep = eval_ckpt(SEED_CKPT, "seed", f"seed_gate{tag_suffix}")
    return seed_rep


def populate_league_t1() -> None:
    if LEAGUE_T1_DIR.exists():
        shutil.rmtree(LEAGUE_T1_DIR)
    LEAGUE_T1_DIR.mkdir(parents=True, exist_ok=True)
    sources = {
        "v5_farm_seed_d48.pt": SEED_CKPT,
        "r17_s2_jugg_def.pt": PATH_R17_S2,
        "r17_s3_tempo_jugg.pt": PATH_R17_S3,
        "r16_s6_counter_b.pt": PATH_R16_S6,
        "exp_r16_self.pt": PATH_EXP_R16,
        "exp_r17a_self.pt": PATH_EXP_R17A,
    }
    if PATH_V3_S1_U300.exists():
        sources["v3_s1_u300.pt"] = PATH_V3_S1_U300
    for dst_name, src in sources.items():
        shutil.copy2(src, LEAGUE_T1_DIR / dst_name)
    print(f"[LEAGUE_T1] Populated {len(sources)} checkpoints in {LEAGUE_T1_DIR}", flush=True)


def populate_league_t2() -> None:
    if LEAGUE_T2_DIR.exists():
        shutil.rmtree(LEAGUE_T2_DIR)
    LEAGUE_T2_DIR.mkdir(parents=True, exist_ok=True)
    # All 1102-dim clean V5 anchors (v5_randlock_anchor is 1103-dim so omitted from PFSP league)
    sources = {
        "r17_s2_jugg_def.pt": PATH_R17_S2,
        "r17_s4_jugg_macro.pt": PATH_R17_S4,
        "r14_s2_jugg.pt": PATH_R14_S2,
        "r16_s1_gen.pt": PATH_R16_S1,
    }
    for dst_name, src in sources.items():
        shutil.copy2(src, LEAGUE_T2_DIR / dst_name)
    print(f"[LEAGUE_T2] Populated {len(sources)} checkpoints in {LEAGUE_T2_DIR}", flush=True)


def run_stage_1b(updates: int = 500, seed: int = 101) -> None:
    populate_league_t1()
    log_file = LOG_ROOT / "track1b_ppo.log"
    cmd = [
        PYTHON_EXE,
        "rl/train_v5.py",
        "--map-paths", OFFSIDE_MAP,
        "--map-summary-dim", "48",
        "--init-ckpt", str(SEED_CKPT),
        "--save-dir", str(T1_SAVE_DIR),
        "--run-name", "track1_ppo_kla",
        "--league-dir", str(LEAGUE_T1_DIR),
        "--league-frac", "0.50",
        "--pfsp-mode", "hard",
        "--pfsp-k-sim", "4",
        "--pfsp-switch-every", "3",
        "--no-dual-selfplay",
        "--v4-league-dir", V4_SPARRING_POOL,
        "--v4-league-frac", "0.15",
        "--v4-allow-hash-mismatch",
        "--mode", "33",
        "--shaping", "0.0",
        "--sim2real",
        "--search-every", "0",
        "--wait1-only",
        "--disable-reserve",
        "--allow-hash-mismatch",
        "--num-envs", "512",
        "--rollout-steps", "128",
        "--updates", str(updates),
        "--ppo-epochs", "2",
        "--minibatches", "8",
        "--critic-warmup-updates", "40",
        "--lr", "1.5e-4",
        "--lr-end", "4e-5",
        "--critic-lr", "3e-4",
        "--ent-coef", "0.002",
        "--ent-coef-end", "0.0005",
        "--sub-ent-mult", "0.05",
        "--clip-coef", "0.15",
        "--target-kl", "0.015",
        "--gamma", "1.0",
        "--gae-lambda", "0.996",
        "--kl-anchor-ckpt", str(SEED_CKPT),
        "--kl-anchor-coef", "0.04",
        "--kl-anchor-coef-end", "0.0",
        "--kl-anchor-anneal-end", "300",
        "--fork-archive", FORK_ARCHIVE_TRAIN,
        "--fork-prob", "0.20",
        "--fork-include-bots",
        "--fork-burnin", "12",
        "--log-every", "10",
        "--save-every", "50",
        "--seed", str(seed),
        "--log-file", str(log_file),
    ]
    run_cmd(cmd, label="track1b_ppo")


def run_stage_2(updates: int = 500, seed: int = 202, resume: bool = False) -> None:
    if not resume:
        populate_league_t2()
    init_ckpt = PATH_V3_S1_U150 if PATH_V3_S1_U150.exists() else PATH_R14_S2
    log_file = LOG_ROOT / "track2_rlock20_26.log"
    cmd = [
        PYTHON_EXE,
        "rl/train_v5.py",
        "--map-paths", OFFSIDE_MAP,
        "--map-summary-dim", "48",
        "--init-ckpt", str(T2_SAVE_DIR / "latest.pt") if resume else str(init_ckpt),
        "--save-dir", str(T2_SAVE_DIR),
        "--run-name", "track2_rlock20_26",
        "--league-dir", str(LEAGUE_T2_DIR),
        "--league-frac", "0.35",
        "--pfsp-mode", "hard",
        "--pfsp-k-sim", "4",
        "--pfsp-switch-every", "3",
        "--no-dual-selfplay",
        "--v4-league-dir", V4_SPARRING_POOL,
        "--v4-league-frac", "0.15",
        "--v4-allow-hash-mismatch",
        "--mode", "33",
        "--shaping", "0.0",
        "--sim2real",
        "--search-every", "0",
        "--wait1-only",
        "--disable-reserve",
        "--allow-hash-mismatch",
        "--num-envs", "512",
        "--rollout-steps", "128",
        "--updates", str(updates),
        "--ppo-epochs", "2",
        "--minibatches", "8",
        "--critic-warmup-updates", "0" if resume else "25",
        "--lr", "2e-4",
        "--lr-end", "5e-5",
        "--critic-lr", "4e-4",
        "--ent-coef", "0.003",
        "--ent-coef-end", "0.001",
        "--sub-ent-mult", "0.05",
        "--rev-kl-coef", "0.0015",
        "--gamma", "1.0",
        "--gae-lambda", "0.998",
        "--rand-lock",
        "--rand-lock-no-obs-flag",
        "--rand-lock-min-round", "20",
        "--rand-lock-max-round", "26",
        "--rand-lock-anneal-start", "100",
        "--rand-lock-anneal-end", "300",
        "--rand-lock-min-unlocked-tail", "200",
        "--rand-lock-total-updates", "500",
        "--fork-archive", FORK_ARCHIVE_TRAIN,
        "--fork-prob", "0.20",
        "--fork-include-bots",
        "--fork-burnin", "12",
        "--log-every", "10",
        "--save-every", "50",
        "--seed", str(seed),
        "--log-file", str(log_file),
    ]
    if resume:
        cmd.append("--resume")
    run_cmd(cmd, label="track2_rlock20_26")


def eval_track1_fast(checkpoints: Sequence[int] = (100, 250, 300, 400, 500)) -> None:
    for u in checkpoints:
        p = T1_SAVE_DIR / f"ckpt_u{u}.pt"
        if p.exists():
            eval_ckpt(p, "fast", f"track1_u{u:03d}_fast")
        else:
            print(f"[WARN] Missing checkpoint: {p}", flush=True)


def eval_track2_fast(checkpoints: Sequence[int] = (100, 250, 300, 500)) -> None:
    for u in checkpoints:
        p = T2_SAVE_DIR / f"ckpt_u{u}.pt"
        if p.exists():
            eval_ckpt(p, "fast", f"track2_u{u:03d}_fast")
        else:
            print(f"[WARN] Missing checkpoint: {p}", flush=True)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offside-Only Dual-Track Farming A/B Bake-Off")
    p.add_argument(
        "--stage",
        choices=("1a", "1a-fast", "1b", "1b-eval", "2", "2-eval", "full-eval"),
        required=True,
    )
    p.add_argument("--updates", type=int, default=0)
    p.add_argument("--beta-end", type=float, default=0.10)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-end", type=float, default=1e-4)
    p.add_argument("--label-smooth", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag-suffix", default="")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--ckpts", nargs="*", type=int, default=[])
    p.add_argument("--full-ckpt", default="")
    p.add_argument("--full-stem", default="")
    return p.parse_args(argv)


def main() -> int:
    args = parse_args()
    verify_environment()

    if args.stage == "1a":
        upd = args.updates if args.updates > 0 else 150
        sd = args.seed if args.seed > 0 else 42
        run_stage_1a(
            updates=upd,
            beta_end=args.beta_end,
            seed=sd,
            tag_suffix=args.tag_suffix,
            epochs=args.epochs,
            lr=args.lr,
            lr_end=args.lr_end,
            label_smooth=args.label_smooth,
        )
    elif args.stage == "1a-fast":
        eval_ckpt(SEED_CKPT, "fast", "track1_u000_fast")
    elif args.stage == "1b":
        upd = args.updates if args.updates > 0 else 500
        sd = args.seed if args.seed > 0 else 101
        run_stage_1b(updates=upd, seed=sd)
    elif args.stage == "1b-eval":
        ckpts = args.ckpts if args.ckpts else [100, 250, 300, 400, 500]
        eval_track1_fast(ckpts)
    elif args.stage == "2":
        upd = args.updates if args.updates > 0 else 500
        sd = args.seed if args.seed > 0 else 202
        run_stage_2(updates=upd, seed=sd, resume=bool(args.resume))
    elif args.stage == "2-eval":
        ckpts = args.ckpts if args.ckpts else [100, 250, 300, 500]
        eval_track2_fast(ckpts)
    elif args.stage == "full-eval":
        if not args.full_ckpt or not args.full_stem:
            raise ValueError("--full-ckpt and --full-stem are required for --stage full-eval")
        eval_ckpt(Path(args.full_ckpt), "full", args.full_stem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
