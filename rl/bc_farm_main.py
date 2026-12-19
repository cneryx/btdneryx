"""
Behavior Cloning + DAgger pre-trainer for a pure Neural Offside DFA Farm-Main policy.

Collects exact 63-action discrete demonstrations from `ProFarmBot v5` across diverse opponents
(MacroBot, AgroBot, ProFarmBot v5, Cycle 10 u40000, Cycle 11 u44000), trains an exact
`OffsideDFAGruPolicy(512, 384)` with masked sequence-chunked cross-entropy + value pre-training,
runs 1 DAgger pass to eliminate recurrent covariate shift, and saves a checkpoint directly
resumable by `rl/train_ppo.py`.
"""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import btdb_env
from train_ppo import (
    OffsideDFAGruPolicy,
    UniversalDFAGruPolicy,
    V3_OBS_DIM,
    build_policy,
    build_sim2real_obs_mask,
    _resolve_map_paths,
)


def _gru_done_aware(gru: nn.GRU, x: torch.Tensor, hx: torch.Tensor, prev_done: torch.Tensor) -> torch.Tensor:
    """Exact done-aware GRU over (T, B, D) using fast cuDNN calls split at done boundaries."""
    T, B, _ = x.shape
    done_any = prev_done.any(dim=1)
    if not done_any.any():
        out, _ = gru(x, hx)
        return out
    reset_ts = torch.nonzero(done_any, as_tuple=False).flatten().tolist()
    outs = []
    cur = 0
    h = hx
    for rt in reset_ts:
        if rt > cur:
            seg, h = gru(x[cur:rt], h)
            outs.append(seg)
        h = h * (1.0 - prev_done[rt].view(1, B, 1))
        cur = rt
    if cur < T:
        seg, h = gru(x[cur:T], h)
        outs.append(seg)
    return torch.cat(outs, dim=0)


@torch.no_grad()
def collect_chunked_dataset(
    data_dir: str,
    opp_specs: list[tuple[str, int, str | None, bool]],
    envs_per_opp: int,
    steps_per_env: int,
    chunk_len: int,
    device: torch.device,
    student_pol: OffsideDFAGruPolicy | None = None,
    student_prob: float = 0.0,
    gamma: float = 0.997,
    frame_skip: int = 5,
    max_ticks: int = 20000,
    sim2real: bool = False,
    sim2real_bloon_noise: float = 0.15,
    use_v3: bool = False,
    map_paths: list[str] | None = None,
    num_synthetic_maps: int = 0,
):
    """Returns concatenated (M, T_c, ...) arrays of expert-labeled sequence chunks (obs stored as bf16 uint16 or fp32)."""
    all_obs, all_mask, all_act, all_done, all_ret = [], [], [], [], []
    obs_dim = V3_OBS_DIM if use_v3 else btdb_env.OBS_DIM
    num_actions = btdb_env.NUM_ACTIONS
    s2r_mask_np = (
        build_sim2real_obs_mask(obs_dim, torch.device("cpu"), torch.float32).numpy()
        if sim2real
        else None
    )

    for label, mode, opp_ckpt, drill_mix in opp_specs:
        env = btdb_env.VecOffsideEnv(
            data_dir=data_dir,
            num_envs=envs_per_opp,
            frame_skip=frame_skip,
            max_ticks=max_ticks,
            mode=mode,
            shaping_weight=0.0,
            drill_mix=drill_mix,
            map_paths=map_paths,
            num_synthetic_maps=num_synthetic_maps,
            use_v3_obs=use_v3,
            use_legacy_offside_zones=(not use_v3),
        )
        o0, m0, o1, m1 = env.reset()
        opp = None
        hx1 = None
        if opp_ckpt is not None and Path(opp_ckpt).exists():
            sd = torch.load(opp_ckpt, map_location=device, weights_only=False)["model"]
            h_dim = sd["encoder.0.weight"].shape[0]
            o_dim = sd["encoder.0.weight"].shape[1]
            g_dim = sd["actor.weight"].shape[1]
            opp_v3 = ("zone_query.weight" in sd) or (o_dim >= V3_OBS_DIM)
            opp = build_policy(o_dim, num_actions, hidden=h_dim, gru_dim=g_dim, use_v3=opp_v3).to(device)
            opp.load_state_dict(sd)
            opp.eval()
            hx1 = opp.init_hidden(envs_per_opp, device)

        hx0 = student_pol.init_hidden(envs_per_opp, device) if student_pol is not None else None

        buf_obs = np.empty((steps_per_env, envs_per_opp, obs_dim), dtype=np.float16)
        buf_mask = np.empty((steps_per_env, envs_per_opp, num_actions), dtype=np.bool_)
        buf_act = np.empty((steps_per_env, envs_per_opp), dtype=np.int64)
        buf_prev_done = np.empty((steps_per_env, envs_per_opp), dtype=np.bool_)
        buf_rew = np.empty((steps_per_env, envs_per_opp), dtype=np.float32)
        buf_done = np.empty((steps_per_env, envs_per_opp), dtype=np.bool_)

        prev_done = np.zeros(envs_per_opp, dtype=np.bool_)
        dummy_p1 = np.zeros(envs_per_opp, dtype=np.int64)
        ep_wins, ep_cnt, ep_rnds = 0.0, 0, []

        for t in range(steps_per_env):
            o0_in = (o0 * s2r_mask_np) if s2r_mask_np is not None else o0
            if sim2real and sim2real_bloon_noise > 0.0:
                o0_in = o0_in.copy()
                o0_in[:, 28:220] *= np.random.uniform(
                    1.0 - sim2real_bloon_noise, 1.0 + sim2real_bloon_noise, size=(envs_per_opp, 192)
                ).astype(np.float32)
            buf_obs[t] = o0_in.astype(np.float16)
            buf_mask[t] = m0
            buf_prev_done[t] = prev_done

            exp_a0 = env.expert_profarm_actions()
            buf_act[t] = exp_a0

            if student_pol is not None and student_prob > 0.0:
                dn_t = torch.from_numpy(prev_done.astype(np.float32)).to(device)
                a_stu, _, _, hx0 = student_pol.act_step(
                    torch.from_numpy(o0_in).to(device),
                    torch.from_numpy(m0).to(device),
                    hx0,
                    dn_t,
                )
                use_stu = np.random.rand(envs_per_opp) < student_prob
                exec_a0 = np.where(use_stu, a_stu.cpu().numpy(), exp_a0)
            else:
                exec_a0 = exp_a0

            if opp is not None:
                o1_in = (o1 * s2r_mask_np) if s2r_mask_np is not None else o1
                dn_t = torch.from_numpy(prev_done.astype(np.float32)).to(device)
                a1_t, hx1 = opp.act_only_step(
                    torch.from_numpy(o1_in).to(device),
                    torch.from_numpy(m1).to(device),
                    hx1,
                    dn_t,
                )
                a1 = a1_t.cpu().numpy()
            else:
                a1 = dummy_p1

            o0, m0, o1, m1, r0, _r1, dones, rounds, winners = env.step(exec_a0, a1)
            buf_rew[t] = r0
            buf_done[t] = dones
            prev_done = dones
            if dones.any():
                for idx in np.flatnonzero(dones):
                    w = int(winners[idx])
                    ep_wins += 1.0 if w == 1 else (0.5 if w == 0 else 0.0)
                    ep_cnt += 1
                    ep_rnds.append(int(rounds[idx]))

        # Compute discounted returns for critic pretraining
        buf_ret = np.zeros_like(buf_rew)
        running = np.zeros(envs_per_opp, dtype=np.float32)
        for t in range(steps_per_env - 1, -1, -1):
            running = buf_rew[t] + gamma * (1.0 - buf_done[t].astype(np.float32)) * running
            buf_ret[t] = running

        # Slice into (C * N, chunk_len, ...) sequence chunks
        C = steps_per_env // chunk_len
        T_use = C * chunk_len
        all_obs.append(buf_obs[:T_use].reshape(C, chunk_len, envs_per_opp, obs_dim).transpose(0, 2, 1, 3).reshape(-1, chunk_len, obs_dim))
        all_mask.append(buf_mask[:T_use].reshape(C, chunk_len, envs_per_opp, num_actions).transpose(0, 2, 1, 3).reshape(-1, chunk_len, num_actions))
        all_act.append(buf_act[:T_use].reshape(C, chunk_len, envs_per_opp).transpose(0, 2, 1).reshape(-1, chunk_len))
        all_done.append(buf_prev_done[:T_use].reshape(C, chunk_len, envs_per_opp).transpose(0, 2, 1).reshape(-1, chunk_len))
        all_ret.append(buf_ret[:T_use].reshape(C, chunk_len, envs_per_opp).transpose(0, 2, 1).reshape(-1, chunk_len))

        wr = 100.0 * ep_wins / max(1, ep_cnt)
        avg_r = float(np.mean(ep_rnds)) if ep_rnds else 0.0
        non_noop = 100.0 * float((buf_act != 0).mean())
        print(
            f"  [Collect {label:18s} drill={int(drill_mix)}] steps={steps_per_env*envs_per_opp:6d} | "
            f"eps={ep_cnt:3d} wr={wr:5.1f}% avgR={avg_r:4.1f} | non-noop={non_noop:4.1f}%",
            flush=True,
        )

    return (
        np.concatenate(all_obs, axis=0),
        np.concatenate(all_mask, axis=0),
        np.concatenate(all_act, axis=0),
        np.concatenate(all_done, axis=0),
        np.concatenate(all_ret, axis=0),
    )


def train_bc_epochs(
    policy: OffsideDFAGruPolicy,
    optimizer: torch.optim.Optimizer,
    obs_np: np.ndarray,
    mask_np: np.ndarray,
    act_np: np.ndarray,
    done_np: np.ndarray,
    ret_np: np.ndarray,
    epochs: int,
    batch_seqs: int,
    non_noop_weight: float,
    device: torch.device,
    label_smoothing: float = 0.03,
    sim2real_bloon_noise: float = 0.0,
):
    M, T_c, _ = obs_np.shape
    # Keep dataset on CPU so GPU VRAM stays tiny (<2.5 GB) even with 1.5M+ multi-map steps!
    obs_cpu = torch.from_numpy(obs_np)
    mask_cpu = torch.from_numpy(mask_np)
    act_cpu = torch.from_numpy(act_np)
    done_cpu = torch.from_numpy(done_np.astype(np.float32))
    ret_cpu = torch.from_numpy(ret_np)
    is_v3 = isinstance(policy, UniversalDFAGruPolicy)
    use_cuda = device.type == "cuda"

    policy.train()
    for ep in range(1, epochs + 1):
        perm = torch.randperm(M)
        tot_ce, tot_vf, tot_acc, tot_nn_acc, tot_ent, nb = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        for s in range(0, M, batch_seqs):
            idx = perm[s : s + batch_seqs]
            B = idx.shape[0]
            o = obs_cpu.index_select(0, idx).to(device, dtype=torch.bfloat16 if use_cuda else torch.float32, non_blocking=use_cuda).transpose(0, 1).contiguous()
            if sim2real_bloon_noise > 0.0:
                j = torch.empty((T_c, B, 192), dtype=o.dtype, device=device).uniform_(
                    1.0 - sim2real_bloon_noise, 1.0 + sim2real_bloon_noise
                )
                o[:, :, 28:220].mul_(j)
            m = mask_cpu.index_select(0, idx).to(device, non_blocking=use_cuda).transpose(0, 1).contiguous()
            a = act_cpu.index_select(0, idx).to(device, non_blocking=use_cuda).transpose(0, 1).contiguous()
            dn = done_cpu.index_select(0, idx).to(device, non_blocking=use_cuda).transpose(0, 1).contiguous()
            r = ret_cpu.index_select(0, idx).to(device, non_blocking=use_cuda).transpose(0, 1).contiguous()
            hx = policy.init_hidden(B, device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                x = policy.encoder(o.reshape(T_c * B, -1)).reshape(T_c, B, -1)
                h_seq = _gru_done_aware(policy.gru, x, hx, dn)
                h_seq = policy.head_norm(h_seq)
                logits_bf16 = policy.compute_logits(h_seq, o)
                val_bf16 = policy.critic(h_seq).squeeze(-1)

            logits = logits_bf16.float().masked_fill(~m, -1e9)
            val = val_bf16.float()

            logits_2d = logits.reshape(T_c * B, -1)
            m_2d = m.reshape(T_c * B, -1)
            a_1d = a.reshape(-1)
            log_p = F.log_softmax(logits_2d, dim=-1)
            nll = -log_p.gather(-1, a_1d.unsqueeze(-1)).squeeze(-1)
            if label_smoothing > 0.0:
                m_f = m_2d.float()
                n_legal = m_f.sum(dim=-1).clamp_min(1.0)
                smooth_nll = -(log_p.masked_fill(~m_2d, 0.0) * m_f).sum(dim=-1) / n_legal
                ce_raw = (1.0 - label_smoothing) * nll + label_smoothing * smooth_nll
            else:
                ce_raw = nll
            weights = torch.where(a_1d != 0, non_noop_weight, 1.0)
            ce_loss = (ce_raw * weights).sum() / weights.sum()
            vf_loss = 0.5 * ((val - r) ** 2).mean()
            loss = ce_loss + 0.20 * vf_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

            with torch.no_grad():
                pred = logits.argmax(dim=-1)
                probs = log_p.exp()
                ent_step = -(probs * log_p.masked_fill(~m_2d, 0.0)).sum(dim=-1).mean()
                tot_ce += ce_loss.item()
                tot_vf += vf_loss.item()
                tot_ent += ent_step.item()
                tot_acc += (pred == a).float().mean().item()
                nn_mask = a != 0
                if nn_mask.any():
                    tot_nn_acc += (pred[nn_mask] == a[nn_mask]).float().mean().item()
                nb += 1

        if ep == 1 or ep % 2 == 0 or ep == epochs:
            pgain_s = f" pgain={policy.ptr_gain.item():.2f}" if is_v3 else ""
            print(
                f"  [BC ep={ep:02d}/{epochs}] ce={tot_ce/nb:.4f} vf={tot_vf/nb:.3f} ent={tot_ent/nb:.2f} "
                f"acc={100*tot_acc/nb:5.1f}% non_noop_acc={100*tot_nn_acc/nb:5.1f}%{pgain_s}",
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--out", type=str, default="checkpoints_archive/v3_bc_farm_warmstart.pt")
    ap.add_argument("--v3", action="store_true", help="Train UniversalDFAGruPolicy (1002-dim + Zone Pointer Head)")
    ap.add_argument("--balanced-init", action="store_true", help="Apply balanced action prior + ptr_gain=0.5 before BC")
    ap.add_argument("--maps", type=str, default="", help="Comma-separated map .toml paths or directory (e.g. data/maps)")
    ap.add_argument("--synthetic-maps", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=768)
    ap.add_argument("--gru-dim", type=int, default=512)
    ap.add_argument("--envs-per-opp", type=int, default=48)
    ap.add_argument("--steps-per-env", type=int, default=1536)
    ap.add_argument("--chunk-len", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--dagger-epochs", type=int, default=6)
    ap.add_argument("--batch-seqs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--non-noop-weight", type=float, default=3.5)
    ap.add_argument("--label-smoothing", type=float, default=0.03)
    ap.add_argument("--gamma", type=float, default=0.997)
    ap.add_argument("--frame-skip", type=int, default=5)
    ap.add_argument("--max-ticks", type=int, default=20000)
    ap.add_argument("--sim2real", action="store_true")
    ap.add_argument("--sim2real-bloon-noise", type=float, default=0.15)
    ap.add_argument("--multi-loadout-mix", action="store_true", help="Collect vs hardened ProFarmBot + all 9 MetaLoadoutBots across R1 + Drills")
    ap.add_argument("--scripted-only", action="store_true")
    ap.add_argument("--neural-opps", nargs="*", default=[])
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    map_paths = _resolve_map_paths(args.maps)
    use_v3 = bool(args.v3 or map_paths is not None or args.synthetic_maps > 0)
    obs_dim = V3_OBS_DIM if use_v3 else btdb_env.OBS_DIM

    if args.multi_loadout_mix:
        opp_specs: list[tuple[str, int, str | None, bool]] = [
            ("ProFarmBot R1", 5, None, False),
            ("ProFarmBot Drill", 5, None, True),
            ("NinjaFarmIce R1", 6, None, False),
            ("NinjaFarmIce Drl", 6, None, True),
            ("TackFarmWiz R1", 7, None, False),
            ("BoatFarmWiz R1", 8, None, False),
            ("NinjaFarmMort R1", 9, None, False),
            ("CobraBombMort R1", 11, None, False),
            ("HeliFarmIce R1", 12, None, False),
            ("BoomerFarmSub R1", 13, None, False),
            ("Eco NIV R1", 14, None, False),
            ("Eco HIV Drill", 15, None, True),
        ]
    elif args.scripted_only:
        opp_specs = [
            ("MacroBot", 1, None, False),
            ("AgroBot", 2, None, False),
            ("ProFarmBot R1", 5, None, False),
            ("ProFarmBot Drill", 5, None, True),
        ]
    elif args.neural_opps:
        opp_specs = [("ProFarmBot R1", 5, None, False)]
        for p in args.neural_opps:
            opp_specs.append((Path(p).stem[:16], 0, p, False))
    else:
        opp_specs = [
            ("MacroBot", 1, None, False),
            ("AgroBot", 2, None, False),
            ("ProFarmBot R1", 5, None, False),
            ("ProFarmBot Drill", 5, None, True),
        ]

    print(
        f"=== Stage 1A: Collecting Expert ProFarmBot Demonstrations "
        f"(v3={use_v3}, maps={len(map_paths or [])}+{args.synthetic_maps}s, sim2real={args.sim2real}, "
        f"opps={len(opp_specs)}, envs/opp={args.envs_per_opp}, steps/env={args.steps_per_env}) ==="
    )
    obs, mask, act, done, ret = collect_chunked_dataset(
        args.data_dir, opp_specs, args.envs_per_opp, args.steps_per_env, args.chunk_len, device,
        gamma=args.gamma, frame_skip=args.frame_skip, max_ticks=args.max_ticks,
        sim2real=args.sim2real, sim2real_bloon_noise=args.sim2real_bloon_noise,
        use_v3=use_v3, map_paths=map_paths, num_synthetic_maps=args.synthetic_maps,
    )

    policy = build_policy(obs_dim, btdb_env.NUM_ACTIONS, hidden=args.hidden, gru_dim=args.gru_dim, use_v3=use_v3).to(device)
    if args.balanced_init and isinstance(policy, UniversalDFAGruPolicy):
        policy.apply_balanced_init()
        print(
            f"BALANCED-INIT applied before BC: dart_bias={policy.zone_type_bias[0].item():.3f}, "
            f"ace_bias={policy.zone_type_bias[1].item():.3f}, noop_bias={policy.actor.bias[0].item():.2f}, "
            f"ptr_gain={policy.ptr_gain.item():.2f}"
        )
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)

    print(f"\n=== Stage 1B: Light Supervised BC ({obs.shape[0]} chunks x {args.chunk_len} steps, ls={args.label_smoothing}) ===")
    train_bc_epochs(
        policy, optimizer, obs, mask, act, done, ret,
        args.epochs, args.batch_seqs, args.non_noop_weight, device,
        label_smoothing=args.label_smoothing,
        sim2real_bloon_noise=(args.sim2real_bloon_noise if args.sim2real else 0.0),
    )

    # Stage 1C: 1 light DAgger pass (50% student execution, 100% expert labels) to cure recurrent covariate shift!
    if args.dagger_epochs > 0:
        print("\n=== Stage 1C: DAgger Rollout Collection (50% Student / 50% Expert Execution) ===")
        d_obs, d_mask, d_act, d_done, d_ret = collect_chunked_dataset(
            args.data_dir, opp_specs, max(12, args.envs_per_opp // 2), args.steps_per_env, args.chunk_len, device,
            student_pol=policy, student_prob=0.5, gamma=args.gamma,
            frame_skip=args.frame_skip, max_ticks=args.max_ticks,
            sim2real=args.sim2real, sim2real_bloon_noise=args.sim2real_bloon_noise,
            use_v3=use_v3, map_paths=map_paths, num_synthetic_maps=args.synthetic_maps,
        )
        obs_all = np.concatenate([obs, d_obs], axis=0)
        mask_all = np.concatenate([mask, d_mask], axis=0)
        act_all = np.concatenate([act, d_act], axis=0)
        done_all = np.concatenate([done, d_done], axis=0)
        ret_all = np.concatenate([ret, d_ret], axis=0)

        for pg in optimizer.param_groups:
            pg["lr"] = args.lr * 0.35
        print(f"\n=== Stage 1D: Light DAgger Fine-Tuning ({obs_all.shape[0]} chunks) ===")
        train_bc_epochs(
            policy, optimizer, obs_all, mask_all, act_all, done_all, ret_all,
            args.dagger_epochs, args.batch_seqs, args.non_noop_weight, device,
            label_smoothing=args.label_smoothing,
            sim2real_bloon_noise=(args.sim2real_bloon_noise if args.sim2real else 0.0),
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
    torch.save({"model": sd, "update": 0}, out_path)
    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        print(f"Peak PyTorch VRAM: {peak_mb:.0f} MB")
    print(f"\nSaved Light BC+DAgger v3 Farm-Main warmstart -> {out_path} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
