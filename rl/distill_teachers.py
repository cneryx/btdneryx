"""
Fast Online Multi-Teacher KL Policy + Value Distillation (DAgger-KL) for BTDB1 Offside DFA.

Merges complementary specialist teachers (e.g. `512_c10` = 90.3% Meta / 75% v2_c25 + `512_boss_fao_v2` = 98% ProF / 92% FAO)
into ONE unified `UniversalDFAGruPolicy` in ~2 minutes on GPU, eliminating covariate shift via mixed student/teacher
rollouts and masked forward KL `KL(pi_teacher || pi_student)` + value MSE over exact done-aware GRU chunks.
"""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import btdb_env
from rl.train_ppo import (
    V3_OBS_DIM,
    build_policy,
    build_sim2real_obs_mask,
    _resolve_map_paths,
)


def load_teacher(path: Path, dev: torch.device, dtype: torch.dtype):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model"]
    h = sd["encoder.0.weight"].shape[0]
    o = sd["encoder.0.weight"].shape[1]
    g = sd["actor.weight"].shape[1]
    pol = build_policy(o, btdb_env.NUM_ACTIONS, hidden=h, gru_dim=g, use_v3=(o >= V3_OBS_DIM)).to(dev, dtype=dtype).eval()
    pol.load_state_dict(sd)
    for p in pol.parameters():
        p.requires_grad_(False)
    return pol, h, g, o, ck.get("update", 0)


def main():
    ap = argparse.ArgumentParser(description="Online Multi-Teacher DAgger-KL Distillation")
    ap.add_argument("--macro-teacher", type=str, required=True, help="Teacher for ProFarm (5) & FarmAllOut (17)")
    ap.add_argument("--meta-teacher", type=str, required=True, help="Teacher for Meta Bots (6,7,9,11,12,13,14) & Neural Mirror (0)")
    ap.add_argument("--init-from", type=str, default="", help="Optional student init checkpoint (defaults to --meta-teacher)")
    ap.add_argument("--out", type=str, required=True, help="Output unified checkpoint path")
    ap.add_argument("--map", type=str, default="data/maps/offside.toml")
    ap.add_argument("--envs-per-slot", type=int, default=32, help="Parallel envs per matchup slot")
    ap.add_argument("--iters", type=int, default=30, help="Online DAgger-KL rollout+train iterations (~3s each)")
    ap.add_argument("--rollout-steps", type=int, default=128)
    ap.add_argument("--chunk-len", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-seqs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--vf-coef", type=float, default=0.10)
    ap.add_argument("--bloon-noise", type=float, default=0.15)
    ap.add_argument("--temp", type=float, default=1.0, help="Teacher softmax temperature")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inf_dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    map_paths = _resolve_map_paths(args.map)

    t_macro, h_m, g_m, o_m, u_m = load_teacher(Path(args.macro_teacher), dev, inf_dt)
    t_meta, h_t, g_t, o_t, u_t = load_teacher(Path(args.meta_teacher), dev, inf_dt)
    assert (h_m, g_m, o_m) == (h_t, g_t, o_t), "Teachers must share architecture for student init!"

    student = build_policy(o_t, btdb_env.NUM_ACTIONS, hidden=h_t, gru_dim=g_t, use_v3=True).to(dev)
    init_p = Path(args.init_from) if args.init_from else Path(args.meta_teacher)
    init_ck = torch.load(init_p, map_location="cpu", weights_only=False)
    student.load_state_dict(init_ck["model"])
    base_upd = max(u_m, u_t)

    # Balanced matchup roster:
    #   Macro teacher (50% of slots): 2x ProFarmBot(5), 2x FarmAllOutBot(17)
    #   Meta teacher  (50% of slots): NFI(6), NFM(9), NIV(14), CBM(11) + Mirror vs meta_teacher(0)
    # Using 8 slots -> 4 Macro (2 ProF + 2 FAO) + 4 Meta/Neural (NFI, NFM, NIV, Mirror-vs-c10) + bonus CBM/HFI/BFS!
    # Clean 10-slot roster: 4 Macro (40%) + 4 Hard Meta (NFI, NFM, NIV, CBM = 40%) + 2 Mirror vs meta_teacher (20%)
    slot_specs = [
        ("ProF_1",   5,  "macro"),
        ("ProF_2",   5,  "macro"),
        ("FAO_1",   17,  "macro"),
        ("FAO_2",   17,  "macro"),
        ("NFI",      6,  "meta"),
        ("NFM",      9,  "meta"),
        ("NIV",     14,  "meta"),
        ("CBM",     11,  "meta"),
        ("Mir_c10",  0,  "meta"),
        ("HFI",     12,  "meta"),
    ]
    n_slots = len(slot_specs)
    ne = args.envs_per_slot
    N_tot = n_slots * ne
    T = args.rollout_steps
    T_c = args.chunk_len
    C = T // T_c
    obs_dim = V3_OBS_DIM
    num_actions = btdb_env.NUM_ACTIONS

    envs = [
        btdb_env.VecOffsideEnv("data", ne, 5, 20000, mode, 0.0, False, map_paths, 0, True, False)
        for (_, mode, _) in slot_specs
    ]
    map_tab = torch.from_numpy(np.asarray(envs[0].map_zone_table(), dtype=np.float32)).to(dev, dtype=inf_dt)
    t_macro.refresh_zone_key_cache(map_tab)
    t_meta.refresh_zone_key_cache(map_tab)
    s2r = build_sim2real_obs_mask(obs_dim, dev, inf_dt)
    map_ids_slot = torch.zeros((ne,), dtype=torch.int64, device=dev)
    map_ids_chunk = torch.zeros((T_c, args.batch_seqs), dtype=torch.int64, device=dev)

    # Persistent states across iterations so games progress smoothly from R1 -> R19!
    o0_list, m0_list, o1_list, m1_list = [], [], [], []
    hx_t_list, hx_s_list, hx_opp_list, prev_done_list = [], [], [], []
    for idx, (lbl, mode, t_kind) in enumerate(slot_specs):
        o0, m0, o1, m1 = envs[idx].reset()
        o0_list.append(o0); m0_list.append(m0); o1_list.append(o1); m1_list.append(m1)
        hx_t_list.append(t_macro.init_hidden(ne, dev, dtype=inf_dt))
        hx_s_list.append(student.init_hidden(ne, dev, dtype=inf_dt))
        hx_opp_list.append(t_meta.init_hidden(ne, dev, dtype=inf_dt) if mode == 0 else None)
        prev_done_list.append(np.zeros(ne, dtype=np.bool_))

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.iters, eta_min=args.lr * 0.1)

    buf_obs = torch.empty((T, N_tot, obs_dim), dtype=inf_dt, device=dev)
    buf_mask = torch.empty((T, N_tot, num_actions), dtype=torch.bool, device=dev)
    buf_t_probs = torch.empty((T, N_tot, num_actions), dtype=inf_dt, device=dev)
    buf_t_val = torch.empty((T, N_tot), dtype=torch.float32, device=dev)
    buf_pd = torch.empty((T, N_tot), dtype=torch.float32, device=dev)
    buf_pd_cpu = np.zeros((T, N_tot), dtype=np.bool_)
    buf_hx = torch.empty((C, N_tot, g_t), dtype=inf_dt, device=dev)

    dummy_p1 = np.zeros(ne, dtype=np.int64)
    t0 = time.perf_counter()
    print(f"Distilling 2 teachers ({Path(args.macro_teacher).name} + {Path(args.meta_teacher).name}) -> {args.out}", flush=True)
    print(f"Slots={n_slots}x{ne}={N_tot} envs | T={T} T_c={T_c} | iters={args.iters} | lr={args.lr}", flush=True)

    for it in range(1, args.iters + 1):
        # Beta schedule: start 0% student control (pure teacher demos), ramp smoothly to 65% student DAgger!
        stu_prob = min(0.65, max(0.0, (it - 4) / max(1, args.iters - 8)) * 0.65)
        student.eval()
        # Refresh student bf16 cache for fast rollout
        stu_inf = build_policy(o_t, num_actions, hidden=h_t, gru_dim=g_t, use_v3=True).to(dev, dtype=inf_dt).eval()
        stu_inf.load_state_dict(student.state_dict())
        stu_inf.refresh_zone_key_cache(map_tab)

        with torch.no_grad():
            for step in range(T):
                c_idx = step // T_c
                is_cb = (step % T_c) == 0
                for s_i, (lbl, mode, t_kind) in enumerate(slot_specs):
                    sl = slice(s_i * ne, (s_i + 1) * ne)
                    t_pol = t_macro if t_kind == "macro" else t_meta
                    dn_np = prev_done_list[s_i]
                    dn_t = torch.from_numpy(dn_np.astype(np.float32)).to(dev)

                    obs_t = torch.from_numpy(o0_list[s_i]).to(dev, dtype=inf_dt) * s2r
                    if args.bloon_noise > 0.0:
                        j = torch.empty((ne, 192), dtype=inf_dt, device=dev).uniform_(
                            1.0 - args.bloon_noise, 1.0 + args.bloon_noise
                        )
                        obs_t[:, 28:220].mul_(j)
                    mask_t = torch.from_numpy(m0_list[s_i]).to(dev)

                    if is_cb:
                        buf_hx[c_idx, sl].copy_(hx_s_list[s_i][0])

                    # Teacher step (exact full masked distribution + value!)
                    a_t, h_t_out, logits_t, next_hx_t = t_pol.act_step_inf(
                        obs_t, mask_t, hx_t_list[s_i], dn_t, map_ids=map_ids_slot
                    )
                    hx_t_list[s_i].copy_(next_hx_t)
                    val_t = t_pol.critic(h_t_out).squeeze(-1).float()
                    probs_t = F.softmax((logits_t / args.temp).masked_fill(~mask_t, -1e9), dim=-1).to(inf_dt)

                    # Student step (keeps student GRU hidden state aligned!)
                    a_s, _, _, next_hx_s = stu_inf.act_step_inf(
                        obs_t, mask_t, hx_s_list[s_i], dn_t, map_ids=map_ids_slot
                    )
                    hx_s_list[s_i].copy_(next_hx_s)

                    buf_obs[step, sl].copy_(obs_t)
                    buf_mask[step, sl].copy_(mask_t)
                    buf_t_probs[step, sl].copy_(probs_t)
                    buf_t_val[step, sl].copy_(val_t)
                    buf_pd[step, sl].copy_(dn_t)
                    buf_pd_cpu[step, sl] = dn_np

                    if stu_prob > 0.0:
                        use_s = (torch.rand((ne,), device=dev) < stu_prob)
                        a_exec = torch.where(use_s, a_s, a_t).cpu().numpy()
                    else:
                        a_exec = a_t.cpu().numpy()

                    if mode == 0:
                        opp_pol = t_meta if lbl == "Mir_c10" else t_macro
                        obs1_t = torch.from_numpy(o1_list[s_i]).to(dev, dtype=inf_dt) * s2r
                        mask1_t = torch.from_numpy(m1_list[s_i]).to(dev)
                        a1_t, next_hx_o = opp_pol.act_only_step_inf(
                            obs1_t, mask1_t, hx_opp_list[s_i], dn_t, map_ids=map_ids_slot
                        )
                        hx_opp_list[s_i].copy_(next_hx_o)
                        a1_np = a1_t.cpu().numpy()
                    else:
                        a1_np = dummy_p1

                    o0_n, m0_n, o1_n, m1_n, _r0, _r1, dn_n, _rn, _wn = envs[s_i].step(a_exec, a1_np)
                    o0_list[s_i], m0_list[s_i], o1_list[s_i], m1_list[s_i] = o0_n, m0_n, o1_n, m1_n
                    prev_done_list[s_i] = dn_n

        # Reshape (T, N_tot) -> (T_c, M) where M = C * N_tot
        M = C * N_tot
        c_obs = buf_obs.view(C, T_c, N_tot, obs_dim).transpose(0, 1).reshape(T_c, M, obs_dim)
        c_mask = buf_mask.view(C, T_c, N_tot, num_actions).transpose(0, 1).reshape(T_c, M, num_actions)
        c_tprobs = buf_t_probs.view(C, T_c, N_tot, num_actions).transpose(0, 1).reshape(T_c, M, num_actions)
        c_tval = buf_t_val.view(C, T_c, N_tot).transpose(0, 1).reshape(T_c, M)
        c_pd = buf_pd.view(C, T_c, N_tot).transpose(0, 1).reshape(T_c, M)
        c_pd_cpu = np.ascontiguousarray(buf_pd_cpu.reshape(C, T_c, N_tot).transpose(1, 0, 2).reshape(T_c, M))
        c_hx = buf_hx.view(1, M, g_t)

        student.train()
        kl_acc, v_acc, n_mb = 0.0, 0.0, 0
        for _ep in range(args.epochs):
            perm = np.random.permutation(M)
            for start in range(0, M, args.batch_seqs):
                mb_np = perm[start : start + args.batch_seqs]
                b = len(mb_np)
                mb_t = torch.from_numpy(mb_np).to(dev)
                obs_mb = c_obs.index_select(1, mb_t)
                mask_mb = c_mask.index_select(1, mb_t)
                tp_mb = c_tprobs.index_select(1, mb_t).float()
                tv_mb = c_tval.index_select(1, mb_t)
                pd_mb = c_pd.index_select(1, mb_t)
                hx_mb = c_hx.index_select(1, mb_t)
                mids_mb = map_ids_chunk[:, :b]

                feats = student.encode_cast(obs_mb.reshape(T_c * b, -1), torch.bfloat16).reshape(T_c, b, -1)
                gru_out = student._run_gru_done_aware(
                    feats, pd_mb, hx_mb, done_cpu=c_pd_cpu[:, mb_np], use_bf16_weights=True
                )
                gdt = gru_out.dtype
                h_seq = F.layer_norm(
                    gru_out, (student.gru_dim,),
                    student.head_norm.weight.to(gdt), student.head_norm.bias.to(gdt), student.head_norm.eps,
                )
                logits = student.compute_logits_cast(
                    h_seq, obs_mb, gdt, map_ids=mids_mb, map_zone_table=map_tab
                ).float().masked_fill(~mask_mb, -1e9)
                vals = F.linear(h_seq, student.critic.weight.to(gdt), student.critic.bias.to(gdt)).squeeze(-1).float()

                logp_s = F.log_softmax(logits, dim=-1)
                zeros = torch.zeros_like(logp_s)
                tp_safe = torch.where(mask_mb, tp_mb, zeros)
                logp_t = torch.where(mask_mb, tp_safe.clamp_min(1e-8).log(), zeros)
                logp_s_safe = torch.where(mask_mb, logp_s, zeros)
                # Exact forward KL(pi_teacher || pi_student)
                kl_loss = (tp_safe * (logp_t - logp_s_safe)).sum(dim=-1).mean()
                v_loss = 0.5 * F.mse_loss(vals, tv_mb)
                loss = kl_loss + args.vf_coef * v_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
                kl_acc += kl_loss.item()
                v_acc += v_loss.item()
                n_mb += 1

        scheduler.step()
        if it == 1 or it % 5 == 0 or it == args.iters:
            el = time.perf_counter() - t0
            print(
                f"[DISTILL] it={it:2d}/{args.iters} ({el:5.1f}s) | stu_p={stu_prob:.2f} | "
                f"lr={scheduler.get_last_lr()[0]:.1e} | kl={kl_acc/n_mb:.4f} | v_mse={v_acc/n_mb:.3f}",
                flush=True,
            )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": student.state_dict(), "update": base_upd}, out_p)
    print(f"Saved unified distilled policy -> {out_p} (upd={base_upd})", flush=True)


if __name__ == "__main__":
    main()
