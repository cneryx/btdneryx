"""
Fast diagnostic evaluation for R11 Phase 2 fail-fast stop (`scripts/diag_r11_phase2_stop.py`).

Runs:
  1. Cash/Eco/Send/Upgrade forensics vs DfaReferenceBot (Offside & concrete_alley) explaining
     exactly why Max 2-0+ = 0.00-0.01 despite Farm% = 83-95% and 84-94.5% WR!
  2. Zero-Leakage 9 Part A4 OOD Eval Maps (50g/map x 2 bots: Grandmaster & ProFarm = 900g/model)
     for `v5_macro_farm_s1/ckpt_u700` and `v5_macro_farm_s1_fb/ckpt_u700` vs `g4_s1` baseline (45.33%).
  3. 200-game mirrored H2H on Offside vs `v5_psro_g4_s1`, `v5_psro_g4_s2`, `exp_g4_self`, `v5_randlock_anchor`.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_v5 import (
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    act_v5_batch,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
)
from scripts.eval_v5_scoreboard import (
    _load_v5_for_eval,
    evaluate_v5_h2h_pair,
    evaluate_v5_vs_bot,
)

OOD9_MAPS: List[str] = [
    "data/maps/indoor_pools.toml",
    "data/maps/off_piste.toml",
    "data/maps/zen_garden.toml",
    "data/maps/mountain_pass.toml",
    "data/maps/hydro_dam.toml",
    "data/maps/shipwreck.toml",
    "data/maps/yin_yang.toml",
    "data/maps/battle_river.toml",
    "data/maps/bloon_circles.toml",
]


def forensics_vs_dfa_ref(
    ck_path: Path,
    map_path: str,
    n_games: int = 64,
    device: torch.device = torch.device("cuda"),
    amp_dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, Any]:
    names = list(btdb_env.V5_ACTION_NAMES)
    idx_moab = names.index("SendMoab")
    idx_fc_moab = names.index("SendFastCooldownMoab")
    idx_bfb = names.index("SendBfb")
    idx_grbw = names.index("SendGroupedRainbows")
    idx_gzeb = names.index("SendGroupedZebras")
    send_flags = np.array([n.startswith("Send") for n in names], dtype=bool)
    eco_send_flags = np.array([
        n in (
            "SendGroupedReds", "SendSpacedBlues", "SendGroupedBlues", "SendSpacedGreens",
            "SendGroupedGreens", "SendSpacedYellows", "SendGroupedYellows", "SendSpacedPinks",
            "SendGroupedPinks", "SendSpacedBlacks", "SendGroupedBlacks", "SendSpacedWhites",
            "SendGroupedWhites",
        )
        for n in names
    ], dtype=bool)

    model, meta = _load_v5_for_eval(ck_path, device, amp_dtype, allow_hash_mismatch=True)
    env = btdb_env.VecOffsideEnv("data", n_games, 6, 20000, 26, 0.0, False, [map_path], 0, True, False, 777)
    if meta.get("disable_reserve", False):
        env.set_disable_reserve(True)
    if meta.get("wait1_only", False):
        env.set_wait1_only(True)

    cf, cxy = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    ok = model.encode_oracle_static_keys(torch.from_numpy(cf).to(device, dtype=amp_dtype))
    cxy_g = torch.from_numpy(cxy).to(device, dtype=torch.float32)
    bm64, bm24, bm16 = _make_bit_masks_64(device), _make_bit_masks_24(device), _make_bit_masks_16(device)
    s2r = build_sim2real_obs_mask(V5_OBS_DIM, device, amp_dtype)

    obs = np.empty((n_games, V5_OBS_DIM), dtype=np.uint16)
    tm = np.empty((n_games, V5_NUM_TYPES), dtype=np.bool_)
    pm = np.empty((n_games, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand = np.empty((n_games, 3, 2), dtype=np.uint64)
    rew = np.empty((n_games,), dtype=np.float32)
    done = np.empty((n_games,), dtype=np.float32)
    rnd = np.empty((n_games,), dtype=np.int32)
    win = np.empty((n_games,), dtype=np.int32)
    aw = np.ones((n_games,), dtype=np.uint8)
    dtn = np.ones((n_games,), dtype=np.uint8)
    mids = np.zeros((n_games,), dtype=np.int64)

    env.reset_v5_into_bf16(obs, tm, pm, place_mode="oracle_ptr", cand_bits_p0=cand, map_ids=mids)
    h = model.init_hidden(n_games, device, dtype=amp_dtype)
    fin = np.zeros(n_games, dtype=bool)

    max_cash_r1_8 = np.zeros(n_games, dtype=np.float32)
    ever_1500_with_10farm = np.zeros(n_games, dtype=bool)
    legal_upg_20_steps = 0
    chosen_upg_20_steps = 0
    eco_at_r10 = np.full(n_games, np.nan, dtype=np.float32)
    eco_at_r15 = np.full(n_games, np.nan, dtype=np.float32)
    eco_sends_r1_8 = np.zeros(n_games, dtype=np.int32)
    farm_places = np.zeros(n_games, dtype=np.int32)
    farm_sells = np.zeros(n_games, dtype=np.int32)
    farm_upg_p1 = np.zeros(n_games, dtype=np.int32)
    farm_upg_p2 = np.zeros(n_games, dtype=np.int32)
    moab_sends = np.zeros(n_games, dtype=np.int32)
    bfb_sends = np.zeros(n_games, dtype=np.int32)
    grbw_sends = np.zeros(n_games, dtype=np.int32)
    gzeb_sends = np.zeros(n_games, dtype=np.int32)
    wins = np.zeros(n_games, dtype=np.float32)
    end_r = np.zeros(n_games, dtype=np.int32)

    with torch.no_grad():
        for st in range(3400):
            op = torch.from_numpy(obs).view(torch.bfloat16).to(device, dtype=amp_dtype)
            oa = apply_sim2real_obs_mask(op, s2r)
            op_f = op.float().cpu().numpy()
            r_vec = np.rint(op_f[:, 0] * 40.0).astype(np.int32)
            cash_vec = np.expm1(np.maximum(0.0, op_f[:, 7]) * 12.0)
            eco_vec = np.maximum(0.0, op_f[:, 8]) * 3000.0
            tw = op_f[:, 220:508].reshape(n_games, 24, 12)
            isf = (tw[..., 0] > 0.5) & (tw[..., 2] > 0.5)
            p1 = np.rint(tw[..., 6] * 4.0).astype(np.int32)

            act = ~fin
            r18 = act & (r_vec <= 8)
            np.maximum(max_cash_r1_8, np.where(r18, cash_vec, 0.0), out=max_cash_r1_8)

            # Check actual 1-0 farm slot bit in pm[:, 0] (UpgradePath1 ptr mask) & exact $1,500 Plantation cost
            slot_bits_p1 = ((pm[:, 0:1] >> np.arange(24, dtype=np.uint32)[None, :]) & 1).astype(bool)
            has_legal_10_slot = (isf & (p1 == 1) & slot_bits_p1).any(axis=1)
            can_20 = act & (aw > 0) & has_legal_10_slot & (cash_vec >= 1500.0) & tm[:, 6]
            ever_1500_with_10farm |= can_20
            legal_upg_20_steps += int(can_20.sum())

            need_r10 = act & (r_vec >= 10) & np.isnan(eco_at_r10)
            eco_at_r10[need_r10] = eco_vec[need_r10]
            need_r15 = act & (r_vec >= 15) & np.isnan(eco_at_r15)
            eco_at_r15[need_r15] = eco_vec[need_r15]

            out = act_v5_batch(
                model=model, env=env, player_idx=0, env_indices_np=None,
                obs_actor_gpu=oa, obs_priv_gpu=None,
                tmask_gpu=torch.from_numpy(tm).to(device),
                pmask_gpu=torch.from_numpy(pm.view(np.int32)).to(device),
                place_bits_gpu=torch.from_numpy(cand.view(np.int64)).to(device),
                map_ids_gpu=torch.from_numpy(mids).to(device),
                awake_mask_gpu=torch.from_numpy(aw > 0).to(device),
                h=h, hc=None,
                bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
                oracle_static_keys=ok, oracle_cand_xy=cxy_g, static_map_grid=None,
                greedy=False, compute_logp=False, amp_dtype=amp_dtype,
            )
            h = out["h"]
            at_np = out["at_np"]
            a1_np = out["arg1_np"]

            aw_act = act & (aw > 0)
            eco_sends_r1_8 += (aw_act & (r_vec <= 8) & eco_send_flags[at_np])
            farm_places += (aw_act & (at_np == 4))
            moab_sends += (aw_act & ((at_np == idx_moab) | (at_np == idx_fc_moab)))
            bfb_sends += (aw_act & (at_np == idx_bfb))
            grbw_sends += (aw_act & (at_np == idx_grbw))
            gzeb_sends += (aw_act & (at_np == idx_gzeb))
            for i in np.flatnonzero(aw_act & (at_np == 8)):
                if isf[i, min(23, int(a1_np[i]))]:
                    farm_sells[i] += 1
            for i in np.flatnonzero(aw_act & (at_np == 6)):
                sl = min(23, int(a1_np[i]))
                if isf[i, sl]:
                    farm_upg_p1[i] += 1
                    if can_20[i] and p1[i, sl] == 1:
                        chosen_upg_20_steps += 1
            for i in np.flatnonzero(aw_act & (at_np == 7)):
                if isf[i, min(23, int(a1_np[i]))]:
                    farm_upg_p2[i] += 1

            env.step_v5_into_bf16(
                at_np, a1_np, out["arg2_np"], None, None, None,
                obs, tm, pm, rew, done, rnd, win, aw, dtn,
                place_mode="oracle_ptr", cand_bits_p0=cand, map_ids=mids,
            )
            jd = (done > 0.5) & (~fin)
            if jd.any():
                wins[jd] = np.where(win[jd] > 0, 1.0, np.where(win[jd] == 0, 0.5, 0.0))
                end_r[jd] = rnd[jd]
                fin |= jd
            if fin.all():
                break

    return {
        "map": Path(map_path).stem,
        "wr_pct": round(100.0 * float(wins.mean()), 1),
        "avg_r": round(float(end_r.mean()), 2),
        "max_cash_r1_8_mean": round(float(max_cash_r1_8.mean()), 1),
        "pct_games_cash1500_with_10farm": round(100.0 * float(ever_1500_with_10farm.mean()), 1),
        "legal_upg_20_steps": int(legal_upg_20_steps),
        "chosen_upg_20_steps": int(chosen_upg_20_steps),
        "eco_at_r10": round(float(np.nanmean(eco_at_r10)), 1),
        "eco_at_r15": round(float(np.nanmean(eco_at_r15)), 1),
        "eco_sends_r1_8": round(float(eco_sends_r1_8.mean()), 1),
        "farm_places": round(float(farm_places.mean()), 2),
        "farm_sells": round(float(farm_sells.mean()), 2),
        "farm_upg_p1": round(float(farm_upg_p1.mean()), 2),
        "farm_upg_p2": round(float(farm_upg_p2.mean()), 2),
        "moab_sends": round(float(moab_sends.mean()), 2),
        "bfb_sends": round(float(bfb_sends.mean()), 2),
        "grbw_sends": round(float(grbw_sends.mean()), 2),
        "gzeb_sends": round(float(gzeb_sends.mean()), 2),
    }


def main() -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda")
    amp_dtype = torch.bfloat16

    targets = {
        "s1_u700": Path("checkpoints_r11_farm/v5_macro_farm_s1/ckpt_u700.pt"),
        "s1_fb_u700": Path("checkpoints_r11_farm/v5_macro_farm_s1_fb/ckpt_u700.pt"),
    }
    report: Dict[str, Any] = {"forensics": {}, "ood9": {}, "h2h_offside": {}}

    print("=== 1. Cash / Eco / Farm-Upgrade Forensics vs DfaReferenceBot ===", flush=True)
    for name, ck in targets.items():
        report["forensics"][name] = {}
        for mp in ("data/maps/offside.toml", "data/maps/concrete_alley.toml"):
            r = forensics_vs_dfa_ref(ck, mp, n_games=64, device=device, amp_dtype=amp_dtype)
            report["forensics"][name][r["map"]] = r
            print(f"  {name:10s} | {r['map']:14s}: {r}", flush=True)

    print("\n=== 2. Zero-Leakage 9 Part A4 OOD Eval Maps (50g/map x 2 bots = 900g/model) ===", flush=True)
    s2r_mask = build_sim2real_obs_mask(V5_OBS_DIM, device, amp_dtype)
    for name, ck in targets.items():
        model, meta = _load_v5_for_eval(ck, device, amp_dtype, allow_hash_mismatch=True)
        dr = bool(meta.get("disable_reserve", False))
        w1 = bool(meta.get("wait1_only", False))
        per_map: Dict[str, Any] = {}
        gm_w = gm_d = gm_l = pf_w = pf_d = pf_l = 0
        for m_idx, mp in enumerate(OOD9_MAPS):
            slug = Path(mp).stem
            r_gm = evaluate_v5_vs_bot(
                model=model, data_dir="data", map_paths=[mp], bot_mode=21,
                n_games=50, batch_size=50, frame_skip=6, max_ticks=20000,
                greedy=False, sim2real_mask=s2r_mask, device=device, amp_dtype=amp_dtype,
                disable_reserve=dr, wait1_only=w1, seed=51000 + m_idx * 17,
            )
            r_pf = evaluate_v5_vs_bot(
                model=model, data_dir="data", map_paths=[mp], bot_mode=5,
                n_games=50, batch_size=50, frame_skip=6, max_ticks=20000,
                greedy=False, sim2real_mask=s2r_mask, device=device, amp_dtype=amp_dtype,
                disable_reserve=dr, wait1_only=w1, seed=52000 + m_idx * 17,
            )
            gm_w += r_gm["wins"]; gm_d += r_gm["draws"]; gm_l += r_gm["losses"]
            pf_w += r_pf["wins"]; pf_d += r_pf["draws"]; pf_l += r_pf["losses"]
            gm_s = (r_gm["wins"] + 0.5 * r_gm["draws"]) / max(r_gm["wins"] + r_gm["draws"] + r_gm["losses"], 1)
            pf_s = (r_pf["wins"] + 0.5 * r_pf["draws"]) / max(r_pf["wins"] + r_pf["draws"] + r_pf["losses"], 1)
            per_map[slug] = {
                "gm_score": round(100.0 * gm_s, 1),
                "gm_wdl": f"{r_gm['wins']}-{r_gm['draws']}-{r_gm['losses']}",
                "gm_avg_r": r_gm["avg_round"],
                "pf_score": round(100.0 * pf_s, 1),
                "pf_wdl": f"{r_pf['wins']}-{r_pf['draws']}-{r_pf['losses']}",
                "pf_avg_r": r_pf["avg_round"],
            }
            print(
                f"  {name:10s} | {slug:14s}: GM={per_map[slug]['gm_score']:5.1f}% ({per_map[slug]['gm_wdl']}, R{r_gm['avg_round']:4.1f}) | "
                f"PF={per_map[slug]['pf_score']:5.1f}% ({per_map[slug]['pf_wdl']}, R{r_pf['avg_round']:4.1f})",
                flush=True,
            )
        gm_sc = (gm_w + 0.5 * gm_d) / max(gm_w + gm_d + gm_l, 1)
        pf_sc = (pf_w + 0.5 * pf_d) / max(pf_w + pf_d + pf_l, 1)
        comb_sc = (gm_w + pf_w + 0.5 * (gm_d + pf_d)) / max(gm_w + gm_d + gm_l + pf_w + pf_d + pf_l, 1)
        report["ood9"][name] = {
            "gm_pooled_pct": round(100.0 * gm_sc, 2),
            "gm_wdl": f"{gm_w}-{gm_d}-{gm_l}",
            "pf_pooled_pct": round(100.0 * pf_sc, 2),
            "pf_wdl": f"{pf_w}-{pf_d}-{pf_l}",
            "combined_ood9_pct": round(100.0 * comb_sc, 2),
            "combined_wdl": f"{gm_w+pf_w}-{gm_d+pf_d}-{gm_l+pf_l}",
            "per_map": per_map,
        }
        print(
            f"  >> {name} OOD9 POOLED: GM={100*gm_sc:.2f}% | PF={100*pf_sc:.2f}% | COMBINED={100*comb_sc:.2f}% "
            f"(vs g4_s1 baseline 45.33%!)",
            flush=True,
        )

    print("\n=== 3. Mirrored H2H on Offside vs Gen 4 V5 Champions (200g/pair) ===", flush=True)
    champs = {
        "v5_psro_g4_s1": Path("checkpoints_v5_nash_psro_r8/v5_psro_g4_s1/latest.pt"),
        "v5_psro_g4_s2": Path("checkpoints_v5_nash_psro_r8/v5_psro_g4_s2/latest.pt"),
        "exp_g4_self": Path("checkpoints_v5_nash_psro_r8/exp_g4_self/latest.pt"),
        "v5_randlock_anchor": Path("checkpoints_v5_nash_psro_r8/v5_randlock_anchor/latest.pt"),
    }
    for name, ck in targets.items():
        m_a, meta_a = _load_v5_for_eval(ck, device, amp_dtype, allow_hash_mismatch=True)
        dr_a = bool(meta_a.get("disable_reserve", False))
        w1_a = bool(meta_a.get("wait1_only", False))
        report["h2h_offside"][name] = {}
        for cname, cpath in champs.items():
            m_b, meta_b = _load_v5_for_eval(cpath, device, amp_dtype, allow_hash_mismatch=True)
            res = evaluate_v5_h2h_pair(
                model_a=m_a, model_b=m_b,
                data_dir="data", map_paths=["data/maps/offside.toml"],
                n_games=200, batch_size=100, frame_skip=6, max_ticks=20000,
                greedy=False, sim2real_mask=s2r_mask, device=device, amp_dtype=amp_dtype,
                disable_reserve_a=dr_a, disable_reserve_b=bool(meta_b.get("disable_reserve", False)),
                wait1_only_a=w1_a, wait1_only_b=bool(meta_b.get("wait1_only", False)),
                seed=61000,
            )
            aw = res.get("wins_a", res.get("a_wins", 0))
            drw = res.get("draws", 0)
            bw = res.get("wins_b", res.get("b_wins", 0))
            a_sc = (aw + 0.5 * drw) / max(aw + drw + bw, 1)
            report["h2h_offside"][name][cname] = {
                "a_score_pct": round(100.0 * a_sc, 2),
                "wdl": f"{aw}-{drw}-{bw}",
                "avg_round": res.get("avg_round", 0.0),
            }
            print(
                f"  {name:10s} vs {cname:18s}: {100*a_sc:5.2f}% ({aw}-{drw}-{bw}, R={res.get('avg_round', 0.0):.1f})",
                flush=True,
            )

    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_p = Path("logs/r11_farm/r11_phase2_stop_diagnostics.json")
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p} ({report['elapsed_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
