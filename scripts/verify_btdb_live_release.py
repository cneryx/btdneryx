"""CPU-Only 66-Map `btdb_live` Release Verifier (`scripts/verify_btdb_live_release.py`, 5 Gates)."""
from __future__ import annotations

import os

# Strictly enforce CPU-only execution BEFORE importing torch or btdb_env
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["RAYON_NUM_THREADS"] = "4"

import argparse, datetime as _dt, json, re, subprocess, sys, time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np, torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from btdb_live.benchmark_readiness import (
    DEFAULT_OFFLINE_FRAME, benchmark_agent_across_maps, benchmark_cold_oracle_and_summary, verify_52_action_decoding_all_maps,
)
from btdb_live.config import DATA_DIR, V5_NUM_PTR_TYPES, V5_NUM_TYPES, V5_OBS_DIM, V5_ORACLE_K, V5_PLACE_TYPES, V5_PTR_TYPE_START, load_specs
from btdb_live.map_loader import load_map_profile
from btdb_live.v5_adapter import V5LiveAgent, apply_v5_sim2real_mask_np
from rl.cand_map_summary import build_cand_map_summary
from rl.map_partitions import ALL_ACTIVE_MAPS
from rl.train_v5 import V5_ORACLE_K_DEFAULT, apply_sim2real_obs_mask, build_sim2real_obs_mask, load_v5_model, make_strategy_z_tensor


def _unpack_ptr_u32(pm: np.ndarray) -> np.ndarray:
    return ((pm.astype(np.uint32)[:, None] >> np.arange(24, dtype=np.uint32)[None, :]) & np.uint32(1)) != 0


def _unpack_cand_u64(cb: np.ndarray) -> np.ndarray:
    b = np.arange(64, dtype=np.uint64)[None, :]
    return np.concatenate((((cb[:, 0:1].astype(np.uint64) >> b) & np.uint64(1)) != 0, ((cb[:, 1:2].astype(np.uint64) >> b) & np.uint64(1)) != 0), axis=1)


def _masked_argmax(logits_1d: torch.Tensor, mask_1d: np.ndarray) -> int:
    m = np.asarray(mask_1d[: int(logits_1d.shape[0])], dtype=np.bool_)
    return int(np.argmax(np.where(m, logits_1d.detach().cpu().float().numpy(), -1e9))) if np.any(m) else 0


def run_gate4_offline_dry_run(*, v5_ckpt: str, v5_ensemble_json: str, offline_frame: Path) -> Dict[str, Any]:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", RAYON_NUM_THREADS="4")
    cmd = [sys.executable, "-m", "btdb_live.run_live", "--arch", "v5",
           *(["--v5-ckpt", v5_ckpt] if v5_ckpt else ["--v5-ensemble-json", v5_ensemble_json]),
           "--offline", str(offline_frame), "--dry-run", "--cpu"]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=120)
    out = proc.stdout or ""
    sm = re.search(r"\[step\s+0000.*?Act=(\S+)\s+V=([+-]?\d+\.\d+)\s+\((\d+)\+(\d+)\+(\d+\.\d+)ms\)", out)
    mm = re.search(r"Auto-detected map='([^']+)' \(corr=([0-9.]+), side=(\w+)", out)
    det_map = mm.group(1) if mm else ""
    return {
        "passed": proc.returncode == 0 and sm is not None and det_map.strip().lower() == "offside",
        "returncode": int(proc.returncode), "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "auto_detected_map": det_map, "action": sm.group(1) if sm else "", "value_est": float(sm.group(2)) if sm else 0.0,
        "stderr_tail": (proc.stderr or "").splitlines()[-5:],
    }


def run_gate5_rust_parity(agent: V5LiveAgent, parity_maps: Sequence[str], *, steps_per_map: int = 120, tol: float = 1e-5) -> Dict[str, Any]:
    import btdb_env

    dev = torch.device("cpu")
    s2r = build_sim2real_obs_mask(V5_OBS_DIM, dev, torch.float32)
    ref_cache: Dict[Path, Tuple[Any, Dict[str, Any]]] = {}
    max_diff, tot_aw, tot_match, tot_ill, per_map = 0.0, 0, 0, 0, {}

    for mi, slug in enumerate(parity_maps):
        mprof = load_map_profile(slug, legacy_offside=False)
        agent.set_map(slug); agent.reset_match()
        mem = agent.active_member
        ckp = mem.ckpt_path.resolve()
        if ckp not in ref_cache:
            rm, rc = load_v5_model(str(ckp), dev, allow_hash_mismatch=True)
            ref_cache[ckp] = (rm.to(device=dev, dtype=torch.float32).eval(), rc)
        ref_m, ref_ck = ref_cache[ckp]

        env = btdb_env.VecOffsideEnv(str(DATA_DIR), 1, 6, 12000, 21, 0.0, False, [str(DATA_DIR / "maps" / f"{slug}.toml")], 0, True, False, 170001 + mi * 37)
        env.set_disable_reserve(bool(agent.disable_reserve))
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        cf_t, cxy_t = torch.from_numpy(cf_np).float(), torch.from_numpy(cxy_np).float()
        ms_ref = build_cand_map_summary(cf_t).float() if mem.map_summary_dim > 0 else None
        sk_ref, ms_ad = ref_m.encode_oracle_static_keys(cf_t), (mem.map_summary_cache[slug] if mem.map_summary_dim > 0 else None)
        m_diff = max(float(np.max(np.abs(agent.oracle_table.cand_feats - cf_np[0]))), float(np.max(np.abs(agent.oracle_table.cand_xy - cxy_np[0]))),
                     float((ms_ad - ms_ref).abs().max().item()) if (ms_ad is not None and ms_ref is not None) else 0.0)

        obs_u16, tm_np, pm_np, cand_np = np.empty((1, V5_OBS_DIM), np.uint16), np.empty((1, V5_NUM_TYPES), np.bool_), np.empty((1, V5_NUM_PTR_TYPES), np.uint32), np.empty((1, 3, 2), np.uint64)
        rew_np, done_np, rnd_np, win_np = np.empty((1,), np.float32), np.empty((1,), np.float32), np.empty((1,), np.int32), np.empty((1,), np.int32)
        aw_np, dt_np, mids_np = np.ones((1,), np.uint8), np.ones((1,), np.uint8), np.empty((1,), np.int64)
        env.reset_v5_into_bf16(obs_u16, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np)
        aw_np.fill(1)
        agent.hx, agent.hc = mem.model.init_hidden(1, dev, torch.float32), mem.model.init_critic_hidden(1, dev, torch.float32)
        z_role = str(ref_ck.get("strategy_z", "") or "")
        z_ref = make_strategy_z_tensor(z_role, 1, int(getattr(ref_m, "z_dim", 0)), dev, torch.float32) if z_role else None
        m_aw, m_match, m_ill = 0, 0, 0

        for _ in range(steps_per_map * 12):
            if m_aw >= steps_per_map: break
            if aw_np[0] == 0:
                env.step_v5_into_bf16(np.zeros(1, np.int64), np.zeros(1, np.int64), np.zeros(1, np.int64), None, None, None,
                                      obs_u16, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np, place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np)
                if done_np[0] > 0.5: break
                continue
            obs_raw = torch.from_numpy(obs_u16).view(torch.bfloat16).float()
            obs_ref, obs_ad_np = apply_sim2real_obs_mask(obs_raw, s2r), apply_v5_sim2real_mask_np(obs_raw[0].numpy())
            m_diff = max(m_diff, float(np.max(np.abs(obs_ad_np - obs_ref[0].numpy()))))
            tmask = tm_np[0].copy()
            if agent.disable_reserve: tmask[18:24] = False
            if agent.wait1_only: tmask[1:3] = False
            if agent.forbid_farm: tmask[4] = tmask[21] = False
            pmasks, cmasks = _unpack_ptr_u32(pm_np[0]), _unpack_cand_u64(cand_np[0])
            pm_c = torch.from_numpy(np.asarray(pmasks[:2], np.bool_)).unsqueeze(0) if mem.legal_target_cond else None
            hx0, hc0 = agent.hx.clone(), agent.hc.clone()
            with torch.no_grad():
                r_tl, r_ho, r_hx = ref_m.forward_actor_step(obs_ref, hx0, z=z_ref, map_summary=ms_ref, ptr_mask=pm_c)
                r_rv, r_hc = ref_m.forward_critic_step(obs_ref, hc0, z=z_ref, map_summary=ms_ref)
                r_val, r_at = float(ref_m.value_from_raw(r_rv).item()), _masked_argmax(r_tl[0], tmask)
                ad_obs = torch.from_numpy(obs_ad_np).unsqueeze(0)
                a_tl, a_ho, _ = mem.model.forward_actor_step(ad_obs, hx0, z=agent._strategy_z_tensor(mem), map_summary=ms_ad, ptr_mask=pm_c)
                m_diff = max(m_diff, float((a_tl - r_tl).abs().max().item()))
            dec = agent.act(obs_ad_np, tmask, pmasks, cmasks, map_profile=mprof, deterministic=True)
            m_diff = max(m_diff, float((agent.hx - r_hx).abs().max().item()), float((agent.hc - r_hc).abs().max().item()), abs(float(dec.value_est) - r_val))
            ok, match, arg1 = (0 <= dec.act_type < V5_NUM_TYPES and bool(tmask[dec.act_type])), (dec.act_type == r_at), 0
            if dec.act_type in V5_PLACE_TYPES:
                ks, ci = dec.act_type - 3, int(dec.oracle_cand_idx or 0)
                ok = ok and (0 <= ci < V5_ORACLE_K) and bool(cmasks[ks, ci])
                with torch.no_grad():
                    ts, m0 = torch.tensor([ks], dtype=torch.long), torch.tensor([0], dtype=torch.long)
                    r_cl = ref_m.oracle_place_logits(r_ho, obs_ref[:, :V5_OBS_DIM], ts, m0, sk_ref, cxy_t)
                    a_sk, a_cxy = mem.oracle_keys_cache[slug]
                    a_cl = mem.model.oracle_place_logits(a_ho, ad_obs[:, :V5_OBS_DIM], ts, m0, a_sk, a_cxy)
                m_diff, match, arg1 = max(m_diff, float((a_cl - r_cl).abs().max().item())), (match and ci == _masked_argmax(r_cl[0], cmasks[ks])), ci
            elif V5_PTR_TYPE_START <= dec.act_type < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES:
                vi, ps = dec.act_type - V5_PTR_TYPE_START, int(dec.ptr_slot or 0)
                ok = ok and (0 <= ps < 24) and bool(pmasks[vi, ps])
                with torch.no_grad():
                    vt = torch.tensor([vi], dtype=torch.long)
                    r_pl, a_pl = ref_m.tower_ptr_logits(r_ho, obs_ref[:, :V5_OBS_DIM], vt), mem.model.tower_ptr_logits(a_ho, ad_obs[:, :V5_OBS_DIM], vt)
                m_diff, match, arg1 = max(m_diff, float((a_pl - r_pl).abs().max().item())), (match and ps == _masked_argmax(r_pl[0], pmasks[vi])), ps
            m_aw, m_match, m_ill = m_aw + 1, m_match + int(match), m_ill + int(not ok)
            env.step_v5_into_bf16(np.array([dec.act_type], np.int64), np.array([arg1], np.int64), np.zeros(1, np.int64), None, None, None,
                                  obs_u16, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np, place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np)
            if done_np[0] > 0.5: break
        max_diff, tot_aw, tot_match, tot_ill = max(max_diff, m_diff), tot_aw + m_aw, tot_match + m_match, tot_ill + m_ill
        per_map[slug] = {"awake_steps": m_aw, "max_abs_diff": m_diff, "illegal_actions": m_ill, "argmax_match_pct": round(100.0 * m_match / max(m_aw, 1), 2)}

    return {"maps_tested": len(parity_maps), "total_awake_steps": tot_aw, "max_abs_diff": max_diff, "tol": tol, "illegal_actions": tot_ill,
            "argmax_match_pct": round(100.0 * tot_match / max(tot_aw, 1), 2), "per_map": per_map,
            "passed": (tot_aw > 0 and max_diff < tol and tot_ill == 0 and tot_match == tot_aw)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CPU-Only 66-Map btdb_live Release Verifier (5 Gates).")
    ap.add_argument("--v5-ckpt", type=str, default=""); ap.add_argument("--v5-ensemble-json", type=str, default="")
    ap.add_argument("--ticks-per-map", type=int, default=10); ap.add_argument("--parity-steps", type=int, default=120)
    ap.add_argument("--parity-maps", type=str, default="offside,bloon_circles,battle_park,battle_river,a_game")
    ap.add_argument("--offline-frame", type=str, default=str(DEFAULT_OFFLINE_FRAME)); ap.add_argument("--budget-ms", type=float, default=300.0)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args(argv)
    if bool(args.v5_ckpt) == bool(args.v5_ensemble_json): ap.error("Provide exactly one of --v5-ckpt or --v5-ensemble-json.")
    t0, specs = time.perf_counter(), load_specs()
    agent = V5LiveAgent(ckpt_path=(args.v5_ckpt or None), ensemble_json=(args.v5_ensemble_json or None), map_slug=ALL_ACTIVE_MAPS[0], device="cpu", deterministic=True, seed=2026, specs=specs)
    g1 = benchmark_cold_oracle_and_summary(ALL_ACTIVE_MAPS)
    g2 = benchmark_agent_across_maps(agent, ALL_ACTIVE_MAPS, ticks_per_map=args.ticks_per_map, specs=specs, budget_ms=args.budget_ms)
    g3 = verify_52_action_decoding_all_maps(agent, ALL_ACTIVE_MAPS, specs=specs)
    g4 = run_gate4_offline_dry_run(v5_ckpt=args.v5_ckpt, v5_ensemble_json=args.v5_ensemble_json, offline_frame=Path(args.offline_frame))
    g5 = run_gate5_rust_parity(agent, [s.strip() for s in args.parity_maps.split(",") if s.strip()], steps_per_map=args.parity_steps)
    rep = {"timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "target": args.v5_ckpt or args.v5_ensemble_json,
           "device": "cpu", "wall_s": round(time.perf_counter() - t0, 2), "all_passed": all(g["passed"] for g in (g1, g2, g3, g4, g5)),
           "gate1_cold_oracle_summary": g1, "gate2_agent_66map_bench": g2, "gate3_52action_decode": g3, "gate4_offline_dry_run": g4, "gate5_rust_btdb_env_parity": g5}
    print(json.dumps({
        "all_passed": rep["all_passed"], "wall_s": rep["wall_s"],
        "g1_oracle_66": {"passed": g1["passed"], "maps": g1["maps_tested"], "nans": g1["nan_count"], "empty_pools": g1["zero_valid_pools"]},
        "g2_bench_66": {"passed": g2["passed"], "ticks": g2["total_ticks"], "max_ms": g2["tick_latency_ms"]["max_ms"], "p99_ms": g2["tick_latency_ms"]["p99_ms"]},
        "g3_decode_52": {"passed": g3["passed"], "types": f"{g3['action_types_covered']}/{g3['action_types_total']}", "oob": g3["oob_click_count"] + g3["oob_canonical_count"], "crashes": g3["crash_count"]},
        "g4_offline_dry": {"passed": g4["passed"], "rc": g4["returncode"], "map": g4["auto_detected_map"], "act": g4["action"], "v": g4["value_est"]},
        "g5_rust_parity": {"passed": g5["passed"], "maps": g5["maps_tested"], "steps": g5["total_awake_steps"], "max_abs_diff": g5["max_abs_diff"], "illegal": g5["illegal_actions"], "argmax_pct": g5["argmax_match_pct"]},
    }, indent=2))
    if args.out_json:
        out_p = Path(args.out_json); out_p.parent.mkdir(parents=True, exist_ok=True); out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return 0 if rep["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
