"""Deep R18-R42 trace diagnostics for Part 1 DfaReferenceBot (mode=26) on battle_park (CPU-only, 2 threads)."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["RAYON_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import json
import sys
from pathlib import Path
import torch

torch.set_num_threads(2)
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_v5 import V5_OBS_DIM, build_sim2real_obs_mask
from scripts.forensics_matchup import _load_ckpt_with_meta
from logs.r17_stage0a_verify.run_stage0a_verify import eval_matchup

if torch.cuda.is_available():
    raise RuntimeError("CUDA must be disabled!")

device = torch.device("cpu")
sim2real_mask = build_sim2real_obs_mask(V5_OBS_DIM, device, torch.float32)
offside_hash = str(btdb_env.sim_hash("data", ["data/maps/offside.toml"]))

for model_name, ckpt_path in [
    ("r16_s1_gen", "checkpoints_r16_gen7/end_league/r16_s1_gen.pt"),
    ("r15_s1_gen", "checkpoints_r15_gen6/r15_s1_gen/latest.pt"),
]:
    m, meta = _load_ckpt_with_meta(ckpt_path, device, torch.float32, offside_hash, allow_hash_mismatch=True)
    meta["label"] = model_name
    res = eval_matchup(
        model_a=m,
        meta_a=meta,
        bot_mode=26,
        bot_name="DfaReferenceBot",
        map_slug="battle_park",
        map_path="data/maps/battle_park.toml",
        n_games=20,
        batch_size=20,
        seed=202614 + 26000 + 3 * 101,
        device=device,
        sim2real_mask=sim2real_mask,
        trace_first_k=20,
    )
    out_p = Path(f"logs/r17_stage0a_verify/deep_trace_{model_name}_battle_park_20g.json")
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"=== {model_name} 20g battle_park deep trace saved -> {out_p} ===")
    for g in res["games"]:
        t = g["telemetry"]
        if g["end_round"] >= 25:
            tr = t["trace_rounds"] or {}
            # Print compact R20..R36 trajectory for selected interesting games
            if g["game_idx"] in (9, 10, 11, 13, 14, 15, 18):
                print(
                    f"  G{g['game_idx']} {g['outcome_rl']} R{g['end_round']} "
                    f"(kt={g['killing_threat']['source']}:{g['killing_threat']['original_layer']}->{g['killing_threat']['layer']}) "
                    f"f30={t['r20_peak_f30']} f40={t['r20_peak_f40']} brfR={t['first_brf_round']} zomg={t['sent_zomg_reg']+t['sent_fc_zomg']} zomgR={t['first_zomg_round']} "
                    f"frz={t['r26_max_freeze_s']}s r26gz={t['r26_ever_gz']} r26max$={t['r26_max_cash']}"
                )
                for rk in sorted(tr.keys(), key=int):
                    if int(rk) >= 20:
                        rv = tr[rk]
                        print(f"    R{int(rk):2d}: t={rv['t_s']:5.1f}s bot[$={rv['bot_cash']:5.0f} e={rv['bot_eco']:3.0f} f20={rv['bot_f20']} f30={rv['bot_f30']} f40={rv['bot_f40']} smfc={rv['bot_smfc']} ods={rv['bot_ods']} gz={rv['bot_gz']}] p0[e={rv['p0_eco']:4.0f} smfc={rv['p0_smfc']}]")
                evs = [e for e in (t["trace_events"] or []) if "BRF" in e or "SENT" in e or "Farm sold" in e]
                # Deduplicate consecutive identical event strings
                dedup = []
                for e in evs:
                    if not dedup or dedup[-1] != e:
                        dedup.append(e)
                if dedup:
                    print(f"    EVENTS: {dedup[:10]}")
