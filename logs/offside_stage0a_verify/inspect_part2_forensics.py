"""Forensic breakdown of Part 2 R20+ games + 12g deep trace on battle_park & offside_rlock20."""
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
from logs.offside_stage0a_verify.run_offside_stage0a_verify import eval_matchup

BASE = Path("logs/offside_stage0a_verify")

for fn in [
    "part2_bp_dfaref_r16_s1_gen_battle_park.json",
    "part2_bp_dfaref_r15_s1_gen_battle_park.json",
    "part2_off_rlock20_dfaref_r16_s1_gen_offside_rlock20.json",
    "part2_off_rlock20_dfaref_r17_s2_jugg_def_offside_rlock20.json",
]:
    d = json.loads((BASE / fn).read_text(encoding="utf-8"))
    print("=" * 95)
    print(f"SAVED PER-GAME BREAKDOWN: {fn}")
    r20 = [g for g in d["games"] if g["telemetry"]["reached_r20"]]
    print(
        f"  Total={len(d['games'])}, R20+={len(r20)}, R26+={sum(1 for g in r20 if g['telemetry']['reached_r26'])}, "
        f"f30>=1:{sum(1 for g in r20 if g['telemetry']['r20_peak_f30']>=1)}, "
        f"f30>=2:{sum(1 for g in r20 if g['telemetry']['r20_peak_f30']>=2)}, "
        f"f40>=1:{sum(1 for g in r20 if g['telemetry']['r20_peak_f40']>=1)}, "
        f"bfb>0:{sum(1 for g in r20 if g['telemetry']['sent_bfb']>0)}, "
        f"zomg>0:{sum(1 for g in r20 if g['telemetry']['sent_zomg']>0)}, "
        f"min_eco<200:{sum(1 for g in r20 if g['telemetry']['min_eco']<200)}"
    )
    for g in r20[:20]:
        t = g["telemetry"]
        kt = g["killing_threat"]
        print(
            f"  G{g['game_idx']:2d} {g['outcome_rl']} R{g['end_round']:2d} "
            f"minE={t['min_eco']:5.1f} endE={t['end_eco']:5.1f} "
            f"r20[f20={t['r20_peak_f20']} f30={t['r20_peak_f30']} f42={t['r20_peak_f42']} brfR={t['first_brf_round']}] "
            f"r26sF={t['r26_start_farms']} endF={t['end_farms_tot']} "
            f"moab={t['sent_moab']} bfb={t['sent_bfb']} zomg={t['sent_zomg']} "
            f"gz={int(t['r26_ever_gz'])} frz={t['r26_max_freeze_s']:4.1f}s "
            f"kt={kt['source']}:{kt['original_layer']}->{kt['layer']}"
        )

# Now run a targeted 15-game deep trace on battle_park (r15_s1_gen) & offside_rlock20 (r16_s1_gen)
assert not torch.cuda.is_available()
device = torch.device("cpu")
sim2real_mask = build_sim2real_obs_mask(V5_OBS_DIM, device, torch.float32)
offside_hash = str(btdb_env.sim_hash("data", ["data/maps/offside.toml"]))

for tag, ckpt, mslug, mpath, seed, rlock in [
    ("deep_bp_r15", "checkpoints_r17_gen8/wave_b_league/r15_s1_gen.pt", "battle_park", "data/maps/battle_park.toml", 228917, 0),
    ("deep_off_rl20_r16", "checkpoints_r17_gen8/wave_b_league/r16_s1_gen.pt", "offside", "data/maps/offside.toml", 230634, 20),
]:
    m, meta = _load_ckpt_with_meta(ckpt, device, torch.float32, offside_hash, allow_hash_mismatch=True)
    meta["label"] = tag
    res = eval_matchup(
        m, meta, 26, "DfaReferenceBot", mslug, mpath, 15, 15, seed, device, sim2real_mask,
        trace_first_k=15, rand_lock_until_round=rlock
    )
    print("\n" + "#" * 95)
    print(f"DEEP TRACE: {tag}")
    shown = 0
    for g in res["games"]:
        t = g["telemetry"]
        if g["end_round"] >= 26 and shown < 5:
            shown += 1
            kt = g["killing_threat"]
            print(
                f"  G{g['game_idx']:2d} {g['outcome_rl']} R{g['end_round']} "
                f"kt={kt['source']}:{kt['original_layer']}->{kt['layer']} "
                f"f30={t['r20_peak_f30']} f42={t['r20_peak_f42']} brfR={t['first_brf_round']} "
                f"bfb={t['sent_bfb']} zomg={t['sent_zomg']} minE={t['min_eco']} frz={t['r26_max_freeze_s']}s"
            )
            tr = t["trace_rounds"] or {}
            for rk in sorted(tr.keys(), key=int):
                if int(rk) >= 18:
                    rv = tr[rk]
                    print(
                        f"    R{int(rk):2d}: t={rv['t_s']:5.1f}s bot[$={rv['bot_cash']:5.0f} e={rv['bot_eco']:3.0f} "
                        f"f20={rv['bot_f20']} f30={rv['bot_f30']} f40={rv['bot_f40']} smfc={rv['bot_smfc']} "
                        f"ods={rv['bot_ods']} gz={rv['bot_gz']}] p0[e={rv['p0_eco']:4.0f} smfc={rv['p0_smfc']}]"
                    )
            evs = t["trace_events"] or []
            dedup = []
            for e in evs:
                if not dedup or dedup[-1] != e:
                    dedup.append(e)
            if dedup:
                print(f"    EVS: {dedup[:12]}")
