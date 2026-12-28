"""Read-only post-hoc analyzer over logs/offside_stage0a_verify/*.json (CPU-only)."""
import json
from pathlib import Path

BASE = Path("logs/offside_stage0a_verify")
summary = json.loads((BASE / "summary_all.json").read_text(encoding="utf-8"))["results"]

for k, s in summary.items():
    print("=" * 90)
    print(f"{k} | {s['rl_label']} vs {s['bot_name']} ({s['map']}, lock={s['rand_lock_until_round']})")
    print(
        f"  RL: {s['rl_wdl']} {s['rl_wr_pct']:.2f}% {s['rl_ci95_pct']} | "
        f"Bot: {s['bot_wdl']} {s['bot_wr_pct']:.2f}% {s['bot_ci95_pct']}"
    )
    print(
        f"  AvgR={s['avg_end_round']} MedR={s['median_end_round']} MaxR={s['max_end_round']} | "
        f"R15+={s['r15p_pct']}% R18+={s['r18p_pct']}% R20+={s['r20p_pct']}% R22+={s['r22p_pct']}% "
        f"R25+={s['r25p_pct']}% R26+={s['r26p_pct']}% R30+={s['r30p_pct']}%"
    )
    print(f"  Hist W={s['round_hist_rl_W']} | L={s['round_hist_rl_L']}")
    if s["bot_mode"] == 26:
        h6, bf, br20, br26 = s["bot_h6"], s["bot_full"], s["bot_r20p"], s["bot_r26p"]
        print(
            f"  H6: f20={h6['peak_f20']} (>=2:{h6['peak_f20_ge2_pct']}%) ODS={h6['ods_built_pct']}% (R11-15={h6['r11_15_ods_built_pct']}%) "
            f"TB@R13.0={h6['tb_left_at_r13_0_avg']} Trips@R13.0={h6['r13_0_trips_avg']} "
            f"R14(n={h6['r14_reached_n']}): startF={h6['farms_kept_r14_start_avg']} (f20={h6['f20p_kept_r14_start_avg']}, >=1:{h6['farms_kept_r14_start_ge1_pct']}%) "
            f"endF={h6['farms_kept_r14_end_avg']} (>=1:{h6['farms_kept_r14_end_ge1_pct']}%) "
            f"R15startF={h6['farms_kept_r15_start_avg']} (>=1:{h6['farms_kept_r15_start_ge1_pct']}%)"
        )
        print(
            f"  Full: f30={bf['peak_f30']} (>=1:{bf['f30_ge1_pct']}% >=2:{bf['f30_ge2_pct']}%) "
            f"f40={bf['peak_f40']} f42={bf['peak_f42']} (>=1:{bf['f42_ge1_pct']}%) "
            f"MOAB={bf['sent_moab_pct']}%({bf['sent_moab_avg']}) "
            f"BFB={bf['sent_bfb_pct']}%({bf['sent_bfb_avg']}, reg={bf['sent_bfb_reg_avg']}, fc={bf['sent_fc_bfb_avg']}) "
            f"ZOMG={bf['sent_zomg_pct']}%({bf['sent_zomg_avg']}, reg={bf['sent_zomg_reg_avg']}, fc={bf['sent_fc_zomg_avg']}) "
            f"EcoSuic={bf['eco_suicide_pct']}% ZeroEco={bf['hit_zero_eco_pct']}% MinEco={bf['min_eco']} EndEco={bf['end_eco']} "
            f"firstBRF={bf['first_brf_round_avg']} firstBFB={bf['first_bfb_round_avg']} firstZOMG={bf['first_zomg_round_avg']}"
        )
        print(
            f"  R20+(n={br20['n']}): f20={br20['peak_f20']} f30={br20['peak_f30']} (>=1:{br20['f30_ge1_pct']}% >=2:{br20['f30_ge2_pct']}%) "
            f"f40={br20['peak_f40']} f42={br20['peak_f42']} (>=1:{br20['f40_ge1_pct']}%) "
            f"Zomb00={br20['max_zombie_00_s']}s BFB={br20['sent_bfb_pct_r20p']}% ZOMG={br20['sent_zomg_pct_r20p']}%"
        )
        print(
            f"  R26+(n={br26['n']}): startF>=1={br26['r26_start_farms_ge1_pct']}% (avg={br26['r26_start_farms_avg']}) "
            f"GZ={br26['gz_pct_of_r26p']}% NeverGZ_AI={br26['r26_ai_never_gz_cnt']}/{br26['r26_ai_losses']} "
            f"4kNoGZ={br26['r26_ai_4k_nogz_cnt']} MaxFrz={br26['max_freeze_s']}s End0F={br26['r26_end_zero_farms_pct']}%"
        )
    else:
        rp, rlp = s["r13_punisher"], s["rl_profile"]
        print(f"  R13Pun: variants={rp['variants']}")
        for vn, vo in rp["variant_outcomes"].items():
            print(f"    {vn}: n={vo['n']} RL={vo['rl_wdl']} ({vo['rl_wr_pct']}%) Bot={vo['bot_wr_pct']}% AvgR={vo['avg_r']}")
        print(
            f"  Floor: exact42/23={rp['bot_reached_exact_42_23_pct']}% juggSold={rp['bot_sold_jugg_cnt']} "
            f"breach_tps={rp['bot_floor_breached_trip_or_smfc_cnt']} breach_strict={rp['bot_floor_breached_strict_trip_cnt']} "
            f"peakTrip={rp['bot_peak_trip_r11_15_avg']} (>=3:{rp['bot_trip_ge3_r11_15_pct']}%) R18(n={rp['r18_reached_n']})"
        )
        print(
            f"  RL_Loss(n={rlp['rl_loss_n']}): J0={rlp['rl_loss_jugg_eq0_pct']}% ZL={rlp['rl_loss_zero_lead_pct']}% "
            f"ZC={rlp['rl_loss_zero_camo_pct']}% UnspentTB={rlp['rl_loss_unspent_tb_pct']}% (avg={rlp['rl_loss_tb_left_avg']})"
        )
    print(f"  KT RL_Loss: {s['killing_threats_on_rl_loss']}")
    print(f"  KT Bot_Loss: {s['killing_threats_on_bot_loss']}")

# Extra forensic inspection: TB@R13.0 exact distribution for Part 1 + R20+ trace inspection for Part 2
print("\n" + "#" * 90)
print("PART 1 EXTRA H6 FORENSICS (TB@R13.0 exact dist, R13/R14 farms, ODS timing)")
for fn in sorted(BASE.glob("part1_h6_dfaref_*.json")):
    d = json.loads(fn.read_text(encoding="utf-8"))
    gs = d["games"]
    tb_dist = {}
    for g in gs:
        v = g["telemetry"]["bot_tb_left_at_r13_0"]
        tb_dist[v] = tb_dist.get(v, 0) + 1
    p0_rl_losses = [g for g in gs if g["outcome_rl"] == "L"]
    p0_loss_j0 = sum(1 for g in p0_rl_losses if g["loser_defense"]["Jugg"] == 0)
    print(
        f"  {fn.name}: TB@R13.0={dict(sorted(tb_dist.items(), key=lambda x: str(x[0])))} | "
        f"RL_losses={len(p0_rl_losses)} (J0={p0_loss_j0})"
    )

print("\n" + "#" * 90)
print("PART 2 TRACE FORENSICS (why BRF/ZOMG fired or failed)")
for fn in [
    "part2_bp_dfaref_r16_s1_gen_battle_park.json",
    "part2_bp_dfaref_r15_s1_gen_battle_park.json",
    "part2_off_rlock20_dfaref_r16_s1_gen_offside_rlock20.json",
    "part2_off_mirror_dfaref_vs_dfaref_offside.json",
]:
    d = json.loads((BASE / fn).read_text(encoding="utf-8"))
    print(f"\n--- {fn} ---")
    gs = d["games"]
    # Summarize all games reaching R20+ with f30 >= 2 or f40 >= 1 or sent_zomg/bfb > 0
    r20_gs = [g for g in gs if g["telemetry"]["reached_r20"]]
    print(
        f"  R20+ games={len(r20_gs)} | f30>=2: {sum(1 for g in r20_gs if g['telemetry']['r20_peak_f30']>=2)} | "
        f"f40>=1: {sum(1 for g in r20_gs if g['telemetry']['r20_peak_f40']>=1)} | "
        f"sent_bfb>0: {sum(1 for g in r20_gs if g['telemetry']['sent_bfb']>0)} | "
        f"sent_zomg>0: {sum(1 for g in r20_gs if g['telemetry']['sent_zomg']>0)}"
    )
    # Print first 5 traced games
    for g in gs[:5]:
        t = g["telemetry"]
        tr = t.get("trace_rounds") or {}
        print(
            f"  G{g['game_idx']} {g['outcome_rl']} R{g['end_round']} "
            f"kt={g['killing_threat']['source']}:{g['killing_threat']['original_layer']}->{g['killing_threat']['layer']} "
            f"f30={t['r20_peak_f30']} f42={t['r20_peak_f42']} bfb={t['sent_bfb']} zomg={t['sent_zomg']} "
            f"frz={t['r26_max_freeze_s']}s"
        )
        for rk in sorted(tr.keys(), key=int):
            if int(rk) >= 18:
                rv = tr[rk]
                print(
                    f"    R{int(rk):2d}: t={rv['t_s']:5.1f}s bot[$={rv['bot_cash']:5.0f} e={rv['bot_eco']:3.0f} "
                    f"f20={rv['bot_f20']} f30={rv['bot_f30']} f40={rv['bot_f40']} smfc={rv['bot_smfc']} "
                    f"ods={rv['bot_ods']} gz={rv['bot_gz']}] p0[e={rv['p0_eco']:4.0f} f20={rv['p0_f20']} smfc={rv['p0_smfc']}]"
                )
        evs = t.get("trace_events") or []
        if evs:
            dedup = []
            for e in evs:
                if not dedup or dedup[-1] != e:
                    dedup.append(e)
            print(f"    EVS: {dedup[:12]}")
