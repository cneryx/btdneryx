"""Deep forensic analysis of Stage-3.0A verification JSONs (CPU-only)."""
from __future__ import annotations

import collections
import json
from pathlib import Path

D = Path("logs/offside_stage3_verify")

def inspect_matchup(fname: str, title: str) -> None:
    data = json.loads((D / fname).read_text(encoding="utf-8"))
    s = data["summary"]
    games = data["games"]
    print(f"\n==================== {title} ====================")
    print(f"RL={s['rl_wdl']} ({s['rl_wr_pct']}% {s['rl_ci95_pct']}) | Bot={s['bot_wdl']} ({s['bot_wr_pct']}% {s['bot_ci95_pct']})")
    print(f"AvgR={s['avg_end_round']} MedR={s['median_end_round']} MaxR={s['max_end_round']}")
    print(f"R14+={s['r14p_pct']}% R15+={s['r15p_pct']}% R16+={s['r16p_pct']}% R18+={s['r18p_pct']}% R20+={s['r20p_pct']}% R22+={s['r22p_pct']}% R25+={s['r25p_pct']}% R26+={s['r26p_pct']}%")
    print("round_hist_rl_W (Bot losses):", s["round_hist_rl_W"])
    print("round_hist_rl_L (Bot wins):  ", s["round_hist_rl_L"])
    print("killing_threats_on_bot_loss:", s["killing_threats_on_bot_loss"])
    print("killing_threats_on_rl_loss: ", s["killing_threats_on_rl_loss"])
    print("bot_r18_20_ai:", s["bot_r18_20_ai"])
    print("bot_r14_17_wave2:", s["bot_r14_17_wave2"])
    print("bot_h6:", s["bot_h6"])
    print("bot_full:", s["bot_full"])
    print("bot_r20p:", s["bot_r20p"])
    print("bot_r26p:", s["bot_r26p"])

    # Detailed inspection of R19-R20 AI bot losses
    r19_20_ai = [
        g for g in games
        if g["winner_p0_code"] > 0 and 19 <= g["end_round"] <= 20 and g["killing_threat"]["source"] == "AI"
    ]
    if r19_20_ai:
        print(f"  -- R19-R20 AI Bot Losses (n={len(r19_20_ai)}):")
        for g in r19_20_ai[:12]:
            ld = g["loser_defense"]
            tel = g["telemetry"]
            kt = g["killing_threat"]
            print(
                f"     G{g['game_idx']} R{g['end_round']} t={g['terminal_time_s']}s "
                f"kt={kt['source']}:{kt['original_layer']}->{kt['layer']} "
                f"TB_left={ld['TB_left']} cash=${tel['end_cash']:.0f} "
                f"f={tel['end_farms_tot']} ods={tel['end_ods']}(13={tel['end_ods13']}) "
                f"trips={tel['end_trips']} smfc={tel['end_smfc']} gz={tel['end_gz']} "
                f"ever_ods={tel['ever_ods']} r18_ods={tel['r18p_ods_present']} tb_used_18_20={tel['tb_used_r18_20']} "
                f"ld_keys={ {k: ld[k] for k in ('TB_left','TB_active','spikes_left','J','T','SMFC','ODS','GZ') if k in ld} }"
            )

    # Detailed inspection of R14-R16 bot losses
    r14_16_bl = [g for g in games if g["winner_p0_code"] > 0 and 14 <= g["end_round"] <= 16]
    if r14_16_bl:
        print(f"  -- R14-R16 Bot Losses (n={len(r14_16_bl)}):")
        for g in r14_16_bl:
            ld = g["loser_defense"]
            tel = g["telemetry"]
            kt = g["killing_threat"]
            print(
                f"     G{g['game_idx']} R{g['end_round']} t={g['terminal_time_s']}s "
                f"kt={kt['source']}:{kt['original_layer']}->{kt['layer']} bb={kt.get('boosted')} c={kt.get('camo')} r={kt.get('regrow')} "
                f"TB_left={ld['TB_left']} cash=${tel['end_cash']:.0f} "
                f"f={tel['end_farms_tot']} ods={tel['end_ods']}(13={tel['end_ods13']}) "
                f"trips={tel['end_trips']} smfc={tel['end_smfc']} "
                f"smfc_u_ids={tel['smfc_unique_ids_r13_17']} smfc_acts_13_17={tel['smfc_activations_r13_17']} "
                f"cd_sold={tel['cd_smfc_sold_r14_17']} atom_resell={tel['atomic_smfc_resell_r14_17']}"
            )

    # Check SMFC unique IDs / resell activity across all games in R13-R17
    u_ids_dist = collections.Counter(g["telemetry"]["smfc_unique_ids_r13_17"] for g in games)
    acts_13_17_dist = collections.Counter(g["telemetry"]["smfc_activations_r13_17"] for g in games)
    acts_14_17_dist = collections.Counter(g["telemetry"]["smfc_activations_r14_17"] for g in games)
    print(f"  -- R13-17 SMFC unique_ids dist: {dict(sorted(u_ids_dist.items()))} | acts_13_17: {dict(sorted(acts_13_17_dist.items()))} | acts_14_17: {dict(sorted(acts_14_17_dist.items()))}")

    # Sample traces
    print("  -- Sample Traces (first 5):")
    for tr in s["sample_traces"][:5]:
        kt = tr["killing_threat"]
        print(f"     G{tr['game_idx']} RL={tr['outcome_rl']} R{tr['end_round']} kt={kt['source']}:{kt['original_layer']}->{kt['layer']} TB_left={tr['loser_tb_left']}")
        for r in sorted(tr["trace_rounds"], key=int):
            ri = int(r)
            if ri in (13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 26):
                rr = tr["trace_rounds"][r]
                print(
                    f"       R{ri}: lives={rr['bot_lives']:.0f} tb={rr['bot_tb']} cash={rr['bot_cash']:.0f} "
                    f"f={rr['bot_f_tot']}(20={rr['bot_f20']},30={rr['bot_f30']},42={rr['bot_f42']}) "
                    f"j={rr['bot_jugg']} t={rr['bot_trip']} smfc={rr['bot_smfc']} ods={rr['bot_ods']}(13={rr['bot_ods13']}) gz={rr['bot_gz']}"
                )
        if tr["trace_events"]:
            print("       events:", tr["trace_events"][:12])


inspect_matchup("check1_r19_20_ai_farm_s1_macro_u1200_offside.json", "Check 1: farm_s1_macro_u1200")
inspect_matchup("check2_r19_20_ai_farm_s2_combat_u1000_offside.json", "Check 2: farm_s2_combat_u1000")
inspect_matchup("check3_wave2_r14_16_exp_farm2_cross_offside.json", "Check 3: exp_farm2_cross")
inspect_matchup("check4a_reg_h6_v3_s1_u300_offside.json", "Check 4a: v3_s1_u300")
inspect_matchup("check4b_reg_whites_track1_u500_offside.json", "Check 4b: track1_u500")
