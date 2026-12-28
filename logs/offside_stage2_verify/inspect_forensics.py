import json
from pathlib import Path

d = Path("logs/offside_stage2_verify")

c2b = json.loads((d / "check2b_h6_anti_tb_bait_exp_r16_self_offside.json").read_text(encoding="utf-8"))
print("=== check2b exp_r16_self ===")
print("  hist_W:", c2b["summary"]["round_hist_rl_W"], "hist_L:", c2b["summary"]["round_hist_rl_L"])
print("  kill_bot_loss:", c2b["summary"]["killing_threats_on_bot_loss"])
print("  kill_rl_loss:", c2b["summary"]["killing_threats_on_rl_loss"])
print("  bot_h6:", c2b["summary"]["bot_h6"])

c1 = json.loads((d / "check1_r8_10_whites_track1_u500_offside.json").read_text(encoding="utf-8"))
print("\n=== check1 track1_u500 sample traces ===")
for tr in c1["summary"]["sample_traces"][:4]:
    kt = tr["killing_threat"]
    print(f"  G{tr['game_idx']} {tr['outcome_rl']} R{tr['end_round']} kt={kt['source']}:{kt['original_layer']}->{kt['layer']} tb_left={tr['loser_tb_left']}")
    for r in sorted(tr["trace_rounds"], key=int):
        if int(r) in (8, 9, 10, 13, 14, 18, 19, 20, 21):
            rr = tr["trace_rounds"][r]
            print(f"    R{r}: lives={rr['bot_lives']:.0f} tb={rr['bot_tb']} cash={rr['bot_cash']:.0f} f={rr['bot_f_tot']}(20={rr['bot_f20']},30={rr['bot_f30']}) j={rr['bot_jugg']} t={rr['bot_trip']} smfc={rr['bot_smfc']} ods={rr['bot_ods']} | p0_f20={rr['p0_f20']} p0_eco={rr['p0_eco']:.0f}")
    print("    events:", tr["trace_events"][:8])

c3a = json.loads((d / "check3a_brf_bfb_zomg_r16_s1_gen_offside_rlock20.json").read_text(encoding="utf-8"))
print("\n=== check3a offside RandLock forensics ===")
brf_gs = [g for g in c3a["games"] if g["telemetry"]["r20_peak_f42"] >= 1]
print(f"  BRF games (n={len(brf_gs)}):", [(g["game_idx"], g["outcome_rl"], g["end_round"], "brfR=", g["telemetry"]["first_brf_round"], "bfb=", g["telemetry"]["sent_bfb"], "zomg=", g["telemetry"]["sent_zomg"]) for g in brf_gs])
es_gs = [g for g in c3a["games"] if g["telemetry"]["eco_suicide_no_farm"]]
print(f"  EcoSuic games (n={len(es_gs)}):", [(g["game_idx"], g["outcome_rl"], g["end_round"], "bfbR=", g["telemetry"]["first_bfb_round"], "f30=", g["telemetry"]["r20_peak_f30"], "min_eco=", g["telemetry"]["min_eco"]) for g in es_gs])
ze_gs = [g for g in c3a["games"] if g["telemetry"]["hit_zero_eco"]]
print(f"  ZeroEco games (n={len(ze_gs)}):", [(g["game_idx"], g["outcome_rl"], g["end_round"], "bfb=", g["telemetry"]["sent_bfb"], "zomg=", g["telemetry"]["sent_zomg"], "f42=", g["telemetry"]["r20_peak_f42"]) for g in ze_gs])
for tr in c3a["summary"]["sample_traces"][:8]:
    print(f"  G{tr['game_idx']} {tr['outcome_rl']} R{tr['end_round']} f30={tr['r20_peak_f30']} f42={tr['r20_peak_f42']} brfR={tr['first_brf_round']} bfb={tr['sent_bfb']} zomg={tr['sent_zomg']}")
    for r in sorted(tr["trace_rounds"], key=int):
        if int(r) >= 20:
            rr = tr["trace_rounds"][r]
            print(f"    R{r}: cash={rr['bot_cash']:.0f} eco={rr['bot_eco']:.0f} f={rr['bot_f_tot']}(20={rr['bot_f20']},30={rr['bot_f30']},42={rr['bot_f42']}) smfc={rr['bot_smfc']} ods={rr['bot_ods']} gz={rr['bot_gz']} p0_smfc={rr['p0_smfc']}")
    print("    events:", tr["trace_events"][:10])

c3b = json.loads((d / "check3b_brf_bfb_zomg_r16_s1_gen_battle_park.json").read_text(encoding="utf-8"))
print("\n=== check3b battle_park forensics ===")
ngz = [g for g in c3b["games"] if g["winner_p0_code"] > 0 and g["end_round"] >= 26 and g["killing_threat"]["source"] == "AI" and not g["telemetry"]["r26_ever_gz"]]
print(f"  Never-GZ AI games (n={len(ngz)}):", [(g["game_idx"], f"R{g['end_round']}", "end_cash=", g["telemetry"]["end_cash"], "f_tot=", g["telemetry"]["end_farms_tot"], "ods=", g["telemetry"]["end_ods"], "r26_frz=", g["telemetry"]["r26_max_freeze_s"], "f30=", g["telemetry"]["r20_peak_f30"]) for g in ngz])
for tr in c3b["summary"]["sample_traces"][:5]:
    print(f"  G{tr['game_idx']} {tr['outcome_rl']} R{tr['end_round']} f30={tr['r20_peak_f30']} f42={tr['r20_peak_f42']} bfb={tr['sent_bfb']} zomg={tr['sent_zomg']}")
    for r in sorted(tr["trace_rounds"], key=int):
        if int(r) in (18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 30, 32):
            rr = tr["trace_rounds"][r]
            print(f"    R{r}: cash={rr['bot_cash']:.0f} eco={rr['bot_eco']:.0f} f={rr['bot_f_tot']}(20={rr['bot_f20']},30={rr['bot_f30']},42={rr['bot_f42']}) smfc={rr['bot_smfc']} ods={rr['bot_ods']} gz={rr['bot_gz']} p0_smfc={rr['p0_smfc']} p0_eco={rr['p0_eco']:.0f}")
    print("    events:", tr["trace_events"][:10])
