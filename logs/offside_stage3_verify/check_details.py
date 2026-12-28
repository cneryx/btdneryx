import json
from pathlib import Path

for p in sorted(Path("data").glob("*.toml")):
    txt = p.read_text(encoding="utf-8")
    for line in txt.splitlines():
        if "boost" in line.lower() and any(k in line.lower() for k in ("cd", "cool", "dur")):
            print(p.name, ":", line.strip())

d3 = json.loads(Path("logs/offside_stage3_verify/check3_wave2_r14_16_exp_farm2_cross_offside.json").read_text())
for label, pred in [("Bot WIN", lambda g: g["winner_p0_code"] < 0), ("Bot LOSS", lambda g: g["winner_p0_code"] > 0)]:
    sub = [g for g in d3["games"] if pred(g)]
    n = len(sub)
    print(f"\nexp_farm2_cross {label} (n={n}):")
    print("  end_rounds:", sorted([g["end_round"] for g in sub]))
    print("  cd_smfc_sold_r14_17 > 0:", sum(1 for g in sub if g["telemetry"]["cd_smfc_sold_r14_17"] > 0), f"/{n}")
    print("  smfc_unique_ids_r13_17 >= 2:", sum(1 for g in sub if g["telemetry"]["smfc_unique_ids_r13_17"] >= 2), f"/{n}")
    print("  r14_17_ods13_built:", sum(1 for g in sub if g["telemetry"]["r14_17_ods13_built"]), f"/{n}")
    print("  r14_17_ods13_after_smfc:", sum(1 for g in sub if g["telemetry"]["r14_17_ods13_after_smfc"]), f"/{n}")
    print("  trip_ge3 / ge4 r14_17:", sum(1 for g in sub if g["telemetry"]["peak_trip_r14_17"] >= 3), "/", sum(1 for g in sub if g["telemetry"]["peak_trip_r14_17"] >= 4))

for fn in ["check1_r19_20_ai_farm_s1_macro_u1200_offside.json", "check2_r19_20_ai_farm_s2_combat_u1000_offside.json"]:
    d = json.loads(Path("logs/offside_stage3_verify/" + fn).read_text())
    sub = [g for g in d["games"] if g["winner_p0_code"] > 0 and 19 <= g["end_round"] <= 20 and g["killing_threat"]["source"] == "AI"]
    print(f"\n{fn} R19-20 AI losses (n={len(sub)}):")
    for g in sub:
        tr_ev = g["telemetry"].get("trace_events") or []
        tb_evs = [e for e in tr_ev if "TOWER BOOST" in e]
        smfc_evs = [e for e in tr_ev if "SMFC" in e]
        gid = g["game_idx"]
        er = g["end_round"]
        ts = g["terminal_time_s"]
        tbl = g["loser_defense"]["TB_left"]
        sr = g["telemetry"]["smfc_resell_r18_20"]
        tbu = g["telemetry"]["tb_used_r18_20"]
        print(f"  G{gid} R{er} t={ts}s TB_left={tbl} tb_used_18_20={tbu} smfc_resell={sr} | tb_evs={tb_evs[-2:]} | smfc_evs={smfc_evs[-2:]}")
