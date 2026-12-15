import re

for name in ["Dart_Monkey_(BTD5)", "Banana_Farm_(BTD5)", "Monkey_Ace_(BTD5)"]:
    txt = open(f"calibration/wiki_{name}.txt", encoding="utf-8").read()
    print(f"\n==================== {name} ====================")
    for line in txt[:2400].splitlines():
        if any(k in line.lower() for k in ["cost", "damage", "pierce", "attackspeed", "range", "footprint", "camo", "income"]):
            print("  ", line)
    m = re.search(r"==\s*In .*Bloons TD Battles.*\s*==", txt)
    if m:
        s = m.start()
        me = re.search(r"\n==[^=]", txt[s + 10:])
        e = s + 10 + me.start() if me else len(txt)
        section = txt[s:e]
        # Print costs & balance changes cleanly
        print(section[:6000])
    else:
        print("  NO BTDB SECTION")
