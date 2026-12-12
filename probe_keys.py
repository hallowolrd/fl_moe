import json
d = json.load(open("outputs/paperA_craft01/craft01/summary.json"))
ai = d["round_results"][1]["aggregation_info"]
for scope in ("expert", "non_expert"):
    blk = ai.get(scope)
    print("==", scope, "==")
    if isinstance(blk, dict):
        for k, v in blk.items():
            if isinstance(v, dict) and len(v) > 3:
                print("  ", k, "= dict(", len(v), ")")
            elif isinstance(v, list) and len(v) > 6:
                print("  ", k, "= list(", len(v), ")")
            else:
                print("  ", k, "=", str(v)[:80])
