import json
d = json.load(open("outputs/paperA_craft01/craft01/summary.json"))
ai = d["round_results"][1]["aggregation_info"]
for scope in ("expert", "non_expert"):
    dg = ai[scope]["diagnostics"]
    print("==", scope, "diagnostics ==")
    for k, v in dg.items():
        print("  ", k, "=", (f"list({len(v)})" if isinstance(v, list) else str(v)[:90]))
