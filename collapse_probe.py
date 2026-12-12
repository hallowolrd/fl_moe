import json, math, sys
p = sys.argv[1]
d = json.load(open(p + "/summary.json"))
rr = d["round_results"]
r = rr[1]
print("moe_stats blocks:", list(r["moe_stats"].keys()))
b = list(r["moe_stats"].keys())[0]
print("moe_stats[b] keys:", list(r["moe_stats"][b].keys()))
cd = r.get("client_diagnostics") or {}
k = list(cd.keys())[0]
print("client_diagnostics[client] keys:", list(cd[k].keys()))
