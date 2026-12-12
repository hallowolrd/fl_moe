#!/usr/bin/env python3
"""LE=5 三臂 80 轮长跑汇总：能否到 60% + 领先多少 + 塌陷。

用法: python3 report_final.py
"""
import json
import math
import os
import re
import statistics as st

ARMS = [
    ("uniform      ", "/tmp/unif_le5_80.log", "outputs/unif_le5_80/unif_le5_80"),
    ("CRAFT eta0.1 ", "/tmp/craft_le5_80.log", "outputs/craft_le5_80/craft_le5_80"),
    ("CRAFT eta0.2 ", "/tmp/craft_le5_e02.log", "outputs/craft_le5_e02/craft_le5_e02"),
]
RE = re.compile(r"\[Round\s+(\d+)\].*?train_loss=([\d.]+).*?train_acc=([\d.]+)%.*?test_acc=([\d.]+)%")


def parse(path):
    out = {}
    if not os.path.isfile(path):
        return out
    for line in open(path, errors="ignore"):
        m = RE.search(line)
        if m:
            out[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
    return out


def collapse(path, label):
    p = os.path.join(path, "summary.json")
    if not os.path.isfile(p):
        return f"  [{label}] 无 summary.json"
    d = json.load(open(p))
    rr = d["round_results"]
    lines = []
    for b in list(rr[0]["moe_stats"].keys()):
        per = [[] for _ in range(4)]
        ents = []
        for r in rr:
            t = r["moe_stats"][b]["tokens_per_expert"]
            s = sum(t)
            if s == 0:
                continue
            pr = [x / s for x in t]
            for j in range(4):
                per[j].append(pr[j])
            ents.append(-sum(x * math.log(x) for x in pr if x > 0))
        mins = [min(e) for e in per]
        means = [st.mean(e) for e in per]
        dead = sum(1 for m in mins if m < 0.05)
        lines.append(f"  {b}: 均值 {[round(m,3) for m in means]} 最低 {[round(m,3) for m in mins]} "
                     f"熵 {st.mean(ents):.3f}/1.386  <0.05 专家数 {dead}")
    return "\n".join(lines)


def main():
    data = {}
    for label, log, _ in ARMS:
        d = parse(log)
        if d:
            data[label] = d

    print("=" * 84)
    print("一、各臂总览（LE=5, lr 0.005, momentum 0, seed 0）")
    print("=" * 84)
    print(f"{'臂':<15}{'已跑':>4}{'最佳':>8}{'最佳轮':>7}{'末轮':>8}{'均值':>8}{'末10均值':>9}{'训练acc':>8}")
    for label, d in data.items():
        n = max(d)
        accs = [d[i][2] for i in sorted(d)]
        best = max(accs)
        print(f"{label:<15}{n:>4}{best:>8.2f}{accs.index(best)+1:>7}"
              f"{accs[-1]:>8.2f}{st.mean(accs):>8.2f}{st.mean(accs[-10:]):>9.2f}"
              f"{st.mean([d[i][1] for i in sorted(d)][-10:]):>8.2f}")

    print()
    print("=" * 84)
    print("二、分段均值（每 10 轮）")
    print("=" * 84)
    header = f"{'区间':<10}" + "".join(f"{lb.strip():>14}" for lb in data)
    print(header)
    labels = list(data)
    nmin = min(max(d) for d in data.values())
    for lo in range(1, nmin + 1, 10):
        hi = min(lo + 9, nmin)
        row = f"R{lo:02d}-{hi:03d}   "
        for lb in labels:
            vals = [data[lb][i][2] for i in range(lo, hi + 1) if i in data[lb]]
            row += f"{st.mean(vals):>14.2f}" if vals else f"{'—':>14}"
        print(row)

    print()
    print("=" * 84)
    print("三、CRAFT 相对 uniform 的领先（同 seed，逐轮配对）")
    print("=" * 84)
    base = data.get("uniform      ")
    if base:
        for lb in labels:
            if lb.startswith("uniform"):
                continue
            d = data[lb]
            diffs = [(d[i][2] - base[i][2], i) for i in sorted(base) if i in d]
            if not diffs:
                continue
            ds = [x for x, _ in diffs]
            pos = sum(1 for x in ds if x > 0)
            print(f"{lb.strip()}: {len(ds)} 轮, 领先 {pos} 轮 ({pos/len(ds)*100:.0f}%), "
                  f"均值 {st.mean(ds):+.2f}, 末10轮 {st.mean(ds[-10:]):+.2f}, "
                  f"最小 {min(ds):+.2f}, 最大 {max(ds):+.2f}")

    print()
    print("=" * 84)
    print("四、60% 达标情况")
    print("=" * 84)
    for lb in labels:
        d = data[lb]
        hit = [i for i in sorted(d) if d[i][2] >= 60.0]
        mx = max(d[i][2] for i in sorted(d))
        if hit:
            print(f"{lb.strip()}: 首次 >=60% 在第 {hit[0]} 轮；目前最高 {mx:.2f}")
        else:
            print(f"{lb.strip()}: 未达 60%，目前最高 {mx:.2f}（差 {60-mx:.2f}pt）")

    print()
    print("=" * 84)
    print("五、专家塌陷")
    print("=" * 84)
    for label, _, path in ARMS:
        print(f"\n--- {label.strip()} ---")
        print(collapse(path, label))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
