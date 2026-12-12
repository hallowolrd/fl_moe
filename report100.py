#!/usr/bin/env python3
"""100 轮对照分析：差距趋势 + 客户端平均训练准确率 + 专家塌陷。

用法: python3 report100.py
读取:
  /tmp/r100_uniform.log, /tmp/r100_craft01.log        （逐轮 test_acc / train_acc）
  outputs/r100_uniform/uniform/summary.json           （moe_stats，用于塌陷检测）
  outputs/r100_craft01/craft01/summary.json
"""
import json
import math
import os
import re
import statistics as st
import sys

LOGS = {
    "uniform": "/tmp/r100_uniform.log",
    "CRAFT": "/tmp/r100_craft01.log",
}
SUMS = {
    "uniform": "outputs/r100_uniform/uniform/summary.json",
    "CRAFT": "outputs/r100_craft01/craft01/summary.json",
}

RE_TEST = re.compile(r"\[Round\s+(\d+)\].*?train_loss=([\d.]+).*?train_acc=([\d.]+)%.*?test_acc=([\d.]+)%")


def parse_log(path):
    """返回 {round: (train_loss, train_acc, test_acc)}"""
    out = {}
    if not os.path.isfile(path):
        return out
    with open(path, errors="ignore") as f:
        for line in f:
            m = RE_TEST.search(line)
            if m:
                r = int(m.group(1))
                out[r] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
    return out


def decades(vals, key_idx, n_per=10):
    """按每 10 轮分段求均值。"""
    rows = []
    for i in range(0, len(vals), n_per):
        chunk = [v[key_idx] for v in vals[i:i + n_per]]
        rows.append((i + 1, min(i + n_per, len(vals)), st.mean(chunk)))
    return rows


def collapse(summary_path, label):
    if not os.path.isfile(summary_path):
        return f"\n[{label}] summary.json 不存在，无法做塌陷检测"
    d = json.load(open(summary_path))
    rr = d["round_results"]
    blocks = list(rr[0]["moe_stats"].keys())
    lines = [f"\n--- {label} 专家塌陷检测（{len(rr)} 轮）---"]

    # 全局：每层每专家在各轮的占比
    for b in blocks:
        per_expert = [[] for _ in range(4)]
        ents = []
        for r in rr:
            t = r["moe_stats"][b]["tokens_per_expert"]
            s = sum(t)
            if s == 0:
                continue
            p = [x / s for x in t]
            for j in range(4):
                per_expert[j].append(p[j])
            ents.append(-sum(x * math.log(x) for x in p if x > 0))
        mins = [min(e) for e in per_expert]
        means = [st.mean(e) for e in per_expert]
        lines.append(
            f"  {b}: 各专家占比均值 {[round(m,3) for m in means]}  "
            f"最低值 {[round(m,3) for m in mins]}  "
            f"熵 {st.mean(ents):.3f}/1.386"
        )
        dead = sum(1 for m in mins if m < 0.05)
        lines.append(f"      低于 0.05 的专家数: {dead} / 4  {'← 出现塌陷迹象' if dead else ''}")

    # 漂移
    def share(r, b):
        t = r["moe_stats"][b]["tokens_per_expert"]
        s = sum(t)
        return [round(x / s, 3) for x in t]

    b0 = blocks[0]
    lines.append(f"  漂移 {b0}: R1 {share(rr[0], b0)} → R{rr[-1]['round_id']} {share(rr[-1], b0)}")

    # 客户端级
    max_shares, zero_cnt, pairs, over06 = [], 0, 0, 0
    for r in rr:
        cd = r.get("client_diagnostics") or {}
        for _cid, diag in cd.items():
            for b, mb in (diag.get("moe_stats") or {}).items():
                t = mb.get("tokens_per_expert")
                if not t or sum(t) == 0:
                    continue
                s = sum(t)
                p = [x / s for x in t]
                max_shares.append(max(p))
                pairs += 1
                zero_cnt += sum(1 for x in t if x == 0)
                over06 += sum(1 for x in p if x > 0.6)
    if pairs:
        lines.append(
            f"  客户端×层: {pairs} 对，单专家占比>0.6 次数 {over06}，"
            f"专家 0 token 次数 {zero_cnt}"
        )
        lines.append(
            f"  每对最大单专家占比 均值 {st.mean(max_shares):.3f} / "
            f"中位 {st.median(max_shares):.3f} / 最大 {max(max_shares):.3f}"
        )
    return "\n".join(lines)


def main():
    data = {k: parse_log(v) for k, v in LOGS.items()}
    for k, v in data.items():
        if not v:
            print(f"[缺] {k} 没有可用日志: {LOGS[k]}")
    if not any(data.values()):
        return 1

    keys = sorted(k for k in data if data[k])
    n = min(max(data[k]) for k in keys)

    print("=" * 78)
    print(f"一、测试准确率与训练准确率（共 {n} 轮）")
    print("=" * 78)
    hdr = "  区间      " + "".join(f"{k+' test':>14}" for k in keys) + "   差距"
    print(hdr)
    for k in keys:
        vals = [data[k][r] for r in sorted(data[k]) if r <= n]
    seg_test = {k: decades([data[k][r] for r in sorted(data[k]) if r <= n], 2) for k in keys}
    for i in range(len(seg_test[keys[0]])):
        row = f"  R{seg_test[keys[0]][i][0]:02d}-{seg_test[keys[0]][i][1]:03d}  "
        vals = []
        for k in keys:
            v = seg_test[k][i][2]
            vals.append(v)
            row += f"{v:>14.2f}"
        if len(vals) == 2:
            row += f"   {vals[1]-vals[0]:+.2f}"
        print(row)

    print()
    print("  训练准确率（各客户端本地训练集均值）")
    seg_tr = {k: decades([data[k][r] for r in sorted(data[k]) if r <= n], 1) for k in keys}
    print("  区间      " + "".join(f"{k:>14}" for k in keys) + "   差距")
    for i in range(len(seg_tr[keys[0]])):
        row = f"  R{seg_tr[keys[0]][i][0]:02d}-{seg_tr[keys[0]][i][1]:03d}  "
        vals = []
        for k in keys:
            v = seg_tr[k][i][2]
            vals.append(v)
            row += f"{v:>14.2f}"
        if len(vals) == 2:
            row += f"   {vals[1]-vals[0]:+.2f}"
        print(row)

    if len(keys) == 2:
        a, b = keys
        print()
        print("二、逐轮配对差（同 seed，每轮客户端相同）")
        diffs = [(data[b][r][2] - data[a][r][2], r) for r in sorted(data[a]) if r in data[b]]
        pos = sum(1 for d, _ in diffs if d > 0)
        ds = [d for d, _ in diffs]
        print(f"  轮数 {len(ds)}，为正 {pos} 轮（{pos/len(ds)*100:.1f}%）")
        print(f"  平均 {st.mean(ds):+.2f}，中位 {st.median(ds):+.2f}，"
              f"最小 {min(ds):+.2f}，最大 {max(ds):+.2f}")
        last20 = ds[-20:]
        print(f"  最后20轮平均 {st.mean(last20):+.2f}")
        tr_d = [(data[b][r][1] - data[a][r][1]) for r in sorted(data[a]) if r in data[b]]
        print(f"  训练准确率配对差 平均 {st.mean(tr_d):+.2f}")

    print()
    print("=" * 78)
    print("三、专家塌陷检测（全局专家是否死亡）")
    print("=" * 78)
    for k in keys:
        print(collapse(SUMS[k], k))
    return 0


if __name__ == "__main__":
    sys.exit(main())
