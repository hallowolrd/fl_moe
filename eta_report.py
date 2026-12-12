#!/usr/bin/env python3
"""η_g 敏感性扫描结果汇总。

读 outputs/<exp>/<run>/summary.json，输出各 η 的关键指标表。
用法: python3 eta_report.py [--root outputs]
"""
import argparse
import glob
import json
import os
import sys


def load_one(root, exp, run=None):
    """返回 (label, summary_dict) 或 (label, None)。"""
    if run:
        path = os.path.join(root, exp, run, "summary.json")
        cands = [path] if os.path.isfile(path) else []
    else:
        cands = glob.glob(os.path.join(root, exp, "*", "summary.json"))
    if not cands:
        return None
    # 同名实验可能被 unique_name 改成 _v2/v3，取最新
    cands.sort(key=lambda p: os.path.getmtime(p))
    with open(cands[-1]) as f:
        return json.load(f)


def summarize(summary):
    rounds = summary["round_results"]
    accs = [r["test_metrics"]["test_acc"] for r in rounds]
    n = len(accs)
    tail = accs[-20:] if n >= 20 else accs
    # 诊断量在 aggregation_info.expert.diagnostics，且是"截至当前轮的累计平均"，
    # 因此取最后一轮的非空值即可代表整段训练。
    conflict = cos_vs_avg = de = dn = None
    for r in reversed(rounds):
        dg = ((r.get("aggregation_info") or {}).get("expert") or {}).get("diagnostics")
        if isinstance(dg, dict) and dg:
            conflict = dg.get("conflict_rate_before")
            cos_vs_avg = dg.get("mean_cosine_to_fedavg")
            de = dg.get("expert_update_norm")
            dn = dg.get("nonexpert_update_norm")
            break
    return {
        "rounds": n,
        "mean": sum(accs) / n if n else float("nan"),
        "tail20": sum(tail) / len(tail) if tail else float("nan"),
        "best": summary.get("best_acc"),
        "best_round": summary.get("best_round"),
        "r1": accs[0] if accs else float("nan"),
        "r10": accs[9] if n >= 10 else float("nan"),
        "r20": accs[19] if n >= 20 else float("nan"),
        "r30": accs[29] if n >= 30 else float("nan"),
        "r40": accs[39] if n >= 40 else float("nan"),
        "r50": accs[49] if n >= 50 else accs[-1] if accs else float("nan"),
        "conflict": conflict,
        "cos": cos_vs_avg,
        "de": de,
        "dn": dn,
        "accs": accs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs")
    ap.add_argument("--csv", default="", help="可选：导出逐轮准确率 csv")
    args = ap.parse_args()

    # (显示名, 实验目录, 子目录)
    targets = [
        ("uniform      ", "paperA_uniform", "uniform"),
        ("fedavg eta.1 ", "paperA_fedavg01", "fedavg01"),
        ("CRAFT eta.01 ", "eta001", None),
        ("CRAFT eta.03 ", "eta003", None),
        ("CRAFT eta.1  ", "paperA_craft01", "craft01"),
        ("CRAFT eta.3  ", "eta030", None),
        ("CRAFT eta1.0 ", "eta100", None),
    ]

    rows = []
    series = {}
    for label, exp, run in targets:
        s = load_one(args.root, exp, run)
        if s is None:
            print(f"[缺] {label.strip():14s} -> {exp} 无 summary.json", file=sys.stderr)
            continue
        st = summarize(s)
        rows.append((label, st))
        series[label] = st["accs"]

    if not rows:
        print("没有任何结果。", file=sys.stderr)
        return 1

    hdr = ("η/臂", "轮", "全程均值", "后20均值", "最佳", "最佳轮",
           "R1", "R10", "R20", "R30", "R40", "R50", "冲突率", "cos", "|dE|", "|dN|")
    print()
    print(" | ".join(f"{h}" for h in hdr))
    print("-" * 122)
    for label, st in rows:
        def f(x, fmt="{:.2f}"):
            return "—" if x is None else fmt.format(x)
        print(" | ".join([
            label,
            str(st["rounds"]),
            f(st["mean"]), f(st["tail20"]), f(st["best"]), str(st["best_round"]),
            f(st["r1"]), f(st["r10"]), f(st["r20"]), f(st["r30"]),
            f(st["r40"]), f(st["r50"]),
            f(st["conflict"], "{:.3f}"), f(st["cos"], "{:.3f}"),
            f(st["de"], "{:.2e}"), f(st["dn"], "{:.2e}"),
        ]))

    # 相对 uniform 的净增益
    base = next((st for lb, st in rows if lb.startswith("uniform")), None)
    if base:
        print()
        print("相对 uniform 的增益（后20均值 / R50）：")
        for label, st in rows:
            if label.startswith("uniform"):
                continue
            print(f"  {label}  {st['tail20'] - base['tail20']:+.2f}   {st['r50'] - base['r50']:+.2f}")

    if args.csv:
        import csv as _csv
        n_max = max(len(v) for v in series.values())
        with open(args.csv, "w", newline="") as fh:
            w = _csv.writer(fh)
            w.writerow(["round"] + [k.strip() for k in series])
            for i in range(n_max):
                w.writerow([i + 1] + [
                    (f"{series[k][i]:.2f}" if i < len(series[k]) else "")
                    for k in series
                ])
        print(f"\n逐轮曲线已写入 {args.csv}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
