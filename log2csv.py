#!/usr/bin/env python3
"""从训练日志（/tmp/etaXXX.log）解析逐轮指标 —— summary.json 只在跑完才写，
中途崩溃时用这个救数据。

解析两类行：
  [Round 007] train_loss=.. test_acc=..% best_acc=..%
  [ACRAFT] R007 group=module rho=samples blocks=24 skip=0 drop=0
           conflict 0.558->0.000 corr=0.531 eta=0.0098 resid=0.0e+00
           cos_vs_avg=0.287 |dE|=4.90e-02 |dN|=8.89e-02

用法:
  python3 log2csv.py /tmp/eta001.log /tmp/eta030.log ...
  python3 log2csv.py --dir /tmp --pattern "eta*.log"
"""
import argparse
import glob
import os
import re

RE_ROUND = re.compile(
    r"\[Round\s+(\d+)\].*?test_acc=([\d.]+)%"
)
RE_ACRAFT = re.compile(
    r"\[ACRAFT\]\s+R(\d+).*?conflict\s+([\d.]+)->([\d.]+).*?"
    r"cos_vs_avg=(-?[\d.]+)\s+\|dE\|=([\d.eE+-]+)\s+\|dN\|=([\d.eE+-]+)"
)


def parse(path):
    accs, diag = {}, {}
    with open(path, errors="ignore") as f:
        for line in f:
            m = RE_ROUND.search(line)
            if m:
                r, acc = int(m.group(1)), float(m.group(2))
                accs[r] = acc          # 同一轮重复出现时取最后一次
                continue
            m = RE_ACRAFT.search(line)
            if m:
                r = int(m.group(1))
                diag[r] = {
                    "conflict_before": float(m.group(2)),
                    "conflict_after": float(m.group(3)),
                    "cos": float(m.group(4)),
                    "dE": float(m.group(5)),
                    "dN": float(m.group(6)),
                }
    return accs, diag


def summarize(accs, diag):
    if not accs:
        return None
    n = max(accs)
    vals = [accs.get(i) for i in range(1, n + 1)]
    got = [v for v in vals if v is not None]
    tail = got[-20:]
    last = diag.get(max(diag)) if diag else None
    return {
        "rounds": len(got),
        "mean": sum(got) / len(got),
        "tail20": sum(tail) / len(tail),
        "best": max(got),
        "best_round": vals.index(max(got)) + 1,
        "r1": accs.get(1), "r10": accs.get(10), "r20": accs.get(20),
        "r30": accs.get(30), "r40": accs.get(40),
        "r50": accs.get(50) if 50 in accs else got[-1],
        "diag": last,
        "vals": vals,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="*")
    ap.add_argument("--dir", default="")
    ap.add_argument("--pattern", default="eta*.log")
    ap.add_argument("--csv", default="")
    args = ap.parse_args()

    paths = list(args.logs)
    if args.dir:
        paths += sorted(glob.glob(os.path.join(args.dir, args.pattern)))

    rows = []
    for p in paths:
        if not os.path.isfile(p):
            print(f"[跳过] 不存在: {p}")
            continue
        accs, diag = parse(p)
        st = summarize(accs, diag)
        label = os.path.basename(p).replace(".log", "")
        if st is None:
            print(f"[空] {label} 无轮次记录")
            continue
        rows.append((label, st))

    if not rows:
        return 1

    print()
    print(f"{'日志':<10} {'轮':>3} {'全程均值':>8} {'后20均值':>9} {'最佳':>6} "
          f"{'R1':>6} {'R10':>6} {'R20':>6} {'R30':>6} {'R40':>6} {'R50':>6} "
          f"{'冲突率':>7} {'cos':>6}")
    print("-" * 108)
    for label, st in rows:
        def f(x):
            return "—" if x is None else f"{x:.2f}"
        d = st["diag"] or {}
        print(f"{label:<10} {st['rounds']:>3} {st['mean']:>8.2f} {st['tail20']:>9.2f} "
              f"{st['best']:>6.2f} {f(st['r1']):>6} {f(st['r10']):>6} {f(st['r20']):>6} "
              f"{f(st['r30']):>6} {f(st['r40']):>6} {f(st['r50']):>6} "
              f"{(d.get('conflict_before', 0)):>7.3f} {(d.get('cos', 0)):>6.3f}")

    if args.csv:
        import csv as _csv
        n_max = max(len(st["vals"]) for _, st in rows)
        with open(args.csv, "w", newline="") as fh:
            w = _csv.writer(fh)
            w.writerow(["round"] + [lb for lb, _ in rows])
            for i in range(n_max):
                w.writerow([i + 1] + [
                    ("" if st["vals"][i] is None else f"{st['vals'][i]:.2f}")
                    for _, st in rows
                ])
        print(f"\n逐轮曲线 -> {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
