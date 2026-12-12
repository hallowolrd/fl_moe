"""对比 uniform / ACRAFT(tensor) / ACRAFT(expert) 的训练曲线。"""
import json
import sys
from pathlib import Path

RUNS = [
    ("baseline(uniform)", "/home/hmw/Project/fl_moe/outputs/baseline_uniform/uniform"),
    ("acraft(tensor)", "/home/hmw/Project/fl_moe/outputs/acraft50_tensor/tensor"),
    ("acraft(expert)", "/home/hmw/Project/fl_moe/outputs/acraft50_expert/expert"),
]


def parse_log(path: Path):
    """从 train.log 里解析每轮 test_acc（summary.json 只在跑完后才写）。"""
    log = path / "train.log"
    if not log.exists():
        return None
    accs = []
    marker = "[RoundMetrics] round="
    for line in log.read_text(errors="ignore").splitlines():
        if marker not in line or "test_acc=" not in line:
            continue
        try:
            accs.append(float(line.split("test_acc=")[1].split("%")[0]) / 100.0)
        except (IndexError, ValueError):
            continue
    if not accs:
        return None
    return {"accs": accs, "best": max(accs), "best_round": accs.index(max(accs)) + 1}


def load(path: Path):
    summary = path / "summary.json"
    if not summary.exists():
        return parse_log(path)
    data = json.loads(summary.read_text())
    rounds = data.get("round_results", [])
    accs = [float(r["test_metrics"]["acc"]) for r in rounds]
    return {"accs": accs, "best": data.get("best_acc"), "best_round": data.get("best_round")}


def main() -> int:
    loaded = {}
    for name, directory in RUNS:
        info = load(Path(directory))
        if info is None:
            print(f"{name:20s} 还没有 summary.json")
            continue
        loaded[name] = info

    if not loaded:
        return 0

    common = min(len(info["accs"]) for info in loaded.values())
    print(f"共同可比较轮数: {common}")
    print("-" * 72)
    header = f"{'round':>6}" + "".join(f"{name:>20}" for name in loaded)
    print(header)
    checkpoints = [r for r in (1, 5, 10, 20, 30, 40, common) if 1 <= r <= common]
    checkpoints = sorted(set(checkpoints))
    for r in checkpoints:
        row = f"{r:>6}"
        for info in loaded.values():
            row += f"{info['accs'][r - 1]:>20.4f}"
        print(row)

    print("-" * 72)
    for name, info in loaded.items():
        tail = info["accs"][-5:]
        print(
            f"{name:20s} 轮数={len(info['accs']):3d} "
            f"最后5轮均值={sum(tail) / len(tail):.4f} "
            f"最佳={info['best']:.4f}(R{info['best_round']})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
