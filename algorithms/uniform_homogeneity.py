"""Run paired uniform experiments and diagnose the two final global models."""

from __future__ import annotations

# Import base before the diagnostic module loads PyTorch.
import base

import argparse
import json
from pathlib import Path
import sys

import uniform


OUTPUT_ROOT = Path("outputs/qingcai/homogeneity")
CONDITIONS = (
    ("no_balance", 0.0, 0.0),
    ("with_balance", 0.01, 1.0),
)
EXPERIMENT_DEFAULTS = {
    **uniform.EMBEDDED_METHOD_CONFIG,
    "dataset": "cifar10",
    "num_clients": 5,
    "frac": 1.0,
    "partition": {
        "method": "dirichlet",
        "dirichlet": {"alpha": 0.1, "sample_balance": "unbalanced"},
    },
    "rounds": 100,
    "local_steps": 200,
    "batch_size": 128,
    "data_augmentation": True,
    "num_experts": 4,
    "model_cfg": {"top_k": 2},
    "optimizer": {"type": "sgd", "lr": 0.01, "momentum": 0.0, "weight_decay": 0.0},
    "seed": 0,
}


def describe_experiment_pair(parser: argparse.ArgumentParser) -> None:
    parser.description = "运行两组 Uniform 实验并诊断各自最终全局模型的专家冗余度。"
    parser.epilog = (
        "两组共用训练参数，辅助损失和容量系数分别固定为 (0, 0) 和 (0.01, 1.0)。"
        f"输出根目录默认为 {OUTPUT_ROOT}，可用 --output-dir 指定。"
    )


def diagnose_final_model(
    _args: argparse.Namespace, server: base.FLServer, run_dir: Path
) -> None:
    project_root = str(Path(__file__).resolve().parents[1])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from tools.diagnose_expert_homogeneity import diagnose_model_experts

    cfg = server.cfg
    report = diagnose_model_experts(
        model=server.global_model,
        data_loader=server.test_loader,
        device=server.device,
        max_batches=4,
        shuffled_cka_repeats=1,
        shuffle_seed=cfg.seed,
        token_output_cosine=True,
    )
    report.update({
        "diagnostic_stage": "final_global_model",
        "dataset": cfg.dataset,
        "data_split": "test",
        "round": server.train_state.round_id,
        "seed": cfg.seed,
        "model_config": {"num_experts": cfg.num_experts, **cfg.model_cfg.to_dict()},
    })

    output_path = run_dir / "expert_homogeneity.json"
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"[Expert Homogeneity] 已保存到 {output_path}")


def run_condition(name: str, aux_loss_coef: float, capacity_factor: float) -> int:
    def condition_overrides(args: argparse.Namespace) -> dict:
        return {
            "output_dir": str(Path(args.output_dir or OUTPUT_ROOT) / name),
            "model_cfg": {
                "aux_loss_coef": aux_loss_coef,
                "capacity_factor": capacity_factor,
            },
        }

    return base.main(
        expert_aggregator_builder=uniform.build_expert_aggregator,
        embedded_method_config=EXPERIMENT_DEFAULTS,
        expert_method_name=uniform.ALGORITHM_NAME,
        method_cli_argument_registrar=describe_experiment_pair,
        method_cli_overrides_builder=condition_overrides,
        post_training=diagnose_final_model,
    )


def main() -> int:
    statuses = [run_condition(*condition) for condition in CONDITIONS]
    return max(statuses)


if __name__ == "__main__":
    raise SystemExit(main())
