"""Compare V2 Uniform and Diversity modes using the same expert diagnosis."""

from __future__ import annotations

# Import base before the algorithm and diagnostic modules load PyTorch.
import base

import argparse
from pathlib import Path
from typing import Any

import dual_geometry_v2 as dual
from uniform_homogeneity import EXPERIMENT_DEFAULTS, diagnose_final_model


OUTPUT_ROOT = Path("outputs/qingcai/dual_geometry_v2_homogeneity")
MODES = ("uniform", "diversity")
EMBEDDED_CONFIG = {
    **EXPERIMENT_DEFAULTS,
    **dual.EMBEDDED_METHOD_CONFIG,
    "model_cfg": {
        **EXPERIMENT_DEFAULTS["model_cfg"],
        "aux_loss_coef": 0.0,
        "capacity_factor": 0.0,
    },
}
V2_DEFAULTS = dual.METHOD_CONFIG_DEFAULTS["method_config"]
METHOD_DEFAULTS = {
    "method_config": {
        **V2_DEFAULTS,
        "local": {
            **V2_DEFAULTS["local"],
            "lambda_div": 0.5,
            "diversity_target_overlap": 0.20,
        },
    },
}


def register_arguments(parser: argparse.ArgumentParser) -> None:
    parser.description = "依次运行 Dual Geometry v2 的 uniform 和 diversity，并诊断最终全局模型。"
    parser.epilog = (
        "模式由入口固定，其他命令行参数对两组共同生效。"
        f"输出根目录默认为 {OUTPUT_ROOT}，可用 --output-dir 指定。"
    )
    dual.register_method_cli_arguments(parser)


def run_mode(mode: str) -> int:
    def mode_overrides(args: argparse.Namespace) -> dict[str, Any]:
        overrides = dual.build_method_cli_overrides(args)
        overrides.setdefault("method_config", {})["mode"] = mode
        overrides["output_dir"] = str(Path(args.output_dir or OUTPUT_ROOT) / mode)
        return overrides

    return base.main(
        expert_aggregator_builder=dual.build_expert_aggregator,
        embedded_method_config=EMBEDDED_CONFIG,
        expert_method_name=dual.ALGORITHM_NAME,
        method_config_defaults=METHOD_DEFAULTS,
        method_config_validator=dual.validate_method_config,
        expert_evidence_collector=dual.collect_dual_geometry_evidence,
        expert_client_training_strategy_builder=dual.build_client_training_strategy,
        method_cli_argument_registrar=register_arguments,
        method_cli_overrides_builder=mode_overrides,
        post_training=diagnose_final_model,
    )


def main() -> int:
    statuses = [run_mode(mode) for mode in MODES]
    return max(statuses)


if __name__ == "__main__":
    raise SystemExit(main())
