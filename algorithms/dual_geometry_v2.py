"""Dual Geometry v2: local Grassmann regularization + server consensus aggregation.

This module is intentionally self-contained and reuses the extension hooks in
algorithms/base.py. It does not modify the FL framework or the legacy method.

Modes:
    uniform   : no local geometry regularization; uniform expert aggregation
    align     : local same-id alignment + server Grassmann consensus
    diversity : local within-client expert diversity; uniform expert aggregation
    joint     : both local regularizers + server Grassmann consensus
"""

from __future__ import annotations

# Import base before torch so the repository's deterministic CUDA setup runs
# before PyTorch initializes CUDA/cuBLAS.
import base

import argparse
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

import dual_geometry_uniform as dual_v1


ALGORITHM_NAME = "dual_geometry_v2"
EVIDENCE_KEY = "dual_geometry_v2"
EVIDENCE_VERSION = 1

METHOD_CONFIG_DEFAULTS = {
    "method_config": {
        "mode": "joint",
        "subspace_rank": 64,
        "local": {
            "lambda_div": 0.1,
            "lambda_align": 0.1,
            "diversity_target_overlap": 0.25,
            "geometry_interval": 10,
        },
        "server": {
            "align_beta": 1.0,
            "temperature": 1.0,
        },
    },
}

EMBEDDED_METHOD_CONFIG = {
    "agg": {
        "non_expert": {"method": "uniform"},
        "expert": {"method": ALGORITHM_NAME},
    },
}

_MISSING = object()


def _to_mapping(value: Any) -> Mapping[str, Any]:
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    if not isinstance(value, Mapping):
        raise ValueError("method_config/local/server 必须是 Mapping。")
    return value


def _get_path(cfg: Any, path: str, default: Any = None) -> Any:
    """Read a dotted path from ConfigNode, mapping, or attribute objects."""
    if hasattr(cfg, "get"):
        try:
            value = cfg.get(path, _MISSING)
        except TypeError:
            value = _MISSING
        if value is not _MISSING:
            return value

    current = cfg
    for part in path.split("."):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        elif hasattr(current, part):
            current = getattr(current, part)
        else:
            return default
    return current


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是有限实数，当前值：{value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} 必须是有限实数，当前值：{value!r}")
    return result


def _config_sections(config: Mapping[str, Any]):
    root = _to_mapping(config)
    method = root.get("method_config", root)
    method = _to_mapping(method)
    local = _to_mapping(method.get("local", {}))
    server = _to_mapping(method.get("server", {}))
    return method, local, server


def validate_method_config(config: Mapping[str, Any]) -> None:
    method, local, server = _config_sections(config)

    mode = str(method.get("mode", "joint")).strip().lower()
    if mode not in {"uniform", "align", "diversity", "joint"}:
        raise ValueError(
            "method_config.mode 只能是 uniform/align/diversity/joint。"
        )

    rank = method.get("subspace_rank", 64)
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        raise ValueError("method_config.subspace_rank 必须是正整数。")

    for key in ("lambda_div", "lambda_align"):
        value = _finite_float(local.get(key, 0.1), f"method_config.local.{key}")
        if value < 0:
            raise ValueError(f"method_config.local.{key} 不能小于 0。")

    target = _finite_float(
        local.get("diversity_target_overlap", 0.25),
        "method_config.local.diversity_target_overlap",
    )
    if not 0.0 <= target <= 1.0:
        raise ValueError("diversity_target_overlap 必须位于 [0, 1]。")

    interval = local.get("geometry_interval", 10)
    if isinstance(interval, bool) or not isinstance(interval, int) or interval <= 0:
        raise ValueError("geometry_interval 必须是正整数。")

    beta = _finite_float(server.get("align_beta", 1.0), "server.align_beta")
    temperature = _finite_float(
        server.get("temperature", 1.0),
        "server.temperature",
    )
    if beta < 0:
        raise ValueError("server.align_beta 不能小于 0。")
    if temperature <= 0:
        raise ValueError("server.temperature 必须大于 0。")


def _read_settings(cfg: Any) -> Dict[str, Any]:
    mode = str(_get_path(cfg, "method_config.mode", "joint")).strip().lower()
    rank = _get_path(cfg, "method_config.subspace_rank", 64)
    num_experts = _get_path(cfg, "num_experts", 4)

    lambda_div = _finite_float(
        _get_path(cfg, "method_config.local.lambda_div", 0.1),
        "method_config.local.lambda_div",
    )
    lambda_align = _finite_float(
        _get_path(cfg, "method_config.local.lambda_align", 0.1),
        "method_config.local.lambda_align",
    )
    target_overlap = _finite_float(
        _get_path(cfg, "method_config.local.diversity_target_overlap", 0.25),
        "method_config.local.diversity_target_overlap",
    )
    interval = _get_path(cfg, "method_config.local.geometry_interval", 10)
    beta = _finite_float(
        _get_path(cfg, "method_config.server.align_beta", 1.0),
        "method_config.server.align_beta",
    )
    temperature = _finite_float(
        _get_path(cfg, "method_config.server.temperature", 1.0),
        "method_config.server.temperature",
    )

    if mode not in {"uniform", "align", "diversity", "joint"}:
        raise ValueError(f"不支持的 Dual Geometry mode：{mode!r}")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        raise ValueError("method_config.subspace_rank 必须是正整数。")
    if (
        isinstance(num_experts, bool)
        or not isinstance(num_experts, int)
        or num_experts < 2
    ):
        raise ValueError("Dual Geometry v2 要求 num_experts 至少为 2。")
    if lambda_div < 0 or lambda_align < 0:
        raise ValueError("本地几何损失系数不能小于 0。")
    if not 0.0 <= target_overlap <= 1.0:
        raise ValueError("diversity_target_overlap 必须位于 [0, 1]。")
    if isinstance(interval, bool) or not isinstance(interval, int) or interval <= 0:
        raise ValueError("geometry_interval 必须是正整数。")
    if beta < 0 or temperature <= 0:
        raise ValueError("server.align_beta 必须非负且 temperature 必须为正。")

    if mode == "uniform":
        lambda_div = 0.0
        lambda_align = 0.0
    elif mode == "align":
        lambda_div = 0.0
    elif mode == "diversity":
        lambda_align = 0.0

    return {
        "mode": mode,
        "subspace_rank": int(rank),
        "num_experts": int(num_experts),
        "lambda_div": lambda_div,
        "lambda_align": lambda_align,
        "diversity_target_overlap": target_overlap,
        "geometry_interval": int(interval),
        "align_beta": beta,
        "temperature": temperature,
        "use_server_consensus": mode in {"align", "joint"},
    }


def _differentiable_right_subspace(
    weight: torch.Tensor,
    rank: int,
    parameter_name: str,
) -> torch.Tensor:
    """Top-r right singular subspace; retains the autograd graph."""
    dual_v1._validate_fc1_weight(weight, rank, parameter_name)
    if not bool(torch.isfinite(weight.detach()).all().item()):
        raise ValueError(f"{parameter_name} 包含 NaN 或 Inf。")

    # SVD backward is more reliable in fp32 than in mixed-precision dtypes.
    work = weight.float()
    _, _, vh = torch.linalg.svd(work, full_matrices=False)
    return vh[:rank, :].transpose(0, 1).contiguous()


def _subspace_overlap(basis_a: torch.Tensor, basis_b: torch.Tensor) -> torch.Tensor:
    rank = int(basis_a.shape[1])
    cross = basis_a.transpose(0, 1) @ basis_b
    return cross.square().sum() / float(rank)


def _normalized_chordal_distance(
    basis_a: torch.Tensor,
    basis_b: torch.Tensor,
) -> torch.Tensor:
    """Squared normalized chordal distance on the Grassmann manifold."""
    return (1.0 - _subspace_overlap(basis_a, basis_b)).clamp(min=0.0, max=1.0)


def _softmax_weights(scores: Mapping[int, float]) -> Dict[int, float]:
    if not scores:
        raise ValueError("服务器几何聚合分数不能为空。")
    values = {int(k): float(v) for k, v in scores.items()}
    if any(not math.isfinite(v) for v in values.values()):
        raise ValueError("服务器几何聚合分数包含 NaN 或 Inf。")
    maximum = max(values.values())
    exp_values = {k: math.exp(v - maximum) for k, v in values.items()}
    total = sum(exp_values.values())
    if not math.isfinite(total) or total <= 0:
        raise ValueError("服务器几何权重归一化失败。")
    return {k: v / total for k, v in exp_values.items()}


class DualGeometryClientTrainingStrategy(base.ExpertClientTrainingStrategy):
    """Update experts with task gradients plus periodic Grassmann gradients."""

    def __init__(self, settings: Mapping[str, Any]) -> None:
        self.settings = dict(settings)
        self.layout = None
        self.context = None
        self.expert_optimizer = None
        self.global_bases: Dict[str, torch.Tensor] = {}
        self.fc1_parameters = []
        self.geometry_steps = 0
        self.diversity_loss_sum = 0.0
        self.alignment_loss_sum = 0.0
        self.geometry_grad_norm_sum = 0.0

    @property
    def strategy_name(self) -> str:
        return "DualGeometryV2ClientTrainingStrategy"

    @property
    def includes_expert_parameters_in_model_delta(self) -> bool:
        # The expert optimizer updates local expert parameters in-place;
        # base.py must include those expert deltas in ClientUpdate.model_delta.
        return True

    @property
    def handles_expert_grad_clip(self) -> bool:
        # When geometric gradients are active, clip expert gradients after
        # adding them. Otherwise preserve base.py's original whole-model clip.
        return bool(
            self.settings["lambda_div"] > 0.0
            or self.settings["lambda_align"] > 0.0
        )

    def on_train_start(self, context: base.ExpertClientTrainContext) -> None:
        self.context = context
        self.geometry_steps = 0
        self.diversity_loss_sum = 0.0
        self.alignment_loss_sum = 0.0
        self.geometry_grad_norm_sum = 0.0
        self.global_bases.clear()
        self.layout = dual_v1._build_parameter_layout(
            context.optimization_groups,
            expected_num_experts=self.settings["num_experts"],
        )
        self.expert_optimizer = base.build_optimizer(
            model=context.model,
            cfg=context.cfg,
            param_names=context.optimization_groups.expert_parameter_names,
        )

        parameter_map = dict(context.model.named_parameters())
        self.fc1_parameters = [
            parameter_map[name]
            for layer in self.layout.fc1_names_by_layer_and_id.values()
            for name in layer.values()
        ]

        if self.settings["lambda_align"] > 0.0:
            for layer in sorted(self.layout.fc1_names_by_layer_and_id):
                for expert_id, name in sorted(
                    self.layout.fc1_names_by_layer_and_id[layer].items()
                ):
                    global_weight = context.global_state.get(name)
                    if global_weight is None:
                        raise KeyError(f"全局状态中缺少专家参数：{name}")
                    basis = dual_v1.extract_right_singular_subspace(
                        weight=global_weight,
                        rank=self.settings["subspace_rank"],
                        parameter_name=name,
                    )
                    self.global_bases[name] = basis.to(
                        device=context.device,
                        dtype=torch.float32,
                    )

    def _compute_geometry_losses(self):
        assert self.context is not None
        assert self.layout is not None

        parameter_map = dict(self.context.model.named_parameters())
        rank = self.settings["subspace_rank"]
        diversity_terms = []
        alignment_terms = []

        for layer in sorted(self.layout.fc1_names_by_layer_and_id):
            bases: Dict[int, torch.Tensor] = {}
            for expert_id, name in sorted(
                self.layout.fc1_names_by_layer_and_id[layer].items()
            ):
                basis = _differentiable_right_subspace(
                    parameter_map[name],
                    rank=rank,
                    parameter_name=name,
                )
                bases[expert_id] = basis
                if self.settings["lambda_align"] > 0.0:
                    reference = self.global_bases[name]
                    alignment_terms.append(
                        _normalized_chordal_distance(basis, reference)
                    )

            if self.settings["lambda_div"] > 0.0:
                expert_ids = sorted(bases)
                for index, left_id in enumerate(expert_ids):
                    for right_id in expert_ids[index + 1:]:
                        overlap = _subspace_overlap(
                            bases[left_id],
                            bases[right_id],
                        )
                        excess = torch.relu(
                            overlap - self.settings["diversity_target_overlap"]
                        )
                        diversity_terms.append(excess.square())

        zero = self.fc1_parameters[0].new_zeros(())
        diversity_loss = (
            torch.stack(diversity_terms).mean()
            if diversity_terms else zero
        )
        alignment_loss = (
            torch.stack(alignment_terms).mean()
            if alignment_terms else zero
        )
        return diversity_loss, alignment_loss

    def step(self, context: base.ExpertClientBatchContext) -> None:
        if self.expert_optimizer is None:
            raise RuntimeError("Dual Geometry 本地优化器尚未初始化。")

        active_geometry = (
            self.settings["lambda_div"] > 0.0
            or self.settings["lambda_align"] > 0.0
        )
        interval = self.settings["geometry_interval"]

        if active_geometry and context.local_step % interval == 0:
            diversity_loss, alignment_loss = self._compute_geometry_losses()
            geometry_loss = (
                self.settings["lambda_div"] * diversity_loss
                + self.settings["lambda_align"] * alignment_loss
            )

            if not bool(torch.isfinite(geometry_loss.detach()).item()):
                raise FloatingPointError("Dual Geometry 本地几何损失出现 NaN/Inf。")

            if geometry_loss.requires_grad:
                gradients = torch.autograd.grad(
                    geometry_loss,
                    self.fc1_parameters,
                    allow_unused=True,
                    retain_graph=False,
                    create_graph=False,
                )
                squared_norm = 0.0
                with torch.no_grad():
                    for parameter, gradient in zip(
                        self.fc1_parameters,
                        gradients,
                    ):
                        if gradient is None:
                            continue
                        if not bool(torch.isfinite(gradient).all().item()):
                            raise FloatingPointError(
                                "Dual Geometry 本地几何梯度出现 NaN/Inf。"
                            )
                        squared_norm += float(gradient.float().square().sum().item())
                        if parameter.grad is None:
                            parameter.grad = gradient.detach().clone()
                        else:
                            parameter.grad.add_(gradient.detach())

                self.geometry_grad_norm_sum += math.sqrt(max(0.0, squared_norm))

            self.geometry_steps += 1
            self.diversity_loss_sum += float(diversity_loss.detach().item())
            self.alignment_loss_sum += float(alignment_loss.detach().item())

        grad_clip = context.train_context.non_expert_grad_clip
        if self.handles_expert_grad_clip and grad_clip is not None and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                list(context.train_context.expert_parameters.values()),
                max_norm=float(grad_clip),
            )

        # base.py clears model gradients before each batch. This optimizer
        # therefore consumes the current batch's task + geometric gradients.
        self.expert_optimizer.step()

    def on_train_end(
        self,
        context: base.ExpertClientTrainContext,
    ) -> Mapping[str, Any]:
        self.context = None
        self.expert_optimizer = None
        self.fc1_parameters.clear()
        self.global_bases.clear()
        denominator = max(1, self.geometry_steps)
        return {
            "dual_geometry_v2_training": {
                "mode": self.settings["mode"],
                "geometry_steps": int(self.geometry_steps),
                "mean_diversity_loss": self.diversity_loss_sum / denominator,
                "mean_alignment_loss": self.alignment_loss_sum / denominator,
                "mean_geometry_grad_norm": (
                    self.geometry_grad_norm_sum / denominator
                ),
            }
        }


def build_client_training_strategy(
    cfg: Any,
    client_id: int,
) -> base.ExpertClientTrainingStrategy:
    _ = client_id
    return DualGeometryClientTrainingStrategy(_read_settings(cfg))


def collect_dual_geometry_evidence(
    model: nn.Module,
    evidence_loader: Any,
    criterion: nn.Module,
    device: torch.device,
    cfg: Any,
) -> Mapping[str, Any]:
    """Upload post-local-training fc1 subspaces only when server consensus is on."""
    _ = evidence_loader, criterion, device
    settings = _read_settings(cfg)
    if not settings["use_server_consensus"]:
        return {}

    optimization_groups = base.build_federated_optimization_groups(
        model=model,
        expected_num_experts=settings["num_experts"],
        strict=True,
    )
    layout = dual_v1._build_parameter_layout(
        optimization_groups,
        expected_num_experts=settings["num_experts"],
    )
    state = model.state_dict()
    subspaces: Dict[str, torch.Tensor] = {}

    for layer in sorted(layout.fc1_names_by_layer_and_id):
        for expert_id, name in sorted(
            layout.fc1_names_by_layer_and_id[layer].items()
        ):
            weight = state.get(name)
            if weight is None:
                raise KeyError(f"本地模型 state_dict 中缺少专家参数：{name}")
            subspaces[name] = dual_v1.extract_right_singular_subspace(
                weight=weight,
                rank=settings["subspace_rank"],
                parameter_name=name,
            )

    return {
        EVIDENCE_KEY: {
            "version": EVIDENCE_VERSION,
            "subspaces": subspaces,
        }
    }


class DualGeometryV2ExpertAggregator(base.Aggregator):
    """Use Grassmann extrinsic means to guide same-id expert aggregation."""

    def __init__(self, cfg: Any, param_group_name: str = "expert") -> None:
        super().__init__(cfg=cfg, param_group_name=param_group_name)
        if param_group_name != "expert":
            raise ValueError("DualGeometryV2ExpertAggregator 只能聚合 expert 参数。")
        self.settings = _read_settings(cfg)
        self._layout = None

    @property
    def method_name(self) -> str:
        return ALGORITHM_NAME

    def compute_weights(
        self,
        client_updates: Sequence[base.ClientUpdate],
    ) -> Dict[int, float]:
        # aggregate() computes per-(layer, expert) weights; this method is
        # retained for the base Aggregator interface and returns a neutral fallback.
        return base.build_uniform_weights(client_updates)

    def _resolve_layout(self, model: Optional[nn.Module] = None):
        if self._layout is not None:
            return self._layout

        if model is not None:
            groups = base.build_federated_optimization_groups(
                model=model,
                expected_num_experts=self.settings["num_experts"],
                strict=True,
            )
        elif (
            self.method_context is not None
            and self.method_context.optimization_groups is not None
        ):
            groups = self.method_context.optimization_groups
        elif (
            self.method_context is not None
            and self.method_context.global_model is not None
        ):
            groups = base.build_federated_optimization_groups(
                model=self.method_context.global_model,
                expected_num_experts=self.settings["num_experts"],
                strict=True,
            )
        else:
            raise RuntimeError("无法解析 Dual Geometry v2 的专家参数布局。")

        self._layout = dual_v1._build_parameter_layout(
            groups,
            expected_num_experts=self.settings["num_experts"],
        )
        return self._layout

    def initialize_model(self, model: nn.Module) -> None:
        layout = self._resolve_layout(model)
        state = model.state_dict()
        for layer in sorted(layout.fc1_names_by_layer_and_id):
            for name in layout.fc1_names_by_layer_and_id[layer].values():
                weight = state.get(name)
                if weight is None:
                    raise KeyError(f"全局模型缺少专家参数：{name}")
                dual_v1._validate_fc1_weight(
                    weight,
                    self.settings["subspace_rank"],
                    name,
                )

    def _collect_client_subspaces(
        self,
        client_updates: Sequence[base.ClientUpdate],
        layout: Any,
        global_state: Mapping[str, torch.Tensor],
    ) -> Dict[int, Dict[str, torch.Tensor]]:
        expected_names = {
            name
            for layer in layout.fc1_names_by_layer_and_id.values()
            for name in layer.values()
        }
        result: Dict[int, Dict[str, torch.Tensor]] = {}

        for update in client_updates:
            client_id = int(update.client_id)
            evidence = update.extra.get(EVIDENCE_KEY)
            if not isinstance(evidence, Mapping):
                raise ValueError(
                    f"客户端 {client_id} 缺少 {EVIDENCE_KEY} 子空间证据。"
                )
            if evidence.get("version") != EVIDENCE_VERSION:
                raise ValueError(
                    f"客户端 {client_id} 的子空间证据版本不正确。"
                )
            raw_subspaces = evidence.get("subspaces")
            if not isinstance(raw_subspaces, Mapping):
                raise TypeError(
                    f"客户端 {client_id} 的 subspaces 必须是 Mapping。"
                )
            if set(raw_subspaces) != expected_names:
                raise ValueError(
                    f"客户端 {client_id} 上传的专家子空间名称集合不完整。"
                )

            client_bases = {}
            for name in sorted(expected_names):
                global_weight = global_state.get(name)
                if global_weight is None:
                    raise KeyError(f"全局状态缺少专家参数：{name}")
                expected_shape = (
                    int(global_weight.shape[1]),
                    self.settings["subspace_rank"],
                )
                client_bases[name] = dual_v1._validate_uploaded_basis(
                    basis=raw_subspaces[name],
                    expected_shape=expected_shape,
                    client_id=client_id,
                    parameter_name=name,
                )
            result[client_id] = client_bases

        return result

    def _grassmann_extrinsic_mean(
        self,
        bases: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        if not bases:
            raise ValueError("计算 Grassmann 共识中心时没有客户端子空间。")
        rank = self.settings["subspace_rank"]
        dimension = int(bases[0].shape[0])
        projector_mean = torch.zeros(
            (dimension, dimension),
            dtype=torch.float64,
            device="cpu",
        )
        for basis in bases:
            basis64 = basis.to(device="cpu", dtype=torch.float64)
            projector_mean.add_(basis64 @ basis64.transpose(0, 1))
        projector_mean.div_(float(len(bases)))

        _, eigenvectors = torch.linalg.eigh(projector_mean)
        return eigenvectors[:, -rank:].to(dtype=torch.float32).contiguous()

    def aggregate(
        self,
        global_state: Mapping[str, torch.Tensor],
        client_updates: Sequence[base.ClientUpdate],
        param_names: Optional[Sequence[str]] = None,
        base_state: Optional[Mapping[str, torch.Tensor]] = None,
        strict: bool = True,
    ) -> base.AggregationResult:
        self._validate_client_updates(client_updates)
        if not client_updates:
            raise ValueError("client_updates 不能为空。")

        layout = self._resolve_layout()
        expected_names = set(layout.expert_state_names)
        selected_names = expected_names if param_names is None else set(param_names)
        if selected_names != expected_names:
            raise ValueError("服务器传入的 expert 参数集合与模型专家分组不一致。")

        use_consensus = self.settings["use_server_consensus"]
        if use_consensus:
            subspaces_by_client = self._collect_client_subspaces(
                client_updates=client_updates,
                layout=layout,
                global_state=global_state,
            )
        else:
            subspaces_by_client = {}

        client_ids = [int(update.client_id) for update in client_updates]
        weights_by_expert: Dict[Tuple[str, int], Dict[int, float]] = {}
        per_expert_diagnostics: Dict[str, Any] = {}
        all_distances = []

        result_state = base.clone_state_dict(
            global_state if base_state is None else base_state
        )

        for layer in sorted(layout.expert_state_names_by_layer_and_id):
            per_layer = {}
            for expert_id, names in sorted(
                layout.expert_state_names_by_layer_and_id[layer].items()
            ):
                parameter_name = layout.fc1_names_by_layer_and_id[layer][expert_id]

                if use_consensus:
                    client_bases = [
                        subspaces_by_client[client_id][parameter_name]
                        for client_id in client_ids
                    ]
                    center = self._grassmann_extrinsic_mean(client_bases)
                    distances = {
                        client_id: float(
                            _normalized_chordal_distance(
                                subspaces_by_client[client_id][parameter_name],
                                center,
                            ).item()
                        )
                        for client_id in client_ids
                    }
                    scores = {
                        client_id: (
                            -self.settings["align_beta"]
                            * distances[client_id]
                            / self.settings["temperature"]
                        )
                        for client_id in client_ids
                    }
                    expert_weights = _softmax_weights(scores)
                    all_distances.extend(distances.values())
                    per_layer[str(expert_id)] = {
                        "client_weights": {
                            str(client_id): expert_weights[client_id]
                            for client_id in client_ids
                        },
                        "distance_to_consensus": {
                            str(client_id): distances[client_id]
                            for client_id in client_ids
                        },
                    }
                else:
                    expert_weights = base.build_uniform_weights(client_updates)
                    per_layer[str(expert_id)] = {
                        "client_weights": {
                            str(client_id): expert_weights[client_id]
                            for client_id in client_ids
                        },
                        "distance_to_consensus": {},
                    }

                weights_by_expert[(layer, int(expert_id))] = expert_weights
                result_state = base.apply_weighted_delta(
                    global_state=global_state,
                    client_updates=client_updates,
                    weights=expert_weights,
                    param_names=names,
                    base_state=result_state,
                    strict=strict,
                )

            per_expert_diagnostics[layer] = per_layer

        base.validate_state_dict_shapes(
            reference_state=global_state,
            candidate_state=result_state,
            context="dual_geometry_v2 专家聚合结果",
        )
        base.check_finite_state_dict(
            state_dict=result_state,
            param_names=layout.expert_state_names,
        )

        group_count = max(1, len(weights_by_expert))
        mean_client_weights = {
            client_id: sum(
                weights[client_id] for weights in weights_by_expert.values()
            ) / group_count
            for client_id in client_ids
        }

        local_training_metrics = []
        for update in client_updates:
            payload = update.algorithm_payload
            if not isinstance(payload, Mapping):
                continue
            local_metrics = payload.get("dual_geometry_v2_training")
            if isinstance(local_metrics, Mapping):
                local_training_metrics.append(dict(local_metrics))

        diagnostics = {
            "method": self.method_name,
            "mode": self.settings["mode"],
            "param_group": self.param_group_name,
            "num_clients": len(client_updates),
            "num_moe_layers": len(layout.fc1_names_by_layer_and_id),
            "num_experts_per_layer": self.settings["num_experts"],
            "subspace_rank": self.settings["subspace_rank"],
            "local_lambda_div": self.settings["lambda_div"],
            "local_lambda_align": self.settings["lambda_align"],
            "local_geometry_interval": self.settings["geometry_interval"],
            "server_grassmann_consensus": bool(use_consensus),
            "server_align_beta": self.settings["align_beta"],
            "server_temperature": self.settings["temperature"],
            "aggregation": (
                "per_expert_grassmann_consensus_weighted_delta"
                if use_consensus else "per_expert_uniform_delta"
            ),
            "mean_client_distance_to_consensus": (
                sum(all_distances) / len(all_distances)
                if all_distances else 0.0
            ),
            "per_layer_expert": per_expert_diagnostics,
            "client_local_geometry": local_training_metrics,
        }

        return base.AggregationResult(
            new_state_dict=result_state,
            weights=mean_client_weights,
            diagnostics=diagnostics,
        )

    def build_post_aggregate_diagnostics(
        self,
        model: nn.Module,
    ) -> Dict[str, Any]:
        layout = self._resolve_layout(model)
        state = model.state_dict()
        rank = self.settings["subspace_rank"]
        overlaps = []
        distances = []

        for layer in sorted(layout.fc1_names_by_layer_and_id):
            bases = {}
            for expert_id, name in sorted(
                layout.fc1_names_by_layer_and_id[layer].items()
            ):
                bases[expert_id] = dual_v1.extract_right_singular_subspace(
                    weight=state[name],
                    rank=rank,
                    parameter_name=name,
                )
            expert_ids = sorted(bases)
            for index, left_id in enumerate(expert_ids):
                for right_id in expert_ids[index + 1:]:
                    overlap = float(
                        _subspace_overlap(
                            bases[left_id],
                            bases[right_id],
                        ).item()
                    )
                    overlaps.append(overlap)
                    distances.append(1.0 - overlap)

        if not overlaps:
            return {}
        return {
            "post_mean_intra_expert_overlap": sum(overlaps) / len(overlaps),
            "post_mean_intra_expert_chordal_distance": (
                sum(distances) / len(distances)
            ),
            "post_num_intra_expert_pairs": len(overlaps),
        }


def build_expert_aggregator(cfg: Any) -> base.Aggregator:
    return DualGeometryV2ExpertAggregator(cfg=cfg, param_group_name="expert")


def register_method_cli_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dual-mode",
        choices=("uniform", "align", "diversity", "joint"),
        default=None,
    )
    parser.add_argument("--subspace-rank", type=int, default=None)
    parser.add_argument("--lambda-div", type=float, default=None)
    parser.add_argument("--lambda-align", type=float, default=None)
    parser.add_argument("--diversity-target-overlap", type=float, default=None)
    parser.add_argument("--geometry-interval", type=int, default=None)
    parser.add_argument("--server-align-beta", type=float, default=None)
    parser.add_argument("--server-temperature", type=float, default=None)


def build_method_cli_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    method: Dict[str, Any] = {}
    local: Dict[str, Any] = {}
    server: Dict[str, Any] = {}

    if args.dual_mode is not None:
        method["mode"] = args.dual_mode
    if args.subspace_rank is not None:
        method["subspace_rank"] = args.subspace_rank
    if args.lambda_div is not None:
        local["lambda_div"] = args.lambda_div
    if args.lambda_align is not None:
        local["lambda_align"] = args.lambda_align
    if args.diversity_target_overlap is not None:
        local["diversity_target_overlap"] = args.diversity_target_overlap
    if args.geometry_interval is not None:
        local["geometry_interval"] = args.geometry_interval
    if args.server_align_beta is not None:
        server["align_beta"] = args.server_align_beta
    if args.server_temperature is not None:
        server["temperature"] = args.server_temperature

    if local:
        method["local"] = local
    if server:
        method["server"] = server
    return {"method_config": method} if method else {}


def main(model_builder: Optional[base.ModelBuilder] = None) -> int:
    return base.main(
        expert_aggregator_builder=build_expert_aggregator,
        embedded_method_config=EMBEDDED_METHOD_CONFIG,
        expert_method_name=ALGORITHM_NAME,
        method_config_defaults=METHOD_CONFIG_DEFAULTS,
        method_config_validator=validate_method_config,
        expert_evidence_collector=collect_dual_geometry_evidence,
        method_cli_argument_registrar=register_method_cli_arguments,
        method_cli_overrides_builder=build_method_cli_overrides,
        expert_client_training_strategy_builder=build_client_training_strategy,
        model_builder=model_builder,
    )


if __name__ == "__main__":
    raise SystemExit(main())
