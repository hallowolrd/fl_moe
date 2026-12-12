"""Activation-guided Conflict-Resolved expert Aggregation (ACRAFT).

本文件只包含专家聚合策略与可执行入口；公共实验流程（配置、数据划分、
客户端本地训练、服务端协调、日志与结果落盘）仍由 base.py 负责。

与 CRAFT 的关系
---------------
CRAFT 把聚合写成"以参考方向为锚点的无冲突投影"：

    g = g_hat + U^T (rho - U g_hat)

其中
    U     : 第 i 行是客户端 i 归一化后的更新方向 u_i = g_i / (||g_i|| + eps)
    rho   : 每个客户端应当获得的正对齐目标，rho_i > 0
    g_hat : 参考方向，取上一轮全局更新方向的归一化结果

原论文把 rho 取成客户端的样本量占比。本实现把它换成"客户端对该专家的实际
使用量"：

    rho_i^{q,e} 正比于 客户端 i 在 MoE 层 q 上分配给专家 e 的 Token 数

改动只有一处，但含义变了：样本量回答"这个客户端有多少数据"，使用量回答
"这个客户端到底多依赖这个专家"。在 MoE 里后者才是决定"谁的方向不能被破坏"
的量——从未把 Token 路由到专家 e 的客户端，对 e 的参数没有任何梯度，它对 e 的
参数差分恰好是 0，不应该分到正的对齐目标；重度使用 e 的客户端才应该在投影里
占主导。

步长尺度
--------
CRAFT 的输出是单位尺度的方向，需要服务端学习率；本项目的聚合结果直接加到
参数上（new_state = global + delta），没有这一层。因此这里用范数匹配把位移
缩放到与 FedAvg 相同的量级：

    eta  = || sum_i w_i delta_i || / || g ||,      delta_block = -eta * g

正缩放不改变 <g_i, g> 的符号，所以无冲突性完全保留，同时少一个需要手调的超参。
eta 额外被 eta_max 截断，避免参考方向与当前约束几乎正交时位移爆炸。

符号约定（容易踩坑，单独说明）
------------------------------
    base.py 里  delta_i = local_i - global = -g_i，其中 g_i = global - local_i 是
    客户端 i 的下降方向（论文里的 g_i^t = theta^t - theta_i^{t,K}）。
    所以本实现内部先取 g_i = -delta_i 做投影，得到全局下降方向 g，
    最后再按 theta_new = theta - eta * g 写回参数。
"""

from __future__ import annotations

# 先导入 base，让 base.py 在 torch 初始化 CUDA 之前写好确定性环境变量。
import base

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch


ALGORITHM_NAME = "acraft"

Aggregator = base.Aggregator
ClientUpdate = base.ClientUpdate
AggregationResult = base.AggregationResult


# ============================================================================
# 1. 方法配置
# ============================================================================

GROUP_MODES: Tuple[str, ...] = ("tensor", "module", "expert")
TARGET_SOURCES: Tuple[str, ...] = ("activation", "samples", "uniform")
MOE_STAT_KEYS: Tuple[str, ...] = (
    "tokens_per_expert",
    "processed_tokens_per_expert",
    "router_prob_sum",
)
ETA_MODES: Tuple[str, ...] = ("norm_match", "fixed", "absolute")
SOLVERS: Tuple[str, ...] = ("gram", "pinv")
NORM_MATCH_WEIGHT_SOURCES: Tuple[str, ...] = ("uniform", "samples")
NORM_MATCH_SCOPES: Tuple[str, ...] = ("all", "active")
COMPUTE_DEVICES: Tuple[str, ...] = ("auto", "cpu", "cuda")
AGGREGATION_MODES: Tuple[str, ...] = ("craft", "fedavg")


DEFAULT_METHOD_CONFIG: Dict[str, Any] = {
    # 冲突消解的分组粒度。
    #   tensor : 每个专家的每个参数张量一组（对应论文的 layer-wise，Q 最大）
    #   expert : 每个专家的全部参数拉直成一组（Q = 专家实例数）
    "group_mode": "tensor",
    # 对齐目标 rho 的来源。
    #   activation : 该客户端在该层分配给该专家的 Token 占比（本实现的改进点）
    #   samples    : 样本量占比（复现原论文 CRAFT 的默认设置）
    #   uniform    : 均匀目标，每个活跃客户端相同
    "target_source": "activation",
    # 读取 moe_stats 里的哪个统计量作为使用量。
    "moe_stat_key": "tokens_per_expert",
    # 使用量低于该阈值的客户端不参与该专家的对齐约束。
    "activation_floor": 0.0,
    # 参数差分范数低于该阈值的客户端不参与该块的对齐约束。
    "active_norm_tau": 0.0,
    # 方向归一化 U(v) = v / (||v|| + eps) 里的 eps。
    "alignment_eps": 1e-12,
    # 服务端步长的确定方式。
    "eta_mode": "norm_match",
    # eta_mode = fixed 时使用的固定步长。
    "eta_fixed": 1.0,
    # eta_mode = absolute 时的目标位移（等价论文的服务端学习率 η_g）。
    # 论文用 η_g = 0.1：每个参数组的方向是单位尺度，位移就是 0.1。
    "target_step": 0.1,
    # norm_match 步长的上界。
    "eta_max": 10.0,
    # 参考方向的记忆长度：1.0 表示只用上一轮（论文默认），
    # 0.0 表示退化成零参考（等价于 ConFIG），中间值表示指数滑动平均。
    "reference_decay": 1.0,
    # 伪逆求解方式。
    #   gram : 用 U U^T 的伪逆（m x m），当 d >> m 时快得多
    #   pinv : 直接对 m x d 的 U 做伪逆，作为数值对照
    "solver": "gram",
    # 范数匹配时用来定义"目标位移"的权重来源。
    "norm_match_weights": "uniform",
    # 专家步长放大倍数（等价于只作用于专家参数的服务端学习率 η_g）。
    # 稀疏路由下专家每参数位移只有非专家的 1/40，=1 时专家几乎不动。
    "eta_scale": 1.0,
    # 聚合模式：craft=无冲突投影；fedavg=加权平均位移按 eta_scale 放大（对照实验）。
    "mode": "craft",
    # 范数匹配时分母取哪些客户端。
    #   all    : 全体参与客户端（等价 FedAvg 的稀释，专家只被少数客户端更新时会变小）
    #   active : 只取真正更新了该块的客户端并重新归一化（专家级参与度归一化）
    "norm_match_scope": "all",
    # 逐块投影（Gram 矩阵 + 伪逆 + 向量运算）在哪个设备上算。
    #   auto : 有 CUDA 就用 CUDA（CPU 饱和时差别极大）
    #   cpu  : 强制 CPU
    "compute_device": "auto",
    # 每轮往日志里打一行聚合诊断，方便短跑筛选时直接看冲突率变化。
    "log_diagnostics": True,
}


EMBEDDED_METHOD_CONFIG = {
    "agg": {
        "non_expert": {"method": "uniform"},
        "expert": {"method": ALGORITHM_NAME},
    },
}


_CLI_ARGUMENT_TO_METHOD_CONFIG: Dict[str, str] = {
    "acraft_group_mode": "group_mode",
    "acraft_target_source": "target_source",
    "acraft_moe_stat_key": "moe_stat_key",
    "acraft_activation_floor": "activation_floor",
    "acraft_active_norm_tau": "active_norm_tau",
    "acraft_alignment_eps": "alignment_eps",
    "acraft_eta_mode": "eta_mode",
    "acraft_eta_fixed": "eta_fixed",
    "acraft_target_step": "target_step",
    "acraft_eta_max": "eta_max",
    "acraft_reference_decay": "reference_decay",
    "acraft_solver": "solver",
    "acraft_norm_match_weights": "norm_match_weights",
    "acraft_norm_match_scope": "norm_match_scope",
    "acraft_eta_scale": "eta_scale",
    "acraft_mode": "mode",
    "acraft_compute_device": "compute_device",
}


def _method_config_value(cfg: Any, key: str) -> Any:
    """读取 method_config.<key>，缺失时回落到本文件的默认值。"""
    default = DEFAULT_METHOD_CONFIG[key]
    if cfg is None:
        return default
    return base._cfg_get(cfg, f"method_config.{key}", default)


def _as_method_config_mapping(cfg: Any) -> Dict[str, Any]:
    """把 cfg.method_config 统一成普通 dict。"""
    raw = base._cfg_get(cfg, "method_config", {})
    if hasattr(raw, "to_dict"):
        raw = raw.to_dict()
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise base.ConfigError("method_config 必须是 dict。")
    return dict(raw)


def _validate_method_config(cfg: Any) -> None:
    """校验 ACRAFT 的方法专属配置。"""

    def require_choice(key: str, allowed: Sequence[str]) -> str:
        value = _method_config_value(cfg, key)
        text = str(value).strip().lower()
        if text not in allowed:
            raise base.ConfigError(
                f"method_config.{key} 必须是 {list(allowed)} 之一，当前值：{value!r}。"
            )
        return text

    def require_float(key: str, minimum: float, maximum: Optional[float] = None) -> float:
        value = _method_config_value(cfg, key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise base.ConfigError(
                f"method_config.{key} 必须是数值，当前值：{value!r}。"
            )
        numeric = float(value)
        if numeric < minimum:
            raise base.ConfigError(
                f"method_config.{key} 必须 >= {minimum}，当前值：{numeric}。"
            )
        if maximum is not None and numeric > maximum:
            raise base.ConfigError(
                f"method_config.{key} 必须 <= {maximum}，当前值：{numeric}。"
            )
        return numeric

    require_choice("group_mode", GROUP_MODES)
    require_choice("target_source", TARGET_SOURCES)
    require_choice("moe_stat_key", MOE_STAT_KEYS)
    require_choice("eta_mode", ETA_MODES)
    require_choice("solver", SOLVERS)
    require_choice("norm_match_weights", NORM_MATCH_WEIGHT_SOURCES)
    require_choice("norm_match_scope", NORM_MATCH_SCOPES)
    require_choice("mode", AGGREGATION_MODES)
    require_choice("compute_device", COMPUTE_DEVICES)

    # eps 必须严格为正，否则 U(v) 在零向量上会产生 0/0。
    eps = require_float("alignment_eps", 0.0)
    if eps <= 0.0:
        raise base.ConfigError(
            f"method_config.alignment_eps 必须 > 0，当前值：{eps}。"
        )
    eta_scale = require_float("eta_scale", 0.0)
    if eta_scale <= 0.0:
        raise base.ConfigError(
            f"method_config.eta_scale 必须 > 0，当前值：{eta_scale}。"
        )
    require_float("activation_floor", 0.0)
    require_float("active_norm_tau", 0.0)
    require_float("eta_fixed", 0.0)
    target_step = require_float("target_step", 0.0)
    if target_step <= 0.0:
        raise base.ConfigError(
            f"method_config.target_step 必须 > 0，当前值：{target_step}。"
        )
    eta_max = require_float("eta_max", 0.0)
    if eta_max <= 0.0:
        raise base.ConfigError(
            f"method_config.eta_max 必须 > 0，当前值：{eta_max}。"
        )
    require_float("reference_decay", 0.0, 1.0)

    floor = float(_method_config_value(cfg, "activation_floor"))
    if floor >= 1.0:
        raise base.ConfigError(
            "method_config.activation_floor 必须 < 1，否则所有客户端都会被排除。"
            f"当前值：{floor}。"
        )


def _register_cli_arguments(parser: Any) -> None:
    """注册 ACRAFT 专属命令行参数。"""
    group = parser.add_argument_group("ACRAFT 专家聚合")
    group.add_argument(
        "--acraft-group-mode",
        dest="acraft_group_mode",
        choices=GROUP_MODES,
        default=None,
        help="冲突消解分组：tensor=每个参数张量一组，module=每个FC层(weight+bias)一组（论文默认），expert=每个专家整体一组。",
    )
    group.add_argument(
        "--acraft-target-source",
        dest="acraft_target_source",
        choices=TARGET_SOURCES,
        default=None,
        help="对齐目标来源：activation=专家使用量，samples=样本量占比，uniform=均匀。",
    )
    group.add_argument(
        "--acraft-moe-stat-key",
        dest="acraft_moe_stat_key",
        choices=MOE_STAT_KEYS,
        default=None,
        help="读取 moe_stats 里的哪个统计量作为专家使用量。",
    )
    group.add_argument(
        "--acraft-activation-floor",
        dest="acraft_activation_floor",
        type=float,
        default=None,
        help="使用量低于该值的客户端不参与该专家的对齐约束。",
    )
    group.add_argument(
        "--acraft-active-norm-tau",
        dest="acraft_active_norm_tau",
        type=float,
        default=None,
        help="参数差分范数低于该值的客户端不参与该块的对齐约束。",
    )
    group.add_argument(
        "--acraft-alignment-eps",
        dest="acraft_alignment_eps",
        type=float,
        default=None,
        help="方向归一化时使用的 eps。",
    )
    group.add_argument(
        "--acraft-eta-mode",
        dest="acraft_eta_mode",
        choices=ETA_MODES,
        default=None,
        help="步长模式：norm_match=与 FedAvg 位移范数匹配，absolute=固定位移（论文 η_g），fixed=固定倍率。",
    )
    group.add_argument(
        "--acraft-eta-fixed",
        dest="acraft_eta_fixed",
        type=float,
        default=None,
        help="eta_mode=fixed 时使用的步长。",
    )
    group.add_argument(
        "--acraft-target-step",
        dest="acraft_target_step",
        type=float,
        default=None,
        help="eta_mode=absolute 时的目标位移，等价论文的服务端学习率 η_g（论文用 0.1）。",
    )
    group.add_argument(
        "--acraft-eta-max",
        dest="acraft_eta_max",
        type=float,
        default=None,
        help="norm_match 步长的上界。",
    )
    group.add_argument(
        "--acraft-reference-decay",
        dest="acraft_reference_decay",
        type=float,
        default=None,
        help="参考方向记忆长度：1.0 只用上一轮，0.0 退化为零参考。",
    )
    group.add_argument(
        "--acraft-solver",
        dest="acraft_solver",
        choices=SOLVERS,
        default=None,
        help="伪逆求解方式：gram=用 U U^T 的伪逆，pinv=直接对 U 求伪逆。",
    )
    group.add_argument(
        "--acraft-norm-match-weights",
        dest="acraft_norm_match_weights",
        choices=NORM_MATCH_WEIGHT_SOURCES,
        default=None,
        help="范数匹配时目标位移的权重来源。",
    )
    group.add_argument(
        "--acraft-compute-device",
        dest="acraft_compute_device",
        choices=COMPUTE_DEVICES,
        default=None,
        help="逐块投影的计算设备：auto=有 CUDA 就用 CUDA，cpu=强制 CPU。",
    )
    group.add_argument(
        "--acraft-eta-scale",
        dest="acraft_eta_scale",
        type=float,
        default=None,
        help="专家步长放大倍数（只作用于专家参数的服务端学习率）。",
    )
    group.add_argument(
        "--acraft-mode",
        dest="acraft_mode",
        choices=AGGREGATION_MODES,
        default=None,
        help="聚合模式：craft=无冲突投影，fedavg=加权平均位移放大（对照用）。",
    )
    group.add_argument(
        "--acraft-norm-match-scope",
        dest="acraft_norm_match_scope",
        choices=NORM_MATCH_SCOPES,
        default=None,
        help="范数匹配的分母：all=全体参与客户端（FedAvg 口径，含稀释），active=只取更新过该块的客户端并重新归一化。",
    )


def _build_cli_overrides(args: Any) -> Dict[str, Any]:
    """把 ACRAFT 命令行参数转换成 method_config 覆盖项。"""
    overrides: Dict[str, Any] = {}
    for argument_name, config_key in _CLI_ARGUMENT_TO_METHOD_CONFIG.items():
        value = getattr(args, argument_name, None)
        if value is None:
            continue
        overrides[config_key] = value
    return {"method_config": overrides} if overrides else {}


# ============================================================================
# 2. 参数块
# ============================================================================

@dataclass(frozen=True)
class _ParamBlock:
    """一个独立的冲突消解子问题。"""

    key: Tuple[str, int, str]
    moe_layer: str
    expert_id: int
    names: Tuple[str, ...]


def _build_blocks(
    param_names: Iterable[str],
    group_mode: str,
) -> List[_ParamBlock]:
    """把专家参数名划分成冲突消解子问题。

    group_mode = "tensor":
        blocks.0.mlp.experts.expert_1.fc1.weight -> (blocks.0.mlp, 1, "fc1.weight")
        blocks.0.mlp.experts.expert_1.fc1.bias   -> (blocks.0.mlp, 1, "fc1.bias")
    group_mode = "module":
        blocks.0.mlp.experts.expert_1.fc1.*      -> (blocks.0.mlp, 1, "fc1")
    group_mode = "expert":
        blocks.0.mlp.experts.expert_1.*          -> (blocks.0.mlp, 1, "<expert>")

    说明：
        论文 Algorithm 1 的分组规则是"每个可训练的全连接/卷积层定义一组，
        组内包含该层的 weight 和 bias"，对应 group_mode="module"。
        tensor 模式把 weight 和 bias 拆开，会把 bias 这种小范数向量归一化后
        抬到与 weight 同为一条约束，属于更激进的变体。
    """
    grouped: Dict[Tuple[str, int, str], List[str]] = {}

    for name in param_names:
        moe_layer = base.get_moe_layer_from_name(name)
        expert_id = base.get_expert_id_from_name(name)
        if moe_layer is None or expert_id is None:
            raise ValueError(
                f"ACRAFT 只聚合专家参数，无法识别专家归属：{name!r}"
            )
        if group_mode == "expert":
            tensor_suffix = "<expert>"
        elif group_mode == "module":
            # 去掉最后一段（weight / bias），得到模块路径。
            tensor_suffix = ".".join(name.split(".")[-2:-1])
        else:
            tensor_suffix = ".".join(name.split(".")[-2:])
        key = (str(moe_layer), int(expert_id), tensor_suffix)
        grouped.setdefault(key, []).append(str(name))

    blocks = [
        _ParamBlock(
            key=key,
            moe_layer=key[0],
            expert_id=key[1],
            names=tuple(grouped[key]),
        )
        for key in sorted(grouped)
    ]
    if not blocks:
        raise ValueError("ACRAFT 没有找到任何专家参数块。")
    return blocks


# ============================================================================
# 3. 聚合器
# ============================================================================

class ACRAFTAggregator(Aggregator):
    """
    激活量引导的冲突消解专家聚合器。

    权重规则：
        本方法不做"线性加权求和"，因此不存在传统意义的聚合权重。
        返回的 weights 只用于记录"范数匹配时采用的目标位移权重"。

    聚合公式（逐参数块）：
        g_i       = theta_global - theta_i        （客户端 i 的下降方向）
        u_i       = g_i / (||g_i|| + eps)
        g         = g_hat + U^T (rho - U g_hat)   （以 g_hat 为锚点的最小修正）
        theta_new = theta_global - eta * g
        eta       = ||sum_i w_i delta_i|| / ||g||  （范数匹配，可被 eta_max 截断）

    对齐目标：
        rho_i 正比于 客户端 i 在对应 MoE 层分配给该专家的 Token 数
    """

    def __init__(
        self,
        cfg: Any,
        param_group_name: str = "expert",
    ) -> None:
        super().__init__(cfg=cfg, param_group_name=param_group_name)

        self.group_mode = str(_method_config_value(cfg, "group_mode")).strip().lower()
        self.target_source = str(
            _method_config_value(cfg, "target_source")
        ).strip().lower()
        self.moe_stat_key = str(
            _method_config_value(cfg, "moe_stat_key")
        ).strip().lower()
        self.activation_floor = float(_method_config_value(cfg, "activation_floor"))
        self.active_norm_tau = float(_method_config_value(cfg, "active_norm_tau"))
        self.alignment_eps = float(_method_config_value(cfg, "alignment_eps"))
        self.eta_mode = str(_method_config_value(cfg, "eta_mode")).strip().lower()
        self.eta_fixed = float(_method_config_value(cfg, "eta_fixed"))
        self.target_step = float(_method_config_value(cfg, "target_step"))
        self.eta_max = float(_method_config_value(cfg, "eta_max"))
        self.reference_decay = float(_method_config_value(cfg, "reference_decay"))
        self.solver = str(_method_config_value(cfg, "solver")).strip().lower()
        self.norm_match_weights = str(
            _method_config_value(cfg, "norm_match_weights")
        ).strip().lower()
        self.norm_match_scope = str(
            _method_config_value(cfg, "norm_match_scope")
        ).strip().lower()
        self.compute_device_option = str(
            _method_config_value(cfg, "compute_device")
        ).strip().lower()
        self.log_diagnostics = bool(_method_config_value(cfg, "log_diagnostics"))
        self.eta_scale = float(_method_config_value(cfg, "eta_scale"))
        self.mode = str(_method_config_value(cfg, "mode")).strip().lower()
        # 逐块投影只在服务端做，参数量是单个专家张量，显存占用很小；
        # 但 CPU 被其他任务占满时这一步会比客户端训练还慢，所以默认优先用 GPU。
        self._work_device = self._resolve_compute_device(self.compute_device_option)

        # 参数块只在参数名集合变化时重建。
        self._blocks: Optional[List[_ParamBlock]] = None
        self._blocks_signature: Optional[Tuple[Tuple[str, int, str], ...]] = None

        # 每个块的参考方向 g_hat（未归一化，使用时再归一化）。
        self._reference: Dict[Tuple[str, int, str], torch.Tensor] = {}
        self._round_index = 0

    @property
    def method_name(self) -> str:
        """返回当前聚合方法名称。"""
        return ALGORITHM_NAME

    @staticmethod
    def _resolve_compute_device(option: str) -> torch.device:
        """把 method_config.compute_device 解析成实际设备。"""
        if option == "cpu":
            return torch.device("cpu")
        if not torch.cuda.is_available():
            if option == "cuda":
                raise base.ConfigError(
                    "method_config.compute_device=cuda，但当前环境没有可用的 CUDA。"
                )
            return torch.device("cpu")
        return torch.device("cuda")

    def initialize_model(self, model: Any) -> None:
        """新一次训练开始时清空参考方向。"""
        del model  # 未使用，保持与 base.Aggregator 的接口一致。
        self._reference = {}
        self._blocks = None
        self._blocks_signature = None
        self._round_index = 0

    def compute_weights(
        self,
        client_updates: Sequence[ClientUpdate],
    ) -> Dict[int, float]:
        """返回等权权重（仅用于记录，不参与线性加权聚合）。"""
        return base.build_uniform_weights(client_updates)

    # ---------------------------------------------------------------- 主流程
    def aggregate(
        self,
        global_state: Mapping[str, torch.Tensor],
        client_updates: Sequence[ClientUpdate],
        param_names: Optional[Iterable[str]] = None,
        base_state: Optional[Mapping[str, torch.Tensor]] = None,
        strict: bool = True,
    ) -> AggregationResult:
        """逐参数块执行 ACRAFT 投影，并返回新的全局 state_dict。"""
        self._validate_client_updates(client_updates)

        if param_names is None:
            names = self._infer_expert_names(global_state)
        else:
            names = [str(name) for name in param_names]
        if not names:
            raise ValueError("ACRAFT 的 param_names 为空，无法执行专家聚合。")

        blocks = self._resolve_blocks(names)

        source_state = base_state if base_state is not None else global_state
        new_state = base.clone_state_dict(source_state)

        weights = self._build_displacement_weights(client_updates)
        utilization = self._collect_utilization(client_updates, blocks)

        accumulator = {
            "num_blocks": len(blocks),
            "num_skipped": 0,
            "num_dropped_pairs": 0,
            "num_blocks_without_stats": 0,
            "active_counts": [],
            "etas": [],
            "correction_ratios": [],
            "conflict_before": [0.0, 0.0],  # [冲突对数, 总活跃对数]
            "conflict_after": [0.0, 0.0],
            "alignment_residuals": [],
            "block_cosines": [],
            # 参考方向与各客户端方向的余弦分布：[(-1,-0.5),(-0.5,-0.2),(-0.2,-0.05),(-0.05,0),(0,0.05),(0.05,0.2),(0.2,0.5),(0.5,1]]
            "cos_buckets": [0] * 8,
            "block_delta_norm_sq": [],
        }
        # 非专家参数本轮的平均位移范数，用来和专家位移做量级对比。
        expert_name_set = set(names)
        nonexpert_names = [
            str(name) for name in global_state if str(name) not in expert_name_set
        ]
        accumulator["nonexpert_update_norm"] = self._weighted_delta_norm(
            global_state=global_state,
            client_updates=client_updates,
            weights=weights,
            names=nonexpert_names,
        )

        with torch.no_grad():
            for block in blocks:
                self._solve_block(
                    block=block,
                    global_state=global_state,
                    client_updates=client_updates,
                    weights=weights,
                    utilization=utilization,
                    new_state=new_state,
                    accumulator=accumulator,
                    strict=strict,
                )

        self._round_index += 1

        diagnostics = self._build_acraft_diagnostics(
            client_updates=client_updates,
            names=names,
            accumulator=accumulator,
        )
        if self.log_diagnostics:
            round_id = int(client_updates[0].round_id)
            print(
                f"[ACRAFT] R{round_id:03d} group={diagnostics['group_mode']}"
                f" rho={diagnostics['target_source']}"
                f" blocks={diagnostics['num_blocks']}"
                f" skip={diagnostics['num_skipped_blocks']}"
                f" drop={diagnostics['num_dropped_client_blocks']}"
                f" conflict {diagnostics['conflict_rate_before']:.3f}"
                f"(severe {diagnostics['severe_conflict_rate']:.3f})"
                f"->{diagnostics['conflict_rate_after']:.3f}"
                f" corr={diagnostics['mean_correction_ratio']:.3f}"
                f" eta={diagnostics['mean_eta']:.4g}"
                f" resid={diagnostics['max_alignment_residual']:.1e}"
                f" cos_vs_avg={diagnostics['mean_cosine_to_fedavg']:.3f}"
                f" buckets={['%.2f' % v for v in diagnostics['cos_bucket_rates']]}"
                f" |dE|={diagnostics['expert_update_norm']:.2e}"
                f" |dN|={diagnostics['nonexpert_update_norm']:.2e}"
            )
        return AggregationResult(
            new_state_dict=new_state,
            weights=weights,
            diagnostics=diagnostics,
        )

    # ------------------------------------------------------------ 参数块解析
    def _infer_expert_names(
        self,
        global_state: Mapping[str, torch.Tensor],
    ) -> List[str]:
        """param_names 缺失时，从 state_dict 里反推专家参数名。"""
        names = [
            str(name)
            for name in global_state
            if base.get_expert_id_from_name(str(name)) is not None
        ]
        return names

    def _resolve_blocks(self, names: Sequence[str]) -> List[_ParamBlock]:
        """构建（或复用）参数块划分。"""
        blocks = _build_blocks(names, group_mode=self.group_mode)
        signature = tuple(block.key for block in blocks)
        if self._blocks_signature != signature:
            # 模型结构发生变化时，旧参考方向已经失去意义。
            self._blocks = blocks
            self._blocks_signature = signature
            self._reference = {}
        return blocks

    # ------------------------------------------------------------ 使用量统计
    def _collect_utilization(
        self,
        client_updates: Sequence[ClientUpdate],
        blocks: Sequence[_ParamBlock],
    ) -> Dict[Tuple[int, str, int], Optional[float]]:
        """收集 (client_id, moe_layer, expert_id) -> 专家使用占比。

        该占比在同一 MoE 层内对所有专家归一化，因此对每个客户端有
        sum_e share(i, layer, e) = 1（统计量缺失时为 None）。
        """
        layers = sorted({block.moe_layer for block in blocks})
        utilization: Dict[Tuple[int, str, int], Optional[float]] = {}

        for update in client_updates:
            client_id = int(update.client_id)
            for layer in layers:
                values = self._layer_stat_values(update.moe_stats, layer)
                if values is None:
                    for block in blocks:
                        if block.moe_layer == layer:
                            utilization[(client_id, layer, block.expert_id)] = None
                    continue
                total = float(sum(values))
                for block in blocks:
                    if block.moe_layer != layer:
                        continue
                    expert_id = block.expert_id
                    if expert_id >= len(values):
                        utilization[(client_id, layer, expert_id)] = None
                        continue
                    if total <= 0.0:
                        utilization[(client_id, layer, expert_id)] = None
                        continue
                    utilization[(client_id, layer, expert_id)] = (
                        float(values[expert_id]) / total
                    )
        return utilization

    def _layer_stat_values(
        self,
        moe_stats: Any,
        layer: str,
    ) -> Optional[List[float]]:
        """读取某一 MoE 层的专家使用量向量。"""
        if not isinstance(moe_stats, Mapping):
            return None
        layer_stats = moe_stats.get(layer)
        if not isinstance(layer_stats, Mapping):
            return None
        values = layer_stats.get(self.moe_stat_key)
        if values is None:
            return None
        if torch.is_tensor(values):
            values = values.detach().cpu().tolist()
        if not isinstance(values, (list, tuple)):
            return None
        parsed: List[float] = []
        for value in values:
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                return None
            parsed.append(max(numeric, 0.0))
        return parsed

    # ---------------------------------------------------------------- 单块求解
    def _solve_block(
        self,
        block: _ParamBlock,
        global_state: Mapping[str, torch.Tensor],
        client_updates: Sequence[ClientUpdate],
        weights: Mapping[int, float],
        utilization: Mapping[Tuple[int, str, int], Optional[float]],
        new_state: Dict[str, torch.Tensor],
        accumulator: Dict[str, Any],
        strict: bool,
    ) -> None:
        """求解一个参数块的 CRAFT 投影，并把结果写入 new_state。"""

        usable_updates: List[ClientUpdate] = []
        directions: List[torch.Tensor] = []
        deltas: List[torch.Tensor] = []
        for update in client_updates:
            delta = self._block_delta(
                update=update,
                block=block,
                global_state=global_state,
                strict=strict,
            )
            if delta is None:
                continue
            usable_updates.append(update)
            directions.append(-delta)  # g_i = global - local = -delta_i
            deltas.append(delta)

        if not directions:
            accumulator["num_skipped"] += 1
            self._reference.pop(block.key, None)
            return

        directions_tensor = torch.stack(directions).to(self._work_device)
        deltas_tensor = torch.stack(deltas).to(self._work_device)
        norms = torch.linalg.vector_norm(directions_tensor, dim=1)

        shares, stats_missing = self._block_shares(
            block=block,
            client_updates=usable_updates,
            utilization=utilization,
            device=directions_tensor.device,
        )
        # 统计量缺失时自动回退到样本量目标，避免整块被误判成"无活跃客户端"。
        use_activation = self.target_source == "activation" and not stats_missing
        if stats_missing and self.target_source == "activation":
            accumulator["num_blocks_without_stats"] += 1

        active_mask = norms > self.active_norm_tau
        if use_activation:
            # 没有任何 Token 走这个专家的客户端，不参与该专家的对齐约束。
            active_mask = active_mask & (shares > self.activation_floor)

        active_index = torch.nonzero(active_mask, as_tuple=False).flatten()
        dropped = int(active_mask.numel() - active_index.numel())
        accumulator["num_dropped_pairs"] += dropped
        if active_index.numel() == 0:
            accumulator["num_skipped"] += 1
            self._reference.pop(block.key, None)
            return

        # 对照模式：不做投影，直接把加权平均位移按 eta_scale 放大。
        if self.mode == "fedavg":
            weighted = self._weighted_delta(
                client_updates=usable_updates,
                deltas_tensor=deltas_tensor,
                weights=weights,
                active_index=active_index,
            )
            weighted_norm = float(torch.linalg.vector_norm(weighted))
            if weighted_norm <= 0.0:
                accumulator["num_skipped"] += 1
                return
            # 对照组也要用相同的位移口径，否则无法区分"步长效应"和"冲突消解效应"。
            if self.eta_mode == "absolute":
                scale = self.target_step * self.eta_scale / weighted_norm
            elif self.eta_mode == "fixed":
                scale = self.eta_fixed * self.eta_scale
            else:
                scale = self.eta_scale
            scaled = scale * weighted
            self._write_back(
                block=block,
                global_state=global_state,
                block_delta=scaled,
                new_state=new_state,
            )
            accumulator["etas"].append(float(scale))
            accumulator["active_counts"].append(int(active_index.numel()))
            accumulator["block_cosines"].append(1.0)
            accumulator["block_delta_norm_sq"].append(float((scale * weighted_norm) ** 2))
            accumulator["correction_ratios"].append(0.0)
            accumulator["alignment_residuals"].append(0.0)
            accumulator["conflict_after"][1] += float(active_index.numel())
            return

        targets = self._alignment_targets(
            client_updates=usable_updates,
            active_index=active_index,
            shares=shares,
            use_activation=use_activation,
            device=directions_tensor.device,
        )
        # 目标必须严格为正，否则该客户端拿不到任何对齐要求。
        targets = torch.clamp(targets, min=1e-12)
        targets = targets / targets.sum()

        active_norms = norms.index_select(0, active_index)
        unit_directions = directions_tensor.index_select(0, active_index) / (
            active_norms.unsqueeze(1) + self.alignment_eps
        )

        reference = self._reference_direction(
            block_key=block.key,
            width=directions_tensor.shape[1],
            device=directions_tensor.device,
        )

        alignment_before = unit_directions @ reference
        reference_norm = float(torch.linalg.vector_norm(reference))
        residual = targets - alignment_before
        correction = self._apply_pseudo_inverse(unit_directions, residual)
        direction = reference + correction

        direction_norm = float(torch.linalg.vector_norm(direction))
        if direction_norm <= self.alignment_eps:
            accumulator["num_skipped"] += 1
            self._reference.pop(block.key, None)
            return

        weighted_delta = self._weighted_delta(
            client_updates=usable_updates,
            deltas_tensor=deltas_tensor,
            weights=weights,
            active_index=active_index,
        )
        eta = self._step_size(
            direction_norm=direction_norm,
            weighted_delta=weighted_delta,
        )
        if eta <= 0.0:
            accumulator["num_skipped"] += 1
            self._reference.pop(block.key, None)
            return

        # theta_new = theta_global - eta * g，即参数位移为 -eta * g。
        block_delta = (-eta) * direction
        self._write_back(
            block=block,
            global_state=global_state,
            block_delta=block_delta,
            new_state=new_state,
        )

        # 记录参考方向（可选的指数滑动平均，decay=1.0 时就是上一轮方向）。
        previous = self._reference.get(block.key)
        if previous is None or self.reference_decay >= 1.0:
            stored = direction.detach().clone()
        else:
            stored = (
                self.reference_decay * direction
                + (1.0 - self.reference_decay) * previous
            ).detach().clone()
        self._reference[block.key] = stored

        # 诊断：修正幅度、投影前后冲突率、约束残差。
        correction_norm = float(torch.linalg.vector_norm(correction))
        ratio = correction_norm / direction_norm
        accumulator["correction_ratios"].append(ratio)
        accumulator["etas"].append(eta)
        accumulator["active_counts"].append(int(active_index.numel()))

        # 机制诊断：ACRAFT 的下降方向与 FedAvg 的平均下降方向有多接近，
        # 以及该块的平均位移有多大（用来判断专家参数到底动没动）。
        weighted_norm = float(torch.linalg.vector_norm(weighted_delta))
        if weighted_norm > 0.0:
            cosine = float(
                torch.dot(direction, -weighted_delta)
                / (direction_norm * weighted_norm)
            )
            accumulator["block_cosines"].append(cosine)
        # 记录实际写回参数的位移范数（= eta * ||g||，已含 eta_scale）。
        accumulator["block_delta_norm_sq"].append(
            float((eta * direction_norm) ** 2)
        )

        alignment_after = unit_directions @ direction
        if reference_norm > 0.0:
            # 首轮参考方向为零，此时不存在"参考方向与客户端冲突"这回事。
            accumulator["conflict_before"][0] += float(
                (alignment_before <= 0.0).sum().item()
            )
            accumulator["conflict_before"][1] += float(alignment_before.numel())
            # 余弦分布：看清"冲突"到底是强对抗还是仅仅正交
            edges = (-0.5, -0.2, -0.05, 0.0, 0.05, 0.2, 0.5)
            values = alignment_before.detach().to("cpu")
            limits = [float("-inf"), *edges, float("inf")]
            for index in range(8):
                lo, hi = limits[index], limits[index + 1]
                mask = (values > lo) & (values <= hi)
                accumulator["cos_buckets"][index] += int(mask.sum().item())
        accumulator["conflict_after"][0] += float(
            (alignment_after <= 0.0).sum().item()
        )
        accumulator["conflict_after"][1] += float(alignment_after.numel())
        accumulator["alignment_residuals"].append(
            float((alignment_after - targets).abs().max())
        )

    # ------------------------------------------------------------ 单块工具函数
    def _block_delta(
        self,
        update: ClientUpdate,
        block: _ParamBlock,
        global_state: Mapping[str, torch.Tensor],
        strict: bool,
    ) -> Optional[torch.Tensor]:
        """把一个客户端在该块上的参数差分拼成向量 delta = local - global。"""
        pieces: List[torch.Tensor] = []
        for name in block.names:
            if name not in update.model_delta:
                if strict:
                    raise KeyError(
                        f"客户端 {update.client_id} 的 model_delta 缺少参数：{name}"
                    )
                return None
            delta = update.model_delta[name]
            if not torch.is_tensor(delta):
                raise TypeError(
                    f"客户端 {update.client_id} 的 model_delta[{name}] 必须是 Tensor，"
                    f"当前类型：{type(delta).__name__}"
                )
            expected = tuple(global_state[name].shape)
            if tuple(delta.shape) != expected:
                raise ValueError(
                    f"客户端 {update.client_id} 的参数 {name} Shape 不匹配："
                    f"expected={expected}, actual={tuple(delta.shape)}"
                )
            pieces.append(delta.detach().to(dtype=torch.float32).reshape(-1))
        if not pieces:
            return None
        return torch.cat(pieces)

    def _block_shares(
        self,
        block: _ParamBlock,
        client_updates: Sequence[ClientUpdate],
        utilization: Mapping[Tuple[int, str, int], Optional[float]],
        device: torch.device,
    ) -> Tuple[torch.Tensor, bool]:
        """取一个块上每个客户端的使用占比；缺失时返回 -1 并标记。"""
        shares: List[float] = []
        missing = False
        for update in client_updates:
            value = utilization.get(
                (int(update.client_id), block.moe_layer, block.expert_id)
            )
            if value is None:
                missing = True
                shares.append(-1.0)
            else:
                shares.append(float(value))
        return torch.tensor(shares, dtype=torch.float32, device=device), missing

    def _alignment_targets(
        self,
        client_updates: Sequence[ClientUpdate],
        active_index: torch.Tensor,
        shares: torch.Tensor,
        use_activation: bool,
        device: torch.device,
    ) -> torch.Tensor:
        """构造活跃客户端的对齐目标（未归一化）。"""
        if use_activation:
            return shares.index_select(0, active_index)
        if self.target_source == "samples":
            samples = torch.tensor(
                [float(update.num_samples) for update in client_updates],
                dtype=torch.float32,
                device=device,
            )
            return samples.index_select(0, active_index)
        return torch.ones(active_index.numel(), dtype=torch.float32, device=device)

    def _reference_direction(
        self,
        block_key: Tuple[str, int, str],
        width: int,
        device: torch.device,
    ) -> torch.Tensor:
        """返回归一化的参考方向；首轮没有历史时返回零向量。"""
        previous = self._reference.get(block_key)
        if previous is None:
            return torch.zeros(width, dtype=torch.float32, device=device)
        previous = previous.to(device=device, dtype=torch.float32)
        if previous.numel() != width:
            return torch.zeros(width, dtype=torch.float32, device=device)
        norm = float(torch.linalg.vector_norm(previous))
        if norm <= 0.0:
            return torch.zeros(width, dtype=torch.float32, device=device)
        return previous / norm

    def _apply_pseudo_inverse(
        self,
        unit_directions: torch.Tensor,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        """计算 U^T residual。

        solver = "gram" 时用恒等式 U^dagger = U^T (U U^T)^dagger：
        d >> m 时只需对 m x m 的 Gram 矩阵求伪逆，比直接对 m x d 求 SVD 快很多。
        """
        if self.solver == "pinv":
            return torch.linalg.pinv(unit_directions) @ residual
        gram = unit_directions @ unit_directions.transpose(0, 1)
        coefficient = torch.linalg.pinv(gram) @ residual
        return unit_directions.transpose(0, 1) @ coefficient

    def _weighted_delta(
        self,
        client_updates: Sequence[ClientUpdate],
        deltas_tensor: torch.Tensor,
        weights: Mapping[int, float],
        active_index: torch.Tensor,
    ) -> torch.Tensor:
        """按客户端权重求加权平均位移。

        norm_match_scope="active" 时只按真正更新过该块的客户端重新归一化，
        这等价于专家级参与度归一化（避免被没碰过该专家的客户端稀释）。
        """
        if self.norm_match_scope == "active":
            active_set = set(int(i) for i in active_index.tolist())
            scope_weights = {
                client_id: value
                for client_id, value in weights.items()
                if client_id in active_set
            }
            total = float(sum(scope_weights.values()))
            if total > 0:
                weights = {
                    client_id: value / total
                    for client_id, value in scope_weights.items()
                }

        weighted = torch.zeros_like(deltas_tensor[0])
        for index, update in enumerate(client_updates):
            weight = float(weights.get(int(update.client_id), 0.0))
            if weight == 0.0:
                continue
            weighted = weighted + weight * deltas_tensor[index]
        return weighted

    def _step_size(
        self,
        direction_norm: float,
        weighted_delta: torch.Tensor,
    ) -> float:
        """计算服务端步长 eta（已含 eta_scale）。"""
        if self.eta_mode == "fixed":
            return self.eta_fixed * self.eta_scale
        if self.eta_mode == "absolute":
            # 论文口径：位移 = η_g（每个参数组）；eta_scale 作为额外倍率保留。
            return (self.target_step * self.eta_scale) / direction_norm

        target_norm = float(torch.linalg.vector_norm(weighted_delta))
        if target_norm <= 0.0:
            return 0.0
        return min(target_norm / direction_norm, self.eta_max) * self.eta_scale

    def _write_back(
        self,
        block: _ParamBlock,
        global_state: Mapping[str, torch.Tensor],
        block_delta: torch.Tensor,
        new_state: Dict[str, torch.Tensor],
    ) -> None:
        """把块位移写回对应的参数张量。"""
        block_delta = block_delta.detach().to("cpu", dtype=torch.float32)
        offset = 0
        for name in block.names:
            reference_tensor = global_state[name]
            numel = int(reference_tensor.numel())
            piece = block_delta[offset: offset + numel].view(reference_tensor.shape)
            offset += numel
            new_state[name] = (
                reference_tensor.to(device=piece.device, dtype=piece.dtype) + piece
            ).detach().clone()
        if offset != block_delta.numel():
            raise RuntimeError(
                f"参数块 {block.key} 写回长度不一致："
                f"{offset} != {block_delta.numel()}"
            )

    # ---------------------------------------------------------------- 诊断信息
    def _weighted_delta_norm(
        self,
        global_state: Mapping[str, torch.Tensor],
        client_updates: Sequence[ClientUpdate],
        weights: Mapping[int, float],
        names: Sequence[str],
    ) -> float:
        """计算一组参数在加权平均位移下的总范数（不拼接，逐张量累加）。"""
        del global_state  # 仅用于保持接口对称，位移本身来自 model_delta。
        total = 0.0
        for name in names:
            acc = None
            for update in client_updates:
                delta = update.model_delta.get(name)
                if delta is None or not torch.is_tensor(delta):
                    continue
                weight = float(weights.get(int(update.client_id), 0.0))
                if weight == 0.0:
                    continue
                term = delta.detach().to(dtype=torch.float32).reshape(-1) * weight
                acc = term if acc is None else acc + term
            if acc is not None:
                total += float(torch.dot(acc, acc))
        return total ** 0.5

    def _build_displacement_weights(
        self,
        client_updates: Sequence[ClientUpdate],
    ) -> Dict[int, float]:
        """范数匹配用的目标位移权重（归一化）。"""
        if self.norm_match_weights == "samples":
            raw = {
                int(update.client_id): float(update.num_samples)
                for update in client_updates
            }
        else:
            raw = {int(update.client_id): 1.0 for update in client_updates}
        total = float(sum(raw.values()))
        if total <= 0.0:
            weight = 1.0 / len(raw)
            return {client_id: weight for client_id in raw}
        return {client_id: value / total for client_id, value in raw.items()}

    def _build_acraft_diagnostics(
        self,
        client_updates: Sequence[ClientUpdate],
        names: Sequence[str],
        accumulator: Mapping[str, Any],
    ) -> Dict[str, Any]:
        """把逐块统计汇总成可写入日志的轻量诊断。"""
        etas: List[float] = list(accumulator["etas"])
        active_counts: List[int] = list(accumulator["active_counts"])
        ratios: List[float] = list(accumulator["correction_ratios"])
        residuals: List[float] = list(accumulator["alignment_residuals"])
        cosines: List[float] = list(accumulator["block_cosines"])
        expert_norm = (
            float(sum(accumulator["block_delta_norm_sq"])) ** 0.5
            if accumulator["block_delta_norm_sq"]
            else 0.0
        )
        nonexpert_norm = float(accumulator.get("nonexpert_update_norm", 0.0))
        before = accumulator["conflict_before"]
        after = accumulator["conflict_after"]

        def mean(values: Sequence[float]) -> float:
            return float(sum(values) / len(values)) if values else 0.0

        return {
            "method": self.method_name,
            "param_group": self.param_group_name,
            "num_clients": len(client_updates),
            "num_state_entries": len(names),
            "group_mode": self.group_mode,
            "target_source": self.target_source,
            "moe_stat_key": self.moe_stat_key,
            "eta_mode": self.eta_mode,
            "solver": self.solver,
            "compute_device": str(self._work_device),
            "num_rounds_processed": int(self._round_index),
            "num_blocks": int(accumulator["num_blocks"]),
            "num_skipped_blocks": int(accumulator["num_skipped"]),
            "num_dropped_client_blocks": int(accumulator["num_dropped_pairs"]),
            "num_blocks_without_stats": int(
                accumulator["num_blocks_without_stats"]
            ),
            "mean_active_clients": _round(mean(active_counts)),
            "min_active_clients": int(min(active_counts)) if active_counts else 0,
            "max_active_clients": int(max(active_counts)) if active_counts else 0,
            "mean_eta": _round(mean(etas)),
            "min_eta": _round(min(etas)) if etas else 0.0,
            "max_eta": _round(max(etas)) if etas else 0.0,
            "mean_correction_ratio": _round(mean(ratios)),
            "cos_bucket_rates": [
                _round(value / before[1]) if before[1] > 0 else 0.0
                for value in accumulator["cos_buckets"]
            ],
            # 只统计"真正反向"（cos <= -0.05）的比例，避免把近似正交也当成冲突。
            "severe_conflict_rate": _round(
                sum(accumulator["cos_buckets"][:3]) / before[1]
                if before[1] > 0
                else 0.0
            ),
            "conflict_rate_before": _round(
                before[0] / before[1] if before[1] > 0 else 0.0
            ),
            "conflict_rate_after": _round(
                after[0] / after[1] if after[1] > 0 else 0.0
            ),
            "max_alignment_residual": _round(max(residuals)) if residuals else 0.0,
            "mean_cosine_to_fedavg": _round(mean(cosines)),
            "expert_update_norm": float(f"{expert_norm:.3e}"),
            "nonexpert_update_norm": float(f"{nonexpert_norm:.3e}"),
            "expert_to_nonexpert_ratio": _round(
                expert_norm / nonexpert_norm if nonexpert_norm > 0 else 0.0
            ),
            "weights_semantics": "norm_match_displacement_target",
        }


def _round(value: float, digits: int = 6) -> float:
    """把浮点诊断值截到固定小数位，避免日志和 CSV 过长。"""
    return float(f"{float(value):.{digits}f}")


# ============================================================================
# 4. 入口
# ============================================================================

def build_expert_aggregator(cfg: Any) -> base.Aggregator:
    """构建注入 base.py 的专家聚合器。"""
    return ACRAFTAggregator(cfg=cfg, param_group_name="expert")


def main(model_builder: base.ModelBuilder | None = None) -> int:
    return base.main(
        expert_aggregator_builder=build_expert_aggregator,
        model_builder=model_builder,
        embedded_method_config=EMBEDDED_METHOD_CONFIG,
        expert_method_name=ALGORITHM_NAME,
        method_config_defaults={"method_config": DEFAULT_METHOD_CONFIG},
        method_config_validator=_validate_method_config,
        method_cli_argument_registrar=_register_cli_arguments,
        method_cli_overrides_builder=_build_cli_overrides,
    )


if __name__ == "__main__":
    raise SystemExit(main())
