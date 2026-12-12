"""ACRAFT 专家聚合的单元测试。

覆盖点：
    1. 平均更新与客户端冲突时，ACRAFT 的输出位移与每个客户端位移正相关；
    2. 对齐目标按专家使用量（Token 占比）分配，且与更新幅值无关；
    3. target_source="samples" 能复现论文 CRAFT 的样本量目标；
    4. 范数匹配使每块位移范数等于 FedAvg 的位移范数；
    5. 首轮参考为零，第二轮在约束已满足时修正量为零（不动点）；
    6. 零差分参数块保持不变，不会被写出噪声；
    7. tensor / expert 两种分组粒度的块数正确；
    8. 方法配置校验与命令行覆盖；
    9. SwitchViT 真实模型上的冒烟测试。
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("PYTHONHASHSEED", "0")

ROOT = Path(__file__).resolve().parents[1]
ALGORITHMS_DIR = ROOT / "algorithms"
if str(ALGORITHMS_DIR) not in sys.path:
    sys.path.insert(0, str(ALGORITHMS_DIR))

import base  # noqa: E402

import torch  # noqa: E402

import acraft  # noqa: E402


EXPERT0_W = "blocks.0.mlp.experts.expert_0.fc1.weight"
EXPERT0_B = "blocks.0.mlp.experts.expert_0.fc1.bias"
EXPERT1_W = "blocks.0.mlp.experts.expert_1.fc1.weight"
EXPERT1_B = "blocks.0.mlp.experts.expert_1.fc1.bias"
NON_EXPERT = "blocks.0.mlp.router.projection.weight"
LAYER = "blocks.0.mlp"


def make_global_state() -> dict:
    return {
        EXPERT0_W: torch.zeros(2, 3),
        EXPERT0_B: torch.zeros(2),
        EXPERT1_W: torch.zeros(2, 3),
        EXPERT1_B: torch.zeros(2),
        NON_EXPERT: torch.full((2, 2), 7.0),
    }


def as_weight_tensor(vector) -> torch.Tensor:
    """把长度为 6 的向量按行优先摊回 (2, 3) 的参数形状。"""
    flat = torch.as_tensor(vector, dtype=torch.float32).reshape(-1)
    return flat.reshape(2, 3)


def make_update(
    client_id: int,
    deltas: dict,
    num_samples: int = 10,
    tokens: list | None = None,
    round_id: int = 1,
) -> base.ClientUpdate:
    moe_stats = {}
    if tokens is not None:
        moe_stats[LAYER] = {
            "tokens_per_expert": list(tokens),
            "router_prob_sum": [float(value) for value in tokens],
        }
    return base.ClientUpdate(
        client_id=client_id,
        round_id=round_id,
        num_samples=num_samples,
        model_delta={
            name: tensor.detach().clone()
            for name, tensor in deltas.items()
        },
        moe_stats=moe_stats,
    )


def build_aggregator(**overrides) -> acraft.ACRAFTAggregator:
    method_config = dict(acraft.DEFAULT_METHOD_CONFIG)
    method_config.update(overrides)
    cfg = {"method_config": method_config}
    acraft._validate_method_config(cfg)
    return acraft.ACRAFTAggregator(cfg=cfg, param_group_name="expert")


def aggregate(agg: acraft.ACRAFTAggregator, updates, global_state=None):
    global_state = global_state if global_state is not None else make_global_state()
    names = [name for name in global_state if name != NON_EXPERT]
    return agg.aggregate(
        global_state=global_state,
        client_updates=updates,
        param_names=names,
        base_state=None,
        strict=True,
    )


def block_delta(result, global_state, name):
    return (result.new_state_dict[name] - global_state[name]).reshape(-1)


class ConflictResolutionTests(unittest.TestCase):
    """平均更新与客户端冲突时，ACRAFT 必须给出无冲突位移。"""

    def setUp(self) -> None:
        # 三条线性无关的方向：前两条在 xy 平面，第三条带 z 分量。
        # 三者之和与第一条负相关，因此平均位移会与客户端 0 冲突。
        u1 = torch.tensor([-1.0, 0.05, 0.0, 0.0, 0.0, 0.0])
        u2 = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0]) / (2.0 ** 0.5)
        u3 = torch.tensor([1.0, -1.0, 1.0, 0.0, 0.0, 0.0]) / (3.0 ** 0.5)
        self.units = [u1 / u1.norm(), u2, u3]
        self.global_state = make_global_state()
        self.updates = []
        for index, unit in enumerate(self.units):
            deltas = {
                # delta_i = -g_i，因此 g_i = unit_i。
                EXPERT0_W: as_weight_tensor(-unit),
                EXPERT0_B: torch.zeros(2),
                EXPERT1_W: torch.zeros(2, 3),
                EXPERT1_B: torch.zeros(2),
            }
            self.updates.append(
                make_update(index, deltas, num_samples=10, tokens=[5, 5])
            )

    def test_fedavg_average_conflicts_with_first_client(self) -> None:
        mean_delta = sum(
            update.model_delta[EXPERT0_W].reshape(-1) for update in self.updates
        ) / len(self.updates)
        inner_0 = float(
            torch.dot(self.updates[0].model_delta[EXPERT0_W].reshape(-1), mean_delta)
        )
        self.assertLess(inner_0, 0.0)

    def test_acraft_displacement_aligns_with_every_client(self) -> None:
        agg = build_aggregator(target_source="uniform")
        result = aggregate(agg, self.updates, self.global_state)
        step = block_delta(result, self.global_state, EXPERT0_W)

        for update in self.updates:
            client_delta = update.model_delta[EXPERT0_W].reshape(-1)
            inner = float(torch.dot(client_delta, step))
            self.assertGreater(
                inner,
                0.0,
                msg=f"客户端 {update.client_id} 与全局位移仍然冲突：{inner}",
            )

    def test_no_conflict_reported_after_projection(self) -> None:
        agg = build_aggregator(target_source="uniform")
        result = aggregate(agg, self.updates, self.global_state)
        self.assertEqual(result.diagnostics["conflict_rate_after"], 0.0)

    def test_norm_matching_reproduces_fedavg_displacement_scale(self) -> None:
        agg = build_aggregator(target_source="uniform", eta_mode="norm_match")
        result = aggregate(agg, self.updates, self.global_state)
        step = block_delta(result, self.global_state, EXPERT0_W)

        mean_delta = sum(
            update.model_delta[EXPERT0_W].reshape(-1) for update in self.updates
        ) / len(self.updates)
        self.assertAlmostEqual(
            float(step.norm()),
            float(mean_delta.norm()),
            places=5,
        )

    def test_fixed_eta_scales_displacement_linearly(self) -> None:
        base_agg = build_aggregator(target_source="uniform", eta_mode="fixed", eta_fixed=1.0)
        double_agg = build_aggregator(target_source="uniform", eta_mode="fixed", eta_fixed=2.0)
        step_base = block_delta(
            aggregate(base_agg, self.updates, self.global_state),
            self.global_state,
            EXPERT0_W,
        )
        step_double = block_delta(
            aggregate(double_agg, self.updates, self.global_state),
            self.global_state,
            EXPERT0_W,
        )
        self.assertAlmostEqual(
            float(step_double.norm() / step_base.norm()),
            2.0,
            places=5,
        )

    def test_second_round_keeps_same_direction(self) -> None:
        """参考方向已经落在可行集里时，第二轮应给出同一条位移。"""
        agg = build_aggregator(target_source="uniform")
        first = aggregate(agg, self.updates, self.global_state)
        second = aggregate(agg, self.updates, self.global_state)

        step_first = block_delta(first, self.global_state, EXPERT0_W)
        step_second = block_delta(second, self.global_state, EXPERT0_W)
        self.assertLess(float((step_first - step_second).norm()), 1e-5)
        self.assertEqual(second.diagnostics["conflict_rate_after"], 0.0)

    def test_correction_ratio_is_non_negative(self) -> None:
        agg = build_aggregator(target_source="uniform")
        result = aggregate(agg, self.updates, self.global_state)
        ratio = result.diagnostics["mean_correction_ratio"]
        self.assertGreaterEqual(ratio, 0.0)
        self.assertLess(ratio, 3.0)

    def test_fedavg_mode_absolute_step_matches_target(self) -> None:
        """对照臂在绝对步长下位移也应等于 target_step，只是方向用平均。"""
        agg = build_aggregator(
            target_source="uniform",
            mode="fedavg",
            eta_mode="absolute",
            target_step=0.2,
        )
        result = aggregate(agg, self.updates, self.global_state)
        step = block_delta(result, self.global_state, EXPERT0_W)
        self.assertAlmostEqual(float(step.norm()), 0.2, places=5)
        mean_delta = sum(
            update.model_delta[EXPERT0_W].reshape(-1) for update in self.updates
        ) / len(self.updates)
        cosine = float(torch.dot(step, mean_delta) / (step.norm() * mean_delta.norm()))
        self.assertGreater(cosine, 0.999)

    def test_absolute_step_sets_prescribed_displacement(self) -> None:
        """eta_mode=absolute 时每个块的位移范数等于 target_step（论文 η_g 口径）。"""
        agg = build_aggregator(target_source="uniform", eta_mode="absolute", target_step=0.25)
        result = aggregate(agg, self.updates, self.global_state)
        step = block_delta(result, self.global_state, EXPERT0_W)
        self.assertAlmostEqual(float(step.norm()), 0.25, places=5)

    def test_eta_scale_multiplies_displacement(self) -> None:
        """eta_scale 只放大专家位移，方向不变。"""
        single = build_aggregator(target_source="uniform", eta_mode="fixed", eta_fixed=1.0)
        quadruple = build_aggregator(
            target_source="uniform", eta_mode="fixed", eta_fixed=1.0, eta_scale=4.0
        )
        step_single = block_delta(
            aggregate(single, self.updates, self.global_state),
            self.global_state,
            EXPERT0_W,
        )
        step_quad = block_delta(
            aggregate(quadruple, self.updates, self.global_state),
            self.global_state,
            EXPERT0_W,
        )
        cosine = float(
            torch.dot(step_single, step_quad)
            / (step_single.norm() * step_quad.norm())
        )
        self.assertAlmostEqual(cosine, 1.0, places=5)
        self.assertAlmostEqual(float(step_quad.norm() / step_single.norm()), 4.0, places=5)

    def test_fedavg_mode_reproduces_scaled_average(self) -> None:
        """mode=fedavg 时不投影，位移等于 eta_scale × 加权平均位移。"""
        agg = build_aggregator(target_source="uniform", mode="fedavg", eta_scale=3.0)
        result = aggregate(agg, self.updates, self.global_state)
        step = block_delta(result, self.global_state, EXPERT0_W)
        mean_delta = sum(
            update.model_delta[EXPERT0_W].reshape(-1) for update in self.updates
        ) / len(self.updates)
        expected = 3.0 * mean_delta
        self.assertLess(float((step - expected).norm()), 1e-6)

    def test_zero_delta_block_is_left_unchanged(self) -> None:
        agg = build_aggregator(target_source="uniform")
        result = aggregate(agg, self.updates, self.global_state)
        self.assertTrue(
            torch.equal(
                result.new_state_dict[EXPERT1_W],
                self.global_state[EXPERT1_W],
            )
        )
        self.assertGreaterEqual(result.diagnostics["num_skipped_blocks"], 1)

    def test_non_expert_entries_are_not_touched(self) -> None:
        agg = build_aggregator(target_source="uniform")
        result = aggregate(agg, self.updates, self.global_state)
        self.assertTrue(
            torch.equal(result.new_state_dict[NON_EXPERT], self.global_state[NON_EXPERT])
        )


class AlignmentTargetTests(unittest.TestCase):
    """对齐目标 rho 的分配规则。"""

    def setUp(self) -> None:
        self.global_state = make_global_state()
        # 三个线性无关的归一化方向，保证约束可行、可精确求解。
        self.unit_directions = [
            torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]]) / (2.0 ** 0.5),
            torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]) / (3.0 ** 0.5),
        ]
        self.scales = [1.0, 2.0, 3.0]
        self.tokens = [[8, 2], [1, 9], [1, 9]]
        self.samples = [8, 1, 1]

    def _updates(self, use_tokens: bool = True) -> list:
        updates = []
        for index, (unit, scale, tokens, samples) in enumerate(
            zip(self.unit_directions, self.scales, self.tokens, self.samples)
        ):
            deltas = {
                # delta_i = -g_i = -scale * u_i
                EXPERT0_W: -scale * unit,
                EXPERT0_B: torch.zeros(2),
                EXPERT1_W: torch.zeros(2, 3),
                EXPERT1_B: torch.zeros(2),
            }
            updates.append(
                make_update(
                    client_id=index,
                    deltas=deltas,
                    num_samples=samples,
                    tokens=tokens if use_tokens else None,
                )
            )
        return updates

    def _realized_targets(self, result) -> list:
        step = block_delta(result, self.global_state, EXPERT0_W)
        # 第一轮参考为零，位移与 g 反向：<u_i, -step> = rho_i * norm(step)
        values = [
            float(torch.dot(unit.reshape(-1), -step))
            for unit in self.unit_directions
        ]
        total = sum(values)
        return [value / total for value in values]

    def test_activation_targets_follow_token_share(self) -> None:
        agg = build_aggregator(target_source="activation")
        result = aggregate(agg, self._updates(), self.global_state)
        realized = self._realized_targets(result)

        # 客户端 0 在 expert_0 上占 8/(8+2)=0.8 的 Token，其余各 0.1。
        expected = [0.8, 0.1, 0.1]
        for got, want in zip(realized, expected):
            self.assertAlmostEqual(got, want, places=4)

    def test_activation_targets_ignore_update_magnitude(self) -> None:
        """方向相同时，位移幅值不应改变目标分配。"""
        updates = self._updates()
        agg = build_aggregator(target_source="activation")
        result = aggregate(agg, updates, self.global_state)
        realized = self._realized_targets(result)
        expected = [0.8, 0.1, 0.1]
        self.assertAlmostEqual(max(abs(g - w) for g, w in zip(realized, expected)), 0.0, places=4)

    def test_similar_activation_but_unequal_scales_stay_proportional(self) -> None:
        """把三个客户端的 Token 改成相同，目标应回到均匀。"""
        global_state = make_global_state()
        updates = []
        for index, (unit, scale) in enumerate(zip(self.unit_directions, self.scales)):
            deltas = {
                EXPERT0_W: -scale * unit,
                EXPERT0_B: torch.zeros(2),
                EXPERT1_W: torch.zeros(2, 3),
                EXPERT1_B: torch.zeros(2),
            }
            updates.append(
                make_update(index, deltas, num_samples=10, tokens=[4, 4])
            )
        agg = build_aggregator(target_source="activation")
        result = aggregate(agg, updates, global_state)
        realized = self._realized_targets(result)
        for value in realized:
            self.assertAlmostEqual(value, 1.0 / 3.0, places=4)

    def test_sample_targets_reproduce_craft(self) -> None:
        agg = build_aggregator(target_source="samples")
        result = aggregate(agg, self._updates(), self.global_state)
        realized = self._realized_targets(result)
        for got, want in zip(realized, [0.8, 0.1, 0.1]):
            self.assertAlmostEqual(got, want, places=4)

    def test_uniform_targets_are_equal(self) -> None:
        agg = build_aggregator(target_source="uniform")
        result = aggregate(agg, self._updates(), self.global_state)
        realized = self._realized_targets(result)
        for value in realized:
            self.assertAlmostEqual(value, 1.0 / 3.0, places=4)

    def test_missing_stats_falls_back_to_samples(self) -> None:
        """没有 moe_stats 时不能把整块当成无活跃客户端。"""
        global_state = make_global_state()
        deltas = {
            EXPERT0_W: torch.tensor([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            EXPERT0_B: torch.zeros(2),
            EXPERT1_W: torch.zeros(2, 3),
            EXPERT1_B: torch.zeros(2),
        }
        updates = [
            make_update(0, deltas, num_samples=9),
            make_update(1, deltas, num_samples=1),
        ]
        agg = build_aggregator(target_source="activation")
        result = aggregate(agg, updates, global_state)
        self.assertGreaterEqual(result.diagnostics["num_blocks_without_stats"], 1)
        self.assertGreater(float(block_delta(result, global_state, EXPERT0_W).norm()), 0.0)

    def test_never_routed_client_is_excluded(self) -> None:
        """完全没有 Token 走该专家的客户端不参与该专家的约束。"""
        global_state = make_global_state()
        unit_a = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        unit_b = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
        updates = [
            make_update(
                0,
                {
                    EXPERT0_W: -unit_a,
                    EXPERT0_B: torch.zeros(2),
                    EXPERT1_W: torch.zeros(2, 3),
                    EXPERT1_B: torch.zeros(2),
                },
                tokens=[10, 0],
            ),
            make_update(
                1,
                {
                    EXPERT0_W: -unit_b,
                    EXPERT0_B: torch.zeros(2),
                    EXPERT1_W: torch.zeros(2, 3),
                    EXPERT1_B: torch.zeros(2),
                },
                tokens=[0, 10],
            ),
        ]
        agg = build_aggregator(target_source="activation")
        result = aggregate(agg, updates, global_state)
        self.assertGreaterEqual(
            result.diagnostics["num_dropped_client_blocks"], 1
        )
        self.assertEqual(result.diagnostics["min_active_clients"], 1)


class GroupingTests(unittest.TestCase):
    """参数块划分粒度。"""

    NAMES = (EXPERT0_W, EXPERT0_B, EXPERT1_W, EXPERT1_B)

    def test_tensor_mode_builds_one_block_per_tensor(self) -> None:
        blocks = acraft._build_blocks(self.NAMES, group_mode="tensor")
        self.assertEqual(len(blocks), 4)
        for block in blocks:
            self.assertEqual(len(block.names), 1)

    def test_module_mode_groups_weight_and_bias_together(self) -> None:
        names = (
            EXPERT0_W,
            EXPERT0_B,
            EXPERT1_W,
            EXPERT1_B,
        )
        blocks = acraft._build_blocks(names, group_mode="module")
        self.assertEqual(len(blocks), 2)
        self.assertEqual([len(block.names) for block in blocks], [2, 2])
        self.assertEqual({block.key[2] for block in blocks}, {"fc1"})

    def test_expert_mode_builds_one_block_per_expert(self) -> None:
        blocks = acraft._build_blocks(self.NAMES, group_mode="expert")
        self.assertEqual(len(blocks), 2)
        self.assertEqual([len(block.names) for block in blocks], [2, 2])

    def test_blocks_are_sorted_and_stable(self) -> None:
        forward = acraft._build_blocks(self.NAMES, group_mode="tensor")
        backward = acraft._build_blocks(tuple(reversed(self.NAMES)), group_mode="tensor")
        self.assertEqual([block.key for block in forward], [block.key for block in backward])

    def test_expert_mode_matches_tensor_mode_on_orthogonal_blocks(self) -> None:
        """只有一个张量有非零差分时，两种粒度必须给出相同位移。"""
        global_state = make_global_state()
        updates = [
            make_update(
                0,
                {
                    EXPERT0_W: torch.tensor([[-1.0, 0.1, 0.0], [0.0, 0.0, 0.0]]),
                    EXPERT0_B: torch.zeros(2),
                    EXPERT1_W: torch.zeros(2, 3),
                    EXPERT1_B: torch.zeros(2),
                },
                tokens=[5, 5],
            ),
            make_update(
                1,
                {
                    EXPERT0_W: torch.tensor([[1.0, 0.1, 0.0], [0.0, 0.0, 0.0]]),
                    EXPERT0_B: torch.zeros(2),
                    EXPERT1_W: torch.zeros(2, 3),
                    EXPERT1_B: torch.zeros(2),
                },
                tokens=[5, 5],
            ),
        ]
        tensor_result = aggregate(
            build_aggregator(target_source="uniform", group_mode="tensor"),
            updates,
            global_state,
        )
        expert_result = aggregate(
            build_aggregator(target_source="uniform", group_mode="expert"),
            updates,
            global_state,
        )
        self.assertLess(
            float(
                (
                    block_delta(tensor_result, global_state, EXPERT0_W)
                    - block_delta(expert_result, global_state, EXPERT0_W)
                ).norm()
            ),
            1e-5,
        )


class ConfigTests(unittest.TestCase):
    """方法配置的默认值、校验与命令行覆盖。"""

    def test_defaults_are_valid(self) -> None:
        acraft._validate_method_config({"method_config": {}})

    def test_embedded_config_passes_base_validation(self) -> None:
        cfg = base.load_embedded_config(
            acraft.EMBEDDED_METHOD_CONFIG,
            method_defaults={"method_config": acraft.DEFAULT_METHOD_CONFIG},
            method_validator=acraft._validate_method_config,
        )
        self.assertEqual(
            str(cfg.get("agg.expert.method")).lower(),
            acraft.ALGORITHM_NAME,
        )
        self.assertEqual(
            cfg.get("method_config.group_mode"),
            acraft.DEFAULT_METHOD_CONFIG["group_mode"],
        )

    def test_invalid_group_mode_is_rejected(self) -> None:
        with self.assertRaises(base.ConfigError):
            acraft._validate_method_config({"method_config": {"group_mode": "layer"}})

    def test_non_positive_eps_is_rejected(self) -> None:
        with self.assertRaises(base.ConfigError):
            acraft._validate_method_config({"method_config": {"alignment_eps": 0.0}})

    def test_activation_floor_must_stay_below_one(self) -> None:
        with self.assertRaises(base.ConfigError):
            acraft._validate_method_config(
                {"method_config": {"activation_floor": 1.0}}
            )

    def test_reference_decay_range(self) -> None:
        with self.assertRaises(base.ConfigError):
            acraft._validate_method_config(
                {"method_config": {"reference_decay": 1.5}}
            )

    def test_cli_overrides_are_nested_under_method_config(self) -> None:
        args = SimpleNamespace(
            acraft_group_mode="expert",
            acraft_target_source=None,
            acraft_eta_fixed=0.5,
        )
        overrides = acraft._build_cli_overrides(args)
        self.assertEqual(overrides["method_config"]["group_mode"], "expert")
        self.assertEqual(overrides["method_config"]["eta_fixed"], 0.5)
        self.assertNotIn("target_source", overrides["method_config"])

    def test_cli_overrides_empty_when_nothing_is_set(self) -> None:
        args = SimpleNamespace()
        self.assertEqual(acraft._build_cli_overrides(args), {})


class SwitchViTSmokeTests(unittest.TestCase):
    """真实 SwitchViT 模型上的形状与数值冒烟测试。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = base.load_embedded_config(
            acraft.EMBEDDED_METHOD_CONFIG,
            method_defaults={"method_config": acraft.DEFAULT_METHOD_CONFIG},
            method_validator=acraft._validate_method_config,
        )
        cls.model = base.build_switch_vit_model(cls.cfg)
        cls.param_groups = base.build_param_groups(cls.model)
        cls.global_state = {
            name: tensor.detach().clone()
            for name, tensor in cls.model.state_dict().items()
        }

    def _random_updates(self, num_clients: int = 3, seed: int = 0) -> list:
        generator = torch.Generator().manual_seed(seed)
        layers = sorted(self.param_groups.expert_by_layer_and_id.keys())
        num_experts = max(
            len(groups) for groups in self.param_groups.expert_by_layer_and_id.values()
        )
        updates = []
        for client_id in range(num_clients):
            deltas = {}
            for name in self.param_groups.expert:
                scale = 0.01 * float(torch.rand((), generator=generator)) + 1e-4
                deltas[name] = torch.randn(
                    self.global_state[name].shape, generator=generator
                ) * scale
            tokens_per_layer = {}
            for layer in layers:
                counts = [
                    float(int(torch.randint(0, 10, (1,), generator=generator))) + 0.0
                    for _ in range(num_experts)
                ]
                tokens_per_layer[layer] = {
                    "tokens_per_expert": counts,
                    "router_prob_sum": [value + 0.5 for value in counts],
                }
            updates.append(
                base.ClientUpdate(
                    client_id=client_id,
                    round_id=1,
                    num_samples=10 + client_id,
                    model_delta=deltas,
                    moe_stats=tokens_per_layer,
                )
            )
        return updates

    def _run(self, group_mode: str) -> base.AggregationResult:
        agg = acraft.ACRAFTAggregator(
            cfg={
                "method_config": {
                    **acraft.DEFAULT_METHOD_CONFIG,
                    "group_mode": group_mode,
                }
            },
            param_group_name="expert",
        )
        return agg.aggregate(
            global_state=self.global_state,
            client_updates=self._random_updates(),
            param_names=self.param_groups.expert,
            base_state=None,
            strict=True,
        )

    def test_shapes_and_finiteness(self) -> None:
        result = self._run("tensor")
        self.assertEqual(
            set(result.new_state_dict.keys()),
            set(self.global_state.keys()),
        )
        for name, tensor in result.new_state_dict.items():
            self.assertEqual(tuple(tensor.shape), tuple(self.global_state[name].shape))
            self.assertTrue(bool(torch.isfinite(tensor).all()), msg=name)

    def test_non_expert_parameters_are_preserved(self) -> None:
        result = self._run("tensor")
        for name in self.param_groups.non_expert:
            self.assertTrue(
                torch.equal(result.new_state_dict[name], self.global_state[name]),
                msg=name,
            )

    def test_expert_blocks_actually_move(self) -> None:
        result = self._run("tensor")
        moved = sum(
            1
            for name in self.param_groups.expert
            if not torch.equal(result.new_state_dict[name], self.global_state[name])
        )
        self.assertGreater(moved, 0)

    def test_expert_mode_runs(self) -> None:
        result = self._run("expert")
        self.assertGreater(result.diagnostics["num_blocks"], 0)
        for name in self.param_groups.expert:
            self.assertTrue(bool(torch.isfinite(result.new_state_dict[name]).all()))

    def test_diagnostics_are_json_safe(self) -> None:
        result = self._run("tensor")
        base.make_json_safe(result.diagnostics)

    def test_gram_and_pinv_solvers_agree(self) -> None:
        updates = self._random_updates()
        outputs = []
        for solver in ("gram", "pinv"):
            agg = acraft.ACRAFTAggregator(
                cfg={
                    "method_config": {
                        **acraft.DEFAULT_METHOD_CONFIG,
                        "solver": solver,
                    }
                },
                param_group_name="expert",
            )
            outputs.append(
                agg.aggregate(
                    global_state=self.global_state,
                    client_updates=updates,
                    param_names=self.param_groups.expert,
                    base_state=None,
                    strict=True,
                )
            )
        max_diff = 0.0
        for name in self.param_groups.expert:
            diff = (
                outputs[0].new_state_dict[name] - outputs[1].new_state_dict[name]
            ).abs().max()
            max_diff = max(max_diff, float(diff))
        scale = max(
            float((outputs[0].new_state_dict[name] - self.global_state[name]).abs().max())
            for name in self.param_groups.expert
        )
        self.assertLess(max_diff, 1e-5 * max(scale, 1.0))


if __name__ == "__main__":
    unittest.main()
