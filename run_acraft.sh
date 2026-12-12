#!/usr/bin/env bash
# fl_moe：ACRAFT（激活量引导的冲突消解专家聚合）实验脚本
#
# 与 run_baseline.sh 保持一致的数据/模型/超参设置，只替换专家聚合算法，
# 方便和 outputs/baseline_uniform 做同条件对比。
#
# 用法：
#   bash run_acraft.sh                          # 默认 tensor 分组
#   ACRAFT_GROUP_MODE=expert bash run_acraft.sh # 每个专家整体一组
#   ROUNDS=100 bash run_acraft.sh               # 覆盖轮数
#   ACRAFT_TARGET_SOURCE=samples bash run_acraft.sh  # 复现论文 CRAFT 的样本量目标
#   OUTPUT_DIR=outputs/acraft_t50_tensor RUN_NAME=tensor bash run_acraft.sh
#
# 环境：/data1/hmw/envs/fl_moe (Python 3.10.20 + torch 2.5.1+cu118)

set -euo pipefail

cd /home/hmw/Project/fl_moe

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
PY=/data1/hmw/envs/fl_moe/bin/python

ACRAFT_GROUP_MODE="${ACRAFT_GROUP_MODE:-tensor}"
ACRAFT_TARGET_SOURCE="${ACRAFT_TARGET_SOURCE:-activation}"
ROUNDS="${ROUNDS:-50}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/acraft_${ACRAFT_GROUP_MODE}}"
RUN_NAME="${RUN_NAME:-}"

RUN_NAME_ARGS=()
if [[ -n "${RUN_NAME}" ]]; then
    RUN_NAME_ARGS=(--run-name "${RUN_NAME}")
fi

exec "$PY" -u algorithms/acraft.py \
    --dataset cifar10 \
    --num-clients 10 \
    --alpha 0.1 \
    --dirichlet-sample-balance unbalanced \
    --rounds "${ROUNDS}" \
    --local-epochs 1 \
    --batch-size 64 \
    --data-augmentation true \
    --num-experts 4 \
    --top-k 2 \
    --transformer-layers 6 \
    --hidden-dim 256 \
    --attention-heads 4 \
    --patch-size 4 \
    --expert-hidden-dim 1024 \
    --moe-block-indices 2 4 6 \
    --dropout 0.0 \
    --aux-loss-coef 0.0 \
    --capacity-factor 0.0 \
    --optimizer sgd \
    --lr 0.01 \
    --momentum 0 \
    --weight-decay 0.000 \
    --seed 0 \
    --acraft-group-mode "${ACRAFT_GROUP_MODE}" \
    --acraft-target-source "${ACRAFT_TARGET_SOURCE}" \
    "${RUN_NAME_ARGS[@]}" \
    --output-dir "${OUTPUT_DIR}"
