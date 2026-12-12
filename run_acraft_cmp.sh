#!/usr/bin/env bash
# 依次跑 ACRAFT 的两种分组，和 outputs/baseline_uniform 同条件（50 轮、同超参、同 seed）。
# 输出：
#   outputs/acraft50_tensor/tensor
#   outputs/acraft50_expert/expert

set -euo pipefail

cd /home/hmw/Project/fl_moe
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
ROUNDS="${ROUNDS:-50}"

echo "[cmp] start $(date '+%F %T') rounds=${ROUNDS} gpu=${CUDA_VISIBLE_DEVICES}"

echo "[cmp] === tensor 分组（每专家每参数张量一组）==="
ROUNDS="${ROUNDS}" \
ACRAFT_GROUP_MODE=tensor \
OUTPUT_DIR=outputs/acraft50_tensor \
RUN_NAME=tensor \
bash run_acraft.sh

echo "[cmp] === expert 分组（每专家整体一组）==="
ROUNDS="${ROUNDS}" \
ACRAFT_GROUP_MODE=expert \
OUTPUT_DIR=outputs/acraft50_expert \
RUN_NAME=expert \
bash run_acraft.sh

echo "[cmp] done $(date '+%F %T')"
