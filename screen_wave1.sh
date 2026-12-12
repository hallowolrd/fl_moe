#!/usr/bin/env bash
# 场景筛选第一波：找 ACRAFT 能赢的配置（α 固定 0.1，每轮 10 个客户端）
set -u
cd /home/hmw/Project/fl_moe || exit 1
export CUDA_VISIBLE_DEVICES=1
PY=/data1/hmw/envs/fl_moe/bin/python

COMMON=(
  --dataset cifar10
  --alpha 0.1
  --dirichlet-sample-balance unbalanced
  --rounds 25
  --local-epochs 1
  --batch-size 64
  --data-augmentation true
  --num-experts 4
  --top-k 2
  --transformer-layers 6
  --hidden-dim 256
  --attention-heads 4
  --patch-size 4
  --expert-hidden-dim 1024
  --moe-block-indices 2 4 6
  --dropout 0.0
  --aux-loss-coef 0.0
  --capacity-factor 0.0
  --optimizer sgd
  --lr 0.01
  --momentum 0
  --weight-decay 0.000
  --seed 0
)

# B0: 100 客户端，每轮 10 个参与（frac=0.1），FedAvg
nohup "$PY" -u algorithms/uniform.py "${COMMON[@]}" \
  --num-clients 100 --frac 0.1 \
  --run-name uniform --output-dir outputs/screen_b_uniform \
  > /tmp/screen_b_uniform.log 2>&1 < /dev/null &

# B1: 同上，ACRAFT（论文默认 module 分组 + 样本量目标）
nohup "$PY" -u algorithms/acraft.py "${COMMON[@]}" \
  --num-clients 100 --frac 0.1 \
  --acraft-group-mode module --acraft-target-source samples \
  --run-name acraft --output-dir outputs/screen_b_acraft \
  > /tmp/screen_b_acraft.log 2>&1 < /dev/null &

# A1: 现场景（10 客户端全参与），只把 rho 换成样本量 + 论文 module 分组
nohup "$PY" -u algorithms/acraft.py "${COMMON[@]}" \
  --num-clients 10 --frac 1.0 \
  --acraft-group-mode module --acraft-target-source samples \
  --run-name acraft --output-dir outputs/screen_a_acraft \
  > /tmp/screen_a_acraft.log 2>&1 < /dev/null &

echo "[wave1] launched 3 runs at $(date '+%F %T')"
