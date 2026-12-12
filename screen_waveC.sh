#!/usr/bin/env bash
# 稀疏路由（8 专家 / top-1）下检验专家聚合是否开始产生影响。
# 目的：top-1 才会让专家按数据分工，专家聚合方式才有意义。
set -u
cd /home/hmw/Project/fl_moe || exit 1
export CUDA_VISIBLE_DEVICES=1
PY=/data1/hmw/envs/fl_moe/bin/python

COMMON=(
  --dataset cifar10
  --alpha 0.1
  --dirichlet-sample-balance unbalanced
  --num-clients 100
  --frac 0.1
  --rounds 20
  --local-epochs 1
  --batch-size 64
  --data-augmentation true
  --num-experts 8
  --top-k 1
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

nohup "$PY" -u algorithms/uniform.py "${COMMON[@]}" \
  --run-name uniform --output-dir outputs/screen_c_uniform \
  > /tmp/screen_c_uniform.log 2>&1 < /dev/null &

nohup "$PY" -u algorithms/acraft.py "${COMMON[@]}" \
  --acraft-group-mode module --acraft-target-source samples \
  --run-name acraft --output-dir outputs/screen_c_acraft \
  > /tmp/screen_c_acraft.log 2>&1 < /dev/null &

echo "[wave-c] launched at $(date '+%F %T')"
