#!/usr/bin/env bash
# 测量"自然等权平均位移"的真实范数：eta_mode=norm_match 会让每块位移 = FedAvg 位移
set -u
ulimit -n 4000 || true
cd /home/hmw/Project/fl_moe || exit 1
PY=/data1/hmw/envs/fl_moe/bin/python
export OMP_NUM_THREADS=4
CUDA_VISIBLE_DEVICES=0 "$PY" -u algorithms/acraft.py \
  --dataset cifar10 --alpha 0.1 --dirichlet-sample-balance unbalanced \
  --num-clients 100 --frac 0.1 --rounds 2 --local-epochs 1 --batch-size 20 \
  --num-workers 2 --data-augmentation true --num-experts 4 --top-k 2 \
  --transformer-layers 6 --hidden-dim 256 --attention-heads 4 --patch-size 4 \
  --expert-hidden-dim 1024 --moe-block-indices 2 4 6 \
  --dropout 0.0 --aux-loss-coef 0.0 --capacity-factor 0.0 \
  --optimizer sgd --lr 0.005 --momentum 0 --weight-decay 0.000 --seed 0 \
  --acraft-group-mode module --acraft-target-source samples \
  --acraft-eta-mode norm_match \
  --run-name probe_norm --output-dir outputs/probe_norm > /tmp/probe_norm.log 2>&1
