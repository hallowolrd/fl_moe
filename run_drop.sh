#!/usr/bin/env bash
# 正则化探针：uniform + dropout 0.1 + wd 1e-4，LE=5
set -u
ulimit -n 4000 || true
cd /home/hmw/Project/fl_moe || exit 1
PY=/data1/hmw/envs/fl_moe/bin/python
export OMP_NUM_THREADS=4
CUDA_VISIBLE_DEVICES=0 "$PY" -u algorithms/uniform.py \
  --dataset cifar10 --alpha 0.1 --dirichlet-sample-balance unbalanced \
  --num-clients 100 --frac 0.1 --rounds 40 --local-epochs 5 --batch-size 20 \
  --num-workers 2 --data-augmentation true --num-experts 4 --top-k 2 \
  --transformer-layers 6 --hidden-dim 256 --attention-heads 4 --patch-size 4 \
  --expert-hidden-dim 1024 --moe-block-indices 2 4 6 \
  --dropout 0.1 --aux-loss-coef 0.0 --capacity-factor 0.0 \
  --optimizer sgd --lr 0.005 --momentum 0 --weight-decay 0.0001 --seed 0 \
  --run-name unif_drop --output-dir outputs/unif_drop > /tmp/unif_drop.log 2>&1
echo "EXIT $? tag=unif_drop"
