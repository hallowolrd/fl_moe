#!/usr/bin/env bash
# B 方案：专家步长放大扫描（2 条并发通道，避免一次性压满机器）
# 场景：100 客户端 / 每轮 10 个 / 8 专家 top-1 / LE1 / lr0.01 / 20 轮
set -u
cd /home/hmw/Project/fl_moe || exit 1
PY=/data1/hmw/envs/fl_moe/bin/python
export OMP_NUM_THREADS=4

COMMON=(
  --dataset cifar10 --alpha 0.1 --dirichlet-sample-balance unbalanced
  --num-clients 100 --frac 0.1 --rounds 20 --local-epochs 1 --batch-size 64
  --data-augmentation true --num-experts 8 --top-k 1
  --transformer-layers 6 --hidden-dim 256 --attention-heads 4 --patch-size 4
  --expert-hidden-dim 1024 --moe-block-indices 2 4 6
  --dropout 0.0 --aux-loss-coef 0.0 --capacity-factor 0.0
  --optimizer sgd --lr 0.01 --momentum 0 --weight-decay 0.000 --seed 0
  --acraft-group-mode module --acraft-target-source samples
)

run() {  # $1=gpu  $2=tag  $3..=extra
  local gpu=$1 tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu "$PY" -u algorithms/acraft.py "${COMMON[@]}" "$@" \
    --run-name "$tag" --output-dir "outputs/scale_$tag" \
    > "/tmp/scale_$tag.log" 2>&1
}

echo "[laneB] fedavg10 start $(date +%T)"
run 1 fedavg10 --acraft-mode fedavg --acraft-eta-scale 10
echo "[laneB] fedavg10 done, fedavg40 start $(date +%T)"
run 1 fedavg40 --acraft-mode fedavg --acraft-eta-scale 40
echo "[laneB] done $(date +%T)"
