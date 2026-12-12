#!/usr/bin/env bash
# 用法: bash run_le.sh <gpu> <le> <rounds> <tag>
set -u
ulimit -n 4000 || true
cd /home/hmw/Project/fl_moe || exit 1
PY=/data1/hmw/envs/fl_moe/bin/python
export OMP_NUM_THREADS=4
gpu=$1; le=$2; rounds=$3; tag=$4
COMMON=(
  --dataset cifar10 --alpha 0.1 --dirichlet-sample-balance unbalanced
  --num-clients 100 --frac 0.1 --rounds "$rounds" --local-epochs "$le" --batch-size 20
  --num-workers 2
  --data-augmentation true --num-experts 4 --top-k 2
  --transformer-layers 6 --hidden-dim 256 --attention-heads 4 --patch-size 4
  --expert-hidden-dim 1024 --moe-block-indices 2 4 6
  --dropout 0.0 --aux-loss-coef 0.0 --capacity-factor 0.0
  --optimizer sgd --lr 0.005 --momentum 0 --weight-decay 0.000 --seed 0
)
CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u algorithms/uniform.py "${COMMON[@]}" \
  --run-name "$tag" --output-dir "outputs/$tag" > "/tmp/${tag}.log" 2>&1
echo "EXIT $? tag=$tag"
