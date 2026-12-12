#!/usr/bin/env bash
# 通用跑臂脚本（新训练配置：lr 0.01 + momentum 0.9）
#   用法: bash run_new.sh <gpu> <uniform|craft> <eta> <rounds> <tag>
#   例:   bash run_new.sh 0 uniform 0 30 unif_new
#         bash run_new.sh 1 craft 0.3 30 craft_e03
set -u
ulimit -n 4000 || true
cd /home/hmw/Project/fl_moe || exit 1
PY=/data1/hmw/envs/fl_moe/bin/python
export OMP_NUM_THREADS=4

gpu=$1; algo=$2; eta=$3; rounds=$4; tag=$5

COMMON=(
  --dataset cifar10 --alpha 0.1 --dirichlet-sample-balance unbalanced
  --num-clients 100 --frac 0.1 --rounds "$rounds" --local-epochs 1 --batch-size 20
  --num-workers 2
  --data-augmentation true --num-experts 4 --top-k 2
  --transformer-layers 6 --hidden-dim 256 --attention-heads 4 --patch-size 4
  --expert-hidden-dim 1024 --moe-block-indices 2 4 6
  --dropout 0.0 --aux-loss-coef 0.0 --capacity-factor 0.0
  --optimizer sgd --lr 0.01 --momentum 0.9 --weight-decay 0.000 --seed 0
)

if [ "$algo" = "uniform" ]; then
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u algorithms/uniform.py "${COMMON[@]}" \
    --run-name "$tag" --output-dir "outputs/$tag" > "/tmp/${tag}.log" 2>&1
else
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u algorithms/acraft.py "${COMMON[@]}" \
    --acraft-group-mode module --acraft-target-source samples \
    --acraft-eta-mode absolute --acraft-target-step "$eta" \
    --run-name "$tag" --output-dir "outputs/$tag" > "/tmp/${tag}.log" 2>&1
fi
echo "EXIT $? tag=$tag"
