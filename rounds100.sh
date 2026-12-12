#!/usr/bin/env bash
# 100 轮：uniform vs CRAFT η=0.1
#   目的：看差距是否继续拉开；同时产出客户端平均训练准确率与专家塌陷指标
#   除 --rounds 100 外，与 §3.1 论文口径逐字一致
#   用法: bash rounds100.sh A   # GPU0: uniform
#          bash rounds100.sh B   # GPU1: CRAFT
set -u
ulimit -n 4000 || true
cd /home/hmw/Project/fl_moe || exit 1
PY=/data1/hmw/envs/fl_moe/bin/python
export OMP_NUM_THREADS=4

COMMON=(
  --dataset cifar10 --alpha 0.1 --dirichlet-sample-balance unbalanced
  --num-clients 100 --frac 0.1 --rounds 100 --local-epochs 1 --batch-size 20
  --num-workers 2
  --data-augmentation true --num-experts 4 --top-k 2
  --transformer-layers 6 --hidden-dim 256 --attention-heads 4 --patch-size 4
  --expert-hidden-dim 1024 --moe-block-indices 2 4 6
  --dropout 0.0 --aux-loss-coef 0.0 --capacity-factor 0.0
  --optimizer sgd --lr 0.005 --momentum 0 --weight-decay 0.000 --seed 0
)

lane=${1:-A}

if [ "$lane" = "A" ]; then
  echo "[A] uniform 100轮 start $(date +%T)"
  CUDA_VISIBLE_DEVICES=0 "$PY" -u algorithms/uniform.py "${COMMON[@]}" \
    --run-name uniform --output-dir outputs/r100_uniform > /tmp/r100_uniform.log 2>&1
  echo "[A] uniform done $(date +%T) rc=$?"
else
  echo "[B] CRAFT 100轮 start $(date +%T)"
  CUDA_VISIBLE_DEVICES=1 "$PY" -u algorithms/acraft.py "${COMMON[@]}" \
    --acraft-group-mode module --acraft-target-source samples \
    --acraft-eta-mode absolute --acraft-target-step 0.1 \
    --run-name craft01 --output-dir outputs/r100_craft01 > /tmp/r100_craft01.log 2>&1
  echo "[B] craft done $(date +%T) rc=$?"
fi
echo "[$lane] ALL DONE $(date +%T)"
