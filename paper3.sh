#!/usr/bin/env bash
# 论文口径三臂对照（重跑版：解决 fd 泄漏 —— 限 num-workers + 提高 ulimit）
#   uniform   : FedAvg，专家位移 ≈ 1e-3
#   craft01   : CRAFT，每块位移 0.1（论文 η_g）
#   fedavg01  : 对照，方向=平均但位移同样 0.1
set -u
ulimit -n 4000 || true
cd /home/hmw/Project/fl_moe || exit 1
PY=/data1/hmw/envs/fl_moe/bin/python
export OMP_NUM_THREADS=4

COMMON=(
  --dataset cifar10 --alpha 0.1 --dirichlet-sample-balance unbalanced
  --num-clients 100 --frac 0.1 --rounds 50 --local-epochs 1 --batch-size 20
  --num-workers 2
  --data-augmentation true --num-experts 4 --top-k 2
  --transformer-layers 6 --hidden-dim 256 --attention-heads 4 --patch-size 4
  --expert-hidden-dim 1024 --moe-block-indices 2 4 6
  --dropout 0.0 --aux-loss-coef 0.0 --capacity-factor 0.0
  --optimizer sgd --lr 0.005 --momentum 0 --weight-decay 0.000 --seed 0
)

lane=${1:-A}

if [ "$lane" = "A" ]; then
  echo "[A] uniform start $(date +%T)"
  CUDA_VISIBLE_DEVICES=0 "$PY" -u algorithms/uniform.py "${COMMON[@]}" \
    --run-name uniform --output-dir outputs/paperA_uniform > /tmp/paperA_uniform.log 2>&1
  echo "[A] uniform done $(date +%T), fedavg01 start"
  CUDA_VISIBLE_DEVICES=0 "$PY" -u algorithms/acraft.py "${COMMON[@]}" \
    --acraft-group-mode module --acraft-target-source samples \
    --acraft-mode fedavg --acraft-eta-mode absolute --acraft-target-step 0.1 \
    --run-name fedavg01 --output-dir outputs/paperA_fedavg01 > /tmp/paperA_fedavg01.log 2>&1
  echo "[A] done $(date +%T)"
else
  echo "[B] craft01 start $(date +%T)"
  CUDA_VISIBLE_DEVICES=1 "$PY" -u algorithms/acraft.py "${COMMON[@]}" \
    --acraft-group-mode module --acraft-target-source samples \
    --acraft-eta-mode absolute --acraft-target-step 0.1 \
    --run-name craft01 --output-dir outputs/paperA_craft01 > /tmp/paperA_craft01.log 2>&1
  echo "[B] done $(date +%T)"
fi
