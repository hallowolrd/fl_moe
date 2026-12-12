#!/usr/bin/env bash
# 论文口径复现：客户端 lr 0.005、batch 20、4 专家 top-2、每轮 10 个客户端、
# 服务端步长用绝对位移 0.1（= 论文 η_g）。uniform 不改，作为基准。
set -u
cd /home/hmw/Project/fl_moe || exit 1
PY=/data1/hmw/envs/fl_moe/bin/python
export OMP_NUM_THREADS=4

COMMON=(
  --dataset cifar10
  --alpha 0.1
  --dirichlet-sample-balance unbalanced
  --num-clients 100
  --frac 0.1
  --rounds 50
  --local-epochs 1
  --batch-size 20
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
  --lr 0.005
  --momentum 0
  --weight-decay 0.000
  --seed 0
)

craft() {  # $1=gpu $2=tag $3=eta_g
  CUDA_VISIBLE_DEVICES=$1 "$PY" -u algorithms/acraft.py "${COMMON[@]}" \
    --acraft-group-mode module --acraft-target-source samples \
    --acraft-eta-mode absolute --acraft-target-step "$3" \
    --run-name "$2" --output-dir "outputs/paper_$2" > "/tmp/paper_$2.log" 2>&1
}

echo "[lane1] uniform start $(date +%T)"
CUDA_VISIBLE_DEVICES=0 "$PY" -u algorithms/uniform.py "${COMMON[@]}" \
  --run-name uniform --output-dir outputs/paper_uniform > /tmp/paper_uniform.log 2>&1
echo "[lane1] uniform done, craft eta=0.03 start $(date +%T)"
craft 0 craft003 0.03
echo "[lane1] done $(date +%T)"
