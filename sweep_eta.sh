#!/usr/bin/env bash
# η_g 敏感性扫描（CRAFT 单臂）
#   与 paper3.sh 除 --acraft-target-step 外逐字一致，seed 0 / 50 轮。
#   用法:  bash sweep_eta.sh A     # GPU0: 0.01, 0.03
#          bash sweep_eta.sh B     # GPU1: 0.3,  1.0
#   η=0.1 已有结果（outputs/paperA_craft01），故不重跑。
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
  LIST="0.01:eta001:0 0.03:eta003:0"
else
  LIST="0.3:eta030:1 1.0:eta100:1"
fi

for item in $LIST; do
  step=${item%%:*}
  rest=${item#*:}
  name=${rest%%:*}
  gpu=${rest##*:}

  echo "[$lane] eta=$step run=$name gpu=$gpu start $(date +%T)"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u algorithms/acraft.py "${COMMON[@]}" \
    --acraft-group-mode module --acraft-target-source samples \
    --acraft-eta-mode absolute --acraft-target-step "$step" \
    --run-name "$name" --output-dir "outputs/$name" \
    > "/tmp/${name}.log" 2>&1
  rc=$?
  echo "[$lane] eta=$step run=$name done $(date +%T) rc=$rc"

  # 失败即留痕，便于事后看是不是发散/NaN/fd
  if [ "$rc" -ne 0 ]; then
    echo "[$lane] !! $name 非零退出，日志尾部："
    tail -25 "/tmp/${name}.log" || true
  fi
done

echo "[$lane] ALL DONE $(date +%T)"
