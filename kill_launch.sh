#!/usr/bin/env bash
cd /home/hmw/Project/fl_moe || exit 1
for p in $(pgrep -f "bash orch.sh"); do kill -9 "$p" 2>/dev/null && echo "killed orch pid=$p"; done
sleep 1
nohup bash run_new.sh 0 craft 0.1 30 craft_e01 > /tmp/w2a.log 2>&1 < /dev/null &
sleep 3
nohup bash run_new.sh 1 craft 0.2 30 craft_e02 > /tmp/w2b.log 2>&1 < /dev/null &
sleep 10
echo "--- 在跑的臂 ---"
ps -eo etime,cmd | grep "[r]un_new.sh" | awk '{print $1, $NF}'
echo "--- 显存 ---"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
