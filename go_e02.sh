#!/usr/bin/env bash
cd /home/hmw/Project/fl_moe || exit 1
nohup bash run_le5.sh 1 craft 80 craft_le5_e02 0.2 > /tmp/g_c.log 2>&1 < /dev/null &
sleep 12
ps -eo etime,cmd | grep "[r]un_le5.sh" | awk '{print $1, $NF}'
echo "--- 显存 ---"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
