#!/usr/bin/env bash
cd /home/hmw/Project/fl_moe || exit 1
nohup bash run_le.sh 0 10 30 unif_le10 > /tmp/le10.log 2>&1 < /dev/null &
sleep 10
ps -eo etime,cmd | grep "[r]un_le" | awk '{print $1, $NF}'
echo "--- GPU ---"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
free -g | head -2
