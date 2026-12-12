#!/usr/bin/env bash
cd /home/hmw/Project/fl_moe || exit 1
nohup bash run_gen.sh 0 uniform 20 15 unif_le20 > /tmp/le20.log 2>&1 < /dev/null &
sleep 10
ps -eo etime,cmd | grep "[r]un_gen.sh" | awk '{print $1, $NF}'
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
free -g | head -2
