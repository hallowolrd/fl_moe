#!/usr/bin/env bash
cd /home/hmw/Project/fl_moe || exit 1
nohup bash run_le5.sh 0 uniform 80 unif_le5_80 > /tmp/g_a.log 2>&1 < /dev/null &
sleep 4
nohup bash run_le5.sh 1 craft 80 craft_le5_80 0.1 > /tmp/g_b.log 2>&1 < /dev/null &
sleep 8
ps -eo etime,cmd | grep "[r]un_le5.sh" | awk '{print $1, $NF}'
