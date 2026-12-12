#!/usr/bin/env bash
cd /home/hmw/Project/fl_moe || exit 1
chmod +x run_le.sh
nohup bash run_le.sh 0 3 20 unif_le3 > /tmp/le_a.log 2>&1 < /dev/null &
sleep 4
nohup bash run_le.sh 1 5 12 unif_le5 > /tmp/le_b.log 2>&1 < /dev/null &
sleep 6
ps -eo etime,cmd | grep "[r]un_le.sh" | awk '{print $1, $NF}'
