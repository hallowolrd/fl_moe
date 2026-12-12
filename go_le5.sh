#!/usr/bin/env bash
cd /home/hmw/Project/fl_moe || exit 1
chmod +x run_le5.sh
nohup bash run_le5.sh 0 uniform 25 unif_le5_long > /tmp/l5a.log 2>&1 < /dev/null &
sleep 4
nohup bash run_le5.sh 1 craft 25 craft_le5 > /tmp/l5b.log 2>&1 < /dev/null &
sleep 6
ps -eo etime,cmd | grep "[r]un_le5.sh" | awk '{print $1, $NF}'
