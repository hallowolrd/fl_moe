#!/usr/bin/env bash
cd /home/hmw/Project/fl_moe || exit 1
nohup bash run_le5.sh 1 craft 25 craft_le5 0.1 > /tmp/l5b.log 2>&1 < /dev/null &
sleep 10
ps -eo etime,cmd | grep "[r]un_le5.sh" | awk '{print $1, $NF}'
tail -3 /tmp/craft_le5.log
