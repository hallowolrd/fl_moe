#!/usr/bin/env bash
cd /home/hmw/Project/fl_moe || exit 1
nohup bash run_200.sh 1 uniform 200 unif_200 > /tmp/g200a.log 2>&1 < /dev/null &
sleep 3
nohup bash queue2.sh > /dev/null 2>&1 < /dev/null &
sleep 8
ps -eo etime,cmd | grep "[r]un_200.sh" | awk '{print $1, $NF}'
