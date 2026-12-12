#!/usr/bin/env bash
cd /home/hmw/Project/fl_moe || exit 1
chmod +x run_opt.sh
nohup bash run_opt.sh 0 uniform adamw 0.001 0.0 0.01 40 unif_adamw > /tmp/o_a.log 2>&1 < /dev/null &
sleep 4
nohup bash run_opt.sh 1 uniform sgd 0.005 0.9 0.0 40 unif_sgd09 > /tmp/o_b.log 2>&1 < /dev/null &
sleep 8
ps -eo etime,cmd | grep "[r]un_opt.sh" | awk '{print $1, $NF}'
