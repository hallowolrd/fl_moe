#!/usr/bin/env bash
cd /home/hmw/Project/fl_moe || exit 1
chmod +x run_new.sh
nohup bash run_new.sh 0 uniform 0 30 unif_new   > /tmp/w1a.log 2>&1 < /dev/null &
sleep 3
nohup bash run_new.sh 1 craft 0.3 30 craft_e03 > /tmp/w1b.log 2>&1 < /dev/null &
sleep 1
echo wave1_launched
