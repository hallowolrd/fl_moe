#!/usr/bin/env bash
cd /home/hmw/Project/fl_moe || exit 1
chmod +x run_200.sh
while [ ! -f outputs/unif_drop/unif_drop/summary.json ]; do sleep 60; done
sleep 60
echo "QUEUE2 launch craft_200 $(date +%T)" >> /tmp/queue2.log
nohup bash run_200.sh 0 craft 200 craft_200 0.1 > /tmp/q2.log 2>&1 < /dev/null &
sleep 5
echo "QUEUE2 started" >> /tmp/queue2.log
