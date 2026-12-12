#!/usr/bin/env bash
cd /home/hmw/Project/fl_moe || exit 1
echo "ORCH start $(date +%T)" >> /tmp/orch.log
while pgrep -f "[r]un_new.sh" > /dev/null 2>&1; do sleep 20; done
echo "WAVE1_DONE $(date +%T)" >> /tmp/orch.log
nohup bash run_new.sh 0 craft 0.1 30 craft_e01 > /tmp/w2a.log 2>&1 < /dev/null &
sleep 3
nohup bash run_new.sh 1 craft 0.2 30 craft_e02 > /tmp/w2b.log 2>&1 < /dev/null &
wait
echo "WAVE2_DONE $(date +%T)" >> /tmp/orch.log
