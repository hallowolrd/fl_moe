#!/usr/bin/env bash
cd /home/hmw/Project/fl_moe || exit 1
chmod +x run_drop.sh
# 等 uniform 长跑收尾（以 summary.json 出现为准，避免匹配自身命令行）
while [ ! -f outputs/unif_le5_80/unif_le5_80/summary.json ]; do sleep 60; done
sleep 30
echo "QUEUE launch unif_drop $(date +%T)" >> /tmp/queue.log
nohup bash run_drop.sh > /tmp/q_drop.log 2>&1 < /dev/null &
sleep 5
echo "QUEUE started $(ps -eo cmd | grep -c '[r]un_drop.sh')" >> /tmp/queue.log
