#!/usr/bin/env bash
cd /home/hmw/Project/fl_moe || exit 1
chmod +x run_gen.sh
for p in $(pgrep -f "[r]un_200.sh"); do kill -9 "$p" 2>/dev/null && echo "killed $p"; done
sleep 4
nohup bash run_gen.sh 0 uniform 10 70 unif_le10_70 > /tmp/p_a.log 2>&1 < /dev/null &
sleep 4
nohup bash run_gen.sh 1 craft 10 70 craft_le10_70 0.1 > /tmp/p_b.log 2>&1 < /dev/null &
sleep 10
ps -eo etime,cmd | grep "[r]un_gen.sh" | awk '{print $1, $NF}'
