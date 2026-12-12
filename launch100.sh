#!/usr/bin/env bash
cd /home/hmw/Project/fl_moe || exit 1
chmod +x rounds100.sh
nohup bash rounds100.sh A > /tmp/laneA100.log 2>&1 < /dev/null &
sleep 3
nohup bash rounds100.sh B > /tmp/laneB100.log 2>&1 < /dev/null &
sleep 2
echo launched
