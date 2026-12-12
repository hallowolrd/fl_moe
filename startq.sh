#!/usr/bin/env bash
cd /home/hmw/Project/fl_moe || exit 1
nohup bash queue.sh > /dev/null 2>&1 < /dev/null &
sleep 1
echo queue_armed
