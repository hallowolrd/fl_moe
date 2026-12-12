#!/usr/bin/env bash
cd /home/hmw/Project/fl_moe || exit 1
nohup bash probe_nat_new.sh > /dev/null 2>&1 < /dev/null &
sleep 1
echo launched
