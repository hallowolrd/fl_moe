#!/usr/bin/env bash
# 每 5 分钟记录一次：轮数 / 主进程 fd / 子进程数 / 最新 test_acc
while true; do
  ts=$(date +%H:%M:%S)
  line="[$ts]"
  for n in eta001 eta030 eta003 eta100; do
    log=/tmp/$n.log
    [ -f "$log" ] || continue
    r=$(grep -c "client_train_time" "$log")
    acc=$(grep -o "test_acc=[0-9.]*%" "$log" | tail -1)
    line="$line $n:r=$r,$acc"
  done
  fd1=$(ls /proc/80398/fd 2>/dev/null | wc -l)
  fd2=$(ls /proc/80421/fd 2>/dev/null | wc -l)
  c1=$(ps --ppid 80398 --no-headers 2>/dev/null | wc -l)
  c2=$(ps --ppid 80421 --no-headers 2>/dev/null | wc -l)
  line="$line | A:fd=$fd1,ch=$c1 B:fd=$fd2,ch=$c2"
  echo "$line" >> /tmp/eta_watch.log
  sleep 300
done
