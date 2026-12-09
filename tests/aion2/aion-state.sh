#!/bin/sh
# On the Pad: wait until the big game process is $1 seconds old (max 4 min), then print its state.
want=${1:-120}; i=0
while [ $i -lt 120 ]; do
  p=$(ps -eo pid,rss,args | grep '[W]in64.AION2.exe' | sort -k2 -n | tail -1 | awk '{print $1}')
  [ -n "$p" ] && [ "$(ps -o etimes= -p $p)" -ge "$want" ] && break
  i=$((i+1)); sleep 2
done
echo pid=$p $(ps -o etime=,pcpu=,rss= -p $p)
for t in /proc/$p/task/*; do echo "$(awk '{print $14+$15}' $t/stat) $(cat $t/comm) $(cat $t/wchan)"; done | sort -rn | head -4
ls -l ~/steam-3393110.log | awk '{print "log", $5}'
cat /sys/class/power_supply/qcom-battmgr-bat/capacity
