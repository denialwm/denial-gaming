#!/bin/sh
# On the Pad 4 as logix: link the x86-64 steamclient for Proton, launch AION 2, wait for it.
ln -sfn ~/.local/share/Steam/linux64 ~/.steam/sdk64
ln -sfn ~/.local/share/Steam/linux32 ~/.steam/sdk32
export DISPLAY=:0 XDG_RUNTIME_DIR=/run/user/1000
~/.local/bin/steam steam://rungameid/3393110 >/dev/null 2>&1 &
i=0
while [ $i -lt 60 ]; do
	ps -eo args | grep -v '[s]team.exe' | grep -q 'Win64/[A]ION2.exe' && break
	i=$((i+1)); sleep 2
done
sleep 30
ps -eo pid,etime,pcpu,rss,args | grep -i '[a]ion2' | cut -c1-140
