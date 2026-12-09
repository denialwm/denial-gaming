#!/bin/sh
# On the Pad 4 as logix: stop every AION 2 process and its Proton session.
for p in $(pgrep -f 'AION2.(exe|Engine)'); do kill $p; done
for p in $(pgrep -f 'system32.steam\.exe'); do kill $p; done
i=0; while [ $i -lt 20 ]; do pgrep -f '[p]roton waitforexitandrun' >/dev/null || break; i=$((i+1)); sleep 1; done
for p in $(pgrep -f 'AION2.(exe|Engine)'); do kill -9 $p; done
