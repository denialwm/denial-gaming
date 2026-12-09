#!/bin/sh
# On the Pad 4 as logix: stop AION 2, set Proton user settings from $1 (python dict body), relaunch.
for p in $(pgrep -f 'AION2\.exe -steam'); do kill $p; done
for p in $(pgrep -f 'system32.steam\.exe'); do kill $p; done
i=0; while [ $i -lt 20 ]; do pgrep -f '[p]roton waitforexitandrun' >/dev/null || break; i=$((i+1)); sleep 1; done
printf 'user_settings = {\n%s\n}\n' "$1" > "$HOME/.local/share/Steam/steamapps/common/Proton - Experimental/user_settings.py"
rm -f /tmp/perf-*.map ~/steam-3393110.log
sh ~/aion-launch.sh | cut -c1-70
