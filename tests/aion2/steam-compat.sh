#!/bin/sh
# On the Pad 4 as logix: stop Steam, map app $1 to compat tool $2 in config.vdf, start Steam again.
APP=$1 TOOL=$2 C=$HOME/.local/share/Steam/config/config.vdf
export DISPLAY=:0 XDG_RUNTIME_DIR=/run/user/1000
~/.local/bin/steam -shutdown >/dev/null 2>&1
i=0; while [ $i -lt 30 ]; do pgrep -x steam >/dev/null || break; i=$((i+1)); sleep 1; done
pgrep -x steam >/dev/null && { echo "steam still running"; exit 1; }
cp "$C" "$C.bak"
python3 -I - "$C" "$APP" "$TOOL" <<'PY'
import sys, re
path, app, tool = sys.argv[1:]
s = open(path).read()
# Drop any mapping this app already has, then add the new one.
s = re.sub(r"\t\t\t\t\t\"" + app + r"\"\n\t\t\t\t\t\{\n(?:\t\t\t\t\t\t[^\n]*\n)*?\t\t\t\t\t\}\n", "", s)
entry = f'\t\t\t\t\t"{app}"\n\t\t\t\t\t{{\n\t\t\t\t\t\t"name"\t\t"{tool}"\n\t\t\t\t\t\t"config"\t\t""\n\t\t\t\t\t\t"priority"\t\t"250"\n\t\t\t\t\t}}\n'
if '"CompatToolMapping"' in s:
    s = re.sub(r'(\t\t\t\t"CompatToolMapping"\n\t\t\t\t\{\n)', lambda m: m.group(1) + entry, s, count=1)
else:
    s = s.replace('\t\t\t"Steam"\n\t\t\t{\n', '\t\t\t"Steam"\n\t\t\t{\n\t\t\t\t"CompatToolMapping"\n\t\t\t\t{\n' + entry + '\t\t\t\t}\n', 1)
open(path, "w").write(s)
PY
grep -n -A8 CompatToolMapping "$C" | head -10
nohup ~/.local/bin/steam -silent >/dev/null 2>&1 &
