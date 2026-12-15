#!/bin/bash
# Puts key 10 (robe10, "red robe + turban (AI, 3D)") on the live try-on; key 8 and key 9 stay as they are:
#   RTV/live_ai.py, RTV/live_puppet.py   <- key 10's options added (depth_code_patch.py; off for the other keys)
#   RTV/live_shade.py                    <- gen/tools/depth/live_shade.py
#   RTV/live_server.py                   <- robe10 added (depth_patch.py)
#   RTV/live_web/thumbs/robe10.jpg       <- the turban garment's picture (robe8h.jpg)
# The same code options also go into the staging copy gen/out/garments/live_next (garment_live.sh copies from there:
# key 10 must not get lost). Backup of RTV's files first: gen/out/garments/deployed_before_<date_time>.
# With --restart the live server is restarted, only if nobody has a window open (checked twice).
# usage: gen/tools/depth/depth_live.sh [--restart]
set -u
P=/home/user/projects/VTON-advanced; R=$P/RTV; G=$P/gen; D=$G/tools/depth; N=$G/out/garments/live_next
RESTART=${1:-}
PY=~/miniconda3/envs/rtv/bin/python
for f in "$D/live_shade.py" "$D/depth_code_patch.py" "$D/depth_patch.py" "$R/live_web/thumbs/robe8h.jpg"; do
  [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
nobody_connected() {  # (as gen/tools/hat/hat_live.sh) no window open on the live try-on now, or no server running
  local log=$R/live_server.log on off last
  pgrep -f "python -u live_server.py" > /dev/null || return 0
  on=$(grep -ac "client connected from" "$log" 2>/dev/null); off=$(grep -ac "client disconnected from" "$log" 2>/dev/null)
  [ "${on:-0}" -gt "${off:-0}" ] && { echo "busy: $((on - off)) window(s) open"; return 1; }
  last=$(grep -a "served\|client connected from\|client disconnected from" "$log" 2>/dev/null | grep -av "BEV\|Threshold" | tail -1)
  case "$last" in *"client disconnected from"*|"") return 0 ;; *) echo "busy: $last"; return 1 ;; esac
}
if [ "$RESTART" = "--restart" ]; then
  nobody_connected || { echo "somebody uses the live try-on: nothing changed, try later"; exit 1; }
  nvidia-smi > /dev/null 2>&1 || { echo "nvidia-smi fails (driver?): nothing changed"; exit 1; }
fi
STAMP=$(date '+%Y%m%d_%H%M%S'); BK=$G/out/garments/deployed_before_$STAMP
mkdir -p "$BK" "$BK/live_next"
for f in live_server.py live_ai.py live_puppet.py live_shade.py; do [ -f "$R/$f" ] && cp -p "$R/$f" "$BK/$f"; done
for f in live_server.py live_ai.py live_puppet.py live_shade.py; do [ -f "$N/$f" ] && cp -p "$N/$f" "$BK/live_next/$f"; done
# everything is made in a work folder first and checked; then copied in
W=$BK/new; mkdir -p "$W"
cp "$R/live_ai.py" "$R/live_puppet.py" "$R/live_server.py" "$W/"
python3 "$D/depth_code_patch.py" "$W" || { echo "code patch failed: nothing changed"; exit 1; }
grep -q '"robe10"' "$W/live_server.py" || python3 "$D/depth_patch.py" "$W/live_server.py" || { echo "server patch failed: nothing changed"; exit 1; }
for f in live_ai.py live_puppet.py live_server.py; do
  $PY -c "import ast, sys; ast.parse(open(sys.argv[1]).read())" "$W/$f" || { echo "$f does not parse: nothing changed"; exit 1; }
done
cp "$D/live_shade.py" "$R/live_shade.py"
cp "$W/live_ai.py" "$R/live_ai.py" && cp "$W/live_puppet.py" "$R/live_puppet.py" && cp "$W/live_server.py" "$R/live_server.py"
[ -f "$R/live_web/thumbs/robe10.jpg" ] || cp "$R/live_web/thumbs/robe8h.jpg" "$R/live_web/thumbs/robe10.jpg"
echo "RTV: key 10 in place (backup: $BK)"
# the staging copy
if [ -d "$N" ]; then
  python3 "$D/depth_code_patch.py" "$N" && cp "$D/live_shade.py" "$N/live_shade.py"
  if grep -q '"robe8h"' "$N/live_server.py" && ! grep -q '"robe10"' "$N/live_server.py"; then python3 "$D/depth_patch.py" "$N/live_server.py"; fi
  echo "live_next: key 10 in place"
fi
[ "$RESTART" = "--restart" ] || { echo "key 10 appears at the live server's next start"; exit 0; }
# restart (checked once more: somebody may have come in the meantime)
nobody_connected || { echo "somebody came: not restarted (key 10 appears at the next start)"; exit 1; }
cp -p "$R/live_server.log" "$BK/live_server.log" 2>/dev/null
tmux kill-session -t rtv-live 2>/dev/null
sleep 3
(cd "$R" && tmux new-session -d -s rtv-live "./start_live.sh 2>&1 | tee live_server.log")
for i in $(seq 1 90); do
  sleep 2
  grep -aq "^  garments: " "$R/live_server.log" 2>/dev/null && break
done
grep -a "^  garments: \|skipping\|Traceback\|Error" "$R/live_server.log" | head -5
if grep -a "^  garments: " "$R/live_server.log" | grep -q "\brobe10\b"; then
  echo "live: robe10 is in the menu"
else
  echo "NOT in the menu: see RTV/live_server.log (old files in $BK)"; exit 1
fi
