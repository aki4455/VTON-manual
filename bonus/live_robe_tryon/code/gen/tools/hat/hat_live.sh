#!/bin/bash
# Puts the red robe + turban garment (key robe8h, "red robe + turban (AI)", key 9 on the page) on the live try-on:
#   RTV/live_hat.py            <- gen/tools/hat/live_hat.py
#   RTV/live_server.py         <- RTV's own, with the turban added (gen/tools/hat/hat_patch.py; key 8 unchanged)
#   RTV/assets/hats/turban/    <- gen/out/hat/turban/views/hat3d.npz (gen/tools/hat/hat_views.py)
#   RTV/live_web/thumbs/robe8h.jpg <- gen/out/hat/turban/robe8h_thumb.jpg
# after a backup of RTV's own files in gen/out/garments/deployed_before_<date_time>; with --restart the live server
# is restarted, only if nobody has a window open (checked twice).
# usage: gen/tools/hat/hat_live.sh [--restart]
set -u
P=/home/user/projects/VTON-advanced; R=$P/RTV; G=$P/gen; H=$G/tools/hat; D=$G/out/hat/turban
RESTART=${1:-}
for f in "$H/live_hat.py" "$H/hat_patch.py" "$D/views/hat3d.npz" "$D/robe8h_thumb.jpg"; do
  [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
nobody_connected() {  # (as gen/tools/garment_live.sh) no window open on the live try-on now, or no server running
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
mkdir -p "$BK"
cp -p "$R/live_server.py" "$BK/live_server.py"
[ -f "$R/live_hat.py" ] && cp -p "$R/live_hat.py" "$BK/live_hat.py"
[ -d "$R/assets/hats/turban" ] && cp -rp "$R/assets/hats/turban" "$BK/hats_turban"
[ -f "$R/live_web/thumbs/robe8h.jpg" ] && cp -p "$R/live_web/thumbs/robe8h.jpg" "$BK/robe8h.jpg"
# the code
cp "$R/live_server.py" "$BK/live_server.patched.py"
if grep -q '"robe8h"' "$R/live_server.py"; then
  echo "live_server.py: already has the turban"
else
  python3 "$H/hat_patch.py" "$BK/live_server.patched.py" || { echo "patch failed: nothing changed"; exit 1; }
  ~/miniconda3/envs/rtv/bin/python -c "import ast, sys; ast.parse(open(sys.argv[1]).read())" "$BK/live_server.patched.py" \
    || { echo "patched file does not parse: nothing changed"; exit 1; }
  cp "$BK/live_server.patched.py" "$R/live_server.py" && echo "live_server.py: turban added (old one in $BK)"
fi
cp "$H/live_hat.py" "$R/live_hat.py" && echo "live_hat.py: in place"
# the files
mkdir -p "$R/assets/hats/turban"
cp "$D/views/hat3d.npz" "$R/assets/hats/turban/hat3d.npz"
cp "$D/robe8h_thumb.jpg" "$R/live_web/thumbs/robe8h.jpg"
echo "files in place; backup: $BK"
[ "$RESTART" = "--restart" ] || { echo "the garment appears at the live server's next start"; exit 0; }
# restart (checked once more: somebody may have come in the meantime)
nobody_connected || { echo "somebody came: not restarted (the garment appears at the next start)"; exit 1; }
cp -p "$R/live_server.log" "$BK/live_server.log" 2>/dev/null
tmux kill-session -t rtv-live 2>/dev/null
sleep 3
(cd "$R" && tmux new-session -d -s rtv-live "./start_live.sh 2>&1 | tee live_server.log")
for i in $(seq 1 90); do
  sleep 2
  grep -aq "^  garments: " "$R/live_server.log" 2>/dev/null && break
done
grep -a "^  garments: \|skipping\|Traceback\|Error" "$R/live_server.log" | head -5
if grep -a "^  garments: " "$R/live_server.log" | grep -q "\brobe8h\b"; then
  echo "live: robe8h is in the menu"
else
  echo "NOT in the menu: see RTV/live_server.log (old files and code in $BK)"; exit 1
fi
