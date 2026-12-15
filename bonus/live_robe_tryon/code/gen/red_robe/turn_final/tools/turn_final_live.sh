#!/bin/bash
# Puts key 15 (robe15, red) and key 16 (robe16, deep red) on the live try-on: the turning plan's final keys
# (gen/red_robe/turn_final/README.md). Keys 1-14 stay as they are: the new code changes the drawing only for picture
# and headdress folders that have an options.json (only the new keys' do).
# Files (backup first: gen/out/garments/deployed_before_<date_time>):
#   RTV/live_puppet.py, RTV/live_hat.py          <- gen/red_robe/turn_final/code (tasks 7 and 9; only if RTV's are still
#                                                   the versions they were made from, else stop)
#   RTV/assets/puppets/red_robe_turn, red_robe_turn_deep <- gen/red_robe/turn_views/puppet_red, puppet_deep
#   RTV/assets/ai_robe_turn, ai_robe_turn_deep    <- gen/garments/red_robe_turn(_deep)/ai (net.pt, net_fp16.engine)
#   RTV/assets/hats/turban_v4                     <- gen/out/hat/turban_v4 (hat3d.npz, options.json)
#   RTV/live_web/thumbs/robe15.jpg, robe16.jpg    <- gen/red_robe/turn_final/thumbs
#   RTV/live_server.py (and gen/out/garments/live_next's) <- robe15 and robe16 added (turn_final_patch.py)
# With --restart the live server is restarted only if nobody has a window open (checked twice); --restart-anyway also
# with an open window that is not streaming (ONLY when its owner agreed). Without: the keys come at the next start.
# Undo: copy the backup's live_server.py, live_puppet.py, live_hat.py back into RTV, restart.
# usage: gen/red_robe/turn_final/tools/turn_final_live.sh [--restart | --restart-anyway]
set -u
P=/home/user/projects/VTON-advanced; R=$P/RTV; G=$P/gen; F=$G/red_robe/turn_final; N=$G/out/garments/live_next
RESTART=${1:-}
PY=~/miniconda3/envs/rtv/bin/python
case "$RESTART" in ""|--restart|--restart-anyway) ;; *) echo "unknown option $RESTART"; exit 1 ;; esac
BASE_PUPPET=2e9ee803d829; BASE_HAT=1f1303fe4685  # (md5 of RTV's files the changes were made from, first 12)
[ "$(md5sum < "$R/live_puppet.py" | cut -c1-12)" = "$BASE_PUPPET" ] || { echo "RTV/live_puppet.py changed since task 7: apply gen/red_robe/turn_smooth/tools/patch_live_puppet.py to it again"; exit 1; }
[ "$(md5sum < "$R/live_hat.py" | cut -c1-12)" = "$BASE_HAT" ] || { echo "RTV/live_hat.py changed since task 9: redo gen/out/turn9/live_hat.diff on it"; exit 1; }
for f in "$F/code/live_puppet.py" "$F/code/live_hat.py" "$F/tools/turn_final_patch.py" "$F/thumbs/robe15.jpg" "$F/thumbs/robe16.jpg" \
         "$G/out/hat/turban_v4/hat3d.npz" "$G/out/hat/turban_v4/options.json" \
         "$G/red_robe/turn_views/puppet_red/options.json" "$G/red_robe/turn_views/puppet_deep/options.json" \
         "$G/red_robe/turn_views/puppet_red/views_flow.npz" "$G/red_robe/turn_views/puppet_deep/views_flow.npz" \
         "$G/garments/red_robe_turn/ai/net.pt" "$G/garments/red_robe_turn/ai/net_fp16.engine" \
         "$G/garments/red_robe_turn_deep/ai/net.pt" "$G/garments/red_robe_turn_deep/ai/net_fp16.engine"; do
  [ -f "$f" ] || { echo "missing $f: nothing changed"; exit 1; }
done
nobody_connected() {  # (as trained_live.sh) no window open on the live try-on now, or no server running
  local log=$R/live_server.log on off last
  pgrep -f "python -u live_server.py" > /dev/null || return 0
  on=$(grep -ac "client connected from" "$log" 2>/dev/null); off=$(grep -ac "client disconnected from" "$log" 2>/dev/null)
  [ "${on:-0}" -gt "${off:-0}" ] && { echo "busy: $((on - off)) window(s) open"; return 1; }
  last=$(grep -a "served\|client connected from\|client disconnected from" "$log" 2>/dev/null | grep -av "BEV\|Threshold" | tail -1)
  case "$last" in *"client disconnected from"*|"") return 0 ;; *) echo "busy: $last"; return 1 ;; esac
}
if [ "$RESTART" = "--restart" ]; then
  nobody_connected || { echo "somebody uses the live try-on: nothing changed, try later"; exit 1; }
fi
if [ -n "$RESTART" ]; then nvidia-smi > /dev/null 2>&1 || { echo "nvidia-smi fails (driver?): nothing changed"; exit 1; }; fi
STAMP=$(date '+%Y%m%d_%H%M%S'); BK=$G/out/garments/deployed_before_$STAMP
mkdir -p "$BK/live_next"
cp -p "$R/live_server.py" "$R/live_puppet.py" "$R/live_hat.py" "$BK/"
[ -f "$N/live_server.py" ] && cp -p "$N/live_server.py" "$BK/live_next/live_server.py"
# the menu: made in a work folder first and checked, then copied in
W=$BK/new; mkdir -p "$W"
cp "$R/live_server.py" "$W/"
python3 "$F/tools/turn_final_patch.py" "$W" || { echo "menu patch failed: nothing changed"; exit 1; }
$PY -c "import ast, sys; ast.parse(open(sys.argv[1]).read())" "$W/live_server.py" || { echo "live_server.py does not parse: nothing changed"; exit 1; }
# the pictures, networks and headdress (new folders: keys 1-14's are not touched)
for pair in red_robe_turn:puppet_red red_robe_turn_deep:puppet_deep; do
  dst=$R/assets/puppets/${pair%%:*}; src=$G/red_robe/turn_views/${pair#*:}
  [ -d "$dst" ] && mv "$dst" "$BK/puppet_${pair%%:*}"
  mkdir -p "$dst" && cp "$src"/front.json "$src"/*.png "$src"/views.npz "$src"/views_flow.npz "$src"/options.json "$dst/" || { echo "copy of $src failed"; exit 1; }
done
for pair in red_robe_turn:ai_robe_turn red_robe_turn_deep:ai_robe_turn_deep; do
  dst=$R/assets/${pair#*:}
  [ -d "$dst" ] && mv "$dst" "$BK/${pair#*:}"
  mkdir -p "$dst" && cp "$G/garments/${pair%%:*}/ai/net.pt" "$G/garments/${pair%%:*}/ai/net_fp16.engine" "$dst/" || { echo "copy of the ${pair%%:*} network failed"; exit 1; }
done
[ -d "$R/assets/hats/turban_v4" ] && mv "$R/assets/hats/turban_v4" "$BK/turban_v4"
mkdir -p "$R/assets/hats/turban_v4" && cp "$G/out/hat/turban_v4/hat3d.npz" "$G/out/hat/turban_v4/options.json" "$R/assets/hats/turban_v4/"
cp "$F/thumbs/robe15.jpg" "$F/thumbs/robe16.jpg" "$R/live_web/thumbs/"
# the code and the menu
cp "$F/code/live_puppet.py" "$F/code/live_hat.py" "$R/"
cp "$F/code/live_hat.py" "$G/tools/hat/live_hat.py"  # (the master copy)
cp "$W/live_server.py" "$R/live_server.py"
echo "RTV: robe15 and robe16 in place (backup: $BK)"
if [ -d "$N" ]; then python3 "$F/tools/turn_final_patch.py" "$N" --staging && echo "live_next: the same menu lines"; fi
[ -n "$RESTART" ] || { echo "the new keys appear at the live server's next start"; exit 0; }
# restart (checked once more: somebody may have come in the meantime)
if [ "$RESTART" = "--restart" ]; then
  nobody_connected || { echo "somebody came: not restarted (the new keys appear at the next start)"; exit 1; }
else
  last=$(grep -a "served\|client connected from\|client disconnected from" "$R/live_server.log" 2>/dev/null | grep -av "BEV\|Threshold" | tail -1)
  case "$last" in *"frames/s served"*) age=$(( $(date +%s) - $(stat -c %Y "$R/live_server.log") )); [ "$age" -lt 30 ] && { echo "somebody is streaming right now: not restarted"; exit 1; } ;; esac
fi
cp -p "$R/live_server.log" "$BK/live_server.log" 2>/dev/null
# (the running server's options kept: it runs with --host 0.0.0.0 --https for phones and other computers; started
# without them it listens only on this machine, with plain http: so it happened on 2026-12-14, fixed by hand)
OPTS=$(ps -eo args | grep "[l]ive_server.py" | head -n 1 | sed 's/.*live_server\.py//')
[ -n "$OPTS" ] || OPTS=" --host 0.0.0.0 --https"
echo "server options:$OPTS"
tmux kill-session -t rtv-live 2>/dev/null
sleep 3
(cd "$R" && tmux new-session -d -s rtv-live "./start_live.sh$OPTS 2>&1 | tee live_server.log")
for i in $(seq 1 90); do
  sleep 2
  grep -aq "^  garments: " "$R/live_server.log" 2>/dev/null && break
done
grep -a "^  garments: \|skipping\|Traceback\|Error" "$R/live_server.log" | head -5
ok=1
for key in robe15 robe16 robe13 robe14; do grep -a "^  garments: " "$R/live_server.log" | grep -q "\b$key\b" || ok=0; done
if [ $ok = 1 ]; then echo "live: robe15 and robe16 in the menu (robe13, robe14 too)"; else echo "NOT all in the menu: see RTV/live_server.log (old files in $BK)"; exit 1; fi
