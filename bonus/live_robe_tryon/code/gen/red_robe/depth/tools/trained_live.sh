#!/bin/bash
# Puts key 13 (robe13) and key 14 (robe14) on the live try-on: keys 11 and 12 with their OWN networks, trained the way
# of key 8 on each look (train_v2.sh; gen/red_robe/depth/README.md, "Training"). Keys 1-12 stay as they are.
# Files:
#   RTV/assets/ai_robe_video2/       <- gen/garments/red_robe_video2/ai       (net.pt, net_fp16.engine; key 13)
#   RTV/assets/ai_robe_video2_deep/  <- gen/garments/red_robe_video2_deep/ai  (key 14)
#   RTV/live_server.py               <- robe13 and robe14 added (trained_patch.py)
#   RTV/live_web/thumbs/robe13.jpg, robe14.jpg <- gen/red_robe/depth/thumbs (trained_thumbs.py)
# A look whose network is not built yet is left out (the server skips its key). The staging copy
# gen/out/garments/live_next gets the same menu lines. Backup first: gen/out/garments/deployed_before_<date_time>.
# With --restart the live server is restarted, only if nobody has a window open (checked twice).
# With --restart-anyway also when a window is open: ONLY when its owner agreed (the page must be reloaded).
# usage: gen/red_robe/depth/tools/trained_live.sh [--restart | --restart-anyway]
set -u
P=/home/user/projects/VTON-advanced; R=$P/RTV; G=$P/gen; D=$G/red_robe/depth; N=$G/out/garments/live_next
RESTART=${1:-}
PY=~/miniconda3/envs/rtv/bin/python
for f in "$D/tools/trained_patch.py" "$D/thumbs/robe13.jpg" "$D/thumbs/robe14.jpg"; do
  [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
grep -q '"robe12"' "$R/live_server.py" || { echo "keys 11 and 12 are not in RTV/live_server.py: run video2_live.sh first"; exit 1; }
nobody_connected() {  # (as video2_live.sh) no window open on the live try-on now, or no server running
  local log=$R/live_server.log on off last
  pgrep -f "python -u live_server.py" > /dev/null || return 0
  on=$(grep -ac "client connected from" "$log" 2>/dev/null); off=$(grep -ac "client disconnected from" "$log" 2>/dev/null)
  [ "${on:-0}" -gt "${off:-0}" ] && { echo "busy: $((on - off)) window(s) open"; return 1; }
  last=$(grep -a "served\|client connected from\|client disconnected from" "$log" 2>/dev/null | grep -av "BEV\|Threshold" | tail -1)
  case "$last" in *"client disconnected from"*|"") return 0 ;; *) echo "busy: $last"; return 1 ;; esac
}
case "$RESTART" in ""|--restart|--restart-anyway) ;; *) echo "unknown option $RESTART"; exit 1 ;; esac
READY=""
for pair in "red_robe_video2:ai_robe_video2:robe13" "red_robe_video2_deep:ai_robe_video2_deep:robe14"; do
  IFS=: read -r name net key <<< "$pair"
  if [ -f "$G/garments/$name/ai/net.pt" ] && [ -f "$G/garments/$name/ai/net_fp16.engine" ]; then READY="$READY $pair"; else echo "not built yet: $G/garments/$name/ai ($key is left out)"; fi
done
[ -n "$READY" ] || { echo "no network is built: nothing changed"; exit 1; }
if [ "$RESTART" = "--restart" ]; then
  nobody_connected || { echo "somebody uses the live try-on: nothing changed, try later"; exit 1; }
fi
if [ -n "$RESTART" ]; then
  nvidia-smi > /dev/null 2>&1 || { echo "nvidia-smi fails (driver?): nothing changed"; exit 1; }
fi
STAMP=$(date '+%Y%m%d_%H%M%S'); BK=$G/out/garments/deployed_before_$STAMP
mkdir -p "$BK/live_next"
cp -p "$R/live_server.py" "$BK/live_server.py"
[ -f "$N/live_server.py" ] && cp -p "$N/live_server.py" "$BK/live_next/live_server.py"
# the networks
KEYS=""
for pair in $READY; do
  IFS=: read -r name net key <<< "$pair"
  dst=$R/assets/$net
  [ -d "$dst" ] && mv "$dst" "$BK/$net"
  mkdir -p "$dst"
  cp "$G/garments/$name/ai/net.pt" "$G/garments/$name/ai/net_fp16.engine" "$dst/" || { echo "copy of $name's network failed"; exit 1; }
  echo "network: $dst ($key)"; KEYS="$KEYS $key"
done
# the menu: made in a work folder first and checked, then copied in
W=$BK/new; mkdir -p "$W"
cp "$R/live_server.py" "$W/"
python3 "$D/tools/trained_patch.py" "$W" || { echo "menu patch failed: live_server.py unchanged"; exit 1; }
$PY -c "import ast, sys; ast.parse(open(sys.argv[1]).read())" "$W/live_server.py" || { echo "live_server.py does not parse: unchanged"; exit 1; }
cp "$W/live_server.py" "$R/live_server.py"
cp "$D/thumbs/robe13.jpg" "$D/thumbs/robe14.jpg" "$R/live_web/thumbs/"
echo "RTV:$KEYS in place (backup: $BK)"
if [ -d "$N" ]; then
  python3 "$D/tools/trained_patch.py" "$N" --staging && echo "live_next: the same menu lines"
fi
[ -n "$RESTART" ] || { echo "the new keys appear at the live server's next start"; exit 0; }
# restart (checked once more: somebody may have come in the meantime)
if [ "$RESTART" = "--restart" ]; then
  nobody_connected || { echo "somebody came: not restarted (the new keys appear at the next start)"; exit 1; }
else  # (--restart-anyway: an open window is accepted, a window that is streaming right now is not)
  last=$(grep -a "served\|client connected from\|client disconnected from" "$R/live_server.log" 2>/dev/null | grep -av "BEV\|Threshold" | tail -1)
  case "$last" in *"frames/s served"*) age=$(( $(date +%s) - $(stat -c %Y "$R/live_server.log") )); [ "$age" -lt 30 ] && { echo "somebody is streaming right now: not restarted"; exit 1; } ;; esac
fi
cp -p "$R/live_server.log" "$BK/live_server.log" 2>/dev/null
tmux kill-session -t rtv-live 2>/dev/null
sleep 3
(cd "$R" && tmux new-session -d -s rtv-live "./start_live.sh 2>&1 | tee live_server.log")
for i in $(seq 1 90); do
  sleep 2
  grep -aq "^  garments: " "$R/live_server.log" 2>/dev/null && break
done
grep -a "^  garments: \|skipping\|Traceback\|Error" "$R/live_server.log" | head -5
ok=1
for key in $KEYS; do grep -a "^  garments: " "$R/live_server.log" | grep -q "\b$key\b" || ok=0; done
if [ $ok = 1 ]; then echo "live:$KEYS in the menu"; else echo "NOT all in the menu: see RTV/live_server.log (old files in $BK)"; exit 1; fi
