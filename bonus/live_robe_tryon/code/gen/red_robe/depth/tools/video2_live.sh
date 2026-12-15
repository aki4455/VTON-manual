#!/bin/bash
# Puts key 11 (robe11) and key 12 (robe12) on the live try-on; keys 1-10 stay as they are:
#   key 11 = key 10 with pictures that have depth: the side and back pictures cut from the new AI video, and deeper
#            folds in the velvet on all pictures (gen/red_robe/depth/README.md)
#   key 12 = key 11 with a deeper red velvet (darker, less bright red)
# Files:
#   RTV/assets/puppets/red_robe_video2/       <- gen/red_robe/depth/puppet_v2
#   RTV/assets/puppets/red_robe_video2_deep/  <- gen/red_robe/depth/puppet_v2_deep
#   RTV/live_server.py                        <- robe11 and robe12 added (video2_patch.py)
#   RTV/live_web/thumbs/robe11.jpg, robe12.jpg <- gen/red_robe/depth/thumbs
# The staging copy gen/out/garments/live_next gets the same menu lines (video2_patch.py --staging), so that
# gen/tools/garment_live.sh does not lose them. Backup of RTV's files first: gen/out/garments/deployed_before_<date_time>.
# With --restart the live server is restarted, only if nobody has a window open (checked twice).
# With --restart-anyway it is restarted also when a window is open: ONLY when the user said so (their page loses the
# picture for about a minute and must be reloaded).
# usage: gen/red_robe/depth/tools/video2_live.sh [--restart | --restart-anyway]
set -u
P=/home/user/projects/VTON-advanced; R=$P/RTV; G=$P/gen; D=$G/red_robe/depth; N=$G/out/garments/live_next
RESTART=${1:-}
PY=~/miniconda3/envs/rtv/bin/python
for f in "$D/tools/video2_patch.py" "$D/thumbs/robe11.jpg" "$D/thumbs/robe12.jpg" "$D/puppet_v2/views.npz" "$D/puppet_v2_deep/views.npz"; do
  [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
nobody_connected() {  # (as gen/tools/depth/depth_live.sh) no window open on the live try-on now, or no server running
  local log=$R/live_server.log on off last
  pgrep -f "python -u live_server.py" > /dev/null || return 0
  on=$(grep -ac "client connected from" "$log" 2>/dev/null); off=$(grep -ac "client disconnected from" "$log" 2>/dev/null)
  [ "${on:-0}" -gt "${off:-0}" ] && { echo "busy: $((on - off)) window(s) open"; return 1; }
  last=$(grep -a "served\|client connected from\|client disconnected from" "$log" 2>/dev/null | grep -av "BEV\|Threshold" | tail -1)
  case "$last" in *"client disconnected from"*|"") return 0 ;; *) echo "busy: $last"; return 1 ;; esac
}
case "$RESTART" in ""|--restart|--restart-anyway) ;; *) echo "unknown option $RESTART"; exit 1 ;; esac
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
[ -f "$N/live_ai.py" ] && cp -p "$N/live_ai.py" "$BK/live_next/live_ai.py"
# the pictures
for pair in "puppet_v2:red_robe_video2" "puppet_v2_deep:red_robe_video2_deep"; do
  src=$D/${pair%%:*}; dst=$R/assets/puppets/${pair##*:}
  [ -d "$dst" ] && mv "$dst" "$BK/puppet_${pair##*:}"
  mkdir -p "$dst"
  for f in front.json trunk.png trunk_lit.png up_l.png up_r.png low_l.png low_r.png views.npz; do
    cp -L "$src/$f" "$dst/$f" || { echo "copy of $src/$f failed"; exit 1; }
  done
  echo "pictures: $dst"
done
# the menu: made in a work folder first and checked, then copied in
W=$BK/new; mkdir -p "$W"
cp "$R/live_server.py" "$W/"
python3 "$D/tools/video2_patch.py" "$W" || { echo "menu patch failed: live_server.py unchanged"; exit 1; }
$PY -c "import ast, sys; ast.parse(open(sys.argv[1]).read())" "$W/live_server.py" || { echo "live_server.py does not parse: unchanged"; exit 1; }
cp "$W/live_server.py" "$R/live_server.py"
cp "$D/thumbs/robe11.jpg" "$D/thumbs/robe12.jpg" "$R/live_web/thumbs/"
echo "RTV: keys 11 and 12 in place (backup: $BK)"
if [ -d "$N" ]; then
  python3 "$D/tools/video2_patch.py" "$N" --staging && echo "live_next: keys 11 and 12 in place"
fi
[ -n "$RESTART" ] || { echo "keys 11 and 12 appear at the live server's next start"; exit 0; }
# restart (checked once more: somebody may have come in the meantime)
if [ "$RESTART" = "--restart" ]; then
  nobody_connected || { echo "somebody came: not restarted (keys 11 and 12 appear at the next start)"; exit 1; }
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
if grep -a "^  garments: " "$R/live_server.log" | grep -q "\brobe12\b"; then
  echo "live: robe10, robe11 and robe12 are in the menu"
else
  echo "NOT in the menu: see RTV/live_server.log (old files in $BK)"; exit 1
fi
