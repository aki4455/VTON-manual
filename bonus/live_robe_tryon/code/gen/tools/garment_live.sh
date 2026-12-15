#!/bin/bash
# Puts a garment made by tools/garment_make.sh into the live try-on (its menu, right after the red robe (AI)):
#
#   cd gen && bash tools/garment_live.sh <name> [<key> ["<label>"]] [--restart]
#   e.g.     bash tools/garment_live.sh jin_18 --restart     (key jin18ai, the label from its garment.json)
#   several: all but the last without --restart (one restart for all)
#
# copies gen/garments/<name>/puppet -> RTV/assets/puppets/<name> (the cut-out pictures), gen/garments/<name>/ai ->
# RTV/assets/ai/<name> (the network and its engine), puppet/thumb.jpg -> RTV/live_web/thumbs/<key>.jpg, and adds
# {key, label, puppet} to RTV/assets/ai/garments.json (live_server.py reads it at its start). The first time it also puts
# in the live code that knows other garments (gen/out/garments/live_next: live_puppet, live_parser, live_ai,
# live_server), after a backup of RTV's own in gen/out/garments/deployed_before_<date_time>.
# --restart: restarts the live server, only if nobody is connected right now (else it stops and says so), and checks
# that the garment loaded (the log's garments line). Without it the garment appears at the server's next start.
set -u
G=/home/user/projects/VTON-advanced/gen; R=/home/user/projects/VTON-advanced/RTV; PY=$HOME/miniconda3/envs/rtv/bin/python
NAME=$1; shift
KEY=""; LABEL=""; RESTART=""
for a in "$@"; do
  case "$a" in --restart) RESTART=--restart ;; *) if [ -z "$KEY" ]; then KEY=$a; else LABEL=$a; fi ;; esac
done
D=$G/garments/$NAME; NEXT=$G/out/garments/live_next
[ -f "$D/garment.json" ] || { echo "no $D/garment.json"; exit 1; }
[ -n "$KEY" ] || KEY="$(echo "$NAME" | tr -d '_')ai"
[ -n "$LABEL" ] || LABEL=$($PY -c "import json; print(json.load(open('$D/garment.json'))['label'])")
echo "garment $NAME: key $KEY, label \"$LABEL\""
for f in "$D/puppet/front.json" "$D/puppet/views.npz" "$D/ai/net.pt" "$D/ai/net_fp16.engine"; do
  [ -f "$f" ] || { echo "missing $f (tools/garment_make.sh $NAME not finished?)"; exit 1; }
done
nobody_connected() {  # no window open on the live try-on now (or the server not running)
  local log=$R/live_server.log on off last
  pgrep -f "python -u live_server.py" > /dev/null || return 0
  # windows opened minus closed since the server's start ("client connected from" is not part of "disconnected from")
  on=$(grep -ac "client connected from" "$log" 2>/dev/null); off=$(grep -ac "client disconnected from" "$log" 2>/dev/null)
  [ "${on:-0}" -gt "${off:-0}" ] && { echo "busy: $((on - off)) window(s) open"; return 1; }
  # and its last word about clients is a goodbye (not a frames line)
  last=$(grep -a "served\|client connected from\|client disconnected from" "$log" 2>/dev/null | grep -av "BEV\|Threshold" | tail -1)
  case "$last" in *"client disconnected from"*|"") return 0 ;; *) echo "busy: $last"; return 1 ;; esac
}
if [ "$RESTART" = "--restart" ]; then
  nobody_connected || { echo "somebody uses the live try-on: nothing changed, try later"; exit 1; }
  nvidia-smi > /dev/null 2>&1 || { echo "nvidia-smi fails (driver?): nothing changed"; exit 1; }
fi
STAMP=$(date '+%Y%m%d_%H%M%S'); BK=$G/out/garments/deployed_before_$STAMP
mkdir -p "$BK"
# 1 the live code that knows other garments (only files that differ; each backed up first)
for f in live_puppet.py live_parser.py live_ai.py live_ai_net.py live_server.py live_hat.py; do
  if [ -f "$NEXT/$f" ] && ! cmp -s "$NEXT/$f" "$R/$f"; then
    cp -p "$R/$f" "$BK/$f" && cp "$NEXT/$f" "$R/$f" && echo "live code: $f updated (old one in $BK)"
  fi
done
# 2 the garment's files
[ -d "$R/assets/puppets/$NAME" ] && cp -rp "$R/assets/puppets/$NAME" "$BK/puppet_$NAME"
[ -d "$R/assets/ai/$NAME" ] && cp -rp "$R/assets/ai/$NAME" "$BK/ai_$NAME"
mkdir -p "$R/assets/puppets/$NAME" "$R/assets/ai/$NAME"
cp "$D"/puppet/*.png "$D/puppet/front.json" "$D/puppet/views.npz" "$R/assets/puppets/$NAME/"
cp "$D/ai/net.pt" "$D/ai/net_fp16.engine" "$R/assets/ai/$NAME/"
[ -f "$D/puppet/thumb.jpg" ] && cp "$D/puppet/thumb.jpg" "$R/live_web/thumbs/$KEY.jpg"
[ -f "$R/assets/ai/garments.json" ] && cp -p "$R/assets/ai/garments.json" "$BK/garments.json"
$PY - "$R/assets/ai/garments.json" "$KEY" "$LABEL" "$NAME" <<'EOF'
import json, os, sys
path, key, label, puppet = sys.argv[1:5]
items = json.load(open(path)) if os.path.isfile(path) else []
items = [g for g in items if g["key"] != key] + [dict(key=key, label=label, puppet=puppet)]
json.dump(items, open(path + ".part", "w"), indent=1, ensure_ascii=False)
os.replace(path + ".part", path)
print("menu:", ", ".join(f"{g['key']} ({g['label']})" for g in items))
EOF
echo "files in place; backup: $BK"
[ "$RESTART" = "--restart" ] || { echo "the garment appears at the live server's next start"; exit 0; }
# 3 restart (checked once more: somebody may have come in the meantime)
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
if grep -a "^  garments: " "$R/live_server.log" | grep -q "\b$KEY\b"; then
  echo "live: $KEY is in the menu"
else
  echo "NOT in the menu: see RTV/live_server.log (old files and code in $BK)"; exit 1
fi
