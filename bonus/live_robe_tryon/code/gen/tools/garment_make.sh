#!/bin/bash
# A new garment for the live try-on, made the way of key 8 (the red robe (AI)), with one command:
#
#   cd gen && bash tools/garment_make.sh <name> [hours of training work, default 6]
#   (UNTIL=4 bash tools/garment_make.sh <name>: only steps 1 to 4, the cut-out pictures: to look at them first)
#
# Needs gen/garments/<name>/garment.json (tools/garment_spec.py): label, category ("tops" or "one-pieces"), the front
# photo and its kind ("flat-lay": a product photo; "model": worn by a person), and the back's if there is one.
# Steps (each one is skipped when its result is there already, so the command can be run again after a stop):
#   1 the back: a flat-lay front without a back photo gets a plain back made from it (tools/garment_back.py)
#   2 a 3D mannequin seen from the front and from behind (tools/garment_mannequin.py)
#   3 the AI teacher (FASHN VTON 1.5) dresses it (tools/garment_dress.py)
#   4 the cut-out pictures: body part, sleeves, back view, joints, page tile (tools/garment_build.py -> <name>/puppet)
#   5 the AI teacher dresses the ~2,800 training people (tools/ai_teacher.py, about 4 h on the A6000)
#   6 their training data, while 5 runs (tools/ai_prep.py --watch)
#   7 the network, trained from the red robe's, then its numbers, the test clips and the fast engine (<name>/ai)
#     (tools/garment_train.sh; out/key8/g_<name>/)
# 5, 6 and 7 pause while somebody uses the live try-on. Nothing goes live here.
# Log: gen/out/garments/<name>/make.log (each step's own log beside it).
set -u
G=/home/user/projects/VTON-advanced/gen; R=/home/user/projects/VTON-advanced/RTV
PY=$HOME/miniconda3/envs/rtv/bin/python; FPY=$HOME/miniconda3/envs/fashn/bin/python
NAME=$1; HOURS=${2:-6}
D=$G/garments/$NAME; O=$G/out/garments/$NAME
NEXT=$G/out/garments/live_next  # the live code that knows other garments (while RTV's does not yet)
mkdir -p "$O"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$O/make.log"; }
spec() { (cd "$G/tools" && $PY -c "import garment_spec; s = garment_spec.load('$NAME'); print($1)"); }
set_spec() { (cd "$G/tools" && $PY -c "
import json, sys
p = '$D/garment.json'; d = json.load(open(p)); d[sys.argv[1]] = sys.argv[2]
json.dump(d, open(p, 'w'), indent=1, ensure_ascii=False)" "$1" "$2"); }
set_list() { (cd "$G/tools" && $PY -c "
import json, sys
p = '$D/garment.json'; d = json.load(open(p)); d[sys.argv[1]] = sys.argv[2:]
json.dump(d, open(p, 'w'), indent=1, ensure_ascii=False)" "$@"); }
[ -f "$D/garment.json" ] || { echo "no $D/garment.json (see tools/garment_spec.py)"; exit 1; }
CAT=$(spec "s.category")
case $CAT in
  tops) FRAME=top ;;
  one-pieces) FRAME=full ;;
  *) say "category '$CAT': not yet (the cut-out has a body part and two sleeves: tops, jackets, coats, dresses, robes)"; exit 1 ;;
esac
say "garment $NAME ($CAT): start"
LIVE=""
grep -q "cover=\"full\"" "$R/live_parser.py" || LIVE="LIVE_CODE=$NEXT"  # (RTV's live code does not know covers yet)

# 1 the back
if [ -z "$(spec "s.get('back') or ''")" ] && [ "$(spec "s.front_type")" = "flat-lay" ]; then
  say "1 a plain back from the front photo"
  (cd "$G" && $PY tools/garment_back.py "$(spec "s.path('front')")" "$D/back.png" --candidates) >> "$O/make.log" 2>&1 || { say "1 failed"; exit 1; }
  set_spec back back.png; set_spec back_type flat-lay
  # (the next choices if the AI teacher does not read the first as the same garment: step 3 picks)
  # shellcheck disable=SC2046
  set_list back_candidates $(cd "$D" && ls back.png back_details.png back_mirror.png 2>/dev/null)
fi
# 2 the mannequin
if [ ! -f "$D/build/mannequin.json" ]; then
  say "2 mannequin ($FRAME)"
  (cd "$G" && $PY tools/garment_mannequin.py "$D/build" --frame $FRAME --angles 0,180 --dress trousers) >> "$O/make.log" 2>&1 || { say "2 failed"; exit 1; }
fi
# 3 the teacher dresses it
if [ ! -f "$D/build/dressed_+180.png" ]; then
  say "3 the AI teacher dresses the mannequin"
  (cd "$G" && $FPY -u tools/garment_dress.py "$NAME" "$D/build" "$D/build") > "$O/dress.log" 2>&1 || { say "3 failed: $O/dress.log"; exit 1; }
  grep "^dressed" "$O/dress.log" >> "$O/make.log"
  CHOSEN=$($PY -c "import json; print(json.load(open('$D/build/dress.json')).get('back') or '')" 2>/dev/null)
  if [ -n "$CHOSEN" ] && [ "$CHOSEN" != "$(spec "s.get('back') or ''")" ]; then
    set_spec back "$CHOSEN"; say "3 the back picture the AI reads as the same garment: $CHOSEN"
  fi
fi
# 4 the cut-out pictures
if [ ! -f "$D/puppet/views.npz" ]; then
  say "4 cut-out pictures"
  (cd "$G" && $PY tools/garment_build.py "$NAME" "$D/build" --out "$D/puppet") > "$O/build.log" 2>&1 || { say "4 failed: $O/build.log"; exit 1; }
  set_spec puppet puppet
fi
say "4 done: look at $D/puppet (trunk.png, up_*.png, low_*.png, thumb.jpg) and $D/build/dressed_*.png"
[ "${UNTIL:-7}" -le 4 ] && exit 0
# 5 + 6 the teacher's pictures of the training people and their training data
if ! grep -q "teacher finished" "$O/teacher.log" 2>/dev/null; then
  say "5 the AI teacher dresses the training people (about 4 h)"
  (cd "$G" && exec $FPY -u tools/ai_teacher.py --garment "$NAME" >> "$O/teacher.log" 2>&1) &
  TEACHER=$!
  (cd "$G" && exec bash tools/pause_while_live.sh "tools/ai_teacher.py --garment $NAME" "$O/teacher.log" "$O/teacher_pause.log" "teacher finished") &
fi
if ! grep -q "^prepared" "$O/prep.log" 2>/dev/null; then
  say "6 their training data (follows the teacher)"
  (cd "$R" && exec env $LIVE PYTHONDONTWRITEBYTECODE=1 PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=3 $PY -u ../gen/tools/ai_prep.py --garment "$NAME" --watch 60 >> "$O/prep.log" 2>&1) &
  (cd "$G" && exec bash tools/pause_while_live.sh "ai_prep.py --garment $NAME" "$O/prep.log" "$O/prep_pause.log" "^prepared") &
fi
# 7 the network (starts when 600 pictures are prepared; takes new ones every 15 min). One network at a time: the GPU is
# full with one (100% on the A6000), so two side by side would each get about half the steps in their hours.
# (the lock: garments waiting together start one after the other; the wait: a training started without the lock)
if pgrep -f "[k]ey8_train.py" > /dev/null; then
  say "7 waits: another network is training"
  while pgrep -f "[k]ey8_train.py" > /dev/null; do sleep 60; done
fi
say "7 the network: out/key8/g_$NAME (steps.log, ready.txt)"
(cd "$G" && flock "$G/out/garments/train.lock" bash -c 'while pgrep -f "[k]ey8_train.py" > /dev/null; do sleep 60; done; exec bash tools/garment_train.sh "$0" "g_$0" "$1"' "$NAME" "$HOURS")
wait
if [ -f "$G/out/key8/g_$NAME/ready.txt" ]; then say "done: network in $D/ai; numbers out/key8/g_$NAME/eval.txt, clips.txt, clips/"; else say "the network step did not finish: out/key8/g_$NAME/steps.log"; fi
