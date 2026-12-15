#!/bin/bash
# A garment's live AI network (as key 8's), once its teacher pictures are being prepared (tools/ai_teacher.py,
# tools/ai_prep.py --watch): waits for enough prepared pictures, trains from the red robe's network (it already knows
# people, light and cloth), then the numbers on people left out of the training, the test clips and the fast engine
# (TensorRT) in gen/garments/<garment>/ai. Nothing goes live. The training pauses while somebody uses the live try-on;
# the steps after it wait until the try-on is idle.
#
#   cd gen && bash tools/garment_train.sh <garment> <run name> [hours of training work, default 6]
# writes gen/out/key8/<run>/ (log.txt, val_*.jpg, final.pt, eval.txt, clips/, clips.txt, build.txt, steps.log, ready.txt)
set -u
G=/home/user/projects/VTON-advanced/gen; R=/home/user/projects/VTON-advanced/RTV; PY=$HOME/miniconda3/envs/rtv/bin/python
NAME=$1; RUN=$2; HOURS=${3:-6}
O=$G/out/key8/$RUN
NEXT=$G/out/garments/live_next  # the live code that knows other garments (until it is deployed into RTV)
mkdir -p "$O"
say() { echo "[$(date '+%F %T')] $*" >> "$O/steps.log"; }
cpu_ticks() { local pid; pid=$(pgrep -f "python -u live_server.py" | head -1); [ -n "$pid" ] && awk '{print $14 + $15}' /proc/$pid/stat 2>/dev/null || echo 0; }
wait_idle() {  # until the live server has used less than 20% of a core for 60 s in a row
  local idle=0 prev now
  prev=$(cpu_ticks)
  while [ $idle -lt 60 ]; do
    sleep 2; now=$(cpu_ticks)
    if [ $((now - prev)) -gt 40 ]; then idle=0; else idle=$((idle + 2)); fi
    prev=$now
  done
}
PREP=$(cd "$G/tools" && $PY -c "import garment_spec; print(garment_spec.load('$NAME').prep_dir)")
PREP_LOG=$G/out/garments/$NAME/prep.log
say "garment $NAME, run $RUN, $HOURS h; waiting for 600 prepared pictures in $PREP"
while [ "$(find "$PREP" -maxdepth 1 -name '*.npz' ! -name '*.part.npz' 2>/dev/null | wc -l)" -lt 600 ] && ! grep -q "^prepared" "$PREP_LOG" 2>/dev/null; do
  sleep 60
done
say "training starts ($(find "$PREP" -maxdepth 1 -name '*.npz' ! -name '*.part.npz' | wc -l) pictures so far; it takes new ones every 15 min)"
cd "$G" || exit 1
bash tools/pause_while_live.sh "key8_train.py $RUN " "$O/log.txt" "$O/pause.log" &
WATCH=$!
$PY -u tools/key8_train.py "$RUN" --garment "$NAME" --from "$R/assets/ai_robe/net.pt" --hours "$HOURS" --pairs 1 > "$O.out" 2>&1
kill $WATCH 2>/dev/null
if ! grep -q "training finished" "$O/log.txt"; then say "training did not finish: see $O.out"; exit 1; fi
cp "$O/last.pt" "$O/final.pt"
say "training finished; numbers on people left out"
wait_idle
$PY tools/key8_eval.py "$O/final.pt" 200 "$NAME" > "$O/eval.txt" 2>&1
say "test clips"
wait_idle
cd "$R" && PYTHONDONTWRITEBYTECODE=1 $PY -u ../gen/tools/key8_clips.py "$O/final.pt" "$O/clips" --lp "$NEXT" --garment "$NAME" --max 100 > "$O/clips.txt" 2>&1
say "engine"
wait_idle
cd "$NEXT" && PYTHONDONTWRITEBYTECODE=1 $PY -u live_ai.py build "$O/final.pt" "$G/garments/$NAME/ai" > "$O/build.txt" 2>&1
say "done"
echo "ready $(date)" > "$O/ready.txt"
