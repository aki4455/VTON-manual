#!/bin/bash
# Several garments made one after the other with tools/garment_make.sh (each to its network; nothing goes live):
#
#   cd gen && bash tools/garment_queue.sh <hours> <name> [<name> ...]
#
# One AI teacher at a time (the next garment's teacher starts when the one before has finished; its training data are
# prepared beside it); the networks train one at a time (garment_make.sh waits for the training lock). So the GPU does a
# teacher and a training side by side, like the red robe's teacher and network did (2026-12-04).
# Log: gen/out/garments/queue.log; each garment's own: gen/out/garments/<name>/make.log.
set -u
G=/home/user/projects/VTON-advanced/gen
HOURS=$1; shift
say() { echo "[$(date '+%F %T')] $*" | tee -a "$G/out/garments/queue.log"; }
cd "$G" || exit 1
say "queue: $* ($HOURS h of training each)"
for NAME in "$@"; do
  [ -f "$G/garments/$NAME/garment.json" ] || { say "$NAME: no garments/$NAME/garment.json, skipped"; continue; }
  if pgrep -f "[a]i_teacher.py" > /dev/null; then
    say "$NAME waits for the teacher that runs now"
    while pgrep -f "[a]i_teacher.py" > /dev/null; do sleep 60; done
  fi
  say "$NAME: start"
  bash tools/garment_make.sh "$NAME" "$HOURS" > /dev/null 2>&1 &
  # until its teacher runs (or it needs none, or it stopped)
  for _ in $(seq 1 60); do
    pgrep -f "[a]i_teacher.py --garment $NAME" > /dev/null && break
    grep -q "teacher finished" "$G/out/garments/$NAME/teacher.log" 2>/dev/null && break
    kill -0 $! 2>/dev/null || break
    sleep 10
  done
done
say "all started; waiting for them to finish"
wait
for NAME in "$@"; do
  if [ -f "$G/out/key8/g_$NAME/ready.txt" ]; then say "$NAME: ready (out/key8/g_$NAME)"; else say "$NAME: NOT ready (out/garments/$NAME/make.log)"; fi
done
