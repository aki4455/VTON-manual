#!/bin/bash
# The live network of a red robe look with depth (key 11's or key 12's pictures), trained the way of key 8 with key 8's
# own scripts (gen/tools: ai_teacher.py, ai_prep.py, key8_train.py, key8_eval.py; live_ai.py build):
#
#   bash train_v2.sh <garment> [hours of training work, default 6]
#   garments (gen/garments/<garment>/garment.json): red_robe_video2_deep = key 12's pictures,
#                                                   red_robe_video2      = key 11's pictures
#
# Steps (each is skipped when its result is there: the command can be run again after a stop):
#   1 the AI teacher (FASHN VTON 1.5) dresses the ~2,700 training people with the look's front and back picture
#     (made by teacher_pictures.py)                                      -> data/train_people/dressed_<garment>
#   2 their training data, while 1 runs: RTV's live code draws the cut-out robe on every person
#                                                                        -> data/train_people/prep_<garment>
#   3 the network, started from key 8's (RTV/assets/ai_robe/net.pt) once 600 pictures are prepared; it takes the new
#     ones every 15 minutes; one network at a time                       -> gen/out/key8/g_<garment>
#   4 numbers on people left out of the training: the new network, and key 8's network on the same pictures
#   5 the fast engine (TensorRT), when no other training or teacher uses the GPU -> gen/garments/<garment>/ai
# 1, 2 and 3 pause while somebody uses the live try-on; 4 and 5 wait until it is idle. Nothing goes live here.
# Logs: gen/out/garments/<garment>/ (make.log, teacher.log, prep.log) and gen/out/key8/g_<garment>/ (log.txt,
# val_*.jpg, eval.txt, eval_key8.txt, build.txt, ready.txt).
set -u
G=/home/user/projects/VTON-advanced/gen; R=/home/user/projects/VTON-advanced/RTV
PY=$HOME/miniconda3/envs/rtv/bin/python; FPY=$HOME/miniconda3/envs/fashn/bin/python
NAME=${1:?garment}; HOURS=${2:-6}; RUN=g_$NAME
O=$G/out/garments/$NAME; T=$G/out/key8/$RUN
NEXT=$G/out/garments/live_next  # (its live_ai.py builds an engine into any folder; RTV's own writes key 8's files)
[ -f "$G/garments/$NAME/garment.json" ] || { echo "no $G/garments/$NAME/garment.json"; exit 1; }
mkdir -p "$O" "$T"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$O/make.log"; }
running() { pgrep -f -- "$1" > /dev/null; }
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
prepared() { find "$PREP" -maxdepth 1 -name '*.npz' ! -name '*.part.npz' 2>/dev/null | wc -l; }
PREP=$(cd "$G/tools" && $PY -c "import garment_spec; print(garment_spec.load('$NAME').prep_dir)")
say "garment $NAME: start ($HOURS h of training work)"

# 1 the teacher's pictures of the training people
if ! grep -q "teacher finished" "$O/teacher.log" 2>/dev/null; then
  if running "ai_teacher.py --garment $NAME\$"; then
    say "1 the AI teacher is running already"
  else
    say "1 the AI teacher dresses the training people (about 4 h)"
    (cd "$G" && exec $FPY -u tools/ai_teacher.py --garment "$NAME" >> "$O/teacher.log" 2>&1) &
  fi
  if ! running "pause_while_live.sh tools/ai_teacher.py --garment ${NAME}[\$ ]"; then
    (cd "$G" && exec bash tools/pause_while_live.sh "tools/ai_teacher.py --garment $NAME\$" "$O/teacher.log" "$O/teacher_pause.log" "teacher finished") &
  fi
fi
# 2 their training data
if ! grep -q "^prepared" "$O/prep.log" 2>/dev/null; then
  if running "ai_prep.py --garment $NAME --watch"; then
    say "2 the training data step is running already"
  else
    say "2 their training data (follows the teacher)"
    # (the second call: one more pass after the teacher's last picture, for any the watching pass did not see)
    (cd "$R" && export PYTHONDONTWRITEBYTECODE=1 PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=3
     $PY -u ../gen/tools/ai_prep.py --garment "$NAME" --watch 60 >> "$O/prep.log" 2>&1
     $PY -u ../gen/tools/ai_prep.py --garment "$NAME" >> "$O/prep_last.log" 2>&1) &
    (cd "$G" && exec bash tools/pause_while_live.sh "ai_prep.py --garment $NAME --watch" "$O/prep.log" "$O/prep_pause.log" "^prepared") &
  fi
fi
# 3 the network
if ! grep -q "training finished" "$T/log.txt" 2>/dev/null; then
  say "3 the network waits for 600 prepared pictures"
  while [ "$(prepared)" -lt 600 ] && ! grep -q "^prepared" "$O/prep.log" 2>/dev/null; do sleep 60; done
  (
    flock 9
    while pgrep -f "[k]ey8_train.py" > /dev/null; do sleep 60; done
    say "3 the network trains: out/key8/$RUN ($(prepared) pictures so far)"
    cd "$G" || exit 1
    bash tools/pause_while_live.sh "key8_train.py $RUN " "$T/log.txt" "$T/pause.log" 9>&- &
    WATCH=$!
    $PY -u tools/key8_train.py "$RUN" --garment "$NAME" --from "$R/assets/ai_robe/net.pt" --hours "$HOURS" --pairs 1 > "$T.out" 2>&1
    kill $WATCH 2>/dev/null
  ) 9> "$G/out/garments/train.lock"
  if ! grep -q "training finished" "$T/log.txt" 2>/dev/null; then say "3 the training did not finish: see $T.out"; exit 1; fi
  cp "$T/last.pt" "$T/final.pt"
  say "3 training finished: $(grep "training finished" "$T/log.txt" | tail -1)"
fi
[ -f "$T/final.pt" ] || cp "$T/last.pt" "$T/final.pt"
# 4 numbers on people left out of the training
if ! grep -q "^key 8:" "$T/eval.txt" 2>/dev/null; then
  wait_idle
  (cd "$G" && $PY tools/key8_eval.py "$T/final.pt" 200 "$NAME" > "$T/eval.txt" 2>&1)
  wait_idle
  (cd "$G" && $PY tools/key8_eval.py "$R/assets/ai_robe/net.pt" 200 "$NAME" > "$T/eval_key8.txt" 2>&1)
  say "4 outline against the teacher's, new network: $(grep "^key 8:" "$T/eval.txt") | key 8's network: $(grep "^key 8:" "$T/eval_key8.txt")"
fi
# 5 the fast engine (its build measures speeds on the GPU: not beside a training or the teacher)
if [ ! -f "$G/garments/$NAME/ai/net_fp16.engine" ]; then
  say "5 the engine waits for a quiet GPU"
  (
    flock 8
    while pgrep -f "[k]ey8_train.py|[a]i_teacher.py" > /dev/null; do sleep 60; done
    wait_idle
    cd "$NEXT" && PYTHONDONTWRITEBYTECODE=1 $PY -u live_ai.py build "$T/final.pt" "$G/garments/$NAME/ai" > "$T/build.txt" 2>&1
  ) 8> "$G/out/garments/engine.lock"
  if [ ! -f "$G/garments/$NAME/ai/net_fp16.engine" ]; then say "5 the engine was not built: see $T/build.txt"; exit 1; fi
  say "5 engine: $(grep "engine:" "$T/build.txt" | tail -1)"
fi
wait
echo "ready $(date)" > "$T/ready.txt"
say "done: network in $G/garments/$NAME/ai; numbers in $T/eval.txt"
