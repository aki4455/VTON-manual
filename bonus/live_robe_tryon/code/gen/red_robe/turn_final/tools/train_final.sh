#!/bin/bash
# The turning plan's task 10: the final networks of the new keys, trained on task 6's 48 side and back pictures (drawn
# with task 7's code) and on all the people (task 2's turned ones shown more often), started from task 4's networks;
# then the new keys against keys 13 and 14. Restartable (each step is skipped when its result is there and newer than
# what it is made from); pauses while somebody is in front of a live camera. Nothing goes live here.
#   bash gen/red_robe/turn_final/tools/train_final.sh [steps] [weights] [keep]     (run by the vton-jobs service)
# Per look (deep red first: key 14's teacher pictures; then red: key 13's):
#   0 the training pictures drawn with the new pictures and task 7's code (ai_prep.py, LIVE_CODE) -> data/train_people/prep_<new>
#   1 the network, from task 4's (gen/out/key8/s_<old>/final.pt), --turns, a step kept every <keep> -> gen/out/key8/f2_<new>
#   2 numbers per turn on the held-out people (turn_eval.py): the start network and every kept step
#   3 the step (pick_step.py; none better than the start: the start)            -> f2_<new>/final.pt
#   4 the fast engine (TensorRT)                                                  -> gen/garments/<new>/ai
# Then: 5 the turning test (keys 13, 14 and the two new ones, with task 7 and 9's code) -> gen/pages/turn_final/turn_test
#       6 the 26 test clips                                                        -> gen/pages/turn_final/cmp26
set -u
G=/home/user/projects/VTON-advanced/gen; R=/home/user/projects/VTON-advanced/RTV; F=$G/red_robe/turn_final
PY=$HOME/miniconda3/envs/rtv/bin/python
STEPS=${1:-2000}; WEIGHTS=${2:-1,1.5,2.5,2}; KEEP=${3:-250}
# (2000 steps: the first run, 12000 steps from task 4's network (gen/out/key8/f_red_robe_turn_deep), learned its training
# people by heart: its test loss was lowest at 500-1000 steps (alpha 0.1737) and 0.1888 at the end, and on the held-out
# people no kept step beat the start (turned 0.858-0.861 against 0.863): task 4's network had seen these people already)
OUT=$G/pages/turn_final; LOG=$G/out/garments/train_final.log; CODE=$F/code
NEXT=$G/out/garments/live_next
P=$R/assets/puppets; HAT=$R/assets/hats/turban; HAT2=$G/out/hat/turban_v4
mkdir -p "$OUT"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
seen() {
  local line t age ms
  line=$(grep -a "frames/s served" "$R/live_server.log" 2>/dev/null | tail -n 1)
  [ -z "$line" ] && return 1
  t=${line:0:8}
  age=$(( $(date +%s) - $(date -d "$t" +%s 2>/dev/null || echo 0) ))
  [ $age -lt 0 ] && age=$(( age + 86400 ))
  [ $age -gt 15 ] && return 1
  ms=$(echo "$line" | sed -n 's/.*time per frame \([0-9]*\) ms.*/\1/p')
  [ -n "$ms" ] && [ "$ms" -gt 12 ]
}
wait_unseen() { local idle=0; while [ $idle -lt 60 ]; do sleep 5; if seen; then idle=0; else idle=$((idle + 5)); fi; done; }
newer() { [ ! -f "$1" ] || [ "$2" -nt "$1" ]; }
say "start: $STEPS steps per look, --turns $WEIGHTS, a step kept every $KEEP"

for pair in red_robe_turn_deep:red_robe_video2_deep red_robe_turn:red_robe_video2; do
  L=${pair%%:*}; OLD=${pair#*:}
  RUN=f2_$L; T=$G/out/key8/$RUN; START=$G/out/key8/s_$OLD/final.pt; E=$G/garments/$L/ai
  PREP=/home/user/projects/VTON-advanced/data/train_people/prep_$L
  # 0 the training pictures (only while the network or its numbers are still to be made)
  if [ ! -f "$PREP/done.txt" ] && { ! grep -q "training finished" "$T/log.txt" 2>/dev/null || newer "$T/turn_eval.json" "$T/last.pt"; }; then
    free=$(df --output=avail -BG /home | tail -n 1 | tr -dc 0-9)
    if [ "$free" -lt 14 ]; then say "0 $L: only ${free} GB free, the training pictures need about 11: stopped"; exit 1; fi
    wait_unseen
    say "0 $L: the training pictures, drawn with the new pictures and task 7's code -> $PREP"
    (cd "$R" && LIVE_CODE=$CODE exec $PY -u "$G/tools/ai_prep.py" --garment "$L" > "$G/out/garments/prep_$L.log" 2>&1) &
    pid=$!; sleep 5
    bash "$G/tools/pause_while_seen.sh" "ai_prep.py --garment $L" "$G/out/garments/prep_$L.log" "$G/out/garments/prep_${L}_pause.log" "^(never)$" &
    wait $pid || { say "0 $L: ai_prep failed: see $G/out/garments/prep_$L.log"; exit 1; }
    tail -n 2 "$G/out/garments/prep_$L.log" > "$PREP/done.txt"
    say "0 $L: $(tail -n 1 "$G/out/garments/prep_$L.log")"
  fi
  # 1 the network
  if ! grep -q "training finished" "$T/log.txt" 2>/dev/null; then
    mkdir -p "$T"
    say "1 $L: the network trains $STEPS steps from $START -> $T"
    (cd "$G" && exec $PY -u tools/key8_train.py "$RUN" --garment "$L" --from "$START" --steps "$STEPS" --pairs 1 \
       --turns "$WEIGHTS" --keep "$KEEP" > "$T.out" 2>&1) &
    pid=$!; sleep 5
    bash "$G/tools/pause_while_seen.sh" "key8_train.py $RUN " "$T/log.txt" "$T/pause.log" "training finished" &
    wait $pid
    if ! grep -q "training finished" "$T/log.txt" 2>/dev/null; then say "1 $L: the training did not finish: see $T.out"; exit 1; fi
    say "1 $L: $(grep -a "training finished" "$T/log.txt" | tail -n 1)"
  fi
  # 2 numbers per turn on the held-out people
  if newer "$T/turn_eval.json" "$T/last.pt"; then
    wait_unseen
    nets=("start=$START"); for f in "$T"/ema_*.pt; do s=$(basename "$f" .pt); nets+=("s${s#ema_}=$f"); done
    (cd "$G" && $PY red_robe/depth/tools/turn_eval.py "$L" "${nets[@]}" --json "$T/turn_eval.json" > "$T/turn_eval.txt" 2>&1)
    if newer "$T/turn_eval.json" "$T/last.pt"; then say "2 $L: the numbers failed: see $T/turn_eval.txt"; exit 1; fi
    say "2 $L: numbers per turn -> $T/turn_eval.txt"
  fi
  # 3 the step
  if newer "$T/final.pt" "$T/turn_eval.json"; then
    $PY "$G/red_robe/depth/tools/pick_step.py" "$T/turn_eval.json" --live start > "$T/pick.txt" || { say "3 $L: no step picked: see $T/pick.txt"; exit 1; }
    s=$(cut -d' ' -f1 "$T/pick.txt")
    if grep -q "no kept step" "$T/pick.txt" || [ ! -f "$T/ema_${s#s}.pt" ]; then
      cp "$START" "$T/final.pt"; echo "(none better than the start: the start network, task 4's, is the final one)" >> "$T/pick.txt"
    else cp "$T/ema_${s#s}.pt" "$T/final.pt"; fi
    say "3 $L: $(cat "$T/pick.txt")"
  fi
  # 4 the engine
  if newer "$E/net_fp16.engine" "$T/final.pt"; then
    wait_unseen
    mkdir -p "$E"
    (cd "$NEXT" && PYTHONDONTWRITEBYTECODE=1 $PY -u live_ai.py build "$T/final.pt" "$E" > "$T/build.txt" 2>&1)
    if newer "$E/net_fp16.engine" "$T/final.pt"; then say "4 $L: the engine was not built: see $T/build.txt"; exit 1; fi
    say "4 $L: $(grep -a "engine:" "$T/build.txt" | tail -n 1)"
  fi
  # (the disk is 90% full: this look's training pictures (11 GB, made by step 0 above, made again by it in about 30 min)
  # are removed once its network, numbers and engine are there, when less than 25 GB would be left for the next look)
  free=$(df --output=avail -BG /home | tail -n 1 | tr -dc 0-9)
  if [ -f "$E/net_fp16.engine" ] && [ -f "$T/turn_eval.json" ] && [ -d "$PREP" ] && [ "$free" -lt 25 ]; then
    rm -rf "${PREP:?}"
    say "4 $L: its training pictures removed for room ($free GB were free): made again by step 0 if needed"
  fi
done
E13=$G/garments/red_robe_turn/ai/net_fp16.engine; E14=$G/garments/red_robe_turn_deep/ai/net_fp16.engine
V=$G/red_robe/turn_views
# 5 the turning test
if newer "$OUT/turn_test/results.json" "$E13" || newer "$OUT/turn_test/results.json" "$E14"; then
  wait_unseen
  say "5 the turning test: 10 clips, 4 keys (about 30 min)"
  (cd "$G/red_robe/depth/tools" && exec $PY -u turn_test.py "$OUT/turn_test" --code "$CODE" --key "key 13=robe13" \
     --key "new red=$V/puppet_red@$G/garments/red_robe_turn/ai+hat:$HAT2" --key "key 14=robe14" \
     --key "new deep red=$V/puppet_deep@$G/garments/red_robe_turn_deep/ai+hat:$HAT2" > "$OUT/turn_test.txt" 2>&1) &
  pid=$!; sleep 5
  bash "$G/tools/pause_while_seen.sh" "turn_test.py $OUT/turn_test " "$OUT/turn_test.txt" "$OUT/turn_test_pause.log" "^(never)$" &
  wait $pid
  if newer "$OUT/turn_test/results.json" "$E14"; then say "5 the turning test failed: see $OUT/turn_test.txt"; else say "5 done: $OUT/turn_test/index.html"; fi
fi
# 6 the 26 test clips
if newer "$OUT/cmp26/results.json" "$E13" || newer "$OUT/cmp26/results.json" "$E14"; then
  wait_unseen
  say "6 the 26 test clips, 4 keys (about 50 min)"
  (cd "$G/red_robe/depth/tools" && LIVE_CODE=$CODE exec $PY -u net_compare.py "$OUT/cmp26" \
     --key "key 13=$P/red_robe_video2@$G/garments/red_robe_video2/ai" \
     --key "new red=$V/puppet_red@$G/garments/red_robe_turn/ai" \
     --key "key 14=$P/red_robe_video2_deep@$G/garments/red_robe_video2_deep/ai" \
     --key "new deep red=$V/puppet_deep@$G/garments/red_robe_turn_deep/ai" \
     --video woman_dress_desert,woman_dress_workshop,turning_dancer,lamp_man_turn > "$OUT/cmp26.txt" 2>&1) &
  pid=$!; sleep 5
  bash "$G/tools/pause_while_seen.sh" "net_compare.py $OUT/cmp26 " "$OUT/cmp26.txt" "$OUT/cmp26_pause.log" "^(never)$" &
  wait $pid
  if newer "$OUT/cmp26/results.json" "$E14"; then say "6 the 26 clips failed: see $OUT/cmp26.txt"; else say "6 done: $OUT/cmp26"; fi
fi
wait
say "train_final finished"
