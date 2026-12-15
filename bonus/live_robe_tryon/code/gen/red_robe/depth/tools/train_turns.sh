#!/bin/bash
# The turning plan's task 4 (2026-12-10/11): the live networks of keys 13 and 14 trained on, with the turned people of
# tasks 2 and 3 shown more often (key8_train.py --turns); otherwise the way of key 8, with key 8's own scripts:
#
#   tmux new-session -d -s turns-train "bash gen/red_robe/depth/tools/train_turns.sh [steps per look] [weights] [keep]"
#   (defaults: 12000 steps per look, about 50 min; weights 1,1.5,2.5,2 for facing, half-turned, side, back: the steps
#   show facing people 40%, half-turned 20%, side 21%, back 19%, without --turns 56/19/11/13; a step kept every 2000)
#
# Why 12000 steps and kept steps: the first run (2026-12-10, 6 h of work = 89,633 steps, gen/out/key8/
# t_red_robe_video2_deep) learned its training pictures by heart: its training alpha loss halved (0.16 -> 0.08) while
# the test pictures' rose (0.19 -> 0.20), and on the held-out people it ended where the live network is (turned 0.853
# both). With 12000 steps every kept step beat the live network on them (turned 0.859-0.862 against 0.853).
#
# Per look, deep red (key 14's) first, then red (key 13's):
#   1 the network, started from the look's live network (gen/out/key8/g_<look>/final.pt, the same as
#     RTV/assets/ai_robe_video2*/net.pt), --pairs 1 as before, every <keep>th step kept
#                                                                     -> gen/out/key8/s_<look>/ema_<step>.pt, last.pt
#   2 numbers per turn on the held-out people: the live network and every kept step (turn_eval.py)
#                                                                     -> s_<look>/turn_eval.txt, turn_eval.json
#   3 the step (pick_step.py: the best on the turned people without the facing ones worse; else the last step)
#                                                                     -> s_<look>/final.pt, pick.txt
#   4 the fast engine (TensorRT; its build measures the speed)        -> gen/garments/<look>/ai_turns
# Then both looks, live keys against the new networks:
#   5 the turning test (task 1's turn_test.py, the 10 turning clips)  -> gen/pages/turns_train/turn_test
#   6 the 26 test clips (net_compare.py)                              -> gen/pages/turns_train/cmp26
# 1, 5 and 6 pause while somebody is in front of a live camera (gen/tools/pause_while_seen.sh); 2-6 start only when
# nobody has been in view for a minute. A training of the same run already going (started by hand) is waited for.
# Nothing goes live here. Each step is skipped when its result is there and newer than what it is made from, so the
# command can be run again after a stop. Log: gen/out/garments/train_turns.log.
set -u
G=/home/user/projects/VTON-advanced/gen; R=/home/user/projects/VTON-advanced/RTV; D=$G/red_robe/depth
PY=$HOME/miniconda3/envs/rtv/bin/python
STEPS=${1:-12000}; WEIGHTS=${2:-1,1.5,2.5,2}; KEEP=${3:-2000}
LOOKS="red_robe_video2_deep red_robe_video2"
OUT=$G/pages/turns_train; LOG=$G/out/garments/train_turns.log
NEXT=$G/out/garments/live_next  # (its live_ai.py builds an engine into any folder; RTV's own writes key 8's files)
P=$R/assets/puppets; HAT=$R/assets/hats/turban
mkdir -p "$OUT"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
seen() {  # somebody in front of a live camera now (as pause_while_seen.sh decides it)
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
newer() { [ ! -f "$1" ] || [ "$2" -nt "$1" ]; }  # (true when $1 is missing or older than $2: $1 is to be made again)
say "start: $STEPS steps per look, --turns $WEIGHTS, a step kept every $KEEP"

for L in $LOOKS; do
  RUN=s_$L; T=$G/out/key8/$RUN; START=$G/out/key8/g_$L/final.pt; E=$G/garments/$L/ai_turns
  # 1 the network
  while pgrep -f "key8_train.py $RUN " > /dev/null; do sleep 60; done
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
    nets=("live=$START"); for f in "$T"/ema_*.pt; do s=$(basename "$f" .pt); nets+=("s${s#ema_}=$f"); done
    (cd "$G" && $PY red_robe/depth/tools/turn_eval.py "$L" "${nets[@]}" --json "$T/turn_eval.json" > "$T/turn_eval.txt" 2>&1)
    if newer "$T/turn_eval.json" "$T/last.pt"; then say "2 $L: the numbers failed: see $T/turn_eval.txt"; exit 1; fi
    say "2 $L: numbers per turn for the live network and $(( ${#nets[@]} - 1 )) kept steps -> $T/turn_eval.txt"
  fi
  # 3 the step
  if newer "$T/final.pt" "$T/turn_eval.json"; then
    $PY "$D/tools/pick_step.py" "$T/turn_eval.json" > "$T/pick.txt" || { say "3 $L: no step picked: see $T/pick.txt"; exit 1; }
    s=$(cut -d' ' -f1 "$T/pick.txt")
    cp "$T/ema_${s#s}.pt" "$T/final.pt" || { say "3 $L: $T/ema_${s#s}.pt is missing"; exit 1; }
    say "3 $L: $(cat "$T/pick.txt")"
  fi
  # 4 the engine
  if newer "$E/net_fp16.engine" "$T/final.pt"; then
    while pgrep -f "key8_train.py " > /dev/null; do sleep 60; done  # (the build measures the speed: a free GPU)
    wait_unseen
    (cd "$NEXT" && PYTHONDONTWRITEBYTECODE=1 $PY -u live_ai.py build "$T/final.pt" "$E" > "$T/build.txt" 2>&1)
    if newer "$E/net_fp16.engine" "$T/final.pt"; then say "4 $L: the engine was not built: see $T/build.txt"; exit 1; fi
    say "4 $L: $(grep -a "engine:" "$T/build.txt" | tail -n 1) (the live one: $(grep -a "engine:" "$G/out/key8/g_$L/build.txt" | tail -n 1))"
  fi
done
E13=$G/garments/red_robe_video2/ai_turns/net_fp16.engine; E14=$G/garments/red_robe_video2_deep/ai_turns/net_fp16.engine

# 5 the turning test
if newer "$OUT/turn_test/results.json" "$E13" || newer "$OUT/turn_test/results.json" "$E14"; then
  wait_unseen
  say "5 the turning test: 10 clips, 4 keys (about 30 min)"
  (cd "$D/tools" && exec $PY -u turn_test.py "$OUT/turn_test" --key "key 13=robe13" \
     --key "key 13 turns=$P/red_robe_video2@$G/garments/red_robe_video2/ai_turns+hat:$HAT" --key "key 14=robe14" \
     --key "key 14 turns=$P/red_robe_video2_deep@$G/garments/red_robe_video2_deep/ai_turns+hat:$HAT" \
     > "$OUT/turn_test.txt" 2>&1) &
  pid=$!; sleep 5
  bash "$G/tools/pause_while_seen.sh" "turn_test.py $OUT/turn_test " "$OUT/turn_test.txt" "$OUT/turn_test_pause.log" "^(never)$" &
  wait $pid
  if newer "$OUT/turn_test/results.json" "$E14"; then say "5 the turning test failed: see $OUT/turn_test.txt"; else say "5 done: $OUT/turn_test/index.html"; fi
fi

# 6 the 26 test clips
if newer "$OUT/cmp26/results.json" "$E13" || newer "$OUT/cmp26/results.json" "$E14"; then
  wait_unseen
  say "6 the 26 test clips, 4 keys (about 50 min)"
  (cd "$D/tools" && exec $PY -u net_compare.py "$OUT/cmp26" \
     --key "key 13=$P/red_robe_video2@$G/garments/red_robe_video2/ai" \
     --key "key 13 turns=$P/red_robe_video2@$G/garments/red_robe_video2/ai_turns" \
     --key "key 14=$P/red_robe_video2_deep@$G/garments/red_robe_video2_deep/ai" \
     --key "key 14 turns=$P/red_robe_video2_deep@$G/garments/red_robe_video2_deep/ai_turns" \
     --video woman_dress_desert,woman_dress_workshop,turning_dancer,lamp_man_turn > "$OUT/cmp26.txt" 2>&1) &
  pid=$!; sleep 5
  bash "$G/tools/pause_while_seen.sh" "net_compare.py $OUT/cmp26 " "$OUT/cmp26.txt" "$OUT/cmp26_pause.log" "^(never)$" &
  wait $pid
  if newer "$OUT/cmp26/results.json" "$E14"; then say "6 the 26 clips failed: see $OUT/cmp26.txt"; else say "6 done: $OUT/cmp26"; fi
fi
wait
say "train_turns finished"
