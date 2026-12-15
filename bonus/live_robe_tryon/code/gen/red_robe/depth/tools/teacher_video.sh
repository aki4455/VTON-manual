#!/bin/bash
# The turning plan's task 3 (2026-12-10): the AI teacher dresses the new turned people (data/train_people/crops_video.jsonl,
# from free stock videos: data/train_people/video/README.md) in both robe looks, deep red (key 14's) first, then red
# (key 13's), and their training data is made the way of key 8 (ai_prep.py, RTV's live code). Key 8's own scripts.
#
#   bash teacher_video.sh        (restartable: the teacher and ai_prep.py skip what is done)
#
# Both steps pause while somebody is in view of the live try-on (gen/tools/pause_while_seen.sh). The prep of a look runs
# beside the next look's teacher. Logs: gen/out/garments/<look>/teacher_video.log, prep_video.log, *_pause_video.log
# (the first run's teacher.log/prep.log already say "finished", so these steps keep their own logs). Ends with
# "teacher_video finished".
set -u
G=/home/user/projects/VTON-advanced/gen
FPY=$HOME/miniconda3/envs/fashn/bin/python; PY=$HOME/miniconda3/envs/rtv/bin/python
LOOKS="red_robe_video2_deep red_robe_video2"
say() { echo "[$(date '+%F %T')] $*"; }

teacher() {  # $1 look: dresses the people not dressed yet, waits until done
  local O=$G/out/garments/$1 pid
  mkdir -p "$O"
  say "teacher: $1"
  (cd "$G" && exec $FPY -u tools/ai_teacher.py --garment "$1" >> "$O/teacher_video.log" 2>&1) &
  pid=$!
  sleep 5
  bash "$G/tools/pause_while_seen.sh" "ai_teacher.py --garment $1\$" "$O/teacher_video.log" "$O/teacher_pause_video.log" "teacher finished" &
  wait $pid
  say "teacher done: $1 ($(grep -a 'teacher finished' "$O/teacher_video.log" | tail -n 1))"
}

prep() {  # $1 look: one pass over its dressed pictures that have no training data yet (in the background)
  local O=$G/out/garments/$1
  say "prep: $1"
  (cd "$G/../RTV" && export PYTHONDONTWRITEBYTECODE=1 PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=3
   exec $PY -u ../gen/tools/ai_prep.py --garment "$1" >> "$O/prep_video.log" 2>&1) &
  PREP_PIDS="${PREP_PIDS:-} $!"
  sleep 5
  bash "$G/tools/pause_while_seen.sh" "ai_prep.py --garment $1\$" "$O/prep_video.log" "$O/prep_pause_video.log" "^prepared" &
}

for L in $LOOKS; do
  teacher "$L"
  prep "$L"
done
for p in ${PREP_PIDS:-}; do wait "$p"; done
for L in $LOOKS; do say "prep done: $L ($(grep -a '^prepared' "$G/out/garments/$L/prep_video.log" | tail -n 1))"; done
say "teacher_video finished"
