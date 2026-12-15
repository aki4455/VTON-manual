#!/bin/bash
# Makes the red robe's training video with method B (FASHN picture + Wan-Animate-2) from RTV's 89 s pose routine.
# Runs on its own (keeps going if SSH or Claude Code closes). Every finished segment is saved; a new run continues
# after the last saved segment.
# - If the run stops itself because the shared server is short of system RAM (exit code 75), this script waits
#   until NEED_GIB of RAM is available, then starts it again (at most 30 times).
# - If it stops for another reason, it starts again after a minute, up to 4 tries in all.
# Progress: video/run.log (the run) and run_video.log (this script).
R=/home/user/projects/VTON-advanced/gen/red_robe
T=/home/user/projects/VTON-advanced/gen/tools
GEN=/home/user/miniconda3/envs/vtongen/bin/python
OUT=$R/video/robe_routine.mp4
NEED_GIB=55  # the run holds about 45 GiB while it works, and stops itself below 5 GiB free
note() { echo "$(date '+%F %T') $*" >> $R/run_video.log; }
free_gib() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
tries=0; waits=0
while true; do
  note "starting (failed tries so far: $tries; RAM waits: $waits; RAM free: $(free_gib) GiB)"
  $GEN $T/animate2_run.py --image $R/fashn/robe_front_12.5s_sharp_704x864.png --driving $R/inputs/routine_24fps.mp4 \
    --prompt "$(cat $R/prompt.txt)" --width 704 --height 864 --gpu-cache-layers 8 --out $OUT >> $R/video/run.log 2>&1
  code=$?
  note "exit code $code"
  [ -f $OUT ] && { note "done: $OUT"; exit 0; }
  if [ $code -eq 75 ]; then
    waits=$((waits + 1))
    [ $waits -gt 30 ] && { note "gave up: the server stayed short of RAM"; exit 1; }
    note "the server is short of RAM; waiting until $NEED_GIB GiB is free"
    until [ "$(free_gib)" -ge $NEED_GIB ]; do sleep 60; done
  else
    tries=$((tries + 1))
    [ $tries -ge 4 ] && { note "gave up after 4 failed tries"; exit 1; }
    sleep 60
  fi
done
