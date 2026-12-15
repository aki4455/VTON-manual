#!/bin/bash
# vton-jobs: runs the long jobs (training, tests, 3D runs) one at a time from gen/jobs/queue/*.sh, in name order.
# Runs as a systemd user service (~/.config/systemd/user/vton-jobs.service): it keeps going when nobody is logged in
# and starts again after a machine reset; a job that a reset cut off goes back to the front of the queue.
#   status:   cat ~/projects/VTON-advanced/gen/jobs/status.txt     (or: systemctl --user status vton-jobs)
#   add a job: put a bash script into gen/jobs/queue/ (it runs in the project folder; its output: gen/jobs/logs/<name>.log)
J=/home/user/projects/VTON-advanced/gen/jobs
mkdir -p "$J/queue" "$J/running" "$J/done" "$J/failed" "$J/logs"
note() { echo "$(date '+%F %T') $*" >> "$J/history.txt"; }
status() {
  {
    echo "vton-jobs at $(date '+%F %T')"
    if [ -n "$1" ]; then
      echo "RUNNING: $1 (since $2)"
      echo "  last log line: $(tail -c 2000 "$J/logs/$1.log" 2>/dev/null | tr '\r' '\n' | grep -v '^\s*$' | tail -1 | cut -c1-200)"
    else
      echo "IDLE: nothing running"
    fi
    echo "queue: $(ls "$J/queue" 2>/dev/null | tr '\n' ' ')"
    echo "recent:"; tail -6 "$J/history.txt" 2>/dev/null | sed 's/^/  /'
  } > "$J/status.tmp" && mv "$J/status.tmp" "$J/status.txt"
}
for f in "$J"/running/*.sh; do
  [ -e "$f" ] || continue
  mv "$f" "$J/queue/$(basename "$f")"
  note "back in the queue after a restart: $(basename "$f" .sh)"
done
note "runner started"
while true; do
  next=$(ls "$J"/queue/*.sh 2>/dev/null | sort | head -1)
  if [ -z "$next" ]; then status; sleep 15; continue; fi
  name=$(basename "$next" .sh)
  mv "$next" "$J/running/$name.sh"
  start=$(date '+%F %T')
  note "start $name"
  ( cd /home/user/projects/VTON-advanced && exec bash "$J/running/$name.sh" ) >> "$J/logs/$name.log" 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do status "$name" "$start"; sleep 20; done
  wait $pid; rc=$?
  if [ $rc -eq 0 ]; then mv "$J/running/$name.sh" "$J/done/"; note "done $name"
  else mv "$J/running/$name.sh" "$J/failed/"; note "FAILED $name (exit $rc, log gen/jobs/logs/$name.log)"; fi
done
