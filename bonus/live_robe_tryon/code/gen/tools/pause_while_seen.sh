#!/bin/bash
# Pauses a GPU job (SIGSTOP; its GPU memory stays, its GPU work stops) while somebody is in front of a live try-on camera,
# and lets it go on (SIGCONT) 60 s after nobody is. Unlike pause_while_live.sh it does not pause for a page that only
# sends frames of an empty room (such a page keeps the live server's CPU busy, so pause_while_live.sh would wait for it
# to be closed). "Somebody in view": the live server's last "frames/s served" line is at most 15 s old and its time per
# frame (median) is above 12 ms (an empty room: 6-7 ms; a person with key 13: 30-40 ms).
# Ends (and lets the job go on) when the job's log says it is over.
#
# usage: pause_while_seen.sh <pattern of the job's command line, for pgrep -f> <job log> <this log> <end pattern> [<live log>]
PATTERN=$1; JOB_LOG=$2; LOG=$3; END=$4
LIVE_LOG=${5:-"$(cd "$(dirname "$0")/../.." && pwd)/RTV/live_server.log"}
say() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
paused=0; idle=0
pids() {  # the job's processes: only python ones (the pattern also matches this script's own command line)
  local p
  for p in $(pgrep -f -- "$PATTERN"); do
    case "$(tr '\0' '\n' < /proc/$p/cmdline 2>/dev/null | head -1)" in *python*) echo $p ;; esac
  done
}
pause() { kill -STOP $(pids) 2>/dev/null; }
resume() { kill -CONT $(pids) 2>/dev/null; }
seen() {  # 0 (true) when somebody is in view now
  local line t ms age
  line=$(grep -a "frames/s served" "$LIVE_LOG" 2>/dev/null | tail -n 1)
  [ -z "$line" ] && return 1
  t=${line:0:8}
  age=$(( $(date +%s) - $(date -d "$t" +%s 2>/dev/null || echo 0) ))
  [ $age -lt 0 ] && age=$(( age + 86400 ))
  [ $age -gt 15 ] && return 1
  ms=$(echo "$line" | sed -n 's/.*time per frame \([0-9]*\) ms.*/\1/p')
  [ -n "$ms" ] && [ "$ms" -gt 12 ]
}
trap 'resume; say "watcher stopped"; exit 0' INT TERM
trap 'resume' EXIT
say "watching: '$PATTERN' pauses while somebody is in view of the live try-on"
while ! grep -q "$END" "$JOB_LOG" 2>/dev/null; do
  sleep 2
  if seen; then
    idle=0
    if [ $paused -eq 0 ]; then pause; paused=1; say "somebody in view: paused ($(pids | wc -l) processes)"; fi
  else
    idle=$((idle + 2))
    if [ $paused -eq 1 ] && [ $idle -ge 60 ]; then resume; paused=0; say "nobody in view for 60 s: goes on"; fi
  fi
  if [ -z "$(pids)" ]; then say "the job is gone: watcher done"; exit 0; fi
done
say "the job ended: watcher done"
