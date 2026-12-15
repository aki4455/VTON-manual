#!/bin/bash
# Pauses a training (SIGSTOP; its GPU memory stays, its GPU work stops) while someone uses the live try-on, so the
# live server gets the whole GPU, and lets it go on (SIGCONT) 60 s after they stop. "Someone uses it": the live
# server process used more than 20% of a CPU core over the last 2 s (idle, with pages open or not, it uses ~0%).
# Ends (and lets the training go on) when the training's log says it finished or gave up.
#
# usage: pause_while_live.sh <pattern of the training's command line, for pgrep -f> <training log> <this log> [<end pattern>]
# (end pattern: what the job's log says when it is over; grep pattern, default "training finished\|giving up")
PATTERN=$1; TRAIN_LOG=$2; LOG=$3; END=${4:-"training finished\|giving up"}
say() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
paused=0; idle=0
pids() {  # the training's processes: only python ones (the pattern also matches this script's own command line)
  local p
  for p in $(pgrep -f -- "$PATTERN"); do
    case "$(tr '\0' '\n' < /proc/$p/cmdline 2>/dev/null | head -1)" in *python*) echo $p ;; esac
  done
}
pause() { kill -STOP $(pids) 2>/dev/null; }
resume() { kill -CONT $(pids) 2>/dev/null; }
trap 'resume; say "watcher stopped"; exit 0' INT TERM
trap 'resume' EXIT
cpu_ticks() { local pid; pid=$(pgrep -f "python -u live_server.py" | head -1); [ -n "$pid" ] && awk '{print $14 + $15}' /proc/$pid/stat 2>/dev/null || echo 0; }
say "watching: training '$PATTERN' pauses while the live try-on is used"
prev=$(cpu_ticks)
while ! grep -q "$END" "$TRAIN_LOG" 2>/dev/null; do
  sleep 2
  now=$(cpu_ticks)
  busy=$(( now - prev )); prev=$now  # clock ticks (100 per second) in 2 s: 200 = one core fully busy
  if [ $busy -gt 40 ]; then
    idle=0
    if [ $paused -eq 0 ]; then pause; paused=1; say "live try-on in use: training paused ($(pids | wc -l) processes)"; fi
  else
    idle=$((idle + 2))
    if [ $paused -eq 1 ] && [ $idle -ge 60 ]; then resume; paused=0; say "live try-on idle for 60 s: training goes on"; fi
  fi
done
say "the training ended: watcher done"
