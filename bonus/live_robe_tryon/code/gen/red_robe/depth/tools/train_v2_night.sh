#!/bin/bash
# Both looks of the robe with depth, trained one after the other (train_v2.sh; key 12's pictures first):
#   bash train_v2_night.sh [hours of training work per network, default 6]
# The second look's teacher starts when the first look's teacher has finished; its network waits for the first network.
# Log: gen/out/garments/train_v2_night.log (and each garment's own logs, see train_v2.sh).
set -u
D=$(cd "$(dirname "$0")" && pwd); G=/home/user/projects/VTON-advanced/gen; H=${1:-6}
A=red_robe_video2_deep; B=red_robe_video2
LOG=$G/out/garments/train_v2_night.log
echo "[$(date '+%F %T')] start: $A, then $B ($H h each)" >> "$LOG"
bash "$D/train_v2.sh" $A "$H" >> "$LOG" 2>&1 &
while ! grep -q "teacher finished" "$G/out/garments/$A/teacher.log" 2>/dev/null; do sleep 60; done
bash "$D/train_v2.sh" $B "$H" >> "$LOG" 2>&1 &
wait
echo "[$(date '+%F %T')] all done" >> "$LOG"
