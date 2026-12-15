#!/bin/bash
# Method B again, after the first chain (method A) has finished. Earlier tries stopped on: old layer names in the
# weights, a missing package (decord), and GPU memory; all fixed in animate2_run.py. Rebuilds the page at the end.
C=/home/user/projects/VTON-advanced/gen/compare1
T=/home/user/projects/VTON-advanced/gen/tools
GEN=/home/user/miniconda3/envs/vtongen/bin/python
note() { echo "$(date +%T) $*" >> $C/run_all.log; }
while pgrep -f "bash $C/run_all.sh" > /dev/null; do sleep 20; done
note "method B (fourth try): starting"
$GEN $T/animate2_run.py --image $C/animate2/fashn_front_from_photo_592x1024.png --driving $C/inputs/drive_24fps.mp4 \
  --prompt "$(cat $C/animate2/prompt.txt)" --out $C/animate2/result.mp4 > $C/animate2/run.log 2>&1
note "method B (fourth try): exit code $?"
python3 $T/build_compare_page.py $C >> $C/run_all.log 2>&1
note "all done"
