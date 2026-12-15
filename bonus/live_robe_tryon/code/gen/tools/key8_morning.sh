#!/bin/bash
# after the night's training of key 8: the fast engine, the numbers and the test clips (nothing goes live here)
G=/home/user/projects/VTON-advanced/gen; R=/home/user/projects/VTON-advanced/RTV; O=$G/out/key8/n3; PY=$HOME/miniconda3/envs/rtv/bin/python
while ! grep -q "training finished" $O/log.txt && pgrep -f "tools/key8_train.py n3" > /dev/null; do sleep 60; done
cp $O/last.pt $O/final.pt
cd $G && $PY tools/key8_eval.py $O/final.pt > $O/eval.txt 2>&1
cd $R && PYTHONDONTWRITEBYTECODE=1 $PY -u ../gen/tools/key8_clips.py $O/final.pt $O/clips --lp $G/out/key8/next --max 100 > $O/clips.txt 2>&1
cd $R && $PY -u live_ai.py build $O/final.pt > $O/build.txt 2>&1
echo "ready $(date)" > $O/ready.txt
