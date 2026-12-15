#!/bin/bash
# Runs after the paired training (run_training_paired.sh): TensorRT engine for the new robe, the live server with all
# garments, live speed of the old robe, the new robe and RTV's coat, and side-by-side videos of what the live server
# shows (input | first robe | new robe) on RTV's example video (another outfit, not in either training) and on part
# of the routine (the new robe was trained on its inputs). Log: compare_paired/after_training.log
P=/home/user/projects/VTON-advanced; M=$P/gen/red_robe/minimax; C=$M/compare_paired; PY=~/miniconda3/envs/rtv/bin/python
LOG=$C/after_training.log
say() { echo "[$(date '+%F %T')] $*" >> $LOG; }
until grep -q "training finished\|giving up" $M/run_training_paired.log 2>/dev/null; do sleep 30; done
say "training: $(tail -1 $M/run_training_paired.log)"
cd $P/RTV && OMP_NUM_THREADS=8 $PY live_trt.py red_robe_paired_576 >> $C/engine.log 2>&1 && say "engine built" || say "engine FAILED (see engine.log)"
tmux kill-session -t rtv-live 2>/dev/null; sleep 2; [ -f live_server.log ] && mv live_server.log live_server.prev.log
tmux new-session -d -s rtv-live "./start_live.sh 2>&1 | tee live_server.log"
for i in $(seq 90); do grep -qE "models ready|Traceback" live_server.log 2>/dev/null && break; sleep 2; done
say "live server: $(grep -E 'models ready|Traceback' live_server.log | tail -1)"
sleep 20  # RTV preloads its tight garments into RAM
cd $P/migrate
for g in robe2 robe coat; do
  say "speed: $($PY live_speed_test.py --garment $g --frames 240 --out $C/live_$g 2>&1 | tail -1)"
done
cd $P/gen/tools
for g in robe robe2; do
  $PY live_video.py --garment $g --video $P/data/rtv_example/example_input.mp4 --start 0 --seconds 24 --out $C/example_$g.mp4 >> $LOG 2>&1
  $PY live_video.py --garment $g --video $P/gen/red_robe/inputs/routine_24fps.mp4 --start 40 --seconds 20 --out $C/routine_$g.mp4 >> $LOG 2>&1
done
for v in example routine; do
  src=$P/data/rtv_example/example_input.mp4; start=0; secs=24
  [ $v = routine ] && { src=$P/gen/red_robe/inputs/routine_24fps.mp4; start=40; secs=20; }
  ffmpeg -v error -y -ss $start -t $secs -i $src -i $C/${v}_robe.mp4 -i $C/${v}_robe2.mp4 -filter_complex \
    "[0:v]fps=24,scale=576:1024:force_original_aspect_ratio=increase,crop=576:1024,setpts=N/(24*TB)[a];[1:v]setpts=N/(24*TB)[b];[2:v]setpts=N/(24*TB)[c];[a][b][c]hstack=3,drawtext=text='camera':x=20:y=20:fontsize=36:fontcolor=white:box=1:boxcolor=black@0.5,drawtext=text='first robe model':x=596:y=20:fontsize=36:fontcolor=white:box=1:boxcolor=black@0.5,drawtext=text='new robe model (paired training)':x=1172:y=20:fontsize=36:fontcolor=white:box=1:boxcolor=black@0.5[v]" \
    -map "[v]" -r 24 -c:v libx264 -crf 18 -pix_fmt yuv420p $C/${v}_side_by_side.mp4 >> $LOG 2>&1 && say "made ${v}_side_by_side.mp4" || say "side-by-side $v FAILED"
done
say "done"
