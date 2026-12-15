#!/bin/bash
# Builds the red robe's side and back pictures from the new, deeper AI clips (gen/red_robe/depth: f00 = test1_canny_e05,
# f01, f09), and puppet folders for testing them (the front parts are links to the live robe's files).
#   NAME=g1 GAIN=1.0,1.1,0.8,1.0,16 KEEP="0 0.5 1" bash build_views.sh
# writes depth/views_<NAME>/ (puppet_views.py) and depth/puppet_<NAME>_kl<keep>/ (puppet_views_bake.py --keep-light).
set -euo pipefail
D=/home/user/projects/VTON-advanced/gen/red_robe/depth
T=/home/user/projects/VTON-advanced/gen/tools
LIVE=/home/user/projects/VTON-advanced/RTV/assets/puppets/red_robe
PY=~/miniconda3/envs/rtv/bin/python
NAME=${NAME:-g1}
GAIN=${GAIN:-1.0,1.1,0.8,1.0,16}
KEEP=${KEEP:-0 0.5 1}
FR=$D/frames_new
mkdir -p "$FR"
link() {  # clip folder, its first routine frame, first and last routine frame to take from it
    for f in $(seq "$3" "$4"); do ln -sfn "$1/$(printf %04d $((f - $2 + 1))).png" "$FR/$(printf %04d "$f").png"; done
}
link "$D/test1_canny_e05" 300 300 423
link "$D/f01" 423 424 546
link "$D/f09" 1407 1407 1530
echo "frames: $(ls "$FR" | wc -l)"
OMP_NUM_THREADS=4 $PY "$T/puppet_views.py" --frames "$FR/%04d.png" --out "$D/views_$NAME" --gain "$GAIN"
for kl in $KEEP; do
    out="$D/puppet_${NAME}_kl${kl/./}"
    mkdir -p "$out"
    OMP_NUM_THREADS=4 $PY "$T/puppet_views_bake.py" --views "$D/views_$NAME" --out "$out" --keep-light "$kl" --sheet
    for f in front.json low_l.png low_r.png trunk.png up_l.png up_r.png; do ln -sfn "$LIVE/$f" "$out/$f"; done
    echo "built $out"
done
