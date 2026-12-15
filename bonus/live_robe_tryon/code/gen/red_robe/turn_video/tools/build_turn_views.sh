#!/bin/bash
# Task 6: new side and back pictures of the red robe from the new turning video: 48 views (every 7.5 degrees, twice as
# many as keys 11-14 have), in the looks of key 11 (red) and key 12 (deep red). Keys 11-14's files are only read.
# About 15 minutes (the cut takes most of it). Output in gen/red_robe/turn_views/:
#   views/          the cut pictures (frame colours), views.json, sheet.jpg, check/ (what was found in each frame)
#   baked_kl1/      the same baked to the live puppet's format, the video's own light kept (as keys 11-12's base)
#   puppet_red/     key 11's front pictures + the new views in key 11's colours, light, folds and grain
#   puppet_deep/    key 12's front pictures + the new views in key 12's
#                   (both also: views_flow.npz, where each view's pattern lies in its neighbours, and options.json,
#                   the live robe's task 7 options: see gen/red_robe/turn_smooth/README.md)
set -e
ROOT=/home/user/projects/VTON-advanced
TV=$ROOT/gen/red_robe/turn_video
T=$ROOT/gen/red_robe/turn_views
D=$ROOT/gen/red_robe/depth
PY=$HOME/miniconda3/envs/rtv/bin/python
export OMP_NUM_THREADS=4
mkdir -p "$T"

echo "== 1. cut the 48 views from the new video"
$PY "$TV/tools/turn_views.py" --out "$T/views"

echo "== 2. bake to the live puppet's format (the video's light kept)"
mkdir -p "$T/baked_kl1"
for f in front.json low_l.png low_r.png trunk.png up_l.png up_r.png; do
  ln -sfn "$ROOT/RTV/assets/puppets/red_robe/$f" "$T/baked_kl1/$f"
done
$PY "$ROOT/gen/tools/puppet_views_bake.py" --views "$T/views" --out "$T/baked_kl1" --keep-light 1 --sheet

echo "== 3. the two looks"
for look in red:puppet_v2 deep:puppet_v2_deep; do
  name=${look%%:*}
  key=${look#*:}
  mkdir -p "$T/puppet_$name"
  for f in front.json low_l.png low_r.png trunk.png trunk_lit.png up_l.png up_r.png; do
    cp -f "$D/$key/$f" "$T/puppet_$name/$f"
  done
  echo "-- $name (like $key)"
  $PY "$TV/tools/match_look.py" "$T/baked_kl1" "$D/$key" "$T/puppet_$name"
  echo "-- $name: the neighbours' flows and the live options (task 7)"
  $PY "$TV/tools/view_flow.py" "$T/puppet_$name" | tail -1
  printf '{"view_morph": true, "view_deadband": 1.5, "sleeve_fix": true}\n' > "$T/puppet_$name/options.json"
done
echo "== done"
