#!/bin/bash
# Runs the rest of comparison 1 on its own, so it keeps going if the SSH session or Claude Code closes:
# method B (FASHN picture -> Wan-Animate-2), then method A (MagicTryOn), rebuilding the comparison page after
# each. The page is served at http://localhost:8765 (this machine only; open it through the SSH tunnel).
C=/home/user/projects/VTON-advanced/gen/compare1
T=/home/user/projects/VTON-advanced/gen/tools
GEN=/home/user/miniconda3/envs/vtongen/bin/python
MT=/home/user/miniconda3/envs/magictryon/bin/python
note() { echo "$(date +%T) $*" >> $C/run_all.log; }
page() { python3 $T/build_compare_page.py $C >> $C/run_all.log 2>&1; }
mkdir -p $C/page
if ! ss -ltn | grep -q ":8765 "; then
  setsid nohup python3 -m http.server 8765 --bind 127.0.0.1 --directory $C/page > $C/page_server.log 2>&1 < /dev/null &
  note "page server started on 127.0.0.1:8765"
fi
page
note "method B: starting"
$GEN $T/animate2_run.py --image $C/animate2/fashn_front_from_photo_592x1024.png --driving $C/inputs/drive_24fps.mp4 \
  --prompt "$(cat $C/animate2/prompt.txt)" --out $C/animate2/result.mp4 > $C/animate2/run.log 2>&1
note "method B: exit code $?"
page
note "method A: starting"
$MT $T/magictryon_run.py --video $C/inputs/person_16fps.mp4 --mask $C/magictryon/mask.mp4 \
  --agnostic $C/magictryon/agnostic.mp4 --densepose $C/magictryon/densepose.mp4 --cloth $C/garment/cloth.png \
  --cloth-line $C/garment/anilines_out/cloth.png --caption "$(cat $C/magictryon/caption.txt)" \
  --out $C/magictryon/result.mp4 > $C/magictryon/run.log 2>&1
note "method A: exit code $?"
page
note "all done"
