#!/bin/bash
# Training data from the MiniMax video: robe masks (env vtongen), then body model data (env rtv).
set -e
R=/home/user/projects/VTON-advanced/gen/red_robe/minimax
cd /home/user/projects/VTON-advanced/gen/tools
echo "[$(date '+%F %T')] masks"
nice -n 5 ~/miniconda3/envs/vtongen/bin/python garment_masks.py $R/chain/frames $R/masks --device cuda 2>&1 | grep -vE "Warning|warn\(" | tail -3
echo "[$(date '+%F %T')] body model data"
OMP_NUM_THREADS=8 nice -n 5 ~/miniconda3/envs/rtv/bin/python fullbody_dataset.py $R/chain/frames $R/masks $R/dataset --preview-every 200 2>&1 | grep -E "frames|done|Error|error" | tail -4
echo "[$(date '+%F %T')] finished"
