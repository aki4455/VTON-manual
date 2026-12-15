#!/bin/bash
# Downloads everything the training-video generators need. Safe to re-run: finished files are skipped.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate vtongen
cd /home/user/projects/VTON-advanced
get() {  # get <repo> <local dir> [hf download options...], retried because downloads here sometimes drop
    local repo=$1 dir=$2; shift 2
    for attempt in 1 2 3 4 5 6; do
        echo "[$(date +%T)] $repo -> $dir (attempt $attempt)"
        if hf download "$repo" --local-dir "$dir" "$@" >/dev/null; then echo "[$(date +%T)] done: $repo ($(du -sh "$dir" | cut -f1))"; return 0; fi
        sleep 30
    done
    echo "[$(date +%T)] FAILED: $repo"; return 1
}
get wuzaiqiang/Per-GarmentDataset data/rtv_example --repo-type dataset --include "example_video.mp4" --include "example_input.mp4" --include "example_video/*.tar"
get Wan-AI/Wan2.2-Animate-2-14B-Distilled-Diffusers models/Wan2.2-Animate-2-14B-Distilled-Diffusers
get LuckyLiGY/MagicTryOn models/MagicTryOn_14B_V1
get LuckyLiGY/MagicTryOn-Turbo models/MagicTryOn-Turbo
echo "[$(date +%T)] all downloads finished"
