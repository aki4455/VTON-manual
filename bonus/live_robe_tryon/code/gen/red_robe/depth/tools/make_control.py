"""The control video for one clip of the new AI video: the OUTLINES (Canny edges) of 124 frames of the old AI video
(gen/red_robe/minimax/chain/frames/<routine frame>.png). MiniMax H3 follows them in the first half of its steps
(comfy_minimax.py --pose <this video> --end-percent 0.5), so the new clip has the old clip's shapes and moves, and the
hand-made marks of puppet_views.py still fit; light and folds are its own.
    python make_control.py <first routine frame> <name>      e.g. 300 f00 | 423 f01 | 1407 f09
Writes control_<name>/0000.png ... and control_<name>_canny.mp4 in gen/red_robe/depth."""
import os, subprocess, sys
import cv2

D = "/home/user/projects/VTON-advanced/gen/red_robe/depth"
OLD = "/home/user/projects/VTON-advanced/gen/red_robe/minimax/chain/frames/%04d.png"
first, name = int(sys.argv[1]), sys.argv[2]
out = f"{D}/control_{name}"
os.makedirs(out, exist_ok=True)
cv2.setNumThreads(4)
for j, f in enumerate(range(first, first + 124)):
    g = cv2.GaussianBlur(cv2.cvtColor(cv2.imread(OLD % f), cv2.COLOR_BGR2GRAY), (0, 0), 1.2)
    cv2.imwrite(f"{out}/{j:04d}.png", cv2.cvtColor(cv2.Canny(g, 40, 110), cv2.COLOR_GRAY2BGR))
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "24", "-i", f"{out}/%04d.png", "-c:v", "libx264", "-crf", "10",
                "-pix_fmt", "yuv420p", f"{D}/control_{name}_canny.mp4"], check=True)
print("wrote", f"{D}/control_{name}_canny.mp4")
