"""Side-by-side sheet: old video frames vs a new clip at the same routine frames.
usage: python compare_clip.py <new clip dir with 0001.png..> <first routine frame of the clip> <out.jpg> [frame offsets...]"""
import sys, os
import cv2, numpy as np
OLD = "/home/user/projects/VTON-advanced/gen/red_robe/minimax/chain/frames/%04d.png"
new_dir, first, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
offs = [int(x) for x in sys.argv[4:]] or [0, 36, 53, 61, 71, 82, 98, 113, 123]
rows = []
for name, get in (("old", lambda o: cv2.imread(OLD % (first + o))), ("new", lambda o: cv2.imread(os.path.join(new_dir, f"{o + 1:04d}.png")))):
    tiles = []
    for o in offs:
        im = get(o)
        if im is None:
            im = np.zeros((1024, 832, 3), np.uint8)
        im = cv2.resize(im, (832, 1024))[110:1000, 196:636]
        im = cv2.resize(im, (220, 445), interpolation=cv2.INTER_AREA)
        cv2.putText(im, f"{name} {first + o}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(im, f"{name} {first + o}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        tiles.append(im)
    rows.append(np.hstack(tiles))
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
print("wrote", out)
