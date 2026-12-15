"""The turban in the robe's 4K photo: its cut-out (for TRELLIS) and where it sits relative to the man's eyes (DWPose on
the photo's own pixels: the cut-out's alpha hides the face, the RGB under it is still there)."""
import json, os, sys
import cv2, numpy as np
ROOT = "/home/user/projects/VTON-advanced"
sys.path.insert(0, os.path.join(ROOT, "RTV"))
os.chdir(os.path.join(ROOT, "RTV"))
import live_pose
S = os.environ.get("HAT_DIR", "/home/user/projects/VTON-advanced/gen/out/hat/turban")
im = cv2.imread(os.path.join(ROOT, "garments", "Fin4KUlugbek копия (7).png"), cv2.IMREAD_UNCHANGED)  # BGRA 2286 x 4096
H, W = im.shape[:2]
z = 1024 / H
small = cv2.resize(im[:, :, :3], (int(round(W * z)), 1024), interpolation=cv2.INTER_AREA)
pad = (576 - small.shape[1]) // 2
frame = cv2.copyMakeBorder(small, 0, 0, pad, 576 - small.shape[1] - pad, cv2.BORDER_REPLICATE)
pose = live_pose.Pose()
p = pose(frame, (0, 0, 576, 1024))
xy = (p.xy - [pad, 0]) / z  # in the 4K photo's pixels
sc = p.score
f = xy[23:91]
er, el = f[36:42].mean(0), f[42:48].mean(0)
M = (er + el) / 2
iod = float(np.linalg.norm(el - er))
roll = float(np.degrees(np.arctan2(el[1] - er[1], el[0] - er[0])))
print("face score %.2f, mid-eye %s, eye distance %.1f px, roll %.1f deg" % (sc[23:91].mean(), M.round(1), iod, roll))
# the turban: alpha above the chin's height, the part connected to the top
a = im[:, :, 3]
top = int(np.nonzero(a.max(1) > 128)[0].min())
chin = f[8]
mask = (a[:int(chin[1])] > 128).astype(np.uint8)
n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
k = 1 + int(np.argmin(st[1:, cv2.CC_STAT_TOP]))
x, y, bw, bh = st[k, :4]
print("turban box x %d-%d y %d-%d (%.2f x %.2f eye distances); its lowest row %.2f eye distances below the eyes" % (x, x + bw, y, y + bh, bw / iod, bh / iod, (y + bh - M[1]) / iod))
crop = im[y:y + bh, x:x + bw].copy()
crop[:, :, 3] = np.where(lab[y:y + bh, x:x + bw] == k, crop[:, :, 3], 0)
cv2.imwrite(os.path.join(S, "turban_rgba.png"), crop)
json.dump(dict(mid_eye=M.tolist(), iod=iod, roll=roll, box=[int(x), int(y), int(bw), int(bh)], face=f.tolist(),
               face_score=sc[23:91].tolist(), body=xy[:17].tolist(), body_score=sc[:17].tolist()),
          open(os.path.join(S, "photo_calib.json"), "w"), indent=1)
v = frame.copy()
for q in p.xy[23:91]:
    cv2.circle(v, (int(q[0]), int(q[1])), 1, (0, 255, 0), -1)
cv2.imwrite(os.path.join(S, "photo_points.jpg"), v[60:330, 150:430])
