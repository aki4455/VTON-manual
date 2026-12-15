"""The turban picture without its feather (for TRELLIS: it made the thin plume a big lump), and the feather alone (drawn
later as a flat picture that always faces the camera, on the turban's front top)."""
import os
import json
import cv2, numpy as np
S = os.environ.get("HAT_DIR", "/home/user/projects/VTON-advanced/gen/out/hat/turban")
im = cv2.imread(f"{S}/turban_rgba.png", cv2.IMREAD_UNCHANGED)
h, w = im.shape[:2]
hsv = cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2HSV)
H_, S_, V_ = (hsv[:, :, i].astype(int) for i in range(3))
seed = ((S_ < 80) & (V_ > 120) & (im[:, :, 3] > 128)).astype(np.uint8)  # the plume's light middle
loose = ((S_ < 118) & (V_ > 85) & (H_ >= 14) & (H_ <= 33) & (im[:, :, 3] > 128)).astype(np.uint8)  # and its shaded feathers
seed[int(0.45 * h):] = 0
loose[int(0.45 * h):] = 0
n, lab, st, _ = cv2.connectedComponentsWithStats(seed, connectivity=8)
k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
n2, lab2, st2, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(loose, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), connectivity=8)
keep = set(np.unique(lab2[lab == k]).tolist()) - {0}
F = np.isin(lab2, list(keep)).astype(np.uint8)
F = cv2.morphologyEx(F, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
cnt, _ = cv2.findContours(F, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
F = cv2.drawContours(np.zeros_like(F), cnt, -1, 1, -1)  # (holes filled)
F = cv2.morphologyEx(F, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
Fd = cv2.dilate(F, np.ones((5, 5), np.uint8))
fx, fy, fw, fh = cv2.boundingRect(Fd)
# the turban's top edge behind the feather: from the columns on both sides of it
a = (im[:, :, 3] > 128) & (Fd == 0)
top = np.array([np.argmax(a[:, x]) if a[:, x].any() else h for x in range(w)], float)
xl, xr = max(fx - 4, 0), min(fx + fw + 3, w - 1)
ytop = top.copy()
ytop[fx:fx + fw] = np.interp(np.arange(fx, fx + fw), [xl, xr], [top[xl], top[xr]])
rows = np.arange(h)[:, None]
above = (rows < ytop[None]) & (Fd > 0)
below = (rows >= ytop[None]) & (Fd > 0)
out = im.copy()
out[:, :, 3][above] = 0
rgb = cv2.inpaint(im[:, :, :3], below.astype(np.uint8) * 255, 6, cv2.INPAINT_TELEA)
out[:, :, :3] = np.where(below[..., None], rgb, im[:, :, :3])
cv2.imwrite(f"{S}/turban_nofeather_rgba.png", out)
fe = im.copy()
fe[:, :, 3] = (im[:, :, 3].astype(float) * cv2.GaussianBlur(F.astype(float), (0, 0), 0.8)).clip(0, 255).astype(np.uint8)
x, y, bw, bh = cv2.boundingRect((fe[:, :, 3] > 8).astype(np.uint8))
cv2.imwrite(f"{S}/feather_rgba.png", fe[y:y + bh, x:x + bw])
# its foot: the lowest middle of the plume (crop pixels), and where it is in the crop
ys, xs = np.nonzero(F)
foot = [float(np.median(xs[ys > ys.max() - 6])), float(ys.max())]
json.dump(dict(box=[int(x), int(y), int(bw), int(bh)], foot=foot), open(f"{S}/feather.json", "w"))
print("feather box", (x, y, bw, bh), "foot", foot, "turban top behind it", ytop[fx:fx + fw].round(0)[::10])
v = np.hstack([np.dstack([o[:, :, :3] * (o[:, :, 3:] / 255) + 128 * (1 - o[:, :, 3:] / 255)]).astype(np.uint8) for o in (im, out)])
cv2.imwrite(f"{S}/nofeather_check.png", v)
