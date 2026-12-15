"""How well a new clip's robe lies on the old video's robe: overlap (IoU) of the robe masks (red cloth + gold, by colour)
and the shift of the belt/hem rows, at the frames the side/back pictures are cut from.
usage: python align_check.py <new frames dir with 0001.png..> <first routine frame>"""
import sys, os
import cv2, numpy as np
OLD = "/home/user/projects/VTON-advanced/gen/red_robe/minimax/chain/frames/%04d.png"
new_dir, first = sys.argv[1], int(sys.argv[2])
VIEW_FRAMES = [336, 347, 353, 357, 361, 366, 371, 374, 379, 382, 387, 391, 398, 408, 413, 418, 422, 426, 429, 435, 438, 443, 449, 457,
               1429, 1433, 1440, 1446, 1451, 1456, 1463, 1467, 1471, 1479, 1487, 1495, 1504]

def robe_mask(im):
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    m = ((a > 18) & (a > 0.45 * b)) | ((b > 30) & (a > 4))   # red cloth or gold
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]); m = (lab_ == k)
    return m.astype(bool)

rows = []
for f in VIEW_FRAMES:
    p = os.path.join(new_dir, f"{f - first + 1:04d}.png")
    if not os.path.exists(p) or f < first:
        continue
    o, n = robe_mask(cv2.imread(OLD % f)), robe_mask(cv2.imread(p))
    iou = (o & n).sum() / max((o | n).sum(), 1)
    yo, xo = np.nonzero(o); yn, xn = np.nonzero(n)
    wo = np.percentile(xo, 98) - np.percentile(xo, 2); wn = np.percentile(xn, 98) - np.percentile(xn, 2)
    rows.append((f, iou, xn.mean() - xo.mean(), yn.min() - yo.min(), yn.max() - yo.max(), wn / wo))
    print(f"frame {f}: overlap {iou:.2f}, centre shift x {rows[-1][2]:+.0f} px, top {rows[-1][3]:+.0f}, hem {rows[-1][4]:+.0f}, width x{rows[-1][5]:.2f}")
if rows:
    r = np.array(rows)
    print(f"mean overlap {r[:, 1].mean():.2f}; mean |x shift| {np.abs(r[:, 2]).mean():.1f} px; mean width ratio {r[:, 5].mean():.2f}")
