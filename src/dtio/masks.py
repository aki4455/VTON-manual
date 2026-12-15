"""Person regions from a human-parsing map, and the try-on mask (the "agnostic mask").

The try-on mask is white where the new top will be drawn. Both try-on engines get the same mask.
It is built from:
  1. what will be replaced: the old top (with its sleeves), the arms and the neck (parsing map);
  2. a torso shape and arm "capsules" from the body keypoints, so a new top may be wider or
     longer than the old one;
  3. a small growth (dilation) of all that;
  4. minus the protected parts: face, hair, lower body, accessories and the hands.
This follows the idea of CatVTON's AutoMasker (DensePose + SCHP), rewritten here from parsing labels
and keypoints, without DensePose (DensePose needs detectron2, which we do not install).
"""
import cv2
import numpy as np

from . import pose as P

# Label sets of the human-parsing schemes we meet.
# DATASET: the parsing maps of our VITON-HD copy (labels checked by eye, see report): 5 top body,
#          21/22 sleeves, 6/7 dress/outer layer, 15/16 arms, 11 neck, 14 face, 2 hair, 9/10 trousers,
#          13 skirt, 17/18 legs, 19/20 shoes, 23 accessories.
DATASET = dict(hair=[2], upper=[5, 6, 7, 21, 22], neck=[11], face=[14], arms=[15, 16],
               lower=[8, 9, 10, 13, 17, 18, 19, 20], other=[1, 3, 4, 12, 23])
# LIP (20 labels): the SCHP parser we run on webcam photos.
LIP = dict(hair=[2], upper=[5, 6, 7, 10], neck=[], face=[13], arms=[14, 15],
           lower=[8, 9, 12, 16, 17, 18, 19], other=[1, 3, 4, 11])
# DensePose part index: 3 = right hand, 4 = left hand
DENSE_HANDS = [3, 4]


def regions(labels, scheme):
    """Parsing map (H x W ints) -> dict of boolean masks per region."""
    return {k: np.isin(labels, v) for k, v in scheme.items()}


def _disk(r):
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def hands_from_keypoints(kp, shape, arms=None):
    """Hands when no DensePose map is available.
    With MediaPipe hand points: the hull of wrist, pinky, index and thumb, grown a little.
    Otherwise: a disc just past each wrist, kept inside the arm pixels if we know them."""
    H, W = shape
    out = np.zeros((H, W), np.uint8)
    sw = P.shoulder_width(kp) or 0.25 * W
    for side in "lr":
        pts = kp.get(f"{side}_hand")
        if pts:
            hull = cv2.convexHull(np.asarray(pts, np.float32).astype(np.int32))
            cv2.fillConvexPoly(out, hull, 255)
            size = max(np.ptp(np.asarray(pts)[:, 0]), np.ptp(np.asarray(pts)[:, 1]), 0.08 * sw)
            out = np.maximum(out, cv2.dilate((out > 0).astype(np.uint8) * 255, _disk(0.45 * size)))
        elif P.ok(kp, f"{side}_wrist") and P.ok(kp, f"{side}_elbow"):
            w, e = P.xy(kp, f"{side}_wrist"), P.xy(kp, f"{side}_elbow")
            c = w + 0.30 * (w - e)
            cv2.circle(out, (int(c[0]), int(c[1])), int(0.20 * sw), 255, -1)
    m = out > 0
    if arms is not None:
        m &= cv2.dilate(arms.astype(np.uint8), _disk(0.03 * sw)) > 0
    return m


def tryon_mask(reg, kp, hands=None, grow=0.06):
    """Build the try-on mask (uint8, 255 = area to redraw).

    reg   -- regions(...) of the person
    kp    -- keypoint dict (pose.py)
    hands -- boolean hand mask (DensePose), or None to estimate it from the keypoints
    """
    H, W = reg["upper"].shape
    sw = P.shoulder_width(kp) or 0.25 * W
    m = np.zeros((H, W), np.uint8)

    # 1. what will be replaced
    m[reg["upper"] | reg["arms"] | reg["neck"]] = 255

    # 2a. torso shape from the keypoints
    if P.ok(kp, "l_shoulder") and P.ok(kp, "r_shoulder"):
        ls, rs = P.xy(kp, "l_shoulder"), P.xy(kp, "r_shoulder")
        across = (ls - rs) / (np.linalg.norm(ls - rs) + 1e-6)          # points from right to left shoulder
        down = np.array([-across[1], across[0]], np.float32)            # perpendicular, towards the hips
        if down[1] < 0:
            down = -down
        if P.ok(kp, "l_hip") and P.ok(kp, "r_hip"):
            lh, rh = P.xy(kp, "l_hip"), P.xy(kp, "r_hip")
        else:                                                           # hips not seen: a typical torso
            lh, rh = ls + down * 1.5 * sw, rs + down * 1.5 * sw
        torso_len = float(np.linalg.norm((lh + rh) / 2 - (ls + rs) / 2))
        poly = np.array([rs - across * 0.12 * sw - down * 0.05 * sw,
                         ls + across * 0.12 * sw - down * 0.05 * sw,
                         lh + across * 0.22 * sw + down * 0.10 * torso_len,
                         rh - across * 0.22 * sw + down * 0.10 * torso_len], np.float32)
        cv2.fillPoly(m, [poly.astype(np.int32)], 255)
        # 2b. arm capsules (room for wider or longer sleeves)
        for side in "lr":
            chain = [n for n in (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist") if P.ok(kp, n)]
            for a, b, t in zip(chain[:-1], chain[1:], (0.30, 0.24)):
                pa, pb = P.xy(kp, a), P.xy(kp, b)
                cv2.line(m, tuple(int(v) for v in pa), tuple(int(v) for v in pb), 255,
                         thickness=max(2, int(t * sw)), lineType=cv2.LINE_AA)

    # 3. grow a little
    m = cv2.dilate(m, _disk(grow * sw))
    m = (m > 127).astype(np.uint8) * 255

    # 4. protect face, hair, lower body, accessories and hands
    if hands is None:
        hands = hands_from_keypoints(kp, (H, W), reg["arms"])
    protect = reg["face"] | reg["hair"] | reg["lower"] | reg["other"] | hands
    m[protect] = 0

    # tidy: close pin holes, drop tiny islands
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _disk(2))
    n, lab, stats, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8))
    if n > 1:
        keep = 1 + np.where(stats[1:, cv2.CC_STAT_AREA] >= 0.002 * H * W)[0]
        m = np.isin(lab, keep).astype(np.uint8) * 255
    return m


def grey_out(image, mask, value=128):
    """The person with the mask area painted grey (what an engine is allowed to see)."""
    out = np.array(image).copy()
    out[np.asarray(mask) > 127] = value
    return out
