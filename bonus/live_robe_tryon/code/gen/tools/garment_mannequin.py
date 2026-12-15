"""A plain 3D mannequin (the SMPL body model the live server also uses, average shape) standing in a relaxed A-pose,
drawn from all sides: the "person" the AI teacher dresses to make a garment's cut-out pictures (tools/garment_build.py).
The same body from every side, arms a little away from the body (the garment's sides stay visible), plain grey wall.

    ~/miniconda3/envs/rtv/bin/python gen/tools/garment_mannequin.py <out dir> [--frame full|top] [--angles 0,15,...]

writes for every angle a (degrees; the live puppet's turn: positive = the body's LEFT side comes to the front):
  body_<a>.png      the mannequin (1024 x 1536), what the teacher dresses
  parts_<a>.png     which body part each pixel shows (PARTS: 0 = wall)
  depth_<a>.npy     how near each pixel is (float16; larger = nearer the camera; nan on the wall)
and mannequin.json: the picture's scale (pixels per metre) and the body's joints in every picture (SMPL's 24 joints).
--frame top: from above the head to mid-thigh (tops: the garment gets more pixels); full: head to feet.
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch

PARTS = dict(wall=0, head=1, trunk=2, up_l=3, up_r=4, low_l=5, low_r=6, hand_l=7, hand_r=8, leg_l=9, leg_r=10)
# SMPL's 24 joints -> the part their skin belongs to
JOINT_PART = {0: "trunk", 1: "leg_l", 2: "leg_r", 3: "trunk", 4: "leg_l", 5: "leg_r", 6: "trunk", 7: "leg_l", 8: "leg_r",
              9: "trunk", 10: "leg_l", 11: "leg_r", 12: "head", 13: "trunk", 14: "trunk", 15: "head", 16: "up_l",
              17: "up_r", 18: "low_l", 19: "low_r", 20: "hand_l", 21: "hand_r", 22: "hand_l", 23: "hand_r"}
JOINT_NAMES = ["pelvis", "l_hip", "r_hip", "spine1", "l_knee", "r_knee", "spine2", "l_ankle", "r_ankle", "spine3", "l_foot",
               "r_foot", "neck", "l_collar", "r_collar", "head", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist",
               "r_wrist", "l_hand", "r_hand"]
H, W = 1536, 1024
SKIN = np.array([150.0, 170.0, 205.0])  # BGR
WALL = 226


def a_pose(arm=67.0, collar=0.2, elbow=8.0, legs=4.0):
    """SMPL's pose (72 numbers, axis-angle per joint) for a relaxed A-pose: arms lowered from SMPL's T-pose by `arm`
    degrees (a share at the collar bones), elbows a little bent, legs a little apart."""
    p = np.zeros((24, 3))
    r = np.radians
    p[13, 2], p[14, 2] = -r(arm * collar), r(arm * collar)  # (z: lowers the arms; the body's left arm is at +x)
    p[16, 2], p[17, 2] = -r(arm * (1 - collar)), r(arm * (1 - collar))
    p[18, 1], p[19, 1] = -r(elbow), r(elbow)  # (forearms a little forwards)
    p[1, 2], p[2, 2] = r(legs), -r(legs)
    return p.reshape(1, 72)


def body():
    import romp.smpl as S

    m = S.SMPL(os.path.expanduser("~/.romp/smpl_packed_info.pth"))
    with torch.no_grad():
        v, _, f = m(betas=torch.zeros(1, 10), poses=torch.from_numpy(a_pose()).float())
        joints = torch.einsum("jv,bvk->bjk", m.J_regressor, v)
    V, J, F = v[0].numpy().astype(np.float64), joints[0].numpy().astype(np.float64), f.numpy().astype(np.int64)
    label = np.array([PARTS[JOINT_PART[k]] for k in m.lbs_weights.numpy().argmax(1)])
    return V, J, F, label


TROUSERS = np.array([58.0, 52.0, 50.0])  # BGR: dark plain trousers (the teacher then gives tops their own length)
TANK = np.array([205.0, 205.0, 200.0])  # a light, tight top (optional)


def draw(V, F, label, J, angle, frame, dress="trousers"):
    """The body turned by `angle` (degrees, the puppet's convention), seen from the front (orthographic).
    dress: "none" (bare), "trousers" (dark trousers from the waist down), "tank" (trousers and a light tight top)."""
    t = np.radians(-angle)
    R = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    P, Q = V @ R.T, J @ R.T
    # the same scale and place in every picture (the standing body's own size, not this view's outline)
    top, feet = V[:, 1].max(), V[:, 1].min()
    lo = J[4, 1] * 0.55 + J[1, 1] * 0.45 if frame == "top" else feet  # mid-thigh, or the feet
    span = V[:, 0].max() - V[:, 0].min()  # the hands' span seen from the front (the widest view)
    s = min(0.94 * H / (top - lo), 0.94 * W / span)
    y0 = H * 0.03 + top * s
    cx = (V[:, 0].max() + V[:, 0].min()) / 2
    px = lambda X: np.stack([W / 2 + (X[:, 0] - cx) * s, y0 - X[:, 1] * s], 1)
    xy, z = px(P), P[:, 2]
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    vis = n[:, 2] > 0
    light = np.array([0.25, 0.45, 1.0])
    light /= np.linalg.norm(light)
    lam = np.clip(n @ light, 0, 1) * 0.7 + 0.3
    img = np.full((H, W, 3), WALL, np.uint8)
    parts = np.zeros((H, W), np.uint8)
    depth = np.full((H, W), np.nan, np.float32)
    face_label = np.array([np.bincount(label[f], minlength=16).argmax() for f in F])
    zf = z[F].mean(1)
    # what each face wears: trousers below the waist (a little under the navel), a tight top on the body part
    yf = V[F, 1].mean(1)
    waist = J[0, 1] - 0.02  # (trousers worn at the hips: the teacher ends a top where the trousers begin)
    legs = np.isin(face_label, [PARTS["leg_l"], PARTS["leg_r"]]) | ((face_label == PARTS["trunk"]) & (yf < waist))
    colour = np.repeat(SKIN[None], len(F), 0)
    if dress in ("trousers", "tank"):
        colour[legs] = TROUSERS
    if dress == "tank":
        colour[(face_label == PARTS["trunk"]) & ~legs] = TANK
    for k in np.argsort(zf):  # far ones first (painter's order)
        if not vis[k]:
            continue
        pts = np.round(xy[F[k]] * 4).astype(np.int32)
        c = tuple(int(v) for v in np.clip(colour[k] * lam[k], 0, 255))
        cv2.fillConvexPoly(img, pts, c, lineType=cv2.LINE_AA, shift=2)
        cv2.fillConvexPoly(parts, pts, int(face_label[k]), shift=2)
        x0, y0_, x1, y1 = pts[:, 0].min() // 4, pts[:, 1].min() // 4, pts[:, 0].max() // 4 + 1, pts[:, 1].max() // 4 + 1
        sub = parts[y0_:y1 + 1, x0:x1 + 1] == face_label[k]
        depth[y0_:y1 + 1, x0:x1 + 1][sub] = zf[k]
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img, parts, depth, px(Q), s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--frame", default="full", choices=["full", "top"])
    ap.add_argument("--angles", default=",".join(str(a) for a in range(-165, 181, 15)))
    ap.add_argument("--dress", default="trousers", choices=["none", "trousers", "tank"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    V, J, F, label = body()
    info = dict(frame=a.frame, dress=a.dress, size=[W, H], parts=PARTS, joint_names=JOINT_NAMES, views={})
    for ang in [float(x) for x in a.angles.split(",")]:
        img, parts, depth, j2, s = draw(V, F, label, J, ang, a.frame, a.dress)
        name = f"{int(round(ang)):+04d}"
        cv2.imwrite(os.path.join(a.out, f"body_{name}.png"), img)
        cv2.imwrite(os.path.join(a.out, f"parts_{name}.png"), parts)
        np.save(os.path.join(a.out, f"depth_{name}.npy"), depth.astype(np.float16))
        info["views"][name] = dict(angle=ang, joints=j2.round(2).tolist())
        info["scale"] = s
    json.dump(info, open(os.path.join(a.out, "mannequin.json"), "w"))
    print("drawn", len(info["views"]), "views into", a.out)


if __name__ == "__main__":
    main()
