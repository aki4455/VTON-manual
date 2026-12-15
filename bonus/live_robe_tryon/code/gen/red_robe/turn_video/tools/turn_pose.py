"""Draws the pose video (stick figures in OpenPose colours on black, as gen/tools/pose_video.py) of a slow turn in
place with stops, made from the pose of ONE picture (detect_pose.py's JSON). This is the control video for MiniMax H3:
the person turns like a model on a turntable, and we know her turn in every frame.

How: the picture's points get a depth (a simple body: face points on an egg-shaped head, nose and eyes in front,
ears at the sides, shoulders, hips and legs in one plane), are turned about the upright line through the middle of
the body and drawn again. A point that is behind the head (face points, eyes, ears) or behind the body (the far elbow,
wrist and hand) is left out, as a pose finder would leave it out. Hands keep their shape (they hang beside the body).

TURN (as gen/tools/puppet_views.py): 0 = she faces the camera; positive = HER LEFT side comes to the front (she looks
towards the left edge of the picture, she turns to her right); 180 = the back.

--plan: steps separated by ";":  "stop 1.0" (seconds) | "turn +90 3.0" (degrees, seconds; smooth start and end) |
        "arms down 1.0" (lowers the arms in that time) | "arms apart 1.0" (back to the picture's arms)
--arms: the arms at the start: "apart" = as in the picture, "down" = hanging beside the body.

Writes <out>/pose/NNNN.png (from 0000), <out>/pose.mp4 (24 fps) and <out>/turn.json: the turn and the arms of every
frame, and timed lines for the video prompt ("[1.0s-4.0s] She slowly turns ...").

Runs in the fashn conda environment (its DWPose drawing code):
    ~/miniconda3/envs/fashn/bin/python turn_pose.py start/start_pose.json <out> --plan "stop 1; turn +90 3; stop 1.2"
"""
import argparse
import json
import math
import os
import subprocess

import numpy as np
from fashn_vton.dwpose import draw_pose

from turn_words import timed_lines

FPS = 24
NOSE, NECK, RSHO, RELB, RWRI, LSHO, LELB, LWRI, RHIP, RKNE, RANK, LHIP, LKNE, LANK, REYE, LEYE, REAR, LEAR = range(18)
SHOULDER_M = 0.38          # shoulder width in metres (sets the scale for the depths below)
DOWN_UPPER, DOWN_FORE = 5.0, 2.0   # "arms down": upper arm and forearm, degrees out from the upright


def parse_plan(text):
    steps = []
    for part in [p.strip() for p in text.split(";") if p.strip()]:
        w = part.split()
        if w[0] == "stop":
            steps.append(("stop", 0.0, float(w[1])))
        elif w[0] == "turn":
            steps.append(("turn", float(w[1]), float(w[2])))
        elif w[0] == "arms":
            steps.append(("arms", 1.0 if w[1] == "down" else 0.0, float(w[2])))
        else:
            raise SystemExit(f"unknown step: {part}")
    return steps


def smooth(u):
    return u * u * (3 - 2 * u)


def timeline(steps, arms_start):
    """Turn (degrees) and arms (0 = apart, 1 = down) for every frame."""
    turn, arms, rows = 0.0, arms_start, []
    for kind, value, secs in steps:
        n = max(1, int(round(secs * FPS)))
        for i in range(1, n + 1):
            u = smooth(i / n)
            if kind == "turn":
                rows.append((turn + value * u, arms))
            elif kind == "arms":
                rows.append((turn, arms + (value - arms) * u))
            else:
                rows.append((turn, arms))
        if kind == "turn":
            turn += value
        elif kind == "arms":
            arms = value
    rows.insert(0, (0.0, arms_start))  # frame 0: the picture's own pose
    return rows


class Body:
    """The picture's points with a depth. Pixels; x to the right, y down, z towards the camera."""

    def __init__(self, pose):
        b = {i: np.array(p, float) for i, p in enumerate(pose["body"]) if p is not None}
        self.b2d = b
        self.cx = (b[NECK][0] + (b[RHIP][0] + b[LHIP][0]) / 2) / 2     # the upright turning line
        px_m = abs(b[LSHO][0] - b[RSHO][0]) / SHOULDER_M
        self.px_m = px_m
        head_z = 0.03 * px_m
        z = {NOSE: head_z + 0.10 * px_m, REYE: head_z + 0.075 * px_m, LEYE: head_z + 0.075 * px_m,
             REAR: head_z - 0.01 * px_m, LEAR: head_z - 0.01 * px_m, NECK: 0.0, RSHO: 0.0, LSHO: 0.0,
             RELB: 0.0, LELB: 0.0, RWRI: 0.02 * px_m, LWRI: 0.02 * px_m, RHIP: 0.0, LHIP: 0.0,
             RKNE: 0.01 * px_m, LKNE: 0.01 * px_m, RANK: 0.0, LANK: 0.0}
        self.z = z
        # outward directions for the head points (x, z): what faces away from the camera is hidden
        self.normals = {NOSE: (0.0, 1.0), REYE: (-0.35, 0.94), LEYE: (0.35, 0.94), REAR: (-0.9, 0.45), LEAR: (0.9, 0.45)}
        # face: an egg-shaped head around the middle between the ears, at the eyes' height
        hx = (b[REAR][0] + b[LEAR][0]) / 2
        hy = (b[REYE][1] + b[LEYE][1]) / 2
        ax = abs(b[LEAR][0] - b[REAR][0]) / 2
        ay, az = 1.45 * ax, 1.25 * ax
        self.face = []
        for k, p in enumerate(pose["face"]):
            if p is None:
                self.face.append(None)
                continue
            dx, dy = p[0] - hx, p[1] - hy
            u, v = dx / ax, dy / ay
            dz = az * math.sqrt(max(0.08, 1 - u * u - v * v))
            if 27 <= k <= 35:          # the nose stands out of the face
                dz += 0.012 * px_m * (1.6 if k == 30 else 1.0)
            n = np.array([dx / ax ** 2, dz / az ** 2])
            self.face.append((np.array([p[0], p[1], head_z + dz]), n / np.linalg.norm(n)))
        for i, pts in ((NOSE, [30]), (REYE, range(36, 42)), (LEYE, range(42, 48))):
            zs = [self.face[k][0][2] for k in pts if self.face[k] is not None]
            if zs:
                z[i] = float(np.mean(zs))
        self.hands = [[None if q is None else np.array(q, float) for q in hand] for hand in pose["hands"]]
        # which hand is which: the one nearer to the left wrist is the left hand
        d0 = min((np.linalg.norm(self.hands[0][0] - b[w]), w) for w in (LWRI, RWRI))[1] if self.hands[0][0] is not None else LWRI
        self.hand_wrist = [LWRI, RWRI] if d0 == LWRI else [RWRI, LWRI]
        # torso, seen from above: an ellipse (half width, half depth) for hiding what is behind it
        self.torso = (abs(b[LSHO][0] - b[RSHO][0]) / 2 * 0.95, 0.12 * px_m)

    def arms(self, down):
        """Shoulder, elbow, wrist (2D) of both arms: the picture's arms turned towards hanging by `down` (0..1)."""
        out, turned = {}, {}
        for sho, elb, wri, sign in ((RSHO, RELB, RWRI, -1), (LSHO, LELB, LWRI, 1)):
            s, e, w = self.b2d[sho], self.b2d[elb], self.b2d[wri]
            l1, l2 = np.linalg.norm(e - s), np.linalg.norm(w - e)
            a1 = math.degrees(math.atan2((e - s)[0] * sign, (e - s)[1]))   # degrees out from the upright
            a2 = math.degrees(math.atan2((w - e)[0] * sign, (w - e)[1]))
            b1 = a1 + (DOWN_UPPER - a1) * down
            b2 = a2 + (DOWN_FORE - a2) * down
            e2 = s + l1 * np.array([sign * math.sin(math.radians(b1)), math.cos(math.radians(b1))])
            w2 = e2 + l2 * np.array([sign * math.sin(math.radians(b2)), math.cos(math.radians(b2))])
            out[elb], out[wri] = e2, w2
            turned[wri] = (a2 - b2) * sign   # how much the forearm turned (degrees, picture plane): the hand turns along
        return out, turned

    def frame(self, turn_deg, down, w, h):
        """The pose of one frame, in the format draw_pose takes (coordinates 0..1)."""
        th = math.radians(turn_deg)
        c, s = math.cos(th), math.sin(th)
        arm_pts, hand_turn = self.arms(down)

        def rot(x, z):
            X = x - self.cx
            return self.cx + X * c - z * s, X * s + z * c

        tw, td = self.torso
        half = math.sqrt((tw * c) ** 2 + (td * s) ** 2)   # the torso's half width as seen now

        def behind_body(xr, zr):
            return abs(xr - self.cx) < 0.85 * half and zr < -0.3 * td

        cand = np.zeros((18, 2))
        subset = -np.ones((1, 18))
        screen = {}
        for i, p in self.b2d.items():
            p = arm_pts.get(i, p)
            xr, zr = rot(p[0], self.z[i])
            seen = True
            if i in self.normals:
                nx, nz = self.normals[i]
                nzr = nx * s + nz * c
                seen = nzr > {REAR: -0.5, LEAR: -0.5, NOSE: -0.25}.get(i, 0.05)   # ears and the nose stick out
            elif i in (RELB, RWRI, LELB, LWRI):
                seen = not behind_body(xr, zr)
            screen[i] = (xr, p[1], seen)
            if seen:
                cand[i] = (xr / w, p[1] / h)
                subset[0, i] = i
        hands = -np.ones((2, 21, 2))
        for k, hand in enumerate(self.hands):
            wi = self.hand_wrist[k]
            if wi not in screen or not screen[wi][2] or hand[0] is None:
                continue
            w0 = self.b2d[wi]
            ang = math.radians(hand_turn.get(wi, 0.0))
            rc, rs = math.cos(ang), math.sin(ang)
            wx, wy, _ = screen[wi]
            squeeze = c if abs(c) > 0.6 else math.copysign(0.6, c)   # narrower from the side, mirrored from the back
            for j, q in enumerate(hand):
                if q is None:
                    continue
                d = q - w0
                d = np.array([d[0] * rc - d[1] * rs, d[0] * rs + d[1] * rc])
                hands[k, j] = ((wx + d[0] * squeeze) / w, (wy + d[1]) / h)
        faces = -np.ones((1, 68, 2))
        for k, f in enumerate(self.face):
            if f is None:
                continue
            p, n = f
            xr, zr = rot(p[0], p[2])
            if n[0] * s + n[1] * c > (0.0 if k <= 16 else 0.1):   # the jaw line is the outline: kept a little longer
                faces[0, k] = (xr / w, p[1] / h)
        return dict(bodies=dict(candidate=cand, subset=subset), hands=hands, faces=faces)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pose_json")
    ap.add_argument("out")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--arms", default="apart", choices=["apart", "down"])
    ap.add_argument("--frames", type=int, default=0, help="make the video exactly this long (the last pose is held)")
    args = ap.parse_args()
    pose = json.load(open(args.pose_json))
    w, h = pose["width"], pose["height"]
    body = Body(pose)
    rows = timeline(parse_plan(args.plan), 1.0 if args.arms == "down" else 0.0)
    if args.frames:
        assert args.frames >= len(rows), f"the plan has {len(rows)} frames, more than --frames {args.frames}"
        rows += [rows[-1]] * (args.frames - len(rows))
    pdir = os.path.join(args.out, "pose")
    os.makedirs(pdir, exist_ok=True)
    import cv2
    for i, (turn, down) in enumerate(rows):
        img = draw_pose(body.frame(turn, down, w, h), h, w)
        cv2.imwrite(os.path.join(pdir, f"{i:04d}.png"), img[:, :, ::-1])
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", os.path.join(pdir, "%04d.png"),
                    "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", os.path.join(args.out, "pose.mp4")], check=True)
    lines = timed_lines([t for t, _ in rows], [d for _, d in rows], 0, len(rows) - 1, FPS)
    json.dump(dict(plan=args.plan, arms_start=args.arms, fps=FPS, frames=len(rows),
                   turn=[round(t, 3) for t, _ in rows], arms_down=[round(d, 3) for _, d in rows], timed_lines=lines),
              open(os.path.join(args.out, "turn.json"), "w"), indent=1)
    print(f"{len(rows)} frames ({len(rows) / FPS:.1f} s), turn {rows[0][0]:.0f} -> {rows[-1][0]:.0f} degrees")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
