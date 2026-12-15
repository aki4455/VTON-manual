"""Joints (133 points), the parser's head / face / hands / hair masks and the frames of some test clips, for the head
tracker's tests (offline). python dump_points.py <out folder> name,name,... [<clips json>]
(the out folder: give it whole: this script works in RTV/)"""
import json, os, sys
import cv2, numpy as np
ROOT = "/home/user/projects/VTON-advanced"
sys.path.insert(0, os.path.join(ROOT, "gen", "out", "garments", "live_next"))
sys.path.insert(0, os.path.join(ROOT, "gen", "tools"))
sys.path.insert(0, os.path.join(ROOT, "RTV"))
os.chdir(os.path.join(ROOT, "RTV"))
import torch
torch.set_num_threads(3); cv2.setNumThreads(3)
import live_parser, live_pose, live_puppet
import puppet_people as pp
out, names = os.path.abspath(sys.argv[1]) if os.path.isabs(sys.argv[1]) else os.path.join(ROOT, sys.argv[1]), sys.argv[2].split(",")
clips_file = sys.argv[3] if len(sys.argv) > 3 else pp.CLIPS
parser, pose = live_parser.Parser(), live_pose.Pose()
fake = type("Fake", (), {})()
fake.pose = pose
LP = live_parser.LABELS
for c in json.load(open(clips_file)):
    if c["name"] not in names:
        continue
    pose.reset()
    d = os.path.join(out, c["name"]); os.makedirs(d, exist_ok=True)
    xy, sc, ts = [], [], []
    for i, (t, f) in enumerate(pp.frames_of(c)):
        m = parser.masks(f, refine=True)
        h, w = f.shape[:2]
        p = live_puppet.LivePuppet.points(fake, f, m["background"])
        if p is None:
            xy.append(np.full((133, 2), np.nan, np.float32)); sc.append(np.zeros(133, np.float32))
        else:
            xy.append(p.xy.astype(np.float32)); sc.append(p.score.astype(np.float32))
        ts.append(t)
        cv2.imwrite(os.path.join(d, f"{i:04d}.jpg"), f, [1, 92])
        cls = m["p"].argmax(0).to(torch.uint8).cpu().numpy()
        np.savez_compressed(os.path.join(d, f"{i:04d}_m.npz"), head=m["head"], face=m["face"], hands=m["hands"],
                            background=m["background"], cls=cls)
    np.savez(os.path.join(d, "points.npz"), xy=np.array(xy), score=np.array(sc), t=np.array(ts))
    print(c["name"], len(ts), "frames", flush=True)
