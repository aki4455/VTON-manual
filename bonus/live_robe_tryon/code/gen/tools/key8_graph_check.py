"""The CUDA-graph path of key 8 against the step-by-step path, same inputs (one thread):
python gen/tools/key8_graph_check.py <video> [frames]"""
import os, sys, time
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
R = "/home/user/projects/VTON-advanced/RTV"
DEV = os.environ.get("KEY8_DEV", R)  # a folder with test copies of live_ai.py and live_ai_net.py (else RTV's)
sys.path.insert(0, R); sys.path.insert(0, "/home/user/projects/VTON-advanced/gen/tools"); sys.path.insert(0, DEV)
os.chdir(R)
import logging
logging.basicConfig(level=logging.INFO)
import cv2, numpy as np, torch
import live_parser, live_puppet as lp, live_ai, puppet_video as pv
assert live_ai.__file__.startswith(DEV), live_ai.__file__

n = int(sys.argv[2]) if len(sys.argv) > 2 else 80
cap = cv2.VideoCapture(sys.argv[1]); F = []
while len(F) < n:
    ok, f = cap.read()
    if not ok: break
    h, w = f.shape[:2]
    if w > h * 9 / 16: x = int((w - h * 9 / 16) / 2); f = f[:, x:w - x]
    F.append(cv2.resize(f, (576, 1024)))
folder = os.path.join(R, "assets", "puppets", "red_robe")
run7 = pv.Run(folder)
run = pv.Run.__new__(pv.Run); run.times, run.n, run.info = [], 0, None
run.live = live_ai.make(lp.LivePuppet)(folder, run7.live.body, run7.live.parser, 576, 1024)
fast, slow = run.live.robe, live_ai.Robe()
slow.graph_failed = True
T, D = {"graph": [], "steps": []}, []
class Both:
    def __getattr__(self, k): return getattr(fast, k)
    def __call__(self, frame, a, b, p, pts, fit, t, parts=False, noise=0.0):
        out = []
        for name, r in (("graph", fast), ("steps", slow)):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            out.append(r(frame, a, b, p, pts, fit, t, noise=0.0))
            torch.cuda.synchronize(); T[name].append(time.perf_counter() - t0)
        (x, xb), (y, yb) = out
        d = np.abs(x.astype(np.int16) - y.astype(np.int16))
        D.append((d.max(), d.mean(), np.abs(xb.astype(np.int16) - yb.astype(np.int16)).max()))
        return out[0]
    def reset(self):
        fast.reset(); slow.reset()
run.live.robe = Both()
for i, f in enumerate(F):
    run(f, i / 25)
D = np.array(D, dtype=np.float64)
print("graph used:", fast.graph is not None, "failed:", fast.graph_failed)
print(f"frames {len(D)}: rgba largest difference {D[:, 0].max():.0f} (of 255), mean difference {D[:, 1].mean():.4f}; bg largest {D[:, 2].max():.0f}")
for k, v in T.items():
    print(f"{k}: {np.median(v[5:]) * 1000:.2f} ms median")
