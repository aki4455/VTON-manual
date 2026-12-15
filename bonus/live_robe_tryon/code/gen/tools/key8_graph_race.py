"""Key 8's CUDA graph while another thread keeps recording CUDA graphs, as the server's BEV does when a garment changes
(that turned key 8's graph off in the user's session, 2026-12-04 19:04:50):
    KEY8_DEV=<folder with live_ai.py> python graph_race.py <video> [frames]"""
import logging
import os
import sys
import threading
import time

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
R = "/home/user/projects/VTON-advanced/RTV"
DEV = os.environ.get("KEY8_DEV", R)
sys.path.insert(0, R)
sys.path.insert(0, "/home/user/projects/VTON-advanced/gen/tools")
sys.path.insert(0, DEV)
os.chdir(R)


class Count(logging.Handler):
    def __init__(self):
        super().__init__()
        self.msgs = []

    def emit(self, rec):
        if rec.levelno >= logging.WARNING:
            self.msgs.append(rec.getMessage()[:160])


logging.basicConfig(level=logging.WARNING)
count = Count()
logging.getLogger().addHandler(count)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import live_ai  # noqa: E402
import live_puppet as lp  # noqa: E402
import live_speedups  # noqa: E402
import puppet_video as pv  # noqa: E402

print("live_ai from", live_ai.__file__)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 80
cap = cv2.VideoCapture(sys.argv[1])
F = []
while len(F) < n:
    ok, f = cap.read()
    if not ok:
        break
    h, w = f.shape[:2]
    if w > h * 9 / 16:
        x = int((w - h * 9 / 16) / 2)
        f = f[:, x:w - x]
    F.append(cv2.resize(f, (576, 1024)))
folder = os.path.join(R, "assets", "puppets", "red_robe")
run7 = pv.Run(folder)
run = pv.Run.__new__(pv.Run)
run.times, run.n, run.info = [], 0, None
run.live = live_ai.make(lp.LivePuppet)(folder, run7.live.body, run7.live.parser, 576, 1024)
robe = run.live.robe
used = [0, 0]  # frames, frames on the graph


class Noisy:  # (with the camera's grain, as on the user's webcam)
    def __getattr__(self, k):
        return getattr(robe, k)

    def __call__(self, *a, **k):
        k["noise"] = 2.0
        out = robe(*a, **k)
        used[0] += 1
        used[1] += robe.graph is not None and not robe.graph_failed
        return out

    def reset(self):
        robe.reset()


run.live.robe = Noisy()
stop, caps = threading.Event(), [0]


def recorder():
    conv = torch.nn.Conv2d(3, 8, 3, padding=1).cuda().eval()
    cg = live_speedups.CudaGraphed(lambda x: conv(x), "race")
    i = 0
    while not stop.is_set():
        cg(torch.ones(1, 3, 64 + i % 64, 64, device="cuda"))  # (a new size: a new recording)
        caps[0] += 1
        i += 1
        if len(cg.graphs) > 8:
            cg.graphs.clear()
        time.sleep(GAP)  # (the server records far less often; without a gap this thread starves the other of the lock)
    torch.cuda.synchronize()


import faulthandler  # noqa: E402

faulthandler.dump_traceback_later(int(os.environ.get("HANG_S", "200")), exit=True)
GAP = float(os.environ.get("GAP", "0.05"))
th = threading.Thread(target=recorder, daemon=True)
th.start()
t0 = time.time()
for i, f in enumerate(F):
    run(f, i / 25)
    if i % 20 == 19:
        print(f"frame {i + 1}: {time.time() - t0:.1f} s, recordings {caps[0]}", flush=True)
stop.set()
th.join()
print(f"frames {used[0]}, on the graph {used[1]}; graph recordings by the other thread {caps[0]} in {time.time() - t0:.1f} s")
print("graph:", robe.graph is not None, "failed:", robe.graph_failed)
print("warnings:", len(count.msgs))
for m in count.msgs[:6]:
    print("  ", m)
