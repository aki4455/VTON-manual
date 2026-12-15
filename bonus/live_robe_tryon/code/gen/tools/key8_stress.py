"""Does the key 8 engine freeze beside other GPU work? python gen/tools/key8_stress.py <engine or 'torch'> [seconds]"""
import os, sys, threading, time
sys.path.insert(0, "/home/user/projects/VTON-advanced/RTV")
os.chdir("/home/user/projects/VTON-advanced/RTV")
import numpy as np, torch
import live_ai, live_ai_net as N, live_pose

kind, secs = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 20
count = {"net": 0, "pose": 0, "conv": 0}
stop = time.time() + secs


def net_loop():
    s = torch.cuda.Stream()
    if kind == "torch":
        net = live_ai.load_net().half()
        run = lambda x, low: net(x.half(), low.half())[:4]
    else:
        run = live_ai._Trt(kind)
    x, low = torch.rand(1, 11, N.H, N.W, device="cuda"), torch.rand(1, N.N_LOW, N.H // 4, N.W // 4, device="cuda")
    with torch.no_grad(), torch.cuda.stream(s):
        while time.time() < stop:
            run(x, low)
            s.synchronize()
            count["net"] += 1


def pose_loop():
    pose = live_pose.Pose()
    frame = np.random.randint(0, 255, (1024, 576, 3), np.uint8)
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        while time.time() < stop:
            pose(frame, (0, 0, 576, 1024))
            count["pose"] += 1


def conv_loop():
    s = torch.cuda.Stream()
    m = torch.nn.Sequential(*[torch.nn.Sequential(torch.nn.Conv2d(64, 64, 3, 1, 1), torch.nn.GroupNorm(8, 64), torch.nn.SiLU()) for _ in range(6)]).cuda().half()
    x = torch.rand(1, 64, 512, 288, device="cuda").half()
    with torch.no_grad(), torch.cuda.stream(s):
        while time.time() < stop:
            m(x)
            torch.where(x[0, 0] > 0.5)
            s.synchronize()
            count["conv"] += 1


ts = [threading.Thread(target=f, daemon=True) for f in (net_loop, pose_loop, conv_loop)]
[t.start() for t in ts]
last, still = dict(count), 0
while any(t.is_alive() for t in ts):
    time.sleep(1)
    moved = {k: count[k] - last[k] for k in count}
    last = dict(count)
    still = still + 1 if count["net"] > 0 and moved["net"] == 0 else 0
    if still >= 5:
        print("FROZE after", count, flush=True)
        os._exit(1)
print("fine:", {k: round(v / secs, 1) for k, v in count.items()}, "per second", flush=True)
os._exit(0)
