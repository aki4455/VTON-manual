"""Tests of the red robe's live model (run in the rtv env, live server stopped: the server has 8 GB of RAM).
E1 speed: time of each step of RTV's full-body try-on, as the live server runs it (CUDA graphs for BEV and DensePose).
E2 drift: the network carries a memory (ConvLSTM) from frame to frame and was trained on runs of 2 frames only;
   compare its output after a long continuous run with its output 12 frames after a fresh start.
E3 inputs: the same moment of the routine, with the inputs (body model, DensePose) computed from the real video
   (the woman in her own clothes, as live) or from the MiniMax video (her in the robe, as in training).
usage: python robe_tests.py OUT_DIR
"""
import os
import subprocess
import sys
import time

import cv2
import numpy as np

OUT = os.path.abspath(sys.argv[1])
os.makedirs(OUT, exist_ok=True)
P = "/home/user/projects/VTON-advanced"
RTV = P + "/RTV"
MM = P + "/gen/red_robe/minimax"
REAL = P + "/gen/red_robe/inputs/routine_24fps.mp4"
W, H = 576, 1024
os.chdir(RTV)
sys.path.insert(0, RTV)
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import torch  # noqa: E402

import live_speedups  # noqa: E402

live_speedups.graph_bev()
import VITON.viton_fullbody_seq as seq  # noqa: E402
from live_compose import clean_overlay  # noqa: E402

proc = seq.FullBodySeqFrameProcessor("red_robe_minimax_576")
live_speedups.speed_up_densepose(proc.densepose_extractor)

net_ms = []
_net = proc.viton_model.forward
BF16 = {"on": False}


def net_forward(x):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=BF16["on"]):
        y = _net(x)
    y = y.float()
    torch.cuda.synchronize()
    net_ms.append((time.perf_counter() - t0) * 1000)
    return y


proc.viton_model.forward = net_forward
T = {}


def tick(name, t0, sync=False):
    if sync:
        torch.cuda.synchronize()
    t = time.perf_counter()
    T.setdefault(name, []).append((t - t0) * 1000)
    return t


def forward(raw):
    """viton_fullbody_seq.FullBodySeqFrameProcessor.forward, step by step with timers."""
    h, w = raw.shape[:2]
    torch.cuda.synchronize()
    t = time.perf_counter()
    smpl = proc.smpl_regressor.forward(raw, False)
    t = tick("1 BEV body model (GPU)", t, True)
    if smpl is None:
        return raw, None
    trans2roi, inv = proc.smpl_regressor.get_fullbody_trans2roi(smpl, s=1.4, new_h=proc.roi_height, new_w=proc.roi_width)
    trans2roi, inv = proc.temporal_smoothing(trans2roi)
    verts = torch.from_numpy(proc.smpl_regressor.get_raw_verts(smpl)).unsqueeze(0)
    t = tick("2 crop + body vertices", t, True)
    raw_vm = proc.full_body.render(verts[0], height=h, width=w)
    t = tick("3 draw body model (OpenGL)", t, True)
    roi_vm = cv2.warpAffine(raw_vm, trans2roi, (proc.roi_width, proc.roi_height), flags=cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    t = tick("4 cut out body drawing (CPU)", t)
    iuv = proc.densepose_extractor.get_IUV(raw, isRGB=False)
    if iuv is None:
        iuv = np.zeros_like(raw)
    t = tick("5 DensePose (GPU)", t, True)
    ssdp = seq.IUV2SSDP(iuv)
    roi_ssdp = cv2.warpAffine(ssdp, trans2roi, (proc.roi_width, proc.roi_height), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    t = tick("6 simplify + cut out DensePose (CPU)", t)
    roi_target, roi_alpha = proc(roi_vm, roi_ssdp)
    t = tick("7 robe network + conversions", t, True)
    raw_target = cv2.warpAffine(roi_target, inv, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                borderValue=(0, 0, 0))
    raw_alpha = cv2.warpAffine(roi_alpha, inv, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                               borderValue=(0,))
    t = tick("8 put robe back in the frame (CPU)", t)
    out = clean_overlay(raw, raw_target, raw_alpha)
    tick("9 blend robe onto picture (CPU)", t)
    return out, {"target": raw_target, "alpha": raw_alpha, "ssdp": ssdp, "vm": raw_vm}


def reset():
    proc.viton_model.reset()
    proc.temporal_smoothing.past_trans = None


def fit(img):  # like the live server and tryon_video.py: cover 576x1024, centre crop
    h, w = img.shape[:2]
    s = max(W / w, H / h)
    if abs(s - 1) > 1e-3:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    y, x = (h - H) // 2, (w - W) // 2
    return np.ascontiguousarray(img[y:y + H, x:x + W])


def minimax(n):
    return fit(cv2.imread(f"{MM}/chain/frames/{n:04d}.png"))


def mask(n):
    return fit(cv2.imread(f"{MM}/masks/{n:04d}.png", cv2.IMREAD_GRAYSCALE)).astype(np.float32) / 255


def sharpness(img, region):
    lap = cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.CV_32F)
    return float(lap[region].var()) if region.sum() > 100 else float("nan")


def compare(res, n):
    """The model's robe against the MiniMax video's robe at frame n (the same moment)."""
    a = np.clip(res["alpha"].astype(np.float32) / 127.5 - 1, 0, 1) > 0.5
    m = mask(n) > 0.5
    inter = a & m
    core = cv2.erode(inter.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    tgt = minimax(n)
    return {"iou": float(inter.sum() / max((a | m).sum(), 1)),
            "colour_error": float(np.abs(res["target"].astype(np.float32) - tgt.astype(np.float32))[inter].mean()),
            "detail_model": sharpness(res["target"], core), "detail_video": sharpness(tgt, core)}


CHECK = [300, 700, 1100, 1500, 1900]
LAST = max(CHECK)
keep = {n for c in CHECK for n in range(c - 12, c + 1)}
real_frames, continuous = {}, {}

# ---- E1 + E2: one continuous run over the real routine, frames 0..LAST
src = subprocess.Popen(["ffmpeg", "-v", "error", "-i", REAL, "-frames:v", str(LAST + 1), "-f", "rawvideo",
                        "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
fw, fh = 704, 864
reset()
t_run = time.time()
for n in range(LAST + 1):
    buf = src.stdout.read(fw * fh * 3)
    frame = fit(np.frombuffer(buf, np.uint8).reshape(fh, fw, 3))
    if n in keep:
        real_frames[n] = frame
    out, res = forward(frame)
    if n in CHECK:
        continuous[n] = (out, res)
    if n == 300:  # the speed numbers: frames 50-300 (after warm-up)
        speed = {k: float(np.median(v[50:])) for k, v in T.items()}
        speed_net = float(np.median(net_ms[50:]))
src.wait()
print(f"continuous run: {LAST + 1} frames in {time.time() - t_run:.0f}s", flush=True)

jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]
t0 = time.perf_counter()
for _ in range(50):
    cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
dec = (time.perf_counter() - t0) / 50 * 1000
t0 = time.perf_counter()
for _ in range(50):
    cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
enc = (time.perf_counter() - t0) / 50 * 1000
print("\nE1 speed, median ms per frame (each step waits for the GPU, so the steps add up):")
for k, v in sorted(speed.items()):
    print(f"  {k:40s} {v:6.1f}")
print(f"  {'   of step 7, the network alone':40s} {speed_net:6.1f}")
print(f"  {'JPEG decode + encode (server)':40s} {dec + enc:6.1f}")
print(f"  {'total':40s} {sum(speed.values()) + dec + enc:6.1f}")

# ---- E3 (+ E2): 13-frame runs from a fresh start, inputs from the real video or from the MiniMax video
rows, results = [], []
for c in CHECK:
    fresh = {}
    for source in ["real", "minimax"]:
        reset()
        for n in range(c - 12, c + 1):
            out, res = forward(real_frames[n] if source == "real" else minimax(n))
        fresh[source] = (out, res)
    r = {"frame": c, "continuous": compare(continuous[c][1], c), "fresh_real": compare(fresh["real"][1], c),
         "fresh_minimax": compare(fresh["minimax"][1], c)}
    results.append(r)
    label = lambda img, text: cv2.putText(img.copy(), text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    rows.append(np.concatenate([label(real_frames[c], f"real video {c}"),
                                label(continuous[c][0], f"live, after {c} frames"),
                                label(fresh["real"][0], "live, fresh start"),
                                label(fresh["minimax"][0], "inputs from robe video"),
                                label(minimax(c), "MiniMax video (target)")], 1))
for i, row in enumerate(rows):
    cv2.imwrite(f"{OUT}/compare_{CHECK[i]:04d}.jpg", cv2.resize(row, (row.shape[1] // 2, row.shape[0] // 2)),
                [cv2.IMWRITE_JPEG_QUALITY, 90])
print("\nE2 + E3: model's robe vs the MiniMax video's robe at the same moment")
print("  (shape overlap: 1 = same outline; colour error: 0-255 per pixel; detail: Laplacian variance, the video's in brackets)")
for r in results:
    line = f"  frame {r['frame']:4d}:"
    for k in ["continuous", "fresh_real", "fresh_minimax"]:
        v = r[k]
        line += f"  {k}: overlap {v['iou']:.2f}, colour {v['colour_error']:4.1f}, detail {v['detail_model']:5.0f} ({v['detail_video']:5.0f});"
    print(line)
mean = lambda k, f: np.nanmean([r[k][f] for r in results])
for k in ["continuous", "fresh_real", "fresh_minimax"]:
    print(f"  mean {k:14s}: overlap {mean(k, 'iou'):.2f}, colour error {mean(k, 'colour_error'):.1f}, "
          f"detail {mean(k, 'detail_model'):.0f} vs the video's {mean(k, 'detail_video'):.0f}")

# ---- bf16: speed and difference of the network in bfloat16 (as trained) against float32
outs = {}
for on in [False, True]:
    BF16["on"] = on
    net_ms.clear()
    reset()
    for n in range(CHECK[0] - 12, CHECK[0] + 1):
        out, res = forward(real_frames[n])
    outs[on] = res
    print(f"\nnetwork in {'bfloat16' if on else 'float32'}: {np.median(net_ms[3:]):.1f} ms", end="")
a = (outs[False]["alpha"] > 191) & (outs[True]["alpha"] > 191)
print(f"; bfloat16 vs float32 robe colours differ by {np.abs(outs[False]['target'].astype(float) - outs[True]['target'].astype(float))[a].mean():.2f} of 255 on average")
