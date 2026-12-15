"""Two textured garment models of ours on the same video and the same inputs (one body model and one set of drawings
per frame), each with its own network memory, blended as the live server does (live_compose.Compositor: own clothes
hidden, real hands in front; parser masks shared). Writes <out>/side_by_side.mp4 (camera | model A | model B) and,
for --frames, full_NNNNN.png (the three pictures) and roi_NNNNN.png (each network's own output, before blending).
TensorRT engines are used when the model folders have them, else PyTorch in bfloat16.

Runs in the `rtv` conda environment, on the GPU.

usage: python compare_garments.py <video> <start frame> <frame count> <out dir> <checkpoint A> <checkpoint B>
                                  [--frames a,b,c] [--labels "A,B"]
"""
import argparse, os, subprocess, sys
import cv2, numpy as np, torch
RTV = "/home/user/projects/VTON-advanced/RTV"; os.chdir(RTV); sys.path.insert(0, RTV)
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("start", type=int); ap.add_argument("count", type=int); ap.add_argument("out")
ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--frames", default=""); ap.add_argument("--labels", default="A,B")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
import live_speedups, live_inputs, live_texture, live_parser, live_trt
from live_compose import Compositor
from live_server import fit_portrait
import VITON.viton_fullbody_seq as seq
live_speedups.graph_bev(); live_speedups.fast_smpl_chain()
om = seq.make_pix2pix_model; seq.make_pix2pix_model = lambda name: om(name, input_nc=9)
procs = [seq.FullBodySeqFrameProcessor(c) for c in (args.a, args.b)]
seq.make_pix2pix_model = om
for p, c in zip(procs, (args.a, args.b)):
    p.body_texture = live_texture.BodyTexture(p.full_body, f"{RTV}/rtv_ckpts/{c}/garment_texture.png")
    eng = f"{RTV}/rtv_ckpts/{c}/trt_step_576x432_fp16.engine"
    if os.path.isfile(eng):
        live_trt.use_tensorrt(p.viton_model, eng)
    else:
        def bf16(x, f0=p.viton_model.forward):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return f0(x).float()
        p.viton_model.forward = bf16
    print(c, "TensorRT" if os.path.isfile(eng) else "PyTorch bf16", flush=True)
p0 = procs[0]
live_speedups.unwrap_bev(p0.smpl_regressor); live_speedups.bev_bfloat16(p0.smpl_regressor)
p0.smpl_regressor.regressor_model.size_ref = 0.98
parser = live_parser.Parser(); comps = [Compositor(), Compositor()]
extra = {int(v) for v in args.frames.split(",") if v}
labels = args.labels.split(",")
cap = cv2.VideoCapture(args.video); cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
tmp = os.path.join(args.out, "sbs.tmp.mp4")
writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 24, (576 * 3, 1024))
for k in range(args.count):
    ok, frame = cap.read()
    if not ok: break
    n = args.start + k
    frame = fit_portrait(frame)
    masks = parser.masks(frame)
    prepared = live_inputs.prepare(p0, frame, mesh_parts=True)
    outs, rois = [], []
    for p, comp in zip(procs, comps):
        if prepared is None:
            outs.append(frame); rois.append(None); continue
        drawn = live_inputs.run_network(p, frame, prepared)
        rois.append(drawn[0])
        outs.append(live_inputs.blend(frame, drawn, comp, masks))
    row = [frame] + outs
    for i, lab in enumerate(["camera"] + labels):
        cv2.putText(row[i], lab, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
        cv2.putText(row[i], lab, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 1)
    writer.write(np.concatenate(row, 1))
    if n in extra and rois[0] is not None:
        cv2.imwrite(f"{args.out}/full_{n:05d}.png", np.concatenate(row, 1))
        cv2.imwrite(f"{args.out}/roi_{n:05d}.png", np.concatenate(rois, 1))
writer.release()
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                os.path.join(args.out, "side_by_side.mp4")], check=True)
os.remove(tmp)
print("done", args.out)
