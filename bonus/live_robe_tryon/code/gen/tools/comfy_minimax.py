"""Makes a video with MiniMax H3 on the team's ComfyUI server (https://your-comfyui-server.example): a person who moves like a
pose video (stick figures from pose_video.py) and looks like the reference pictures, optionally starting from a
given first frame. Follows ComfyUI's template "MiniMax H3 Fun ControlNet Union" (ref2va model with the Fun
ControlNet-Union patch, 20 steps, res_multistep sampler, guidance 1), without the template's pose detector
(SDPose is not installed on that server; we draw the pose video here).

- The login is read from the file named by the COMFY_AUTH_FILE environment variable: one line, either
  user:password or curl's form user = "user:password". Keep that file private (chmod 600) and out of the project
  folder; the password is not stored anywhere by this script.
- Files are uploaded to the server's input/vton_robe/ folder. Frames are saved there as PNG
  (output/vton_robe/<name>/), then downloaded to --out (NNNN.png) and joined into --out/<name>.mp4 (24 fps).
- The request, the server's timings and the result are written to --out/run.json.

Standard library only (runs with the system python3).

usage: python3 comfy_minimax.py --name test1 --pose pose.mp4 --ref picture1.png [--ref picture2.png ...]
           [--first-frame image.png] [--last-frame image.png] [--guide FRAME=image.png ...] --prompt-file prompt.txt --out <dir>
           [--width 704 --height 864 --length 124 --steps 20 --seed 42 --strength 1.0 --ref-size match]
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

SERVER = "https://your-comfyui-server.example"
FOLDER = "vton_robe"
MODELS = dict(unet="minimax_h3_ref2va_pruned_int8_convrot.safetensors",
              clip="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
              video_vae="minimax_h3_video_vae_fp16.safetensors",
              audio_vae="minimax_h3_audio_vae_fp32.safetensors",
              control="minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Comfy:
    def __init__(self):
        path = os.environ.get("COMFY_AUTH_FILE")
        if not path:
            sys.exit("set COMFY_AUTH_FILE to a private file with the ComfyUI login (user:password)")
        login = open(path).read().strip()
        if login.startswith("user"):  # curl config form: user = "name:password"
            login = login.split("=", 1)[1].strip().strip('"')
        self.headers = {"Authorization": "Basic " + base64.b64encode(login.encode()).decode()}

    def call(self, path, data=None, headers=None, timeout=120):
        req = urllib.request.Request(SERVER + path, data=data, headers={**self.headers, **(headers or {})})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                raise RuntimeError(f"{path}: HTTP {e.code}: {e.read()[:2000].decode(errors='replace')}")
            except (urllib.error.URLError, TimeoutError) as e:  # the connection sometimes drops: try again
                if attempt == 4:
                    raise
                log(f"{path}: {e}; trying again")
                time.sleep(10)

    def json(self, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        return json.loads(self.call(path, data, {"Content-Type": "application/json"} if data else None))

    def upload(self, path, name=None):
        """Uploads a file to input/vton_robe/ as `name` (default: its own name); returns the name LoadImage /
        LoadVideo take."""
        boundary = uuid.uuid4().hex
        name = name or os.path.basename(path)
        parts = []
        for key, value in (("type", "input"), ("subfolder", FOLDER), ("overwrite", "true")):
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode())
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
                     f'Content-Type: application/octet-stream\r\n\r\n'.encode() + open(path, "rb").read() + b"\r\n")
        parts.append(f"--{boundary}--\r\n".encode())
        res = json.loads(self.call("/upload/image", b"".join(parts),
                                   {"Content-Type": f"multipart/form-data; boundary={boundary}"}, timeout=600))
        return f"{res['subfolder']}/{res['name']}" if res.get("subfolder") else res["name"]


def build(args, pose, refs, first, last=None, guides=()):
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": MODELS["unet"], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": MODELS["clip"], "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": MODELS["video_vae"]}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": MODELS["audio_vae"]}},
        "5": {"class_type": "ModelPatchLoader", "inputs": {"name": MODELS["control"]}},
        "6": {"class_type": "LoadVideo", "inputs": {"file": pose}},
        "7": {"class_type": "GetVideoComponents", "inputs": {"video": ["6", 0]}},
        "8": {"class_type": "MiniMaxH3FunControlNetApply",
              "inputs": {"model": ["1", 0], "model_patch": ["5", 0], "vae": ["3", 0], "strength": args.strength,
                         "start_percent": 0.0, "end_percent": args.end_percent, "control_video": ["7", 0]}},
        "9": {"class_type": "MiniMaxH3ReferenceToVideo",
              "inputs": {"clip": ["2", 0], "prompt": open(args.prompt_file).read().strip(), "width": args.width,
                         "height": args.height, "length": args.length, "ref_image_size": args.ref_size,
                         "vae": ["3", 0], "audio_vae": ["4", 0]}},
        "12": {"class_type": "RandomNoise", "inputs": {"noise_seed": args.seed}},
        "13": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        "14": {"class_type": "BasicScheduler", "inputs": {"model": ["8", 0], "scheduler": "simple", "steps": args.steps,
                                                           "denoise": 1.0}},
    }
    for i, ref in enumerate(refs):
        g[str(20 + i)] = {"class_type": "LoadImage", "inputs": {"image": ref}}
        g["9"]["inputs"][f"ref_images.ref_image_{i}"] = [str(20 + i), 0]
    positive = ["9", 0]
    if first:
        g["10"] = {"class_type": "LoadImage", "inputs": {"image": first}}
        g["11"] = {"class_type": "MiniMaxH3AddGuide", "inputs": {"positive": ["9", 0], "latent": ["9", 1], "frame_idx": 0,
                                                                 "vae": ["3", 0], "image": ["10", 0]}}
        positive = ["11", 0]
    if last:   # the clip must also end on this picture (frame_idx -1 = the last frame)
        g["30"] = {"class_type": "LoadImage", "inputs": {"image": last}}
        g["31"] = {"class_type": "MiniMaxH3AddGuide", "inputs": {"positive": positive, "latent": ["9", 1], "frame_idx": -1,
                                                                 "vae": ["3", 0], "image": ["30", 0]}}
        positive = ["31", 0]
    for i, (idx, name) in enumerate(guides):   # more frames pinned to pictures
        g[str(40 + 2 * i)] = {"class_type": "LoadImage", "inputs": {"image": name}}
        g[str(41 + 2 * i)] = {"class_type": "MiniMaxH3AddGuide", "inputs": {"positive": positive, "latent": ["9", 1],
                                                                          "frame_idx": idx, "vae": ["3", 0],
                                                                          "image": [str(40 + 2 * i), 0]}}
        positive = [str(41 + 2 * i), 0]
    g["15"] = {"class_type": "BasicGuider", "inputs": {"model": ["8", 0], "conditioning": positive}}
    g["16"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["12", 0], "guider": ["15", 0],
                                                                 "sampler": ["13", 0], "sigmas": ["14", 0],
                                                                 "latent_image": ["9", 1]}}
    g["17"] = {"class_type": "VAEDecode", "inputs": {"samples": ["16", 0], "vae": ["3", 0]}}
    g["18"] = {"class_type": "SaveImage", "inputs": {"images": ["17", 0], "filename_prefix": f"{FOLDER}/{args.name}/frame"}}
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--pose", required=True)
    ap.add_argument("--ref", action="append", default=[], help="reference picture, <Picture 1>, <Picture 2>, ... in the prompt")
    ap.add_argument("--first-frame")
    ap.add_argument("--last-frame", help="the clip ends on this picture (as --first-frame, at the other end)")
    ap.add_argument("--guide", action="append", default=[],
                    help="FRAME=picture: this frame of the clip (0 = first, negative = from the end) is pinned to the picture")
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=704)
    ap.add_argument("--height", type=int, default=864)
    ap.add_argument("--length", type=int, default=124, help="frames; 17n+5 (124 = 5 s at 24 fps), at most about 15 s")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--strength", type=float, default=1.0, help="how strictly the pose video is followed")
    ap.add_argument("--end-percent", type=float, default=1.0,
                    help="the control video is followed only in this first share of the steps (1 = all; lower lets the "
                         "later steps add their own folds and light)")
    ap.add_argument("--ref-size", default="match", choices=["match", "max"])
    args = ap.parse_args()
    assert (args.length - 5) % 17 == 0, "length must be 17n+5"
    os.makedirs(args.out, exist_ok=True)
    c = Comfy()
    log("uploading")
    # the pose video and the first frame get the job's name: each job has its own files (no mix-ups in ComfyUI's cache)
    pose = c.upload(args.pose, f"{args.name}_pose{os.path.splitext(args.pose)[1]}")
    refs = [c.upload(r) for r in args.ref]
    first = c.upload(args.first_frame, f"{args.name}_first{os.path.splitext(args.first_frame)[1]}") if args.first_frame else None
    last = c.upload(args.last_frame, f"{args.name}_last{os.path.splitext(args.last_frame)[1]}") if args.last_frame else None
    guides = []
    for k, gd in enumerate(args.guide):
        idx, path = gd.split("=", 1)
        guides.append((int(idx), c.upload(path, f"{args.name}_guide{k}{os.path.splitext(path)[1]}")))
    graph = build(args, pose, refs, first, last, guides)
    res = c.json("/prompt", {"prompt": graph, "client_id": "vton-" + uuid.uuid4().hex[:8]})
    if res.get("node_errors"):
        sys.exit(f"the server refused the workflow: {json.dumps(res['node_errors'])[:3000]}")
    pid = res["prompt_id"]
    log(f"queued as {pid} (place {res.get('number')})")
    t0, last = time.time(), ""
    while True:
        hist = c.json(f"/history/{pid}").get(pid)
        if hist and hist.get("status", {}).get("completed") is not None:
            break
        q = c.json("/queue")
        running = any(item[1] == pid for item in q["queue_running"])
        state = "running" if running else f"waiting ({len(q['queue_running'])} running, {len(q['queue_pending'])} queued)"
        if state != last:
            log(state)
            last = state
        time.sleep(15)
    status = hist["status"]
    msgs = {m[0]: m[1].get("timestamp") for m in status.get("messages", [])}
    took = (msgs.get("execution_success", 0) - msgs.get("execution_start", 0)) / 1000 if "execution_start" in msgs else None
    json.dump({"prompt_id": pid, "graph": graph, "status": status, "seconds_on_server": took,
               "args": vars(args)}, open(os.path.join(args.out, "run.json"), "w"), indent=1, ensure_ascii=False)
    if status.get("status_str") != "success":
        errs = [m for m in status.get("messages", []) if m[0] == "execution_error"]
        sys.exit(f"failed after {time.time() - t0:.0f}s: {json.dumps(errs)[:3000]}")
    images = sorted(hist["outputs"]["18"]["images"], key=lambda im: im["filename"])
    log(f"done: {len(images)} frames, {took:.0f}s on the server ({time.time() - t0:.0f}s with waiting); downloading")
    for i, im in enumerate(images, 1):
        q = urllib.parse.urlencode({"filename": im["filename"], "subfolder": im["subfolder"], "type": im["type"]})
        open(os.path.join(args.out, f"{i:04d}.png"), "wb").write(c.call(f"/view?{q}", timeout=300))
    video = os.path.join(args.out, f"{args.name}.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "24", "-i", os.path.join(args.out, "%04d.png"),
                    "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", video], check=True)
    log(f"wrote {args.out} and {video}")


if __name__ == "__main__":
    main()
