"""Edits a picture with Qwen Image 2.1 on the team's ComfyUI server (https://your-comfyui-server.example), as ComfyUI's template
"Qwen Image 2.1: Image Edit" does (bf16 model and Qwen3-VL 8B text encoder, euler, simple, cfg 1). Used to re-light
the red robe's starting picture, so that a new AI video starts from a robe with real light, shadows and folds.

- --image is the picture that is edited (<image1> in the prompt); every --ref is one more reference picture
  (<image2>, <image3>, ...). The result has the size of --image (rounded to multiples of 32) when --resolution is 0.
- One job per --seed; the results are saved as --out/<name>_s<seed>.png, the settings in --out/<name>.json.
- The login is read from the file named by COMFY_AUTH_FILE (see comfy_minimax.py). Standard library only.

usage: COMFY_AUTH_FILE=<login file> python3 comfy_qwen_edit.py --name relight --image first.png --ref robe.png
           --prompt-file prompt.txt --out <dir> [--seed 1 --seed 2 --steps 40 --resolution 0]
"""
import argparse
import json
import os
import sys
import time
import urllib.parse
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comfy_minimax import FOLDER, Comfy, log  # noqa: E402

MODEL = "qwen_image_2.1_bf16.safetensors"
TEXT = "qwen3vl_8b_bf16.safetensors"
VAE = "qwen_image_2.1_vae_bf16.safetensors"


def build(image, refs, prompt, seed, steps, resolution, prefix):
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": MODEL, "weight_dtype": "default"}},
        "2": {"class_type": "QwenImage21Cache", "inputs": {"model": ["1", 0], "device": "auto", "dtype": "default"}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": TEXT, "type": "qwen_image", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "5": {"class_type": "LoadImage", "inputs": {"image": image}},
        "7": {"class_type": "TextEncodeQwenImage21",
              "inputs": {"clip": ["3", 0], "prompt": prompt, "negative_prompt": "", "resolution": resolution,
                         "images.image_1": ["5", 0], "vae": ["4", 0]}},
        "8": {"class_type": "KSampler",
              "inputs": {"model": ["2", 0], "positive": ["7", 0], "negative": ["7", 1], "latent_image": ["7", 2],
                         "seed": seed, "steps": steps, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
                         "denoise": 1.0}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["4", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": prefix}},
    }
    for i, ref in enumerate(refs, 2):
        g[str(20 + i)] = {"class_type": "LoadImage", "inputs": {"image": ref}}
        g["7"]["inputs"][f"images.image_{i}"] = [str(20 + i), 0]
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--image", required=True, help="the picture to edit, <image1>")
    ap.add_argument("--ref", action="append", default=[], help="more pictures: <image2>, <image3>, ...")
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, action="append")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--resolution", type=int, default=0, help="0 = keep --image's size (multiples of 32)")
    args = ap.parse_args()
    seeds = args.seed or [1]
    os.makedirs(args.out, exist_ok=True)
    prompt = open(args.prompt_file).read().strip()
    c = Comfy()
    image = c.upload(args.image, f"{args.name}_image{os.path.splitext(args.image)[1]}")
    refs = [c.upload(r, f"{args.name}_ref{i}{os.path.splitext(r)[1]}") for i, r in enumerate(args.ref, 2)]
    jobs = {}
    for seed in seeds:
        graph = build(image, refs, prompt, seed, args.steps, args.resolution, f"{FOLDER}/{args.name}/s{seed}")
        res = c.json("/prompt", {"prompt": graph, "client_id": "vton-" + uuid.uuid4().hex[:8]})
        if res.get("node_errors"):
            sys.exit(f"the server refused the workflow: {json.dumps(res['node_errors'])[:3000]}")
        jobs[seed] = res["prompt_id"]
        log(f"seed {seed}: queued as {res['prompt_id']}")
    t0, done, info = time.time(), {}, {}
    while len(done) < len(jobs):
        for seed, pid in jobs.items():
            if seed in done:
                continue
            hist = c.json(f"/history/{pid}").get(pid)
            if not hist or hist.get("status", {}).get("completed") is None:
                continue
            status = hist["status"]
            msgs = {m[0]: m[1].get("timestamp") for m in status.get("messages", [])}
            took = (msgs.get("execution_success", 0) - msgs.get("execution_start", 0)) / 1000 if "execution_start" in msgs else None
            if status.get("status_str") != "success":
                errs = [m for m in status.get("messages", []) if m[0] == "execution_error"]
                log(f"seed {seed} failed: {json.dumps(errs)[:2000]}")
                done[seed] = None
                continue
            im = hist["outputs"]["10"]["images"][0]
            q = urllib.parse.urlencode({"filename": im["filename"], "subfolder": im["subfolder"], "type": im["type"]})
            path = os.path.join(args.out, f"{args.name}_s{seed}.png")
            open(path, "wb").write(c.call(f"/view?{q}", timeout=300))
            done[seed] = path
            info[seed] = dict(prompt_id=pid, seconds_on_server=took)
            log(f"seed {seed}: done in {took}s on the server -> {path}")
        if len(done) < len(jobs):
            time.sleep(10)
    json.dump({"args": vars(args), "prompt": prompt, "jobs": info}, open(os.path.join(args.out, f"{args.name}.json"), "w"),
              indent=1, ensure_ascii=False)
    log(f"all done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
