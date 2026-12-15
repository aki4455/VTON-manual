"""Makes a long training video with MiniMax H3 on the team's ComfyUI server, as a chain of short clips that follow
a pose video (comfy_minimax.py does each clip).

- The chain starts at --anchor-frame, whose dressed picture is --anchor-image (FASHN's), and runs forwards to the
  end of the pose video, and backwards to its start (the backward clips use the pose video reversed, and are
  reversed again afterwards). Each clip (--clip frames, 124 = 5 s) starts from the last frame of the clip before
  it, so the clips join without jumps; consecutive clips share that one frame.
- Every clip also gets the reference pictures (--ref: <Picture 1>, <Picture 2>, ... in the prompt).
- --facing (from facing.py): each clip gets its own prompt (<clip>/prompt.txt), whose timed lines ("[0.0s-1.6s]
  She faces the camera.") say which way she faces when, as in the real video. A stick-figure pose video looks
  almost the same from the front and the back; with one general prompt MiniMax turned her the wrong way in a clip
  (chain/discarded_v2/). The timed lines of --prompt-file (starting with "[") are replaced; the rest is kept.
- Light correction: MiniMax H3 makes its clips darker than the picture they start from (about 15%), and not
  evenly: the carpet gets darker than the wall. In a chain that adds up (a first version, which scaled whole frames
  evenly, grew a bright patch on the wall and a dark green carpet within 5 clips). The camera never moves, so the
  room in every frame should look as in the real video (--real-video) at the same moment. For each frame a smooth
  light map is fitted (per colour channel, a 2nd-degree surface over the frame) that makes the wall, door and
  carpet match the real frame, using only the parts of the room that she never covers in the real video, and
  ignoring spots that do not fit (her robe can be wider than her real clothes); the map is smoothed over 9 frames
  and applied to the whole frame. The next clip starts from a corrected frame. Uncorrected frames: raw/.
- Can be stopped and started again: finished clips are kept (<work>/clips/<id>/done) and not made again; a clip
  whose raw/ already has all its frames is only corrected again (delete its "done" file for that).
  --reuse-first <dir> uses an earlier clip (e.g. a test with the same settings) as the first forward clip.

Output: <work>/frames/NNNN.png (one per frame of the pose video, numbered from 0) and <work>/<name>.mp4.
Progress: <work>/chain.log. Standard library + numpy + Pillow (system python3), ffmpeg.

usage: COMFY_AUTH_FILE=<login file> python3 minimax_chain.py --pose-video pose.mp4 --real-video routine.mp4 --anchor-frame 300
           --anchor-image first.png --ref picture1.png --ref picture2.png --prompt-file prompt.txt --work <dir>
           [--width 832 --height 1024 --clip 124 --ref-size max --seed 42 --name robe_routine_minimax]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
LOW = 8  # the light map is fitted on frames shrunk 8 times (832x1024 -> 104x128)


def log(work, msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(work, "chain.log"), "a") as fh:
        fh.write(line + "\n")


def shrink(img, w, h):
    return np.asarray(img.convert("RGB").resize((w // LOW, h // LOW), Image.BOX), dtype=np.float32)


def light_reference(real_video, w, h, cache):
    """The real video shrunk (frames, h/8, w/8, 3), and where the room is never covered by her (True = room)."""
    if os.path.exists(cache):
        d = np.load(cache)
        return d["frames"], d["room"]
    lw, lh = w // LOW, h // LOW
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", real_video, "-vf", f"scale={lw}:{lh}:flags=area", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, lh, lw, 3)
    lum = frames[::4].astype(np.float32).mean(3)
    room = lum.std(0) < 5  # changes over the video only where she moves
    room[:, :2] = room[:, -2:] = room[:2] = room[-2:] = False  # the very edges are blurred by the shrinking
    np.savez_compressed(cache, frames=frames, room=room)
    return frames, room


def terms(h, w):
    y, x = np.meshgrid(np.linspace(-1, 1, h, dtype=np.float32), np.linspace(-1, 1, w, dtype=np.float32), indexing="ij")
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y])  # 2nd-degree surface


def fit_light(gen_low, real_low, room):
    """Log light map (3 channels x 6 surface terms) that turns gen into real on the room's pixels."""
    t = terms(*room.shape)[:, room].T  # pixels x 6
    coefs = []
    for ch in range(3):
        target = np.log(real_low[..., ch][room] + 1) - np.log(gen_low[..., ch][room] + 1)
        keep = np.ones(len(target), bool)
        for _ in range(3):  # drop spots that do not fit: her robe or arms where the real room shows
            c = np.linalg.lstsq(t[keep], target[keep], rcond=None)[0]
            res = target - t @ c
            mad = np.median(np.abs(res[keep] - np.median(res[keep]))) + 1e-4
            keep = np.abs(res - np.median(res[keep])) < 3 * 1.4826 * mad
        coefs.append(c)
    return np.array(coefs), keep.mean()


def correct(raw_paths, out_dir, frames, real_low, room):
    """Matches each frame's light to the real video at the same moment (see the top of this file)."""
    coefs, kept = [], []
    for p, f in zip(raw_paths, frames):
        c, k = fit_light(shrink(Image.open(p), *Image.open(p).size), real_low[f].astype(np.float32), room)
        coefs.append(c)
        kept.append(k)
    coefs = np.array(coefs)
    k = 4
    padded = np.concatenate([coefs[:1].repeat(k, 0), coefs, coefs[-1:].repeat(k, 0)])
    smooth = np.array([padded[i:i + 2 * k + 1].mean(0) for i in range(len(coefs))])
    os.makedirs(out_dir, exist_ok=True)
    full = None
    for p, c in zip(raw_paths, smooth):
        a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
        if full is None:
            full = terms(*a.shape[:2])
        gain = np.exp(np.tensordot(c, full, axes=(1, 0)))  # 3 x h x w
        out = (a + 1) * gain.transpose(1, 2, 0) - 1
        Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, os.path.basename(p)),
                                                                           compress_level=3)
    gains = np.exp(smooth[:, :, 0])  # the light map's value at the centre of the frame
    return gains, float(np.mean(kept))


SAYS = {"front": "She faces the camera.", "back": "Her back is to the camera; the back of the robe is visible.",
        "left": "She is in profile, facing the left side of the frame.",
        "right": "She is in profile, facing the right side of the frame."}


def clip_prompt(base, frames, facing, fps=24):
    """The prompt with timed lines saying which way she faces in each part of the clip."""
    step, known = facing["step"], facing["frames"]
    labels = [known[str(min(max(int(round(f / step)) * step, 0), max(int(k) for k in known)))]["facing"] for f in frames]
    parts = []  # [label, first, last] (clip frame numbers)
    for j, lab in enumerate(labels):
        if parts and parts[-1][0] == lab:
            parts[-1][2] = j
        else:
            parts.append([lab, j, j])
    merged = []
    for part in parts:  # parts under a quarter of a second join the part before
        if merged and (part[2] - part[1] + 1 < fps // 4 or merged[-1][0] == part[0]):
            merged[-1][2] = part[2]
        else:
            merged.append(part)
    timed = [f"[{a / fps:.1f}s-{(b + 1) / fps:.1f}s] {SAYS.get(lab, 'She stands on the blue square.')}" for lab, a, b in merged]
    lines = base.strip().splitlines()
    first = next((i for i, line in enumerate(lines) if line.startswith("[")), 1)
    rest = [line for line in lines if not line.startswith("[")]
    return "\n".join(rest[:first] + timed + rest[first:]) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose-video", required=True)
    ap.add_argument("--real-video", required=True, help="the real video the pose video was made from (for the light)")
    ap.add_argument("--anchor-frame", type=int, required=True)
    ap.add_argument("--anchor-image", required=True)
    ap.add_argument("--ref", action="append", default=[])
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--name", default="robe_routine_minimax")
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--clip", type=int, default=124)
    ap.add_argument("--ref-size", default="max")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reuse-first")
    ap.add_argument("--facing", help="facing.py's JSON for the real video: a prompt per clip saying which way she faces")
    args = ap.parse_args()
    work = os.path.abspath(args.work)
    os.makedirs(work, exist_ok=True)
    pose_dir = os.path.join(work, "pose")
    if not os.path.isdir(pose_dir):
        os.makedirs(pose_dir + ".tmp", exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", args.pose_video, "-vf",
                        f"scale={args.width}:{args.height}:flags=lanczos", "-start_number", "0",
                        os.path.join(pose_dir + ".tmp", "%04d.png")], check=True)
        os.replace(pose_dir + ".tmp", pose_dir)
    n = len([f for f in os.listdir(pose_dir) if f.endswith(".png")])
    a, step = args.anchor_frame, args.clip - 1
    plan = []  # (id, routine frame of each clip frame)
    i = 0
    while a + step * i < n - 1:
        plan.append((f"f{i:02d}", [min(a + step * i + j, n - 1) for j in range(args.clip)]))
        i += 1
    i = 0
    while a - step * i > 0:
        plan.append((f"b{i:02d}", [max(a - step * i - j, 0) for j in range(args.clip)]))
        i += 1
    real_low, room = light_reference(args.real_video, args.width, args.height, os.path.join(work, "light_reference.npz"))
    assert len(real_low) == n, f"the real video has {len(real_low)} frames, the pose video {n}"
    log(work, f"{n} frames; anchor frame {a}; {len(plan)} clips of {args.clip} frames "
              f"({sum(p[0][0] == 'f' for p in plan)} forwards, {sum(p[0][0] == 'b' for p in plan)} backwards); "
              f"light matched to the real video on {room.mean() * 100:.0f}% of the frame")
    prev = {"f": args.anchor_image, "b": args.anchor_image}
    t_start = time.time()
    for k, (cid, frames) in enumerate(plan):
        cdir = os.path.join(work, "clips", cid)
        raw, fixed = os.path.join(cdir, "raw"), os.path.join(cdir, "fixed")
        if not os.path.exists(os.path.join(cdir, "done")):
            os.makedirs(os.path.join(cdir, "pose"), exist_ok=True)
            for j, f in enumerate(frames):
                dst = os.path.join(cdir, "pose", f"{j:04d}.png")
                if os.path.lexists(dst):
                    os.remove(dst)
                os.symlink(os.path.join(pose_dir, f"{f:04d}.png"), dst)
            pose_mp4 = os.path.join(cdir, "pose.mp4")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "24", "-i", os.path.join(cdir, "pose", "%04d.png"),
                            "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", pose_mp4], check=True)
            have_raw = os.path.isdir(raw) and len([f for f in os.listdir(raw) if f[:4].isdigit() and f.endswith(".png")]) == args.clip
            if have_raw:
                log(work, f"clip {cid}: frames already made; correcting their light")
            elif cid == "f00" and args.reuse_first:
                os.makedirs(raw, exist_ok=True)
                for f in sorted(x for x in os.listdir(args.reuse_first) if x.endswith(".png")):
                    shutil.copy(os.path.join(args.reuse_first, f), raw)
                log(work, f"clip {cid}: reused {args.reuse_first}")
            else:
                log(work, f"clip {cid} ({k + 1}/{len(plan)}): routine frames {frames[0]}..{frames[-1]}, starting from "
                          f"{os.path.relpath(prev[cid[0]], work) if prev[cid[0]].startswith(work) else prev[cid[0]]}")
                prompt_file = args.prompt_file
                if args.facing:
                    prompt_file = os.path.join(cdir, "prompt.txt")
                    open(prompt_file, "w").write(clip_prompt(open(args.prompt_file).read(), frames, json.load(open(args.facing))))
                    log(work, "  " + " ".join(l for l in open(prompt_file).read().splitlines() if l.startswith("[")))
                cmd = [sys.executable, os.path.join(HERE, "comfy_minimax.py"), "--name", f"{args.name}_{cid}",
                       "--pose", pose_mp4, "--first-frame", prev[cid[0]], "--prompt-file", prompt_file,
                       "--out", raw, "--width", str(args.width), "--height", str(args.height),
                       "--length", str(args.clip), "--ref-size", args.ref_size, "--seed", str(args.seed + k)]
                for r in args.ref:
                    cmd += ["--ref", r]
                for attempt in range(3):
                    if subprocess.run(cmd).returncode == 0:
                        break
                    log(work, f"clip {cid}: attempt {attempt + 1} failed; trying again in a minute")
                    time.sleep(60)
                else:
                    sys.exit(f"clip {cid} failed 3 times; see {raw}/run.json")
            raw_paths = sorted(os.path.join(raw, f) for f in os.listdir(raw) if f[:4].isdigit() and f.endswith(".png"))
            assert len(raw_paths) == args.clip, f"{len(raw_paths)} frames in {raw}"
            gains, kept = correct(raw_paths, fixed, frames, real_low, room)
            open(os.path.join(cdir, "done"), "w").write(json.dumps({"frames": frames, "gains": gains.round(4).tolist(),
                                                                    "room_pixels_used": round(kept, 3)}))
            first_diff = np.abs(np.asarray(Image.open(os.path.join(fixed, "0001.png")).convert("RGB"), dtype=np.float32)
                                - np.asarray(Image.open(prev[cid[0]]).convert("RGB").resize((args.width, args.height)),
                                             dtype=np.float32)).mean()
            done_clips = [p for p in plan[:k + 1] if os.path.exists(os.path.join(work, "clips", p[0], "done"))]
            left = (time.time() - t_start) / max(1, k + 1) * (len(plan) - k - 1)
            log(work, f"clip {cid} done: light x{gains.mean(0).round(2).tolist()} (centre), room pixels used {kept:.0%}; "
                      f"first frame differs from the one "
                      f"it started from by {first_diff:.1f}; {len(done_clips)}/{len(plan)} clips; about {left / 60:.0f} min left")
        prev[cid[0]] = os.path.join(fixed, f"{args.clip:04d}.png")

    out = os.path.join(work, "frames")
    os.makedirs(out, exist_ok=True)
    have = set()
    for cid, frames in plan:  # each clip's first frame is the previous clip's last one: keep the earlier copy
        fixed = os.path.join(work, "clips", cid, "fixed")
        for j, f in enumerate(frames):
            if f in have or (j == 0 and cid not in ("f00",)):
                continue
            shutil.copy(os.path.join(fixed, f"{j + 1:04d}.png"), os.path.join(out, f"{f:04d}.png"))
            have.add(f)
    missing = [f for f in range(n) if f not in have]
    assert not missing, f"frames missing: {missing[:10]}"
    video = os.path.join(work, f"{args.name}.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "24", "-i", os.path.join(out, "%04d.png"),
                    "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", video], check=True)
    log(work, f"finished: {n} frames in {out}; {video}; {(time.time() - t_start) / 60:.0f} min")


if __name__ == "__main__":
    main()
