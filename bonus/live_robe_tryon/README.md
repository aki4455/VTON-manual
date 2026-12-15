# Bonus: live webcam try-on of a red robe (built on RTV)

> **Who wrote this code.** All code in `code/` was written by an AI coding agent (Claude, Anthropic)
> under my direction, with my course professor's permission. My part: the goal, the direction, the
> choices between options, approving each plan, and testing every version live on my phone and PC.
> It is shown as a bonus. It is **not** part of the proposal's experiment (that is in the main folder).

## What it does

A person stands in front of a webcam (phone or PC browser). The server dresses them in a garment and
streams the video back at about **20–24 frames per second**. The garments include a long red robe
that also works from the side and from the back (keys 15 and 16), and a 3D turban (a hat).

## What is from other people (third party)

| Part | From | Used for |
|---|---|---|
| RTV (Real-time Virtual Try-on) | its authors' code and per-garment network design (pix2pixHD, SMPL/BEV body model) | the core: one small, fast network per garment |
| FASHN VTON 1.5 | FASHN AI | dressing one video frame in the garment from its photo |
| MiniMax H3 / Wan-Animate-2 | MiniMax / Wan team (run on a team ComfyUI server / our GPU) | animating that dressed frame into a training video |
| TRELLIS | Microsoft | first try of the 3D hat (later replaced by our visual hull) |
| DensePose, MediaPipe-style pose models, TensorRT | Meta, Google, NVIDIA | body parts, keypoints, fast inference |

## What was added in this project (the code in `code/`)

- `rtv_additions/` -- **the live system** (RTV has no live demo of this kind): a web server with
  HTTPS/WebSocket streaming to phones and PCs (`live_server.py`, `live_web/`), worker processes, TensorRT
  engines, the body parser and pose steps, compositing, lighting, edges, the garment "puppet" for side and
  back views (`live_puppet.py`), the 3D hat (`live_hat.py`), recording, and the speed-ups (RTV as
  shipped ran at 5–6 frames per second on our server).
- `rtv_upstream_changes.diff` -- the only changes to RTV's own files: 4 files, 81 added lines.
- `gen/` -- the garment factory: making training videos from a garment photo (FASHN + MiniMax / Wan),
  training and testing one network per garment (the "key 8" scripts), the turning robe (side/back views,
  flow-based smoothing, sleeve fixes), the turban (colour cut-out, visual hull from 24 outlines, steady
  head tracking), the 26-clip test suite and the comparison pages.

Size: about 39,000 lines (Python, shell, HTML) in 203 files. RTV's own code is about 26,000 lines and is
not copied here.

## Results (measured on our RTX A6000 server)

| Measure | Before | After |
|---|---|---|
| Speed | RTV as shipped: 5.0–5.6 frames/s (timed inside one process) | 20–24 frames/s seen through the SSH tunnel; up to 27 on the server |
| Red robe, holes in the garment (turning test) | 2.99 | 2.77 |
| Red robe, pattern jumps (turning test) | 4.04 | 3.80 |
| Red robe, sleeve stretch | 0.80 | 0.22 |
| Turban shake | 0.86 | 0.56 |
| Turban "off the head" | 23.4 | 11.5 |

(Lower is better for all rows but the speed. The turning numbers come from our own test scripts on
recorded clips; see `code/gen/red_robe/turn_final/README.md`.)

## How to run (on the server)

```bash
cd RTV && ./start_live.sh --host 0.0.0.0 --https
# on the PC: ssh -N -L 0.0.0.0:8765:127.0.0.1:8765 user@SERVER_IP   then open https://localhost:8765
```

Private server names and addresses were replaced by placeholders in this copy.
