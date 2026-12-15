"""Runs a video through the running live try-on server (RTV/live_server.py) with one garment, the way the browser page
does (JPEG frames, 2 in flight), and writes the returned try-on frames as a video. So the result is exactly what a
person in front of the camera would see live (same models, settings and compositing), for side-by-side comparisons
of garments or model versions on the same input.

Runs in the `rtv` conda environment (aiohttp, OpenCV, ffmpeg); the server must be running.

usage: python live_video.py --garment robe2 --video IN.mp4 --out OUT.mp4 [--port 8765] [--start 0] [--seconds 20]
"""
import argparse
import asyncio
import json
import struct
import subprocess

import aiohttp
import cv2
import numpy as np

W, H = 576, 1024  # the live server's frame size


def read_frames(video, start, seconds, fps):
    src = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(seconds), "-i", video, "-vf",
                            f"fps={fps},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}", "-f",
                            "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    frames = []
    while True:
        buf = src.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        frames.append(np.frombuffer(buf, np.uint8).reshape(H, W, 3))
    src.wait()
    return frames


async def run(args):
    frames = read_frames(args.video, args.start, args.seconds, args.fps)
    jpegs = [cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes() for f in frames]
    results = [None] * len(jpegs)
    async with aiohttp.ClientSession() as session, \
            session.ws_connect(f"http://127.0.0.1:{args.port}/ws?test=1", max_msg_size=0) as ws:
        hello = await ws.receive_json()
        if args.garment not in [g["key"] for g in hello["garments"]]:
            raise SystemExit(f"the server has no garment {args.garment!r}")
        await ws.send_str(json.dumps({"type": "select", "garment": args.garment}))
        while True:  # until the garment is loaded; the server switches to it at the next frame (fresh memory)
            msg = await ws.receive(timeout=180)
            if msg.type == aiohttp.WSMsgType.TEXT:
                st = json.loads(msg.data)
                if st.get("errors", {}).get(args.garment):
                    raise SystemExit(f"the server could not load {args.garment}: {st['errors'][args.garment]}")
                if (st.get("type") == "status" and st.get("ready") and st.get("requested") == args.garment
                        and st.get("pending") is None):
                    break
        sent = got = refused = 0
        for _ in range(min(2, len(jpegs))):
            await ws.send_bytes(struct.pack("<I", sent) + jpegs[sent])
            sent += 1
        while got < len(jpegs):
            msg = await ws.receive(timeout=60)
            if msg.type != aiohttp.WSMsgType.BINARY:
                continue
            frame_id, ms = struct.unpack_from("<If", msg.data)
            if frame_id >= len(jpegs):
                continue
            img = cv2.imdecode(np.frombuffer(msg.data[8:], np.uint8), cv2.IMREAD_COLOR) if len(msg.data) > 8 else None
            refused += len(msg.data) <= 8  # empty reply: a person's window has the stream (this is a test client)
            results[frame_id] = img if img is not None else frames[frame_id]
            got += 1
            if sent < len(jpegs):
                await ws.send_bytes(struct.pack("<I", sent) + jpegs[sent])
                sent += 1
    if refused > 2:  # a person used the live try-on meanwhile: the video would show their frames missing
        raise SystemExit(f"{refused} of {len(jpegs)} frames came back empty (someone used the live try-on); no video made")
    out = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r",
                            str(args.fps), "-i", "-", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", args.out],
                           stdin=subprocess.PIPE)
    for img in results:
        out.stdin.write(img.tobytes())
    out.stdin.close()
    out.wait()
    print(f"{len(results)} frames with {args.garment} -> {args.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--garment", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--fps", type=float, default=24)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
