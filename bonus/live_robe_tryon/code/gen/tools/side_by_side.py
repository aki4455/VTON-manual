"""Side-by-side comparison video: each input video is scaled to the same size, retimed to a common frame
rate (frames repeat, nothing is interpolated), labelled, and stacked left to right.

usage: python side_by_side.py out.mp4 --fps 24 --size 592x1024 "Label A=a.mp4" "Label B=b.mp4" ...
"""
import argparse
import subprocess

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("videos", nargs="+", help='"Label=path.mp4"')
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--size", default="592x1024")
    ap.add_argument("--seconds", type=float, default=8.0)
    args = ap.parse_args()
    w, h = args.size.split("x")
    cmd, chains = ["ffmpeg", "-v", "error", "-y"], []
    for i, item in enumerate(args.videos):
        label, path = item.split("=", 1)
        cmd += ["-i", path]
        text = label.replace(":", r"\:").replace("'", "")
        chains.append(f"[{i}:v]scale={w}:{h}:flags=lanczos,fps={args.fps},trim=duration={args.seconds},setpts=PTS-STARTPTS,"
                      f"drawtext=fontfile={FONT}:text='{text}':x=(w-text_w)/2:y=16:fontsize=30:fontcolor=white:"
                      f"box=1:boxcolor=black@0.6:boxborderw=10[v{i}]")
    stack = "".join(f"[v{i}]" for i in range(len(args.videos)))
    graph = ";".join(chains) + f";{stack}hstack=inputs={len(args.videos)}[out]"
    cmd += ["-filter_complex", graph, "-map", "[out]", "-c:v", "libx264", "-crf", "16", "-preset", "slow",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out]
    subprocess.run(cmd, check=True)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
