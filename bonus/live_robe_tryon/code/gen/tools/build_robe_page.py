"""Progress page for a garment's training video (e.g. gen/red_robe): how far the run is, a preview of the frames
saved so far next to the routine they copy, and the pictures the video starts from. Also writes the index page
of gen/pages, which links every page. Standard library only; uses ffmpeg.

usage: python3 build_robe_page.py <garment folder> [--loop SECONDS]   (writes <folder>/page/; with --loop it keeps
       rebuilding while the video run is going, then once more at the end)
"""
import html
import os
import re
import subprocess
import sys
import time

GEN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def run_state(folder):
    """(running, last stamped log line, segments saved, number of segments or None, frames saved)."""
    log = f"{folder}/video/run.log"
    text = open(log, errors="replace").read().replace("\r", "\n") if os.path.exists(log) else ""
    stamped = [m.group(0) for line in text.splitlines() for m in [re.search(r"\[\d\d:\d\d:\d\d\] .*", line)] if m]
    stamped = [s for s in stamped if "autotun" not in s]
    total = None
    for s in stamped:
        m = re.search(r"in (\d+) segments", s)
        if m:
            total = int(m.group(1))
    seg_dir = f"{folder}/video/robe_routine_segments"
    saved = len([f for f in os.listdir(seg_dir) if f.endswith(".done")]) if os.path.isdir(seg_dir) else 0
    frames_dir = f"{folder}/video/robe_routine_frames"
    frames = len([f for f in os.listdir(frames_dir) if f.endswith(".png")]) if os.path.isdir(frames_dir) else 0
    running = subprocess.run(["pgrep", "-f", "bash " + folder + "/run_video[.]sh"], capture_output=True).returncode == 0
    return running, (stamped[-1] if stamped else ""), saved, total, frames


def segment_times(folder):
    """Seconds taken by each segment computed in this run (from 'segment k/n saved: ... segment took Ns')."""
    log = f"{folder}/video/run.log"
    if not os.path.exists(log):
        return []
    return [int(x) for x in re.findall(r"segment took (\d+)s", open(log, errors="replace").read())]


def build(folder):
    page = f"{folder}/page"
    os.makedirs(page, exist_ok=True)
    running, last, saved, total, frames = run_state(folder)
    final = f"{folder}/video/robe_routine.mp4"
    done = os.path.exists(final)
    preview = f"{page}/preview.mp4"
    stamp = f"{page}/.preview_frames"
    if frames and (not os.path.exists(stamp) or open(stamp).read().strip() != str(frames)):
        ffmpeg("-r", "24", "-i", f"{folder}/inputs/routine_24fps.mp4", "-framerate", "24", "-i",
               f"{folder}/video/robe_routine_frames/%04d.png", "-filter_complex",
               "[0:v]setpts=PTS-STARTPTS[a];[a][1:v]hstack=inputs=2,format=yuv420p", "-frames:v", str(frames),
               "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-movflags", "+faststart", preview + ".tmp.mp4")
        os.replace(preview + ".tmp.mp4", preview)
        open(stamp, "w").write(str(frames))
    for src, dst in [(f"{GEN}/compare1/page/garment.jpg", "garment.jpg"),
                     (f"{folder}/fashn/robe_front_12.5s_sharp_704x864.png", "start_picture.jpg"),
                     (f"{folder}/inputs/front_12.5s.png", "routine_frame.jpg")]:
        if os.path.exists(src) and (not os.path.exists(f"{page}/{dst}") or os.path.getmtime(src) > os.path.getmtime(f"{page}/{dst}")):
            ffmpeg("-i", src, "-q:v", "3", f"{page}/{dst}")

    times = segment_times(folder)
    if done:
        status = f"Finished: all {frames} frames are made. The full video is below."
    elif total:
        left = total - saved
        eta = ""
        if times and running:
            recent = (times[1:] if len(times) > 1 else times)[-3:]  # the first part also sets up the GPU kernels
            per = sum(recent) / len(recent)
            eta = f" Expected to finish around {time.strftime('%H:%M', time.localtime(time.time() + left * per))} (server time)."
        status = f"{'Making the video' if running else 'Stopped'}: {saved} of {total} parts done ({frames} frames).{eta}"
    else:
        status = "Starting: loading the models (about 7 minutes)." if running else "Not running."
    video = (f'<video class="wide" src="{os.path.basename(preview)}?{frames}" controls loop muted playsinline></video>'
             if os.path.exists(preview) else '<p class="empty">The preview appears when the first part is done (about 15 minutes after the start).</p>')
    full = ""
    if done:
        if not os.path.exists(f"{page}/robe_routine.mp4") or os.path.getmtime(final) > os.path.getmtime(f"{page}/robe_routine.mp4"):
            ffmpeg("-i", final, "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", f"{page}/robe_routine.mp4")
        full = '<h2>The finished video</h2><video src="robe_routine.mp4" controls loop muted playsinline></video>'
    pictures = "".join(f'<figure><img src="{f}"><figcaption>{c}</figcaption></figure>' for f, c in
                       [("garment.jpg", "Your garment photo"),
                        ("routine_frame.jpg", "The routine (RTV's pose video), at 12.5 s"),
                        ("start_picture.jpg", "Starting picture: FASHN dressed her in the robe")]
                       if os.path.exists(f"{page}/{f}"))
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Red robe: training video</title>
<style>
body {{ font: 16px/1.5 system-ui, sans-serif; margin: 0 auto; max-width: 1280px; padding: 24px; color: #222; background: #fafafa; }}
h1 {{ font-size: 26px; margin-bottom: 4px; }} h2 {{ font-size: 20px; margin: 28px 0 6px; }}
video {{ max-height: 760px; max-width: 100%; background: #000; display: block; }} video.wide {{ width: 100%; max-height: none; }}
.status {{ font-size: 18px; font-weight: 600; }} .empty {{ color: #777; }} code {{ font-size: 12px; color: #555; }}
figure {{ display: inline-block; margin: 0 16px 16px 0; vertical-align: top; }} figure img {{ height: 420px; }}
figcaption {{ font-size: 14px; color: #555; max-width: 340px; }}
</style></head><body>
<p><a href="../">All pages</a></p>
<h1>Red robe: the training video</h1>
<p>Method B (FASHN picture, then Wan-Animate-2) makes a video of the robe from RTV's 89-second pose routine.
The robe's own small, fast model will learn from this video.</p>
<p class="status">{html.escape(status)}</p>
<p><code>{html.escape(last)}</code></p>
<h2>Made so far (left: the routine it copies; right: the robe)</h2>
{video}
{full}
<h2>Pictures</h2>
{pictures}
<p>The back of the robe is a guess: your photo shows only the front. Page made {time.strftime('%H:%M')} (server time). Reload to see updates.</p>
</body></html>"""
    with open(f"{page}/index.html.tmp", "w") as fh:
        fh.write(doc)
    os.replace(f"{page}/index.html.tmp", f"{page}/index.html")
    write_index()
    return running


def write_index():
    pages = f"{GEN}/pages"
    os.makedirs(pages, exist_ok=True)
    links = [("compare1", "Comparison 1: the red robe, method A against method B"),
             ("red_robe", "Red robe: the training video (method B)")]
    for name, _ in links:
        target = {"compare1": f"{GEN}/compare1/page", "red_robe": f"{GEN}/red_robe/page"}[name]
        if not os.path.islink(f"{pages}/{name}") and os.path.isdir(target):
            os.symlink(target, f"{pages}/{name}")
    items = "".join(f'<li><a href="{n}/">{html.escape(t)}</a></li>' for n, t in links if os.path.exists(f"{pages}/{n}"))
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Virtual try-on: pages</title>
<style>body {{ font: 18px/1.6 system-ui, sans-serif; margin: 40px auto; max-width: 800px; color: #222; }}</style></head>
<body><h1>Virtual try-on: pages</h1><ul>{items}</ul></body></html>"""
    with open(f"{pages}/index.html.tmp", "w") as fh:
        fh.write(doc)
    os.replace(f"{pages}/index.html.tmp", f"{pages}/index.html")


def main():
    folder = os.path.abspath(sys.argv[1])
    loop = int(sys.argv[sys.argv.index("--loop") + 1]) if "--loop" in sys.argv else 0
    while True:
        running = build(folder)
        print(time.strftime("%H:%M:%S"), "page built", flush=True)
        if not loop or not running:
            break
        time.sleep(loop)


if __name__ == "__main__":
    main()
