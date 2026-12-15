"""Builds the comparison page for one comparison folder (e.g. gen/compare1) from whatever results exist so far:
the original clip, method A (MagicTryOn) and method B (FASHN + Wan-Animate-2), side by side and one by one,
with each method's status and timing read from its log. Standard library only; uses ffmpeg.

usage: python3 build_compare_page.py <comparison folder>     (writes <folder>/page/index.html and videos)
"""
import html
import os
import re
import subprocess
import sys
import time

TOOLS = os.path.dirname(os.path.abspath(__file__))


def newer(src, dst):
    return os.path.exists(src) and (not os.path.exists(dst) or os.path.getmtime(src) > os.path.getmtime(dst))


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def status(log_path, script):
    """(state, detail) from a run log: waiting / running / done / failed."""
    pattern = "bin/python[^ ]* [^ ]*gen/tools/" + script.replace(".", "[.]")  # only the Python process itself
    running = subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0
    if not os.path.exists(log_path) or os.path.getsize(log_path) == 0:
        return ("running" if running else "waiting"), ""
    text = open(log_path, errors="replace").read().replace("\r", "\n")
    # our "[HH:MM:SS] ..." lines; progress bars can share a line with them, so search anywhere in the line
    stamped = [m.group(0) for line in text.splitlines() for m in [re.search(r"\[\d\d:\d\d:\d\d\] .*", line)] if m]
    last = stamped[-1] if stamped else ""
    if running:
        return "running", last
    if "wrote " in last:
        return "done", last
    errors = [line for line in text.splitlines() if re.search(r"Error|Killed|giving up", line)]
    return "failed", (errors[-1] if errors else last)


def main():
    folder = os.path.abspath(sys.argv[1])
    page = os.path.join(folder, "page")
    os.makedirs(page, exist_ok=True)
    methods = [
        dict(key="a", name="A: MagicTryOn", src=f"{folder}/magictryon/result.mp4", log=f"{folder}/magictryon/run.log",
             script="magictryon_run.py",
             about="Video try-on. It takes the real video and replaces her clothes in every frame, guided by the "
                   "robe picture, a line drawing of it, a body-shape map and a short text description. "
                   "16 frames per second (shown here at 24 by repeating frames)."),
        dict(key="b", name="B: FASHN + Wan-Animate-2", src=f"{folder}/animate2/result.mp4", log=f"{folder}/animate2/run.log",
             script="animate2_run.py",
             about="Picture, then animation. FASHN first dresses her in the robe in one still picture (below). "
                   "Wan-Animate-2 then makes that picture copy her moves from the real video. "
                   "24 frames per second."),
    ]
    videos = [("Original", f"{folder}/inputs/drive_24fps.mp4", f"{page}/original.mp4")]
    for m in methods:
        m["state"], m["detail"] = status(m["log"], m["script"])
        m["page_video"] = f"{page}/{m['key']}.mp4"
        if os.path.exists(m["src"]) and m["state"] in ("done", "failed"):
            videos.append((m["name"], m["src"], m["page_video"]))
    for _, src, dst in videos:
        if newer(src, dst):
            ffmpeg("-i", src, "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", dst)
    side = f"{page}/side_by_side.mp4"
    if len(videos) > 1 and any(newer(src, side) for _, src, _ in videos):
        subprocess.run([sys.executable, f"{TOOLS}/side_by_side.py", side, *[f"{n}={s}" for n, s, _ in videos]],
                       check=True, capture_output=True)
    photo, ref = f"{folder}/garment/photo.png", f"{folder}/animate2/fashn_front_from_photo_592x1024.png"
    if newer(photo, f"{page}/garment.jpg"):  # over white, so the transparent parts of the photo stay hidden
        w, h = map(int, subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                        "stream=width,height", "-of", "csv=p=0", photo],
                                       capture_output=True, text=True, check=True).stdout.strip().split(","))
        sw = round(w * 1024 / h / 2) * 2
        ffmpeg("-i", photo, "-filter_complex", f"[0:v]scale={sw}:1024[g];color=white:s={sw}x1024[bg];"
               "[bg][g]overlay=0:0:shortest=1", "-frames:v", "1", "-q:v", "3", f"{page}/garment.jpg")
    if newer(ref, f"{page}/b_picture.jpg"):
        ffmpeg("-i", ref, "-q:v", "3", f"{page}/b_picture.jpg")

    def method_html(m):
        label = {"waiting": "Waiting for its turn on the GPU", "running": "Running now",
                 "done": "Finished", "failed": "Stopped with an error (Claude will look at it)"}[m["state"]]
        video = (f'<video src="{m["key"]}.mp4?{int(os.path.getmtime(m["page_video"]))}" controls loop muted playsinline></video>'
                 if os.path.exists(m["page_video"]) else '<div class="empty">No video yet</div>')
        return (f'<section><h2>{html.escape(m["name"])}</h2><p>{html.escape(m["about"])}</p>{video}'
                f'<p class="status {m["state"]}">{label}. <code>{html.escape(m["detail"])}</code></p></section>')

    side_html = (f'<video class="wide" src="side_by_side.mp4?{int(os.path.getmtime(side))}" controls loop muted autoplay playsinline></video>'
                 if os.path.exists(side) and len(videos) > 1 else '<p class="empty">Appears when the first method finishes.</p>')
    pictures = "".join(f'<figure><img src="{f}"><figcaption>{c}</figcaption></figure>' for f, c in
                       [("garment.jpg", "Your garment photo (what both methods copy)"),
                        ("b_picture.jpg", "Method B's dressed picture, made by FASHN")]
                       if os.path.exists(f"{page}/{f}"))
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Comparison 1: red robe</title>
<style>
body {{ font: 16px/1.5 system-ui, sans-serif; margin: 0 auto; max-width: 1280px; padding: 24px; color: #222; background: #fafafa; }}
h1 {{ font-size: 26px; margin-bottom: 4px; }} h2 {{ font-size: 20px; margin: 28px 0 6px; }}
video {{ max-height: 640px; max-width: 100%; background: #000; display: block; }} video.wide {{ width: 100%; max-height: none; }}
.cols {{ display: flex; gap: 24px; flex-wrap: wrap; }} .cols section {{ flex: 1 1 380px; }}
.status {{ font-size: 14px; }} .done {{ color: #1a7f37; }} .failed {{ color: #b42318; }} .running {{ color: #9a6700; }}
.empty {{ color: #777; padding: 40px 0; }} code {{ font-size: 12px; color: #555; }}
figure {{ display: inline-block; margin: 0 16px 0 0; }} figure img {{ height: 420px; }} figcaption {{ font-size: 14px; color: #555; }}
li {{ margin-bottom: 4px; }}
</style></head><body>
<h1>Comparison 1: the red robe</h1>
<p>Both methods dress the same woman, in the same 8-second clip, in the robe from your photo. Pick the one whose
robe looks better. That method will then make the long training video for this garment.</p>
<h2>Side by side</h2>
{side_html}
<h2>Things to look at</h2>
<ul>
<li>Robe details: the gold embroidery, the belt and its round plates, the lilac sleeves, the blue-trimmed collar.</li>
<li>Do her own clothes (white top, dark trousers) show anywhere?</li>
<li>Does the robe stay the same from frame to frame, or does it flicker or change pattern?</li>
<li>Hands, face and arms when they move in front of the robe.</li>
</ul>
<div class="cols">{''.join(method_html(m) for m in methods)}</div>
<h2>Pictures</h2>
{pictures}
<p class="status">The turban is not included: these models change clothing, not headwear. Page made {time.strftime('%H:%M')} (server time). Reload to see updates.</p>
</body></html>"""
    with open(f"{page}/index.html.tmp", "w") as fh:
        fh.write(doc)
    os.replace(f"{page}/index.html.tmp", f"{page}/index.html")
    print(time.strftime("%H:%M:%S"), "page built:", [m["state"] for m in methods])


if __name__ == "__main__":
    main()
