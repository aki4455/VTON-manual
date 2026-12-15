"""The page of the turning plan's task 6: new side and back pictures of the robe (48 views, every 7.5 degrees) cut from
the new turning video, in the looks of key 11 (red) and key 12 (deep red).

    ~/miniconda3/envs/rtv/bin/python gen/red_robe/turn_video/tools/turn_views_page.py

Reads gen/red_robe/turn_views/ (made by build_turn_views.sh) and keys 11/12's pictures (gen/red_robe/depth/puppet_v2,
puppet_v2_deep; only read), writes gen/pages/turn_views/ (index.html, pictures, videos, numbers.json).
Pages server: http://127.0.0.1:8780/turn_views/
"""
import hashlib
import html
import json
import os
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TV = os.path.dirname(HERE)
ROOT = os.path.normpath(os.path.join(TV, "..", "..", ".."))
T = os.path.join(ROOT, "gen", "red_robe", "turn_views")
D = os.path.join(ROOT, "gen", "red_robe", "depth")
OUT = os.path.join(ROOT, "gen", "pages", "turn_views")
sys.path.insert(0, HERE)
import neighbours as nb  # noqa: E402

LOOKS = [("red", "key 11", "puppet_v2"), ("deep", "key 12", "puppet_v2_deep")]
BG = np.array([150, 130, 110], np.float32)  # BGR, a blue-grey


def on_bg(p):
    a = p[..., 3:].astype(np.float32) / 255
    return (p[..., :3] * a + BG * (1 - a)).astype(np.uint8)


def label(im, text, scale=0.5):
    cv2.putText(im, text, (4, int(18 * scale / 0.5)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
    return im


def nearest(angles, t):
    return int(np.argmin(np.abs((angles - t + 180) % 360 - 180)))


def compare_sheet(new, key, out, f=0.18):
    """Two rows: the 48 new views in turn order, and under them the key's 24 at the same angles."""
    order = np.argsort(np.mod(new["angles"] + 180, 360))
    tiles_n, tiles_k = [], []
    for i in order:
        t = float(new["angles"][i])
        a = cv2.resize(on_bg(new["pictures"][i]), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        tiles_n.append(label(a, f"{t:g}", 0.35))
        j = nearest(key["angles"], t)
        if abs((key["angles"][j] - t + 180) % 360 - 180) < 1:
            b = cv2.resize(on_bg(key["pictures"][j]), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        else:
            b = np.full_like(a, 235)
        tiles_k.append(b)
    half = len(tiles_n) // 2
    rows = [np.concatenate(tiles_n[:half], 1), np.concatenate(tiles_k[:half], 1),
            np.full((10, half * tiles_n[0].shape[1], 3), 255, np.uint8),
            np.concatenate(tiles_n[half:], 1), np.concatenate(tiles_k[half:], 1)]
    cv2.imwrite(out, np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])


def closeup(new, key, out, turns=(60, 90, 135, 180, -90, -120), f=0.6):
    """Bigger: the key's view over the new one, at angles both have."""
    cols = []
    for t in turns:
        a = on_bg(key["pictures"][nearest(key["angles"], t)])[250:1150]
        b = on_bg(new["pictures"][nearest(new["angles"], t)])[250:1150]
        col = np.concatenate([label(cv2.resize(a, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), f"key {t:g}"),
                              label(cv2.resize(b, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), f"new {t:g}")], 0)
        cols.append(col)
    cv2.imwrite(out, np.concatenate(cols, 1), [cv2.IMWRITE_JPEG_QUALITY, 90])


def turn_video(new, key, name_key, out, fps=12, turns=2, f=0.5):
    """A turntable: the key's 24 views (each shown while the new set shows two) next to the new 48 views."""
    order = np.argsort(np.mod(new["angles"], 360))
    h, w = int(1280 * f) // 2 * 2, int(400 * f) // 2 * 2
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{2 * w}x{h}",
                             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", out],
                            stdin=subprocess.PIPE)
    for _ in range(turns):
        for i in order:
            t = float(new["angles"][i])
            kt = np.floor(np.mod(t, 360) / 15 + 1e-6) * 15          # the key holds its last view
            a = cv2.resize(on_bg(key["pictures"][nearest(key["angles"], kt)]), (w, h), interpolation=cv2.INTER_AREA)
            b = cv2.resize(on_bg(new["pictures"][i]), (w, h), interpolation=cv2.INTER_AREA)
            label(a, f"{name_key}: 24 views", 0.45)
            label(b, f"new: 48 views ({t:g})", 0.45)
            proc.stdin.write(np.ascontiguousarray(np.concatenate([a, b], 1)).tobytes())
    proc.stdin.close()
    proc.wait()


def checks_sheet(out, f=0.42):
    vj = json.load(open(os.path.join(T, "views", "views.json")))
    vs = sorted(vj["views"], key=lambda v: (v["turn"] + 180) % 360)
    tiles = []
    for v in vs:
        im = cv2.imread(os.path.join(T, "views", "check", v["file"].replace(".png", ".jpg")))
        tiles.append(cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA))
    per = 16
    rows = [np.concatenate(tiles[k:k + per], 1) for k in range(0, len(tiles), per)]
    cv2.imwrite(out, np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def table(head, rows):
    h = ["<table><tr>" + "".join(f"<th>{html.escape(x)}</th>" for x in head) + "</tr>"]
    for r in rows:
        h.append("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>")
    return "".join(h) + "</table>"


def main():
    os.makedirs(OUT, exist_ok=True)
    numbers = {}
    vj = json.load(open(os.path.join(T, "views", "views.json")))
    h = ["<!doctype html><meta charset=utf-8><title>Task 6: new side and back pictures of the robe</title>",
         "<style>body{font-family:sans-serif;max-width:1150px;margin:20px auto;line-height:1.45}table{border-collapse:collapse;"
         "margin:8px 0}td,th{border:1px solid #bbb;padding:3px 7px;font-size:14px}th{background:#eee}.bad{color:#b00}"
         "img{max-width:100%}video{max-width:100%}.row{display:flex;gap:12px;flex-wrap:wrap}.small{font-size:13px;color:#444}</style>",
         "<h1>Task 6: new side and back pictures of the robe (48 views)</h1>",
         "<p>From the new turning video (task 5) the robe is cut at <b>48 angles, every 7.5 degrees</b>. Keys 11 to 14 "
         "have 24, every 15 degrees. For each angle the tool takes the frame whose <b>measured</b> turn is nearest. Of "
         "the two passes (arms a little apart, arms down) it uses the one where the arms hide less of the robe. Arms and "
         "hands are painted out with velvet. Then the pictures get the colours, light, folds and grain of "
         "<b>key 11</b> (red) and <b>key 12</b> (deep red). Keys 11 to 14 are not changed (checked at the end). "
         "These pictures are not live yet: the new keys come in task 10.</p>"]
    looks = {}
    for name, kname, kdir in LOOKS:
        new = dict(np.load(os.path.join(T, f"puppet_{name}", "views.npz")))
        key = dict(np.load(os.path.join(D, kdir, "views.npz")))
        looks[name] = (new, key, kname, kdir)
    # ---- turning
    h.append("<h2>Turning</h2><p>Left: the key's 24 pictures (each one stays while the new set shows two). Right: the "
             "new 48. 12 pictures per second, two full turns.</p><div class=row>")
    for name, (new, key, kname, kdir) in looks.items():
        turn_video(new, key, kname, os.path.join(OUT, f"turn_{name}.mp4"))
        h.append(f"<div><video src='turn_{name}.mp4' controls loop muted autoplay width=420></video><br>"
                 f"<span class=small>{kname} look</span></div>")
    h.append("</div>")
    # ---- all pictures
    h.append("<h2>All 48 pictures</h2><p>Each half: the new pictures (with their angle), and under them the key's "
             "pictures at the same angles (empty where the key has none).</p>")
    for name, (new, key, kname, kdir) in looks.items():
        compare_sheet(new, key, os.path.join(OUT, f"sheet_{name}.jpg"))
        closeup(new, key, os.path.join(OUT, f"closeup_{name}.jpg"))
        h.append(f"<p><b>{kname} look</b></p><img src='sheet_{name}.jpg'>")
    h.append("<p>Bigger, at angles both sets have (upper: the key, lower: new):</p>")
    for name, (new, key, kname, kdir) in looks.items():
        h.append(f"<p class=small>{kname} look</p><img src='closeup_{name}.jpg'>")
    # ---- neighbours
    h.append("<h2>Do neighbours match?</h2><p>Each picture is moved onto the next one with optical flow (a measure of "
             "how every point moved). Then we measure what still differs (brightness L*, 0-100; lower is better), on the "
             "belt, on the hem band and on the whole robe, and how much the outline changes (pixels, mean over the "
             "outline's rows). The pictures are 1280 x 400 pixels. The new pictures are also measured at every "
             "second one (15 degrees apart, like the keys).</p>")
    rows, nbs = [], {}
    for name, (new, key, kname, kdir) in looks.items():
        sets = [(f"new, {kname} look", os.path.join(T, f"puppet_{name}"), 1),
                (f"new, {kname} look, every second", os.path.join(T, f"puppet_{name}"), 2),
                (kname, os.path.join(D, kdir), 1)]
        for label_, folder, every in sets:
            r = nb.measure(folder, every)
            nbs[label_] = r
            s = r["summary"]
            rows.append([html.escape(label_), r["views"], f"{r['step']:g}", s["belt"]["diff_mean"], s["hem_band"]["diff_mean"],
                         s["robe"]["diff_mean"], f"{s['robe']['diff_worst']}", s["outline"]["mean"], s["outline"]["worst"]])
    h.append(table(["pictures", "views", "step (deg)", "belt", "hem band", "whole robe", "whole robe, worst pair",
                    "outline change", "outline, worst pair"], rows))
    numbers["neighbours"] = {k: dict(views=v["views"], step=v["step"], summary=v["summary"]) for k, v in nbs.items()}
    numbers["neighbour_pairs_red"] = nbs["new, key 11 look"]["pairs"]
    # ---- colours
    h.append("<h2>Colour, light and folds</h2><p>The velvet's brightness (L*: 10%, 50% and 90% of its pixels), the "
             "gold's, and how strong its light and shade is in three sizes (in % of brightness): broad (wider than about "
             "35 pixels), folds (3 to 35) and grain (finer). The new video's robe is darker and has more grain, so all "
             "of it is brought to the key's own side and back pictures.</p>")
    rows = []
    for name, (new, key, kname, kdir) in looks.items():
        lk = json.load(open(os.path.join(T, f"puppet_{name}", "look.json")))
        numbers[f"look_{name}"] = lk
        for what, s in (("new, from the video", lk["before"]), (f"new, {kname} look", lk["after"]), (kname, lk["key_look"])):
            rows.append([html.escape(what), s["velvet_L_10_50_90"], s["gold_L_10_50_90"], s["broad"], s["folds"], s["grain"]])
    h.append(table(["pictures", "velvet L*", "gold L*", "broad %", "folds %", "grain %"], rows))
    # ---- arms
    checks_sheet(os.path.join(OUT, "checks.jpg"))
    shares = [v["covered_share"] for v in vj["views"]]
    h.append("<h2>Where the arms were</h2><p>What the tool found in each chosen frame: the robe's outline (green), "
             "the arms and hands it painted out (pink), the belt rows (blue) and the hem band and hem (lines). In "
             f"{sum(s > 0.1 for s in shares)} of the 48 views the arms hide more than a tenth of the robe "
             f"(at most {max(shares) * 100:.0f}%, from the side). There the velvet is painted in: the light from the "
             "velvet around it, the skirt's folds carried up from below the hand and fading toward the belt, and "
             "grain like the velvet's. Where a forearm crossed the belt, the belt is drawn again when the pictures "
             "are baked (for all views more than 46 degrees from the front, as for the keys).</p>"
             "<img src='checks.jpg'>")
    h.append("<p>The cut pictures in the video's own colours, before the keys' looks:</p>")
    cv2.imwrite(os.path.join(OUT, "cut_sheet.jpg"), cv2.imread(os.path.join(T, "views", "sheet.jpg")), [cv2.IMWRITE_JPEG_QUALITY, 85])
    h.append("<img src='cut_sheet.jpg'>")
    # ---- per picture
    rows = []
    for v in sorted(vj["views"], key=lambda v: (v["turn"] + 180) % 360):
        rows.append([f"{v['turn']:g}", v["video"], v["frame"], v["measured_turn_error"], f"{v['covered_share'] * 100:.0f}%",
                     html.escape(v["belt_middle_from"])])
    h.append("<h2>Each picture</h2><p>Which frame it is from, how far that frame's measured turn is from the angle "
             "(degrees), how much of the robe the arms hid, and where the robe's middle was found (its seen edges, or "
             "from the hips or the skirt).</p>")
    h.append(table(["angle", "pass", "frame", "turn off by", "painted", "middle from"], rows))
    numbers["views"] = vj["views"]
    numbers["body_scale"] = vj.get("body_scale")
    # ---- old keys
    before = [l.split() for l in open(os.path.join(T, "old_keys_md5_before.txt")) if l.strip()]
    rows, same = [], True
    for digest, rel in before:
        now = md5(os.path.join(ROOT, rel))
        same &= now == digest
        rows.append([html.escape(rel), digest[:12], now[:12], "same" if now == digest else "<span class=bad>CHANGED</span>"])
    numbers["old_keys_unchanged"] = bool(same)
    h.append("<h2>Old keys not changed</h2><p>Checksums of the keys' side and back pictures before task 6 and now:</p>")
    h.append(table(["file", "before", "now", ""], rows))
    # ---- limits
    h.append("<h2>Limits</h2><ul>"
             "<li>Where an arm hid the robe (up to a fifth of it in the side views) the velvet is painted, not seen: "
             "there the folds are carried up from below and are calmer than the real ones.</li>"
             "<li>The new video's robe is a little different from the old one: the hem band's pattern is more "
             "floral, and its gold was more orange (now brought to the key's gold).</li>"
             "<li>Each picture is one frame, so its skirt folds are those of that moment. Neighbours can come from "
             "different passes (different moments), so their folds can differ: smooth turning between the pictures "
             "is task 7.</li>"
             "<li>The turn of each frame is measured (optical flow on her middle); the chosen frames are within "
             f"{max(v['measured_turn_error'] for v in vj['views']):.1f} degrees of their angle.</li></ul>")
    h.append("<p class=small>Made by <code>gen/red_robe/turn_video/tools/turn_views_page.py</code>; the pictures by "
             "<code>gen/red_robe/turn_video/tools/build_turn_views.sh</code>. Numbers: <a href='numbers.json'>numbers.json</a>.</p>")
    json.dump(numbers, open(os.path.join(OUT, "numbers.json"), "w"), indent=1)
    open(os.path.join(OUT, "index.html"), "w").write("\n".join(h))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
