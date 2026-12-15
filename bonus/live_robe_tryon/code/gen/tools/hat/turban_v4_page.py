"""Task 8's page: gen/pages/turban_v4/ (the live turban against the one carved from the turning video: every side,
on people in the turning test, the numbers).

    ~/miniconda3/envs/rtv/bin/python turban_v4_page.py <turning test folder> <hat_metrics log> [<steady test folder>]

(the steady test folder: task 9's run of the new turban with options.json {"steady": true}, one key)
"""
import html
import json
import os
import re
import shutil
import sys

import cv2
import numpy as np

ROOT = "/home/user/projects/VTON-advanced"
OUT = ROOT + "/gen/pages/turban_v4"
test, metrics_log = sys.argv[1], sys.argv[2]
steady = sys.argv[3] if len(sys.argv) > 3 else ""
os.makedirs(OUT, exist_ok=True)
shutil.copytree(test, OUT + "/test", dirs_exist_ok=True)
e = html.escape

# 1. every side: the live drawing code (live_hat.Drawer), live turban above, new below
sys.path.insert(0, ROOT + "/gen/tools/hat")
import live_hat  # noqa: E402
dr = live_hat.Drawer.get()
rows = []
for name, folder in (("live turban", ROOT + "/gen/out/hat/turban/views"), ("new turban", ROOT + "/gen/out/hat/turban_v4")):
    key = dr.load(folder)
    for nod in (0, 20):
        tiles = []
        for turn in (0, 45, 90, 135, 180, -90):
            canvas = np.full((300, 340, 3), 150, np.uint8)
            got = dr.draw(key, np.array([170.0, 205.0]), 52.0, live_hat.rotation(turn, nod, 0.0), 0.0, canvas.shape[:2])
            if got is not None:
                pic, x0, y0 = got
                a = pic[:, :, 3:4].astype(np.float32) / 255
                h, w = pic.shape[:2]
                xa, ya = max(x0, 0), max(y0, 0)
                xb, yb = min(x0 + w, canvas.shape[1]), min(y0 + h, canvas.shape[0])
                if xb > xa and yb > ya:
                    p = pic[ya - y0:yb - y0, xa - x0:xb - x0].astype(np.float32)
                    al = a[ya - y0:yb - y0, xa - x0:xb - x0]
                    canvas[ya:yb, xa:xb] = np.clip(p[:, :, :3] + canvas[ya:yb, xa:xb] * (1 - al), 0, 255).astype(np.uint8)
            cv2.putText(canvas, f"{name}, turn {turn}, " + ("eye level" if nod == 0 else "camera below"), (6, 18), 0, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
            tiles.append(canvas)
        rows.append(np.hstack(tiles))
cv2.imwrite(OUT + "/sides.jpg", np.vstack([rows[0], rows[2], rows[1], rows[3]]), [cv2.IMWRITE_JPEG_QUALITY, 88])

# 2. on people: turned frames of the turning test, live | new
r = json.load(open(test + "/results.json"))
tiles = []
for clip in ("lamp_man_turn", "man_suit_side", "woman_head_turn", "man_coat_turn", "man_back_to_front", "turning_dancer"):
    fr = r["clips"][clip]["frames"]["key 14"]
    for want in ("back", "side", "facing"):
        cand = [(i, f) for i, f in enumerate(fr) if f.get("bin") == want and f.get("hat") and f.get("head")]
        if not cand:
            continue
        i, f = cand[len(cand) // 2]
        cap = cv2.VideoCapture(f"{test}/{clip}.mp4")
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, im = cap.read()
        if not ok:
            continue
        hx, hy = f["hat"][0] * 432 / 576, f["hat"][1] * 768 / 1024
        s = max(f["hat"][2] * 432 / 576 * 1.1, 70)
        crops = []
        for k in (1, 2):
            x0, y0 = int(max(hx - s, 0)), int(max(hy - s, 0))
            c = im[y0:int(hy + s), k * 432 + x0:k * 432 + int(min(hx + s, 432))]
            crops.append(cv2.resize(c, (240, 240)))
        t = np.hstack(crops)
        cv2.rectangle(t, (0, 0), (480, 18), (0, 0, 0), -1)
        cv2.putText(t, f"{clip} {f['t']:.1f} s, {want}: live | new", (4, 13), 0, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
        break
n = len(tiles) - len(tiles) % 2
cv2.imwrite(OUT + "/people.jpg", np.vstack([np.hstack(tiles[k:k + 2]) for k in range(0, n, 2)]), [cv2.IMWRITE_JPEG_QUALITY, 88])

# 3. numbers
Q = [("t_off", "off the head (sideways, % of head width)"), ("t_shake", "shakes (%)"), ("t_size", "size jumps (%)"),
     ("t_size_err", "size against the facing view (%)"), ("t_height_err", "height against the facing view (%)"),
     ("t_miss", "missing (%)")]
head = "".join(f"<th>{e(t)}</th>" for _, t in Q)
trs = []
for b in ("facing", "half-turned", "side", "back", "all"):
    for k, name in enumerate(r["table"]):
        v = r["table"][name][b]
        trs.append(f"<tr{' class=first' if k == 0 else ''}><th>{e(b) if k == 0 else ''}</th><td class=key>{e(name)}</td><td>{v['frames']}</td>"
                   + "".join(f"<td>{'' if v.get(q) is None else f'{v[q]:.2f}'}</td>" for q, _ in Q) + "</tr>")
fit = []
for line in open(metrics_log):
    m = re.match(r"\s*(live|new)\s+(\S+): n\s+(\d+)\s+hair showing ([\d.]+)\s+overhang ([\d.]+)\s+band (-?[\d.]+)", line)
    if m:
        fit.append(m.groups())
clips = sorted({f[1] for f in fit}, key=lambda c: [f[1] for f in fit].index(c))
fit_rows = ""
for c in clips:
    lv = next(f for f in fit if f[0] == "live" and f[1] == c)
    nw = next(f for f in fit if f[0] == "new" and f[1] == c)
    fit_rows += (f"<tr><td class=key>{e(c)}</td><td>{lv[2]}</td><td>{lv[3]}</td><td>{nw[3]}</td><td>{lv[4]}</td><td>{nw[4]}</td>"
                 f"<td>{-float(lv[5]):.2f}</td><td>{-float(nw[5]):.2f}</td></tr>")
steady_html = ""
if steady:
    shutil.copytree(steady, OUT + "/test_steady", dirs_exist_ok=True)
    rs = json.load(open(steady + "/results.json"))
    ks = next(iter(rs["table"]))
    srows = []
    for b in ("facing", "half-turned", "side", "back", "all"):
        for k, (name, tab) in enumerate((("key 14 (live turban)", r["table"]["key 14"]), ("new turban", r["table"]["key 14 new turban"]),
                                         ("new turban, steady placement", rs["table"][ks]))):
            v = tab[b]
            srows.append(f"<tr{' class=first' if k == 0 else ''}><th>{e(b) if k == 0 else ''}</th><td class=key>{e(name)}</td>"
                         + "".join(f"<td>{'' if v.get(q) is None else f'{v[q]:.2f}'}</td>" for q, _ in Q) + "</tr>")
    # around the moments the face is found or lost, on the frames where both drew a turban
    pairs = {}
    for q in ("t_shake", "t_size"):
        near, far = [], []
        for clip in r["clips"]:
            fa, fb = r["clips"][clip]["frames"]["key 14"], rs["clips"][clip]["frames"][ks]
            fs = [f.get("face_seen") for f in fb]
            for i in range(min(len(fa), len(fb))):
                if fa[i].get(q) is None or fb[i].get(q) is None:
                    continue
                sw = any(fs[j] is not None and fs[j - 1] is not None and fs[j] != fs[j - 1] for j in range(max(i - 2, 1), min(i + 3, len(fb))))
                (near if sw else far).append((fa[i][q], fb[i][q]))
        pairs[q] = (np.mean(near, 0), len(near), np.mean(far, 0), len(far))
    steady_html = f"""<h2>Task 9: a steadier placement when the face comes and goes</h2>
<p>The new turban with its folder's option "steady": when the face is lost (from the side, from behind) the head-and-hair
mask, the ears or the shoulders take over without a jump (what they differ from the face is learnt while it is seen and
carried on), the size changes slowly, a person never seen facing gets the size of their head mask, and a big face may
nod further (a head tilted far back).</p>
<div class=wide><table><tr><th>turn</th><th>turban</th>{head}</tr>{''.join(srows)}</table></div>
<p>Within 2 frames of the face being found or lost (the frames where both drew a turban): turban shakes
{pairs['t_shake'][0][0]:.2f} (key 14) -> {pairs['t_shake'][0][1]:.2f}, size jumps {pairs['t_size'][0][0]:.2f} -> {pairs['t_size'][0][1]:.2f};
elsewhere shakes {pairs['t_shake'][2][0]:.2f} -> {pairs['t_shake'][2][1]:.2f}, size jumps {pairs['t_size'][2][0]:.2f} -> {pairs['t_size'][2][1]:.2f}.
<a href="test_steady/">The turning test of the steady placement (videos)</a></p>"""
page = f"""<!DOCTYPE html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Turban from every side, steadier (tasks 8 and 9)</title><style>
body{{font:15px/1.45 system-ui,sans-serif;margin:16px;background:#111;color:#eee;max-width:1500px}} h1{{font-size:22px}}
h2{{font-size:18px;margin-top:28px}} table{{border-collapse:collapse;margin:8px 0}} td,th{{border:1px solid #444;padding:3px 7px;text-align:right}}
th{{background:#222}} td.key{{text-align:left}} tr.first td,tr.first th{{border-top:2px solid #999}} .wide{{overflow-x:auto}}
img{{max-width:100%}} a{{color:#7cc4ff}} .note{{color:#aaa}}
</style></head><body>
<h1>The turban from every side: carved from the turning video (task 8, 2026-12-12)</h1>
<p>Not live yet: the new keys come in task 10. The live turban's sides and back were guessed by TRELLIS from one front
photo (boxy; from behind it even showed the stone of the front). The new one's shape is carved from the turban's
outline in 24 frames of the turning video (every 15°) and coloured from the frames that see each spot best; its
front still shows the product photo itself. 93% of the carved size (see the fit below).</p>
<h2>Every side (the live drawing code)</h2><img src="sides.jpg" alt="live and new turban from every side">
<h2>On people (turning test, key 14 with each turban)</h2><img src="people.jpg" alt="live and new turban on people">
<h2>Turning test: the turban against the real head</h2>
<p class=note>Lower is better. "Size/height against the facing view" compare each view with the same person facing the
camera; a round turban really is wider from behind and covers the back of the head lower, so these two rise from
behind for the new one without it being wrong.</p>
<div class=wide><table><tr><th>turn</th><th>turban</th><th>frames</th>{head}</tr>{''.join(trs)}</table></div>
<p><a href="test/">The full turning test (videos: camera, key 14 with the live turban, with the new turban)</a></p>
<h2>Fit on 6 frontal test clips (eye distances)</h2>
<div class=wide><table><tr><th>clip</th><th>frames</th><th>hair showing, live</th><th>new</th><th>beyond the head, live</th><th>new</th>
<th>band above the eyes, live</th><th>new (photo: 0.78)</th></tr>{fit_rows}</table></div>
<p>Drawing time per frame: 0.34 ms (live) and 0.36 ms (new). The new model has 37 thousand corners (live: 99 thousand).</p>
{steady_html}
</body></html>"""
open(OUT + "/index.html", "w").write(page)
print("wrote", OUT + "/index.html")
