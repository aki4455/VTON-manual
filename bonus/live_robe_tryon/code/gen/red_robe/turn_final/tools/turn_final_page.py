"""Task 10's page: keys 15 and 16 (the turning plan's final keys) against keys 13 and 14.

    ~/miniconda3/envs/rtv/bin/python gen/red_robe/turn_final/tools/turn_final_page.py

Reads gen/out/key8/f2_red_robe_turn*/ (pick.txt, turn_eval.json, build.txt) and gen/pages/turn_final/ (turn_test/,
cmp26/: what train_final.sh made). Writes gen/pages/turn_final/index.html. Parts not made yet are left out."""
import html
import json
import os
import re

G = "/home/user/projects/VTON-advanced/gen"
OUT = G + "/pages/turn_final"
PAIRS = [("key 13", "new red", "red_robe_turn", "red_robe_video2"), ("key 14", "new deep red", "red_robe_turn_deep", "red_robe_video2_deep")]
BINS = ["facing", "half-turned", "side", "back", "all"]
TURN_Q = [("holes", "body not covered (%)"), ("own", "own clothes seen (%)"), ("jump", "pattern jumps"),
          ("double", "pattern doubled"), ("stretch", "sleeve stretched (%)"), ("t_shake", "turban shakes (%)"),
          ("t_size", "turban size jumps (%)"), ("t_off", "turban off the head (%)"), ("t_miss", "turban missing (%)")]
CMP_Q = [("holes", "blurred wall where the robe does not cover (%)"), ("holes_worst10", "the same, worst tenth (%)"),
         ("side_holes", "the same at the sides, turned people (%)"), ("own", "own clothes still seen (%)"),
         ("steady", "robe size change within 0.2 s (%)"), ("folds", "fold contrast of the red cloth (%)"),
         ("L", "brightness L* of the red cloth"), ("C", "colourfulness of the red cloth")]
LOWER = {"holes", "own", "jump", "double", "stretch", "t_shake", "t_size", "t_off", "t_miss", "holes_worst10", "side_holes", "steady"}
NEUTRAL = {"L", "C"}
e = html.escape


def cell(v, ref=None, key=""):
    if v is None or v != v:
        return "<td>-</td>"
    s = f"{v:.2f}"
    if ref is None or ref != ref or ref == 0:
        return f"<td>{s}</td>"
    d = (v - ref) / abs(ref) * 100
    good = d < 0 if key in LOWER else d > 0
    colour = "#aaa" if key in NEUTRAL or abs(d) <= 2 else "#6c6" if good else "#e66"
    return f"<td>{s} <span style='color:{colour}'>({d:+.0f}%)</span></td>"


def engine_ms(path):
    try:
        m = re.findall(r"engine: ([\d.]+) ms per frame", open(path, errors="replace").read())
        return float(m[-1]) if m else None
    except OSError:
        return None


parts = []
# the networks
rows = []
for old, new, look, oldlook in PAIRS:
    run = f"{G}/out/key8/f2_{look}"
    try:
        pick = open(run + "/pick.txt").read().strip()
    except OSError:
        continue
    ms_new, ms_old = engine_ms(run + "/build.txt"), engine_ms(f"{G}/out/key8/g_{oldlook}/build.txt")
    rows.append(f"<tr><td class=key>{e(new)}</td><td class=key>{e(pick)}</td><td>{'-' if ms_new is None else f'{ms_new:.2f}'}</td>"
                f"<td>{'-' if ms_old is None else f'{ms_old:.2f}'}</td></tr>")
if rows:
    parts.append("<h2>The networks</h2><p>Each trained 2000 steps on from task 4's network (people seen from the side and "
                 "back shown more often) on the new pictures; the kept step that does best on the held-out turned people "
                 "(overlap with the teacher's robe), facing ones not worse.</p><div class=wide><table><tr><th>key</th><th>picked step</th>"
                 "<th>engine ms per frame</th><th>key 13/14's</th></tr>" + "".join(rows) + "</table></div>")
# the turning test
tt = OUT + "/turn_test/results.json"
if os.path.isfile(tt):
    r = json.load(open(tt))["table"]
    head = "".join(f"<th>{e(t)}</th>" for _, t in TURN_Q)
    rows = []
    for b in BINS:
        for k, (old, new, _, _) in enumerate(PAIRS):
            for j, name in enumerate((old, new)):
                v, ref = r[name][b], (None if j == 0 else r[old][b])
                first = k == 0 and j == 0
                rows.append(f"<tr{' class=first' if first else ''}><th>{e(b) if first else ''}</th><td class=key>{e(name)}</td><td>{v['frames']}</td>"
                            + "".join(cell(v.get(q), None if ref is None else ref.get(q), q) for q, _ in TURN_Q) + "</tr>")
    parts.append("<h2>Turning test (10 clips of people who turn)</h2><p>Lower is better; in brackets: against the old key "
                 "of the same red.</p><div class=wide><table><tr><th>turn</th><th>key</th><th>frames</th>" + head + "</tr>"
                 + "".join(rows) + "</table></div><p><a href='turn_test/'>The full test: videos of every clip</a></p>")
# the 26 clips
cm = OUT + "/cmp26/results.json"
if os.path.isfile(cm):
    m = json.load(open(cm))["mean"]
    head = "".join(f"<th>{e(t)}</th>" for _, t in CMP_Q)
    rows = []
    for old, new, _, _ in PAIRS:
        for j, name in enumerate((old, new)):
            v = m[name]
            rows.append(f"<tr{' class=first' if j == 0 else ''}><td class=key>{e(name)}</td>"
                        + "".join(cell(v.get(q), None if j == 0 else m[old].get(q), q) for q, _ in CMP_Q) + "</tr>")
    parts.append("<h2>The 26 everyday test clips (mostly facing the camera)</h2><p>Lower is better except fold contrast "
                 "(higher: deeper folds) and the colour (neither way).</p><div class=wide><table><tr><th>key</th>" + head + "</tr>"
                 + "".join(rows) + "</table></div><p><a href='cmp26/'>Pictures of the worst frames</a></p>")
page = f"""<!DOCTYPE html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Keys 15 and 16 (task 10)</title><style>
body{{font:15px/1.45 system-ui,sans-serif;margin:16px;background:#111;color:#eee;max-width:1500px}} h1{{font-size:22px}}
h2{{font-size:18px;margin-top:28px}} table{{border-collapse:collapse;margin:8px 0}} td,th{{border:1px solid #444;padding:3px 7px;text-align:right}}
th{{background:#222}} td.key{{text-align:left}} tr.first td,tr.first th{{border-top:2px solid #999}} .wide{{overflow-x:auto}} a{{color:#7cc4ff}}
</style></head><body>
<h1>Keys 15 and 16: the turning plan's final keys against keys 13 and 14 (task 10, 2026-12-12)</h1>
<p>Key 15 (red, like key 13) and key 16 (deep red, like key 14) bring together the turning plan: training with people
seen from the side and back (tasks 2-4), 48 side and back pictures (task 6), smoother turning and bent elbows (task 7,
<a href="../turn_smooth/">page</a>), the turban carved from the turning video and placed steadier (tasks 8-9,
<a href="../turban_v4/">page</a>), and networks trained on the new pictures (task 10). Keys 13 and 14 stay, to compare.</p>
{''.join(parts) or '<p>Training still running.</p>'}
</body></html>"""
os.makedirs(OUT, exist_ok=True)
open(OUT + "/index.html", "w").write(page)
print("wrote", OUT + "/index.html")
