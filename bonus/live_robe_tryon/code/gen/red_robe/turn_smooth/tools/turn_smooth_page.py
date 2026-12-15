"""Task 7's page: gen/pages/turn_smooth/index.html (the turning test's numbers per turn group, the elbows before and
after, the front check on the 26 everyday clips, links to the full turning test with its videos).

    ~/miniconda3/envs/rtv/bin/python turn_smooth_page.py <front check folder> <elbows.jpg> <turning test folder> [...]

The turning test folders (turn_test.py's output) are copied to gen/pages/turn_smooth/test1/, test2/, ...; the table
takes every version from the last folder that has it."""
import html, json, os, shutil, sys

P = "/home/user/projects/VTON-advanced"
OUT = P + "/gen/pages/turn_smooth"
front, elbows = (os.path.abspath(a) for a in sys.argv[1:3])
tests = [os.path.abspath(a) for a in sys.argv[3:]]
os.makedirs(OUT, exist_ok=True)
r = dict(table={})
links = []
for k, test in enumerate(tests, 1):
    shutil.copytree(test, f"{OUT}/test{k}", dirs_exist_ok=True)
    t = json.load(open(test + "/results.json"))
    r["table"].update(t["table"])
    links.append(f"<li><a href='test{k}/'>run {k}: {', '.join(html.escape(n) for n in t['table'])}</a></li>")
shutil.copy(elbows, OUT + "/elbows.jpg")
fc = json.load(open(front + "/summary.json")) if os.path.isfile(front + "/summary.json") else None
e = html.escape
COLS = [("jump", "pattern jumps", ""), ("double", "pattern doubled", ""), ("stretch", "sleeve stretched", "%"),
        ("holes", "body not covered", "%"), ("own", "own clothes seen", "%"), ("edge", "robe edge shakes", "%")]
BINS = ["facing", "half-turned", "side", "back", "all"]
rows = []
for b in BINS:
    for k, name in enumerate(r["table"]):
        v = r["table"][name][b]
        best = {q: min(r["table"][n][b][q] for n in r["table"] if r["table"][n][b].get(q) is not None) for q, _, _ in COLS}
        cells = "".join(f"<td{' class=best' if v.get(q) is not None and abs(v[q] - best[q]) < 1e-9 else ''}>"
                        f"{'' if v.get(q) is None else f'{v[q]:.2f}'}</td>" for q, _, _ in COLS)
        rows.append(f"<tr{' class=first' if k == 0 else ''}><th>{e(b) if k == 0 else ''}</th><td class=key>{e(name)}</td>"
                    f"<td>{v['frames']}</td>{cells}</tr>")
head = "".join(f"<th>{e(t)}{(' (' + u + ')') if u else ''}</th>" for _, t, u in COLS)
front_html = ""
if fc:
    items = "".join(f"<tr><td class=key>{e(g['name'])}</td><td>{g['frames']}</td><td>{g['mean']:.3f}</td><td>{g['any']:.1f}</td>"
                    f"<td>{g['max']:.2f}</td></tr>" for g in fc["groups"])
    front_html = f"""<h2>The front: the 26 everyday clips</h2>
<p>The new 48 views with and without the task 7 options, frame by frame on the same frames: how much of the robe changed
(pixels that differ by more than 8 of 255).</p>
<div class=wide><table><tr><th>frames</th><th>count</th><th>robe changed, mean (%)</th><th>frames with a change over 0.1% (%)</th><th>largest change (%)</th></tr>{items}</table></div>
<p>Time per frame (placing, painting, network; both versions on the same frames, one after the other):
without the options {fc['time_a']:.1f} ms, with them {fc['time_b']:.1f} ms (median).</p>"""
page = f"""<!DOCTYPE html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Smooth turning (task 7)</title><style>
body{{font:15px/1.45 system-ui,sans-serif;margin:16px;background:#111;color:#eee;max-width:1400px}} h1{{font-size:22px}}
h2{{font-size:18px;margin-top:28px}} table{{border-collapse:collapse;margin:8px 0}} td,th{{border:1px solid #444;padding:3px 7px;text-align:right}}
th{{background:#222}} td.key{{text-align:left}} td.best{{background:#1f4d2a}} tr.first td,tr.first th{{border-top:2px solid #999}}
.wide{{overflow-x:auto}} img{{max-width:100%}} a{{color:#7cc4ff}} .note{{color:#aaa}}
</style></head><body>
<h1>Smooth turning: no pattern jumps or doubling, sleeves without stretched stripes (task 7, 2026-12-11)</h1>
<p>Not live yet: the new keys come in task 10. Three changes in the live robe, switched on per picture folder (options.json):</p>
<ul><li><b>Views moved onto each other:</b> when the robe is drawn from two side views at once, each is moved so both
show the same point of the pattern, which then slides from one view's place to the next instead of fading (doubling).</li>
<li><b>Calm view choice:</b> small back-and-forth shakes of the measured turn (under 1.5°) no longer move the mixing of the views.</li>
<li><b>Bent elbows:</b> the lilac sleeve of a strongly bent arm is drawn as two straight pieces that overlap at the elbow,
instead of one ribbon twisted round it (that stretched the picture 2–3 times into a bright blob).</li></ul>
<h2>Turning test (10 clips of people who turn; key 14's network and turban in all four)</h2>
<p><b>Lower is better.</b> Green: the best in the group. "key 14" is the live key as it is; "+ task 7": the same pictures with the
three changes; "new 48 views": task 6's pictures.</p>
<div class=wide><table><tr><th>turn</th><th>version</th><th>frames</th>{head}</tr>{''.join(rows)}</table></div>
<p>The full turning test runs (all columns, every clip's video with the camera and the versions side by side, worst
moments). Run 1 has the first try of the views' morph (before it was limited to where the flow is sure); the task 7
rows above come from run 2.</p><ul>{''.join(links)}</ul>
<h2>Bent elbows: before and after</h2>
<p>Top: key 14 as live now; bottom: with the task 7 sleeve fix (the same frames of the turning test).</p>
<img src="elbows.jpg" alt="elbows before and after">
{front_html}
</body></html>"""
open(OUT + "/index.html", "w").write(page)
print("wrote", OUT + "/index.html")
