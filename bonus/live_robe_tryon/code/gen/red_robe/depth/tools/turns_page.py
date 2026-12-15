"""The turning plan's task 4: the comparison page of the networks trained with the turned people shown more often
(train_turns.sh) against the live keys 13 and 14.

    cd gen && ~/miniconda3/envs/rtv/bin/python red_robe/depth/tools/turns_page.py

Reads gen/out/key8/s_<look>/ (the 12000-step runs: turn_eval.json with every kept step, pick.txt, build.txt, log.txt,
pause.log), gen/out/key8/t_red_robe_video2_deep/ (the first run, 6 h, kept for the record), the live networks'
build.txt, and gen/pages/turns_train/ (turn_test/, turn_test_deep/ (the first run), cmp26/: results.json and videos).
Writes gen/pages/turns_train/index.html (pages server: http://127.0.0.1:8780/turns_train/) and numbers.json. Parts
whose results are not there yet are left out.
"""
import glob
import html
import json
import os
import re

G = "/home/user/projects/VTON-advanced/gen"
OUT = os.path.join(G, "pages", "turns_train")
LOOKS = [("red_robe_video2_deep", "key 14", "deep red"), ("red_robe_video2", "key 13", "red")]
RUNS = [("t_red_robe_video2_deep", "key 14 (deep red): the first run, 6 h"),
        ("s_red_robe_video2_deep", "key 14 (deep red): 12000 steps"), ("s_red_robe_video2", "key 13 (red): 12000 steps")]
BINS = ["facing", "half-turned", "side", "back"]
TURNED = "turned (half-turned, side, back)"
TURN_MEASURES = [("holes", "body not covered (%)"), ("own", "own clothes seen (%)"),
                 ("edge", "robe edge shakes (% of the torso)"), ("jump", "pattern jumps (0-255)"),
                 ("double", "pattern doubled (0-255)")]
CMP_MEASURES = [("holes", "blurred wall where the robe does not cover (%)"), ("holes_worst10", "the same, worst tenth of frames (%)"),
                ("side_holes", "the same at the sides, turned people (%)"), ("own", "own clothes still seen (%)"),
                ("steady", "robe size change within 0.2 s (%)"), ("folds", "fold contrast of the red cloth (%)"),
                ("L", "brightness L* of the red cloth"), ("C", "colourfulness of the red cloth")]
LOWER_IS_BETTER = {"holes", "own", "edge", "jump", "double", "holes_worst10", "side_holes", "steady"}
NEUTRAL = {"L", "C"}  # (how the robe looks: neither way is better)


def esc(s):
    return html.escape(str(s))


def fmt(v):
    return "-" if v is None or v != v else f"{v:.3f}" if abs(v) < 1.5 else f"{v:.2f}"


def cell(v, ref=None, key=""):
    """A number, with its change against ref in % (green when better, red when worse by more than 2%)."""
    if v is None or v != v:
        return "<td>-</td>"
    s = fmt(v)
    if ref is None or ref != ref or ref == 0:
        return f"<td>{s}</td>"
    d = (v - ref) / abs(ref) * 100
    good = d < 0 if key in LOWER_IS_BETTER else d > 0
    colour = "#aaa" if key in NEUTRAL or abs(d) <= 2 else "#6c6" if good else "#e66"
    return f"<td>{s} <span style='color:{colour}'>({d:+.0f}%)</span></td>"


def engine_ms(path):
    try:
        m = re.findall(r"engine: ([\d.]+) ms per frame", open(path, errors="replace").read())
        return float(m[-1]) if m else None
    except OSError:
        return None


def picked(run):
    """The kept step train_turns.sh picked (pick_step.py), and why; (None, "") before the pick."""
    try:
        line = open(os.path.join(G, "out", "key8", run, "pick.txt")).read().strip()
    except OSError:
        return None, ""
    return (line.split(" ", 1) + [""])[:2]


def training_facts(run):
    t = os.path.join(G, "out", "key8", run)
    facts = {}
    try:
        lines = open(os.path.join(t, "log.txt"), errors="replace").read().splitlines()
    except OSError:
        return facts
    for x in lines:
        if " turns: " in x:
            facts["turns"] = x.split("turns: ", 1)[1]
        m = re.search(r"training finished (\d+) ([\d.]+) h", x)
        if m:
            facts["steps"], facts["hours"] = int(m.group(1)), float(m.group(2))
        m = re.search(r"training pictures (\d+)", x)
        if m and "pictures" not in facts:
            facts["pictures"] = int(m.group(1))
    tests = [x for x in lines if re.match(r"\S+ test \d+ ", x)]
    if tests:
        def alpha(x):
            m = re.search(r" alpha ([\d.]+)", x)
            return float(m.group(1)) if m else None
        facts["test_alpha_first"], facts["test_alpha_last"] = alpha(tests[0]), alpha(tests[-1])
        facts["test_alpha_best"] = min(a for a in map(alpha, tests) if a is not None)
    trains = [x for x in lines if re.match(r"\S+ \d+ lr ", x)]
    if trains:
        def alpha_t(x):
            m = re.search(r" alpha ([\d.]+)", x)
            return float(m.group(1)) if m else None
        facts["train_alpha_first"], facts["train_alpha_last"] = alpha_t(trains[0]), alpha_t(trains[-1])
    try:
        facts["pauses"] = sum("paused" in x for x in open(os.path.join(t, "pause.log"), errors="replace"))
    except OSError:
        pass
    facts["picked"] = picked(run)[0]
    return facts


def turn_table(h, tab, key, nk, title):
    """The turning test's means per turn: the live key against a new network."""
    h.append(f"<h3>{esc(title)}</h3><table><tr><th>measure</th>"
             + "".join(f"<th>{b}: live</th><th>{b}: new</th>" for b in BINS + ["all"]) + "</tr>")
    h.append("<tr><td>frames</td>" + "".join(f"<td>{tab[key][b].get('frames', '-')}</td><td></td>" for b in BINS + ["all"]) + "</tr>")
    for m, label in TURN_MEASURES:
        row = f"<tr><td>{esc(label)}</td>"
        for b in BINS + ["all"]:
            a, n = tab[key][b].get(m), tab[nk][b].get(m)
            row += f"<td>{fmt(a)}</td>" + cell(n, a, m)
        h.append(row + "</tr>")
    h.append("</table>")


def main():
    os.makedirs(OUT, exist_ok=True)
    numbers = {}
    h = ["<!doctype html><meta charset=utf-8><title>Task 4: the networks trained with turned people</title>",
         "<style>body{font:15px sans-serif;margin:16px;background:#111;color:#eee;max-width:1500px}"
         "td,th{padding:3px 8px;border-bottom:1px solid #333;text-align:right}th:first-child,td:first-child{text-align:left}"
         "video{max-width:100%;margin:6px 0}a{color:#8cf}h2{margin-top:32px}tr.pick td{font-weight:bold;color:#fd6}</style>",
         "<h1>Keys 13 and 14 trained on with turned people shown more often (turning plan, task 4)</h1>",
         "<p>Both networks continued from the live ones of keys 13 and 14, with the 907 turned people of tasks 2-3 added "
         "and pictures shown by weight of their turn (<code>key8_train.py --turns</code>). Everything else as for key 8. "
         "The first run (6 h, 89,633 steps) learned its training pictures by heart and ended no better than the live "
         "network on the held-out people, so both looks were trained again for 12000 steps (about 50 min) with every "
         "2000th step kept; the kept step with the best outline on the held-out turned people, without the facing ones "
         "worse, was taken (<code>pick_step.py</code>). "
         "Green: better than the live key by more than 2%; red: worse by more than 2%. Test people and clips: never used "
         "for training, never published.</p>"]

    # the trainings
    h.append("<h2>The trainings</h2><table><tr><th>run</th><th>pictures</th><th>steps</th><th>hours of work</th>"
             "<th>pauses for the live try-on</th><th>training loss (alpha): first / last</th>"
             "<th>test loss (alpha, 12 pictures): first / best / last</th><th>step taken</th><th>turns shown</th></tr>")
    for run, label in RUNS:
        f = training_facts(run)
        numbers.setdefault("training", {})[run] = f
        if "steps" not in f:
            continue
        h.append(f"<tr><td>{esc(label)}</td><td>{f.get('pictures', '-')}</td><td>{f.get('steps', '-')}</td>"
                 f"<td>{f.get('hours', '-')}</td><td>{f.get('pauses', '-')}</td><td>{f.get('train_alpha_first', '-')} / "
                 f"{f.get('train_alpha_last', '-')}</td><td>{f.get('test_alpha_first', '-')} / "
                 f"{f.get('test_alpha_best', '-')} / {f.get('test_alpha_last', '-')}</td>"
                 f"<td>{esc(f.get('picked') or ('the last' if run.startswith('t_') else '-'))}</td>"
                 f"<td>{esc(f.get('turns', '-'))}</td></tr>")
    h.append("</table><p>The red look's first 6 h run was stopped at step 4700 when the deep red one's result was "
             "known (gen/out/key8/t_red_robe_video2_stopped).</p>")

    # held-out people per turn
    h.append("<h2>Held-out people: the robe's outline against the teacher's, per turn</h2>"
             "<p>Overlap: 1 = the same outline (higher is better); too much / too little: shares of the teacher's robe "
             "(lower is better). People never trained on (1 in 25 photo people, 1 in 25 video clips); few people from "
             "the side and from behind, so small differences there are not certain. The step was picked on these "
             "same people, so its numbers here are a little flattering; the turning test and the 26 clips below were "
             "not used for the pick. \"Better for\": the share of the people whose overlap is higher with the new "
             "network.</p>")
    for look, key, name in LOOKS:
        p = os.path.join(G, "out", "key8", "s_" + look, "turn_eval.json")
        pick, why = picked("s_" + look)
        if not os.path.isfile(p) or pick is None:
            continue
        e = json.load(open(p))
        nets = e["nets"]
        numbers.setdefault(look, {})["held_out"] = {k: {b: v.get(b) for b in BINS + [TURNED, "all"]} for k, v in nets.items()}
        numbers[look]["picked"] = pick
        h.append(f"<h3>{esc(key)} ({esc(name)}): {e['people']} people; the step taken: {esc(pick)}</h3>"
                 f"<p>{esc(why)}</p><table><tr><th>turn</th><th>people</th>"
                 "<th>overlap, live</th><th>overlap, new</th><th>worst tenth, live</th><th>worst tenth, new</th>"
                 "<th>too much, live / new</th><th>too little, live / new</th><th>new better for / worse for</th></tr>")
        live, new = nets["live"], nets[pick]
        lp, np_ = live["per_person"], new["per_person"]
        for b in BINS + [TURNED, "all"]:
            if b not in live:
                continue
            sel = [k for k, x in enumerate(e["bins"]) if b == "all" or x == b or (b.startswith("turned") and x != "facing")]
            better = sum(np_[k][0] > lp[k][0] + 0.005 for k in sel) / max(len(sel), 1)
            worse = sum(np_[k][0] < lp[k][0] - 0.005 for k in sel) / max(len(sel), 1)
            L, N = live[b], new[b]
            h.append(f"<tr><td>{esc(b)}</td><td>{L['people']}</td><td>{L['overlap']:.3f}</td>"
                     + cell(N["overlap"], L["overlap"], "overlap")
                     + f"<td>{L['worst_tenth']:.3f}</td>" + cell(N["worst_tenth"], L["worst_tenth"], "overlap")
                     + f"<td>{L['too_much']:.3f} / {N['too_much']:.3f}</td><td>{L['too_little']:.3f} / {N['too_little']:.3f}</td>"
                     f"<td>{better:.0%} / {worse:.0%}</td></tr>")
        h.append("</table>")
        h.append("<p>Every kept step (overlap; t90k: the first run's end, 6 h):</p><table><tr><th>network</th>"
                 + "".join(f"<th>{esc(b)}</th>" for b in BINS + ["turned", "all"]) + "</tr>")
        for k, v in nets.items():
            h.append(f"<tr{' class=pick' if k == pick else ''}><td>{esc(k)}{' (taken)' if k == pick else ''}</td>"
                     + "".join(f"<td>{v[b]['overlap']:.3f}</td>" if b in v else "<td>-</td>" for b in BINS + [TURNED, "all"])
                     + "</tr>")
        h.append("</table>")

    # the turning test
    tt = os.path.join(OUT, "turn_test", "results.json")
    if os.path.isfile(tt):
        r = json.load(open(tt))
        tab = r["table"]
        numbers["turn_test"] = tab
        h.append("<h2>The turning test: 10 clips of people who turn (task 1's test)</h2>"
                 "<p>Means over the frames of each turn. Lower is better. The turban is the same in all four. "
                 "<a href='turn_test/index.html'>The turning test's own page</a>: every measure, per clip, the worst "
                 "moments. \"Body not covered\" counts all that the person mask takes in: where it takes in a "
                 "mirror image, a robe drawn on that counts as covering, so look at the videos too.</p>")
        for key in ("key 13", "key 14"):
            if key in tab and key + " turns" in tab:
                turn_table(h, tab, key, key + " turns", f"{key} against {key} turns")
        vids = sorted(glob.glob(os.path.join(OUT, "turn_test", "*.mp4")))
        if vids:
            h.append("<h3>Videos: camera | " + " | ".join(esc(k) for k in r.get("keys", {})) + "</h3>")
            for v in vids:
                h.append(f"<p>{esc(os.path.basename(v)[:-4])}<br><video src='turn_test/{esc(os.path.basename(v))}' "
                         "controls loop muted preload=none></video></p>")
    td = os.path.join(OUT, "turn_test_deep", "results.json")
    if os.path.isfile(td):
        r = json.load(open(td))
        numbers["turn_test_first_run"] = r["table"]
        h.append("<h2>The first run (6 h) on the turning test</h2><p>Key 14 against the deep red network of the first "
                 "run (its engine was then in gen/garments/red_robe_video2_deep/ai_turns, now ai_turns_6h). "
                 "<a href='turn_test_deep/index.html'>Its page with the videos</a>.</p>")
        if "key 14" in r["table"] and "key 14 turns" in r["table"]:
            turn_table(h, r["table"], "key 14", "key 14 turns", "key 14 against the first run")

    # the 26 test clips
    cp = os.path.join(OUT, "cmp26", "results.json")
    if os.path.isfile(cp):
        mean = json.load(open(cp))["mean"]
        numbers["cmp26"] = mean
        h.append("<h2>The 26 test clips (people mostly facing the camera)</h2><p>Means over the clips; the live "
                 "server's steps. Lower is better for all but the fold contrast, brightness and colourfulness, "
                 "which say how the robe looks.</p><table><tr><th>measure</th><th>key 13</th><th>key 13 turns</th>"
                 "<th>key 14</th><th>key 14 turns</th></tr>")
        for m, label in CMP_MEASURES:
            row = f"<tr><td>{esc(label)}</td>"
            for key in ("key 13", "key 14"):
                a, n = mean.get(key, {}).get(m), mean.get(key + " turns", {}).get(m)
                row += f"<td>{fmt(a)}</td>" + cell(n, a, m)
            h.append(row + "</tr>")
        h.append("</table>")
        vids = sorted(glob.glob(os.path.join(OUT, "cmp26", "*.mp4")))
        if vids:
            h.append("<h3>Videos: camera | key 13 | key 13 turns | key 14 | key 14 turns</h3>")
            for v in vids:
                h.append(f"<p>{esc(os.path.basename(v)[:-4])}<br><video src='cmp26/{esc(os.path.basename(v))}' "
                         "controls loop muted preload=none></video></p>")

    # speed
    h.append("<h2>Speed</h2><table><tr><th>look</th><th>network engine, live (ms per frame)</th>"
             "<th>network engine, new (ms per frame)</th></tr>")
    for look, key, name in LOOKS:
        a = engine_ms(os.path.join(G, "out", "key8", "g_" + look, "build.txt"))
        n = engine_ms(os.path.join(G, "out", "key8", "s_" + look, "build.txt"))
        numbers.setdefault(look, {})["engine_ms"] = dict(live=a, new=n)
        h.append(f"<tr><td>{esc(key)} ({esc(name)})</td><td>{a if a is not None else '-'}</td><td>{n if n is not None else '-'}</td></tr>")
    h.append("</table><p>The same network shape, so the same work per frame; the build measures it on the GPU.</p>")
    open(os.path.join(OUT, "index.html"), "w").write("\n".join(h))
    json.dump(numbers, open(os.path.join(OUT, "numbers.json"), "w"), indent=1)
    print("written:", os.path.join(OUT, "index.html"))


if __name__ == "__main__":
    main()
