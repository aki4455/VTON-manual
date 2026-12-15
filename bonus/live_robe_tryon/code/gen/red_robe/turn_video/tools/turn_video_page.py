"""The page of the turning plan's task 5: the new AI video of the robe with the turban, a slow full turn with stops,
in two passes (arms a little apart, arms down).

    ~/miniconda3/envs/rtv/bin/python gen/red_robe/turn_video/tools/turn_video_page.py

Reads gen/red_robe/turn_video/ (passes/<pass>/: frames, video, control, pieces/*/done.json; stills/; start/) and
writes gen/pages/turn_video/ (index.html, videos, pictures, numbers.json). Pages server:
http://127.0.0.1:8780/turn_video/
"""
import html
import json
import os
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
TV = os.path.dirname(HERE)
G = os.path.normpath(os.path.join(TV, "..", ".."))
OUT = os.path.join(G, "pages", "turn_video")
sys.path.insert(0, HERE)
import clip_check as cc  # noqa: E402

PASSES = [("apart", "arms a little apart"), ("down", "arms down")]
STILLS = {"apart": [("front", "start/start.png"), ("left side", "stills/left90.png"), ("back", "stills/back180.png"),
                    ("right side", "stills/right270.png")],
          "down": [("front", "stills/down/front_down.png"), ("left side", "stills/down/left90_down.png"),
                   ("back", "stills/down/back180_down.png"), ("right side", "stills/down/right270_down.png")]}


def ff(*a):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *a], check=True)


def seams(pdir, piece=124, after=16):
    """Each join of two pieces, on her: the change from frame to frame at the join without the fade (the piece before's
    last frame against the new piece's second), and with it (the largest change in the frames after the join); and
    the usual change while she stands still (the frames of the same stops before the join)."""
    tj = json.load(open(os.path.join(pdir, "control", "turn.json")))
    frames_dir = os.path.join(pdir, "frames")
    files = sorted(f for f in os.listdir(frames_dir) if f.endswith(".png"))
    still = cc.stops_of(np.array(tj["turn"]), np.array(tj["arms_down"]))
    img = lambda i: cc.load(os.path.join(frames_dir, files[i]))
    fixed = lambda k, j: cc.load(os.path.join(pdir, "pieces", f"p{k:02d}", "fixed", f"{j:04d}.png"))
    out, normal = [], []
    step = piece - 1
    for n, j in enumerate(range(step, len(files) - 1, step)):
        a = img(j)
        zone = cc.wall_zone(*a.shape[:2])
        m = cc.person_mask(a, cc.fit_wall(a, zone))
        diff = lambda x, y: float(np.abs(x - y)[m].mean())
        raw = diff(fixed(n + 1, 2), fixed(n, piece))
        steps = [diff(img(i), img(i - 1)) for i in range(j + 1, min(len(files), j + 1 + after)) if still[i]]
        out.append(dict(frames=[j, j + 1], turn=tj["turn"][j], without_fade=round(raw, 2),
                        largest_after=round(max(steps), 2) if steps else None))
        normal += [diff(img(i), img(i - 1)) for i in range(j - 12, j) if still[i] and still[i - 1]]
    return out, round(float(np.median(normal)), 2) if normal else None


def whole_check(pdir):
    """clip_check.py on the whole joined video (made again when the frames are newer)."""
    out, frames = os.path.join(pdir, "check"), os.path.join(pdir, "frames")
    cj = os.path.join(out, "check.json")
    if not os.path.exists(cj) or os.path.getmtime(cj) < os.path.getmtime(frames):
        subprocess.run([sys.executable, os.path.join(HERE, "clip_check.py"), frames, os.path.join(pdir, "control", "turn.json"),
                        out], check=True, stdout=subprocess.DEVNULL)
    return json.load(open(cj))


SIDE = {0: "front", 90: "left side", 180: "back", 270: "right side", 360: "front"}


def sheet(frames_dir, turn_json, out, every=30):
    tj = json.load(open(turn_json))
    files = sorted(f for f in os.listdir(frames_dir) if f.endswith(".png"))
    turn = np.array(tj["turn"])
    pick = []
    for target in range(0, 361, every):   # the frame nearest to every 30 degrees (the middle of a stop if it is one)
        near = np.nonzero(np.abs(turn - target) < 1e-6)[0]
        pick.append(int(near[len(near) // 2]) if len(near) else int(np.argmin(np.abs(turn - target))))
    tw, th = 160, 230
    im = Image.new("RGB", (tw * len(pick), th + 18), "white")
    d = ImageDraw.Draw(im)
    for k, i in enumerate(pick):
        f = Image.open(os.path.join(frames_dir, files[i])).convert("RGB").crop((216, 150, 616, 980)).resize((tw, th))
        im.paste(f, (k * tw, 18))
        d.text((k * tw + 3, 3), f"{tj['turn'][i]:.0f} deg (#{i})", fill="black")
    im.save(out, quality=88)


def main():
    os.makedirs(OUT, exist_ok=True)
    numbers = {}
    h = ["<!doctype html><meta charset=utf-8><title>Task 5: AI video of the robe and turban, slow turn with stops</title>",
         "<style>body{font-family:sans-serif;max-width:1150px;margin:20px auto;line-height:1.45}table{border-collapse:collapse;"
         "margin:8px 0}td,th{border:1px solid #bbb;padding:3px 7px;font-size:14px}th{background:#eee}.bad{color:#b00}"
         "img{max-width:100%}video{max-width:100%}.row{display:flex;gap:12px;flex-wrap:wrap}.small{font-size:13px;color:#444}</style>",
         "<h1>Task 5: a new AI video of the robe with the turban: a slow turn with stops</h1>",
         "<p>Made with MiniMax H3 on the team's server, piece by piece (5 s each). She turns slowly to her right and stops "
         "facing the camera, with her left side, her back and her right side to the camera. Two passes: arms a little apart "
         "and arms down. The video follows a stick-figure video that we drew, so the planned turn of every frame is "
         "known (<code>passes/&lt;pass&gt;/control/turn.json</code>). At the stops it is exact; between them the video "
         "keeps its own pace (measured below).</p>"]
    for name, words in PASSES:
        pdir = os.path.join(TV, "passes", name)
        video = os.path.join(pdir, f"{name}.mp4")
        if not os.path.exists(video):
            h.append(f"<h2>Pass: {words}</h2><p>not finished yet</p>")
            continue
        shutil.copy(video, os.path.join(OUT, f"{name}.mp4"))
        both = os.path.join(OUT, f"{name}_with_pose.mp4")
        ff("-i", video, "-i", os.path.join(pdir, "control", "pose.mp4"), "-filter_complex",
           "[0:v]scale=416:512[a];[1:v]scale=416:512[b];[a][b]hstack", "-c:v", "libx264", "-crf", "18",
           "-pix_fmt", "yuv420p", both)
        sheet(os.path.join(pdir, "frames"), os.path.join(pdir, "control", "turn.json"), os.path.join(OUT, f"{name}_sheet.jpg"))
        sm, normal = seams(pdir)
        pieces = []
        for k in range(4):
            dj = os.path.join(pdir, "pieces", f"p{k:02d}", "done.json")
            if os.path.exists(dj):
                d = json.load(open(dj))
                d["rejected"] = sorted(x for x in os.listdir(os.path.dirname(dj)) if x.startswith("rejected_"))
                pieces.append(d)
        numbers[name] = dict(seams=sm, usual_change_in_a_stop=normal, pieces=[
            dict(frames=p["frames"], seed=p["seed"], rejected=p["rejected"], stops=p["summary"]["stops"],
                 turban_colour_diff=p["summary"]["turban_colour_diff"], turban_vs_start=p["summary"].get("turban_vs_start"),
                 warp=p["summary"]["warp_error"],
                 light=p["summary"]["light"]) for p in pieces])
        h.append(f"<h2>Pass: {words}</h2>")
        h.append(f"<div class=row><div><video src='{name}.mp4' controls loop muted width=416></video><br>"
                 f"<span class=small>the video ({json.load(open(os.path.join(pdir, 'control', 'turn.json')))['frames']} frames, "
                 f"24 per second)</span></div><div><video src='{name}_with_pose.mp4' controls loop muted width=640></video>"
                 f"<br><span class=small>the same, next to the stick figure it follows</span></div></div>")
        h.append(f"<p><img src='{name}_sheet.jpg'></p>")
        h.append("<table><tr><th>piece</th><th>frames</th><th>turn</th><th>made with seed</th><th>made again</th>"
                 "<th>stops: change while still (0-255)</th><th>stops: sideways (px)</th><th>stops: height change</th>"
                 "<th>turban colour change (Lab, 0-100)</th><th>turban against the start picture (Lab)</th>"
                 "<th>pattern change while turning (0-255)</th></tr>")
        for k, p in enumerate(pieces):
            st = p["summary"]["stops"]
            tj = json.load(open(os.path.join(pdir, "control", "turn.json")))
            h.append(f"<tr><td>{k + 1}</td><td>{p['frames'][0]}-{p['frames'][1]}</td>"
                     f"<td>{tj['turn'][p['frames'][0]]:.0f} &rarr; {tj['turn'][p['frames'][1]]:.0f}</td><td>{p['seed']}</td>"
                     f"<td>{len(p['rejected'])}</td>"
                     f"<td>{' / '.join(str(s['still_mean']) for s in st)}</td>"
                     f"<td>{' / '.join(str(s['centre_range_px']) for s in st)}</td>"
                     f"<td>{' / '.join(str(s['height_range_pct']) + '%' for s in st)}</td>"
                     f"<td>{p['summary']['turban_colour_diff']['max']}</td>"
                     f"<td>{(p['summary'].get('turban_vs_start') or {}).get('max')}</td>"
                     f"<td>{p['summary']['warp_error']['mean']}</td></tr>")
        h.append("</table>")
        h.append("<p class=small>Turban colour change: how far the turban's green moves from what the pinned frames "
                 "around it show (the ends of the stops, blended by the turn between them); limit 5. Against the start "
                 "picture: only shown; from the side and the back the turban looks different from the front view.</p>")
        wc = whole_check(pdir)
        hs = np.array([r["height"] for r in wc["frames"]], float)
        jump = float(np.max(np.abs(np.diff(hs)) / hs[:-1]) * 100)
        numbers[name]["whole"] = dict(stops=wc["summary"]["stops"], largest_height_jump_pct=round(jump, 2),
                                      turban_colour_diff=wc["summary"]["turban_colour_diff"],
                                      warp=wc["summary"]["warp_error"], face=wc["summary"]["face"])
        h.append("<p>The whole video, stop by stop (checked again after joining):</p><table><tr><th>stop</th><th>frames</th>"
                 "<th>turban top (row; start picture 224)</th><th>hem (row; start picture 927)</th>"
                 "<th>height against the start picture (turban top to hem)</th><th>height change in the stop</th>"
                 "<th>sideways (px)</th><th>change while still (0-255)</th><th>face against the start picture</th></tr>"
                 + "".join(f"<tr><td>{SIDE.get(round(st['turn']), st['turn'])}</td><td>{st['frames'][0]}-{st['frames'][1]}</td>"
                           f"<td>{np.mean([wc['frames'][i]['top'] for i in range(st['frames'][0], st['frames'][1] + 1)]):.0f}</td>"
                           f"<td>{np.mean([wc['frames'][i]['bottom'] for i in range(st['frames'][0], st['frames'][1] + 1)]):.0f}</td>"
                           f"<td>{st['height_vs_start']}</td><td>{st['height_range_pct']}%</td><td>{st['centre_range_px']}</td>"
                           f"<td>{st['still_mean']}</td><td>{st['face_min'] if st['face_min'] is not None else '-'}</td></tr>"
                           for st in wc["summary"]["stops"]) + "</table>")
        h.append("<p class=small>From the side the hem line sits up to 19 px higher (the skirt seen from the side; "
                 "from the front its lowest edge is the part over her feet), so 'height' reads about 0.97 at the side "
                 "stops. The turban's top stays on the same row from every side: she does not change size.</p>")
        h.append(f"<p>The largest change of her height from one frame to the next in the whole video: {jump:.2f}% "
                 f"(a jump in size would show here). The turban's colour change over the whole video: at most "
                 f"{wc['summary']['turban_colour_diff']['max']} (limit 5).</p>")
        ts = os.path.join(pdir, "turn_seen.json")
        if os.path.exists(ts):
            t = json.load(open(ts))["summary"]
            numbers[name]["turn_seen"] = t
            q = t["at_quarter_middles"]
            h.append(f"<p><b>Does she turn as planned?</b> Measured from the width of her shoulders (DWPose; tools/turn_seen.py) "
                     f"where that width tells the turn well (turn 30-150 and 210-330 degrees, {t['counted']} frames): "
                     f"difference from the plan on average {t['mean_abs']} degrees, at most {t['largest']} (+ = she has "
                     f"turned further than planned). In the middle of each quarter turn: "
                     + ", ".join(f"{k} deg: {'+' if v and v > 0 else ''}{v}" for k, v in q.items() if v is not None)
                     + ". The stops are exact (pinned pictures); between them the video keeps its own pace, so task 6 "
                     "must measure the turn of each frame rather than take it from the plan. (The shoulder measure can "
                     "itself be about 10 degrees off in three-quarter back views, where DWPose sees the robe's broad "
                     "shoulders.)</p>")
        h.append(f"<p>Joins of the pieces (all in the middle of a stop, on her, 0-255): without the fade the join "
                 f"changed {', '.join(str(x['without_fade']) for x in sm)} in one frame (the video model re-draws the "
                 f"fine pattern and makes her about 3% darker in each piece's first frame); with the 12 frames after it "
                 f"faded in (tools/join_seams.py), the largest change from frame to frame after a join is "
                 f"{', '.join(str(x['largest_after']) for x in sm)}; the usual change while she stands still: {normal}.</p>")
        row = []
        for label, rel in STILLS[name]:
            dst = f"still_{name}_{label.replace(' ', '_')}.jpg"
            Image.open(os.path.join(TV, rel)).convert("RGB").crop((160, 120, 672, 1000)).resize((256, 440)).save(
                os.path.join(OUT, dst), quality=90)
            row.append(f"<div><img src='{dst}' width=200><br><span class=small>{label}</span></div>")
        h.append("<p>The pictures every stop is pinned to (first and last frame of the stop):</p><div class=row>"
                 + "".join(row) + "</div>")
    # the same side in both passes: the middle frame of each stop, away from the arms (where the passes differ)
    cross = []
    if all(os.path.exists(os.path.join(TV, "passes", nm, "frames")) for nm, _ in PASSES):
        tj = json.load(open(os.path.join(TV, "passes", "apart", "control", "turn.json")))
        turn = np.array(tj["turn"])
        for angle, mask in ((90, "left90_down_mask.png"), (180, "back180_down_mask.png"), (270, "right270_down_mask.png")):
            idx = np.nonzero(np.abs(turn - angle) < 1e-6)[0]
            i = int(idx[len(idx) // 2])
            a = cc.load(os.path.join(TV, "passes", "apart", "frames", f"{i:04d}.png"))
            b = cc.load(os.path.join(TV, "passes", "down", "frames", f"{i:04d}.png"))
            arms = np.asarray(Image.open(os.path.join(TV, "stills", "down", mask)).convert("L")) > 10
            zone = cc.wall_zone(*a.shape[:2])
            body = cc.person_mask(a, cc.fit_wall(a, zone)) & ~arms
            cross.append(dict(turn=angle, frame=i, change=round(float(np.abs(a - b)[body].mean()), 2)))
        numbers["same_side_both_passes"] = cross
        tiles = []   # the robe of each side in both passes, side by side
        for c in cross:
            for nm, _ in PASSES:
                tiles.append(Image.open(os.path.join(TV, "passes", nm, "frames", f"{c['frame']:04d}.png")).convert("RGB")
                             .crop((256, 300, 576, 940)).resize((240, 480)))
        both_img = Image.new("RGB", (240 * len(tiles) + 20 * (len(cross) - 1), 500), "white")
        dr = ImageDraw.Draw(both_img)
        for k, t in enumerate(tiles):
            x = k * 240 + (k // 2) * 20
            both_img.paste(t, (x, 20))
            dr.text((x + 4, 4), f"{SIDE[cross[k // 2]['turn']]}: {PASSES[k % 2][1]}", fill="black")
        both_img.save(os.path.join(OUT, "same_side.jpg"), quality=90)
        h.append("<h2>The same side in both passes</h2><p>The middle frame of each stop, arms apart against arms down, "
                 "on the robe and her away from the arms (the arms differ on purpose): mean change "
                 + ", ".join(f"{c['turn']} deg: {c['change']}" for c in cross)
                 + " (0-255). That is a little more than the change from frame to frame while she stands still (1.0-1.4): "
                 "each pass re-draws the finest grain, but the pattern's shapes are the same (left: arms apart, right: "
                 "arms down).</p><p><img src='same_side.jpg'></p>")
    # light and folds of the robe's red cloth, against the AI videos of the live keys (the measure of
    # gen/red_robe/depth/tools/flatness.py); the old and the re-made video on the same frames
    import fold_contrast as fc
    new_dir = os.path.join(TV, "..", "depth", "frames_new")
    same = set(os.listdir(new_dir))
    folds = [("old AI video (keys 1-10, flat light)", fc.folder(os.path.join(TV, "..", "minimax", "chain", "frames"),
                                                                  every=3, names=same)),
             ("re-made AI video (keys 11-14, real light)", fc.folder(new_dir, every=3))]
    for nm, words in PASSES:
        if os.path.isdir(os.path.join(TV, "passes", nm, "frames")):
            folds.append((f"new turn video, {words}", fc.folder(os.path.join(TV, "passes", nm, "frames"), every=3)))
    numbers["folds"] = {k: v for k, v in folds}
    h.append("<h2>Light and folds</h2><p>The robe's red cloth: fold contrast (how strongly its brightness goes up and "
             "down over a few pixels, in % of the brightness) and bright/dark (its bright 5% against its dark 5%). The "
             "same measure as for keys 11 and 12.</p><table><tr><th>video</th><th>frames measured</th>"
             "<th>fold contrast</th><th>bright/dark</th></tr>"
             + "".join(f"<tr><td>{k}</td><td>{v['frames']}</td><td>{v['fold_contrast']}%</td><td>{v['bright_dark']}</td></tr>"
                       for k, v in folds) + "</table>")
    # the start picture and the product photo's turban
    Image.open(os.path.join(TV, "inputs", "turban_photo.png")).convert("RGB").resize((300, 300)).save(
        os.path.join(OUT, "turban_product.jpg"), quality=90)
    st = Image.open(os.path.join(TV, "start", "start.png")).convert("RGB")
    st.crop((326, 170, 486, 330)).resize((300, 300)).save(os.path.join(OUT, "turban_start.jpg"), quality=90)
    st.resize((416, 512)).save(os.path.join(OUT, "start.jpg"), quality=90)
    h.append("<h2>The start picture</h2><p>The woman and the robe with real light of keys 11 and 12, with the product "
             "photo's turban put on (Qwen Image edit on the team's server), on a plain grey studio wall.</p>"
             "<div class=row><div><img src='start.jpg' width=300></div><div><img src='turban_product.jpg' width=240>"
             "<br><span class=small>product photo</span></div><div><img src='turban_start.jpg' width=240><br>"
             "<span class=small>start picture</span></div></div>")
    h.append(open(os.path.join(HERE, "page_notes.html")).read() if os.path.exists(os.path.join(HERE, "page_notes.html")) else "")
    open(os.path.join(OUT, "index.html"), "w").write("\n".join(h))
    json.dump(numbers, open(os.path.join(OUT, "numbers.json"), "w"), indent=1)
    print(json.dumps({k: dict(seams=v["seams"], usual=v["usual_change_in_a_stop"]) for k, v in numbers.items()
                      if isinstance(v, dict) and "seams" in v}, indent=1))


if __name__ == "__main__":
    main()
