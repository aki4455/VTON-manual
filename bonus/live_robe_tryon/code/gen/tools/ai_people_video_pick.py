"""The last check of the video people (the turning plan, task 2), and their move into the training people.

    cd gen && ~/miniconda3/envs/fashn/bin/python -u tools/ai_people_video_pick.py [--write]
reads  data/train_people/video/done/*.json and crops/ (ai_people_video_crops.py), the test clips (data/test_people:
       clips.json, turns.json)
writes data/train_people/video/pick.json (every picture: kept or why not, and the numbers below) and the page
       gen/pages/video_people/ (pages server: http://127.0.0.1:8780/video_people/);
       with --write also data/train_people/crops/<id>.jpg and data/train_people/crops_video.jsonl (the teacher,
       ai_teacher.py, and ai_prep.py read every crops_*.jsonl: from then on these people are training people).

Left out:
- blurred or dark: sharpness (ai_people_video_crops.py's) under SHARP_MIN;
- children: clips whose title speaks of children are never downloaded (ai_people_video_fetch.KIDS), and every picture is
  looked at by eye: video/by_eye.json {"clips": {id: why}, "pictures": {id: why}} lists what was left out so. CLIP's
  child prompts (openai/clip-vit-large-patch14, as ai_people_clip.py) only order that look (most child-like first, shown
  on the page): on these clips they also give 0.96 to grown-up dancers and to people seen from behind;
- a statue, or a person hard to see (a silhouette, laser or stage light, a dark room), or seen through a fence: by eye too
  (by_eye.json). CLIP's statue / painting / cartoon prompts are shown, but they also give 0.9 to a woman painting a wall
  and 0.5 to dancers at a barre in daylight;
- like a test clip: the whole clip goes if CLIP finds one of its pictures more alike than TEST_MAX to a frame of a test
  clip (the ids within NEAR of a test clip's are left out before downloading already: ai_people_video_fetch.is_test).
  A like theme alone gives up to about 0.92 (1012, a woman in a white dress walking away on a rocky beach at dusk, and
  the test clip 1112, another woman in a bikini on a sunny beach); the closest pairs are looked at by eye;
- one person or shoot again: pictures of other clips that CLIP finds alike (above SAME) make a group (the same model of
  the same shoot, in other clips); a group keeps at most GROUP_MAX pictures.
Numbers for the variety of people: CLIP's man or woman, indoors or outdoors, slim or heavier."""
import argparse, collections, glob, html, json, os, random, shutil, sys

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TP = os.path.join(ROOT, "data", "train_people")
D = os.path.join(TP, "video")
T = os.path.join(ROOT, "data", "test_people")
PAGE = os.path.join(ROOT, "gen", "pages", "video_people")
SHARP_MIN, TEST_MAX, SAME, GROUP_MAX = 250, 0.95, 0.93, 12
CHILD = ["a photo of a child", "a photo of a little boy", "a photo of a little girl", "a photo of a baby", "a photo of a kid",
         "a photo of a teenage boy", "a photo of a teenage girl"]
ADULT = ["a photo of an adult", "a photo of a man", "a photo of a woman", "a photo of an old person",
         "a photo of a young adult woman", "a photo of a young adult man"]
THING = ["a photo of a statue", "a photo of a sculpture", "a photo of a mannequin", "a painting of a person", "a cartoon"]
REAL = ["a photo of a person", "a photo of a man", "a photo of a woman"]
PAIRS = {"man": ("a photo of a man", "a photo of a woman"), "indoors": ("a photo taken indoors", "a photo taken outdoors"),
         "heavier": ("a photo of an overweight person", "a photo of a slim person")}
BINS = (("half-turned", 30, 60), ("side", 60, 120), ("back", 120, 181))


def bin_of(a):
    return next((n for n, lo, hi in BINS if lo <= a < hi), "facing")


class Clip:
    def __init__(self):
        name = "openai/clip-vit-large-patch14"
        self.m = CLIPModel.from_pretrained(name, use_safetensors=True).eval().cuda().half()
        self.pr = CLIPProcessor.from_pretrained(name)

    @torch.no_grad()
    def text(self, prompts):
        t = self.m.get_text_features(**self.pr(text=prompts, return_tensors="pt", padding=True).to("cuda"))
        t = getattr(t, "pooler_output", t)
        return (t / t.norm(dim=-1, keepdim=True)).float()

    @torch.no_grad()
    def images(self, ims):
        out = []
        for a in range(0, len(ims), 64):
            x = self.pr(images=ims[a:a + 64], return_tensors="pt")["pixel_values"].cuda().half()
            f = self.m.get_image_features(pixel_values=x)
            f = getattr(f, "pooler_output", f)
            out.append((f / f.norm(dim=-1, keepdim=True)).float())
        return torch.cat(out)


def share(f, t, first):
    """Each picture's probability for the first `first` prompts of t (softmax over all of t, CLIP's scale 100)."""
    p = (100 * f @ t.T).softmax(-1)
    return p[:, :first].sum(-1).cpu().numpy()


def test_features(C):
    """CLIP features of every test clip's frames, every 0.5 s within the part the tests use: the portrait window the
    tests cut (its "box"), else three tall windows (left, middle, right), and the whole frame."""
    out, names = [], []
    for f in ("clips.json", "turns.json"):
        p = os.path.join(T, f)
        if not os.path.isfile(p):
            continue
        for c in json.load(open(p)):
            cap = cv2.VideoCapture(os.path.join(T, c["file"]))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            a, b = c.get("start") or 0, c.get("end")
            ims, at, k, step = [], [], 0, max(int(round(fps / 2)), 1)
            while cap.grab():
                k += 1
                t = (k - 1) / fps
                if t < a or (b is not None and t > b) or (k - 1) % step:
                    continue
                ok, im = cap.retrieve()
                if not ok:
                    break
                h, w = im.shape[:2]
                rgb = Image.fromarray(im[..., ::-1])
                n0 = len(ims)
                ims.append(rgb.resize((w * 448 // h, 448), Image.BILINEAR))
                if c.get("box"):
                    x, y, bw, bh = c["box"]
                    ims.append(rgb.crop((x, y, x + bw, y + bh)).resize((252, 448), Image.BILINEAR))
                else:
                    ww = min(w, int(h * 9 / 16))
                    for x in (0, (w - ww) // 2, w - ww):
                        ims.append(rgb.crop((x, 0, x + ww, h)).resize((252, 448), Image.BILINEAR))
                at += [f"{c['file']}@{t:.1f}"] * (len(ims) - n0)
            cap.release()
            if ims:
                out.append(C.images(ims))
                names += at
    return torch.cat(out), names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(4)
    rows = [r for f in sorted(glob.glob(os.path.join(D, "done", "*.json"))) for r in json.load(open(f))["rows"]]
    print(len(rows), "pictures from", len({r["clip"] for r in rows}), "clips", flush=True)
    C = Clip()
    ims = [Image.open(os.path.join(D, "crops", r["id"] + ".jpg")).convert("RGB") for r in rows]
    f = C.images(ims)
    child = share(f, C.text(CHILD + ADULT), len(CHILD))
    thing = share(f, C.text(THING + REAL), len(THING))
    pairs = {k: share(f, C.text(list(v)), 1) for k, v in PAIRS.items()}
    g, names = test_features(C)
    print(len(g), "test pictures", flush=True)
    like, nearest = (f @ g.T).max(1)
    like, nearest = like.cpu().numpy(), nearest.cpu().numpy()
    same = (f @ f.T).cpu().numpy()
    why = {}
    eye = json.load(open(os.path.join(D, "by_eye.json"))) if os.path.isfile(os.path.join(D, "by_eye.json")) else {}
    test_clip = {}
    for k, r in enumerate(rows):
        r.update(child=round(float(child[k]), 3), thing=round(float(thing[k]), 3), test_like=round(float(like[k]), 3),
                 test_near=names[int(nearest[k])], **{k2: round(float(v[k]), 3) for k2, v in pairs.items()})
        if r["test_like"] > TEST_MAX:
            test_clip[r["clip"]] = f"like the test clip {r['test_near']}"
    for k, r in enumerate(rows):
        if r["clip"] in eye.get("clips", {}):
            why[r["id"]] = "by eye: " + eye["clips"][r["clip"]]
        elif r["id"] in eye.get("pictures", {}):
            why[r["id"]] = "by eye: " + eye["pictures"][r["id"]]
        elif r["clip"] in test_clip:
            why[r["id"]] = test_clip[r["clip"]]
        elif r["sharp"] < SHARP_MIN:
            why[r["id"]] = "blurred or dark"
    # groups: alike pictures of other clips (one model of one shoot in several clips)
    parent = list(range(len(rows)))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    ok = [k for k, r in enumerate(rows) if r["id"] not in why]
    for x in ok:
        for y in ok:
            if y > x and rows[x]["clip"] != rows[y]["clip"] and same[x, y] > SAME:
                parent[root(x)] = root(y)
    groups = collections.defaultdict(list)
    for x in ok:
        groups[root(x)].append(x)
    for n, (gk, members) in enumerate(sorted(groups.items(), key=lambda v: -len(v[1]))):
        clips = {rows[x]["clip"] for x in members}
        for x in members:
            rows[x]["group"] = n if len(clips) > 1 else None
        if len(members) > GROUP_MAX:
            keep = set(random.Random(n).sample(members, GROUP_MAX))
            for x in members:
                if x not in keep:
                    why[rows[x]["id"]] = "the same person again (other clips)"
    kept = [r for r in rows if r["id"] not in why]
    # ---- numbers
    bins = collections.Counter(bin_of(r["angle"]) for r in kept)
    per_clip = collections.Counter(r["clip"] for r in kept)
    report = dict(pictures=len(rows), kept=len(kept), clips=len(per_clip), bins=dict(bins),
                  left_out=dict(collections.Counter(why.values())), most_per_clip=max(per_clip.values()) if per_clip else 0,
                  groups_over_clips=len({r["group"] for r in kept if r.get("group") is not None}),
                  men=round(float(np.mean([r["man"] > 0.5 for r in kept])), 3) if kept else 0,
                  indoors=round(float(np.mean([r["indoors"] > 0.5 for r in kept])), 3) if kept else 0,
                  heavier=round(float(np.mean([r["heavier"] > 0.5 for r in kept])), 3) if kept else 0,
                  closest_to_a_test_clip=round(float(max(r["test_like"] for r in rows)), 3) if rows else 0)
    print(json.dumps(report, indent=1), flush=True)
    json.dump(dict(report=report, rows=rows, why=why), open(os.path.join(D, "pick.json"), "w"), indent=0)
    # ---- the page
    os.makedirs(os.path.join(PAGE, "t"), exist_ok=True)
    for r, im in zip(rows, ims):
        p = os.path.join(PAGE, "t", r["id"] + ".jpg")
        if not os.path.isfile(p):
            im.resize((144, 256), Image.LANCZOS).save(p, quality=85)

    def tile(r):
        tip = html.escape(f"{r['title']} | clip {r['clip']} at {r['t']} s | turn {r['angle']:.0f} | sharp {r['sharp']:.0f} | "
                          f"CLIP child {r['child']:.2f} | statue {r['thing']:.2f} | like test clip {r['test_near']} {r['test_like']:.2f}"
                          + (f" | group {r['group']}" if r.get("group") is not None else ""))
        note = f"<b>{html.escape(why[r['id']])}</b>" if r["id"] in why else f"{r['angle']:.0f}°"
        return f'<figure title="{tip}"><img src="t/{r["id"]}.jpg" loading="lazy"><figcaption>{r["clip"]} {note}</figcaption></figure>'

    parts = []
    for name, lo, hi in BINS:
        these = sorted([r for r in kept if lo <= r["angle"] < hi], key=lambda r: (r["clip"], r["t"]))
        parts.append(f"<h2>{name} ({lo}-{hi - 1 if hi < 181 else 180}°): {len(these)}</h2><div class=g>" + "".join(map(tile, these)) + "</div>")
    out = sorted([r for r in rows if r["id"] in why], key=lambda r: (why[r["id"]], r["clip"]))
    parts.append(f"<h2>Left out: {len(out)}</h2><div class=g>" + "".join(map(tile, out)) + "</div>")
    head = (f"<p>{len(kept)} pictures of {len(per_clip)} clips (at most {report['most_per_clip']} of one clip); half-turned "
            f"{bins.get('half-turned', 0)}, side {bins.get('side', 0)}, back {bins.get('back', 0)}. Men {report['men']:.0%}, "
            f"indoors {report['indoors']:.0%}, heavier build {report['heavier']:.0%} (CLIP's guesses). Left out: "
            + ", ".join(f"{k} {v}" for k, v in report["left_out"].items()) + ". Hold the mouse over a picture for its clip, "
            "time and numbers.</p>")
    page = ("<!doctype html><meta charset=utf-8><title>Training people from videos</title><style>body{background:#111;color:#ddd;"
            "font:14px sans-serif;margin:16px}.g{display:flex;flex-wrap:wrap;gap:6px}figure{margin:0;width:144px}"
            "img{width:144px;height:256px;display:block}figcaption{font-size:11px;color:#aaa}b{color:#f88}</style>"
            "<h1>Training people from videos (turning plan, task 2)</h1>" + head + "".join(parts))
    open(os.path.join(PAGE, "index.html"), "w").write(page)
    print("page", os.path.join(PAGE, "index.html"), flush=True)
    if a.write:
        ids = {r["id"] for r in kept}
        for p in glob.glob(os.path.join(TP, "crops", "mx*.jpg")):  # (pictures of an earlier --write that are left out now)
            if os.path.basename(p)[:-4] not in ids:
                os.remove(p)
        with open(os.path.join(TP, "crops_video.jsonl.part"), "w") as fh:
            for r in kept:
                shutil.copyfile(os.path.join(D, "crops", r["id"] + ".jpg"), os.path.join(TP, "crops", r["id"] + ".jpg"))
                fh.write(json.dumps(r) + "\n")
        os.replace(os.path.join(TP, "crops_video.jsonl.part"), os.path.join(TP, "crops_video.jsonl"))
        print("written:", len(kept), "pictures into data/train_people/crops and crops_video.jsonl", flush=True)


if __name__ == "__main__":
    sys.exit(main())
