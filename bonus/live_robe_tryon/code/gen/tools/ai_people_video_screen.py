"""Which Mixkit clips are worth downloading for the turning plan's training people (task 2): their preview picture must show
one whole standing person (shoulders, hips and a knee seen, the person at least 45% of the picture's height). Most clips
of the people categories are close-ups, several people, or nobody; their titles rule out some first (children, close-ups,
several people, sitting, vehicles: ai_people_video_fetch.KIDS and SKIP).

    ~/miniconda3/envs/rtv/bin/python -u ai_people_video_screen.py      (restartable; after ai_people_video_fetch.py browse)
reads  data/train_people/video/listing.json; the preview pictures go to video/thumbs/<id>.jpg
writes video/screen.json {id: {id, slug, title, ok, why, share, angle, rank}}; then
       ai_people_video_fetch.py fetch --from screen --max <n> downloads the best ranked: titles about turning, walking
       away or dancing first, then previews of a turned person, then a larger person."""
import json, os, re, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "train_people", "video")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "RTV"))
from ai_people_video_fetch import KIDS, SKIP, TURNS, UA, is_test, test_ids  # noqa: E402


PAGE_LOCK = threading.Lock()


def load(url, tries):
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30).read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            time.sleep(2 + 2 * k)
        except Exception:
            time.sleep(2 + 2 * k)
    return None


def thumb(o):
    """The clip's preview picture. The newest clips (ids above about 99,000) keep it at an address of its own, named only
    on the clip's page: that page is read then (one page at a time, gently)."""
    p = os.path.join(D, "thumbs", o["id"] + ".jpg")
    if not os.path.isfile(p):
        b = load(o["thumb"], 3)
        if b is None:
            with PAGE_LOCK:
                page = load(f"https://mixkit.co/free-stock-video/{o['slug']}/", 3)
                time.sleep(0.4)
            m = re.search(r'"thumbnailUrl":"([^"]+)"', page.decode("utf-8", "ignore")) if page else None
            b = load(m.group(1), 3) if m else None
        if b is not None:
            open(p + ".part", "wb").write(b)
            os.replace(p + ".part", p)
        time.sleep(0.1)  # (gently)
    return cv2.imread(p) if os.path.isfile(p) else None


def main():
    os.chdir(os.path.join(ROOT, "RTV"))
    import live_pose
    import live_puppet
    from ai_people_video_crops import angle_of, main_person
    from ai_people_video_detect import Finder

    os.makedirs(os.path.join(D, "thumbs"), exist_ok=True)
    L = json.load(open(os.path.join(D, "listing.json")))["clips"]
    path = os.path.join(D, "screen.json")
    S = json.load(open(path)) if os.path.isfile(path) else {}
    S = {k: v for k, v in S.items() if v["why"] != "no preview"}  # (looked for again)
    have = {f[7:-4] for f in os.listdir(os.path.join(D, "raw"))}
    tests = test_ids()
    finder, pose = Finder(), live_pose.Pose()
    t0, n = time.time(), 0
    todo = []
    for i, o in sorted(L.items(), key=lambda v: int(v[0])):
        if i in S or i in have or is_test(i, tests):
            continue
        r = dict(id=i, slug=o["slug"], title=o["title"], ok=False, why="", share=0.0, angle=None, rank=0.0)
        if KIDS.search(o["title"]):
            r["why"] = "title: children"
            S[i] = r
        elif SKIP.search(o["title"]):
            r["why"] = "title: " + SKIP.search(o["title"]).group(0)
            S[i] = r
        else:
            todo.append((o, r))
    print(len(todo), "previews to look at", flush=True)
    pool = ThreadPoolExecutor(4)  # (the previews come from the site's picture server, four at a time)
    for a in range(0, len(todo), 64):
        part = todo[a:a + 64]
        for (o, r), im in zip(part, pool.map(lambda v: thumb(v[0]), part)):
            i = o["id"]
            if im is None:
                r["why"] = "no preview"
            else:
                h, w = im.shape[:2]
                m, why = main_person(finder(im), w, h)
                if m is None:
                    r["why"] = why
                else:
                    pose.reset()
                    pts = pose(im, tuple(m[:4]))
                    s = pts.score if pts is not None else np.zeros(133)
                    r["share"] = round(float((m[3] - m[1]) / h), 2)
                    if min(s[5], s[6]) < 0.45 or min(s[11], s[12]) < 0.35:
                        r["why"] = "no shoulders or hips"
                    elif max(s[13], s[14]) < 0.5:
                        r["why"] = "no knee"
                    elif r["share"] < 0.45:
                        r["why"] = "person small"
                    else:
                        t = live_puppet.points_turn(pts)
                        r["angle"] = None if t is None else round(angle_of(t), 1)
                        r["ok"] = True
                        r["rank"] = round(2 * min(len(TURNS.findall(o["title"])), 2) + 1.5 * ((r["angle"] or 0) >= 45) + r["share"], 2)
            S[i] = r
            n += 1
        json.dump(S, open(path + ".part", "w"))
        os.replace(path + ".part", path)
        ok = sum(v["ok"] for v in S.values())
        print(n, "previews looked at,", ok, "ok of", len(S), round(time.time() - t0), "s", flush=True)
    json.dump(S, open(path + ".part", "w"))
    os.replace(path + ".part", path)
    print("screen finished:", sum(v["ok"] for v in S.values()), "ok of", len(S), flush=True)


if __name__ == "__main__":
    main()
