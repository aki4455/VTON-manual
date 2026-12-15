"""More training people seen from the side and from behind (the turning plan, task 2): finds free Mixkit clips of people
who turn, walk away or stand sideways, and downloads them. Never a test clip: every Mixkit id found under
data/test_people (its folders, clips.json, turns.json) is left out, and so is every id within NEAR of one (Mixkit numbers
the clips of one shoot one after the other: 41478-41492 are the same man in the same coat as the test clip 41472).

    python ai_people_video_fetch.py find   [--pages 2]   -> video/candidates.json  (search words; most are close-ups)
    python ai_people_video_fetch.py browse               -> video/listing.json     (every clip of the people categories:
                                                            id, title, preview picture; restartable)
    (ai_people_video_screen.py: which clips show one whole standing person -> video/screen.json)
    python ai_people_video_fetch.py fetch  [--from candidates|screen] [--max 260]
                                         -> data/train_people/video/raw/mixkit_<id>.mp4, clips.json (restartable)
clips.json: per clip its id, title, length, licence ("Mixkit Stock Video Free License" or "... Restricted License":
personal and educational use) and how it was found. The pictures are then cut by ai_people_video_crops.py.
The site is read gently: one page at a time, with a pause after each."""
import argparse, glob, json, os, re, sys, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "train_people", "video")
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"}
# search words: people turning, walking away, seen from behind or from the side, posing, dancing
WORDS = ["turning-around", "turn", "spinning", "twirl", "walking-away", "back-view", "rear-view", "from-behind",
         "woman-walking", "man-walking", "walking", "side-view", "profile", "standing", "looking-at-the-view",
         "looking-out-the-window", "fashion", "model", "posing", "catwalk", "runway", "outfit", "dress", "suit",
         "dance", "dancer", "dancing", "hip-hop", "ballet", "yoga", "stretching", "workout", "fitness", "hiking",
         "city-walk", "street", "shopping", "tourist", "museum", "art-gallery", "office", "businessman", "businesswoman",
         "street-style", "jacket", "coat", "traditional-dress", "costume", "musician", "guitarist", "singer", "photographer",
         "worker", "chef", "waiter", "nurse", "doctor", "teacher"]
# titles about children, close-ups, objects or places without a whole person
NOT = re.compile(r"\b(little|kid|kids|child|children|baby|babies|boy|boys|girl|girls|toddler|teen|teenager|teenagers|"
                 r"school|schoolgirl|schoolboy|daughter|son|family|mother|father|newborn|close|closeup|close-up|hand|hands|"
                 r"face|faces|eye|eyes|lips|mouth|feet|foot|legs|fingers|food|drink|coffee|cup|car|cars|drone|aerial|"
                 r"landscape|sky|sunset|sea|ocean|forest|tree|trees|flower|flowers|animal|dog|cat|horse|bird|city-skyline|"
                 r"timelapse|time-lapse|silhouette|shadow|crowd|group|friends|couple|team|people|audience|portrait-of-a-baby)\b")


# the people categories and their pages on 2026-12-10 (the last page is read from page 1 again)
CATS = {"people": 90, "woman": 209, "man": 167, "dance": 58, "fashion": 45, "lifestyle": 53, "sport": 65}
# titles that rule a clip out before its preview is looked at: children (all of them: also "girl", which may be a young
# woman), close-ups, several people, sitting or lying, vehicles, screens, water
KIDS = re.compile(r"\b(little|kid|kids|child|children|childhood|baby|babies|boy|boys|girl|girls|toddler|toddlers|teen|teens|"
                  r"teenage|teenager|teenagers|school|schoolgirl|schoolboy|daughter|daughters|son|sons|family|newborn|"
                  r"student|students|pupil|pupils|youth|kindergarten|playground|mom|mother|dad|father|grandchild)\b")
SKIP = re.compile(r"\b(close|closeup|portrait|face|faces|eye|eyes|lips|mouth|hand|hands|finger|fingers|feet|foot|legs|"
                  r"detail|details|macro|crowd|group|friends|couple|couples|team|people|audience|men|women|dancers|players|"
                  r"workers|colleagues|coworkers|partners|together|two|three|four|sitting|sits|seated|lying|lies|bed|sofa|"
                  r"couch|chair|car|driving|driver|bike|bicycle|cycling|cyclist|riding|rides|swimming|swims|pool|"
                  r"underwater|motorcycle|skateboard|skateboarding|skating|desk|laptop|phone|cellphone|smartphone|"
                  r"computer|tablet|meeting|reading|writing|typing|eating|drinking|cooking|kitchen|guitar|piano|drums|"
                  r"selfie|tv|gaming|bath|bathtub|shower|sleeping|sleeps|massage|kiss|kissing|hug|hugging|drone|aerial|"
                  r"timelapse|silhouette|shadow|shadows|surfing|surfer|boat|kayak)\b")
# titles that make a clip more useful: the person turns, walks away, is seen from behind or the side, or dances
TURNS = re.compile(r"\b(turn|turns|turning|spin|spins|spinning|twirl|twirls|twirling|rotate|rotates|rotating|back|behind|"
                   r"rear|away|profile|side|walk|walks|walking|catwalk|runway|dance|dances|dancing|dancer|pose|poses|"
                   r"posing|model|modeling|outfit|dress|suit|coat|jacket|costume)\b")


def get(url, tries=3):
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
        except Exception:
            time.sleep(2 + 2 * k)
    return None


NEAR = 80


def is_test(i, ids):
    """Whether Mixkit clip i is a test clip or may come from the same shoot as one."""
    return any(abs(int(i) - int(t)) <= NEAR for t in ids)


def test_ids():
    """Every Mixkit id the tests use."""
    T = os.path.join(ROOT, "data", "test_people")
    ids = {m for p in glob.glob(os.path.join(T, "**", "*"), recursive=True) for m in re.findall(r"mixkit_(\d+)", os.path.basename(p))}
    for f in ("clips.json", "turns.json"):
        p = os.path.join(T, f)
        if os.path.isfile(p):
            ids |= {m for c in json.load(open(p)) for m in re.findall(r"mixkit_(\d+)", c["file"])}
    return ids


def find(pages):
    skip, found = test_ids(), {}
    for w in WORDS:
        for page in range(1, pages + 1):
            url = f"https://mixkit.co/free-stock-video/discover/{w}/" + (f"?page={page}" if page > 1 else "")
            body = get(url)
            time.sleep(0.3)  # (gently)
            if body is None:
                continue
            for slug in sorted(set(re.findall(r"free-stock-video/([a-z0-9-]+-(\d{2,6}))/", body.decode("utf-8", "ignore")))):
                name, i = slug
                title = name[:-len(i) - 1].replace("-", " ")
                if is_test(i, skip) or NOT.search(title):
                    continue
                found.setdefault(i, dict(id=i, slug=name, title=title, words=[]))["words"].append(w)
        print(w, "->", len(found), "clips so far", flush=True)
    os.makedirs(D, exist_ok=True)
    json.dump(sorted(found.values(), key=lambda o: -len(o["words"])), open(os.path.join(D, "candidates.json"), "w"), indent=0)
    print(len(found), "candidate clips (test clips left out:", len(skip), "ids)")


def browse(cats):
    """Every clip of the people categories: listing.json {id: {id, slug, title, thumb, cats}} and the pages read."""
    path = os.path.join(D, "listing.json")
    L = json.load(open(path)) if os.path.isfile(path) else {"clips": {}, "pages": []}
    done = set(L["pages"])
    for cat in cats:
        last = CATS.get(cat, 1)
        page = 1
        while page <= last:
            key = f"{cat}:{page}"
            if key in done:
                page += 1
                continue
            body = get(f"https://mixkit.co/free-stock-video/{cat}/" + (f"?page={page}" if page > 1 else ""))
            time.sleep(0.4)  # (gently)
            if body is None:
                print("no page", key, flush=True)
                page += 1
                continue
            html = body.decode("utf-8", "ignore")
            if page == 1:
                last = max([int(x) for x in re.findall(r"\?page=(\d+)", html)] + [1])
            thumbs = {i: f"https://assets.mixkit.co/videos/{i}/{i}-thumb-360-{n}.jpg"
                      for i, n in re.findall(r"assets\.mixkit\.co/videos/(\d+)/\d+-thumb-360-(\d+)\.jpg", html)}
            for name, i in sorted(set(re.findall(r"free-stock-video/([a-z0-9-]+-(\d{2,6}))/", html))):
                o = L["clips"].setdefault(i, dict(id=i, slug=name, title=name[:-len(i) - 1].replace("-", " "), cats=[]))
                o["thumb"] = thumbs.get(i, o.get("thumb") or f"https://assets.mixkit.co/videos/{i}/{i}-thumb-360-0.jpg")
                if cat not in o["cats"]:
                    o["cats"].append(cat)
            L["pages"].append(key)
            done.add(key)
            json.dump(L, open(path + ".part", "w"))
            os.replace(path + ".part", path)
            if page % 20 == 0 or page == last:
                print(cat, page, "of", last, "->", len(L["clips"]), "clips", flush=True)
            page += 1
    print("browse finished:", len(L["clips"]), "clips", flush=True)


def fetch(most, source="candidates"):
    if source == "screen":  # (ai_people_video_screen.py: the clips whose preview shows one whole standing person)
        S = json.load(open(os.path.join(D, "screen.json")))
        cands = sorted([o for o in S.values() if o.get("ok")], key=lambda o: -o["rank"])[:most]
    else:
        cands = json.load(open(os.path.join(D, "candidates.json")))[:most]
    skip = test_ids()
    os.makedirs(os.path.join(D, "raw"), exist_ok=True)
    path = os.path.join(D, "clips.json")
    clips = {c["id"]: c for c in json.load(open(path))} if os.path.isfile(path) else {}
    for o in cands:
        if is_test(o["id"], skip):
            continue
        f = os.path.join(D, "raw", f"mixkit_{o['id']}.mp4")
        if o["id"] in clips and os.path.isfile(f):
            continue
        page = get(f"https://mixkit.co/free-stock-video/{o['slug']}/")
        time.sleep(0.3)
        if page is None:
            print("no page", o["id"], flush=True)
            continue
        page = page.decode("utf-8", "ignore")
        url = re.search(r'"contentUrl":"([^"]+)"', page)
        if not url:
            print("no video", o["id"], flush=True)
            continue
        lic = re.search(r"Mixkit [A-Za-z ]*License", page)
        dur = re.search(r'"duration":"PT(\d+)M(\d+)S"', page)
        if not os.path.isfile(f):
            body = get(url.group(1))
            if body is None or len(body) < 100000:
                print("download failed", o["id"], flush=True)
                continue
            open(f + ".part", "wb").write(body)
            os.replace(f + ".part", f)
        clips[o["id"]] = dict(o, licence=lic.group(0) if lic else "?", seconds=int(dur.group(1)) * 60 + int(dur.group(2)) if dur else None)
        json.dump(list(clips.values()), open(path, "w"), indent=0)
        print(o["id"], clips[o["id"]]["licence"], clips[o["id"]]["seconds"], "s", o["title"][:60], flush=True)
    print(len(clips), "clips downloaded")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["find", "browse", "fetch"])
    ap.add_argument("--pages", type=int, default=2)
    ap.add_argument("--max", type=int, default=260)
    ap.add_argument("--from", dest="source", default="candidates", choices=["candidates", "screen"])
    ap.add_argument("--cats", default=",".join(CATS))
    a = ap.parse_args()
    if a.what == "find":
        find(a.pages)
    elif a.what == "browse":
        browse(a.cats.split(","))
    else:
        fetch(a.max, a.source)
