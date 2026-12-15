"""downloads the picked photos: python fetch.py <from> <to>"""
import json, sys, os, concurrent.futures as cf, urllib.request, time
D = "/home/user/projects/VTON-advanced/data/train_people/"
L = json.load(open(D + "meta/picked.json"))[int(sys.argv[1]):int(sys.argv[2])]
def get(o):
    p = f"{D}raw/{o['id']}.jpg"
    if os.path.exists(p) and os.path.getsize(p) > 5000: return 1
    u = f"https://open-images-dataset.s3.amazonaws.com/{o['part']}/{o['id']}.jpg"
    for k in range(3):
        try:
            b = urllib.request.urlopen(u, timeout=30).read()
            if len(b) > 5000:
                open(p + ".part", "wb").write(b); os.replace(p + ".part", p); return 1
        except Exception: time.sleep(1 + k)
    return 0
t = time.time()
with cf.ThreadPoolExecutor(24) as ex: r = list(ex.map(get, L))
print(sum(r), "of", len(L), "photos in", round(time.time() - t), "s")
