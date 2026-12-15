"""Adds the red robe + turban garment (key robe8h, live_hat.py) to a live_server.py. python hat_patch.py <live_server.py>"""
import sys

p = sys.argv[1]
s = open(p).read()
if '"robe8h"' in s:
    sys.exit("already there: " + p)


def once(old, new):
    global s
    assert s.count(old) == 1, "not found once: " + old[:70]
    s = s.replace(old, new)


once('''    ("robe8", "red robe (AI)", "red_robe", "puppet"),
''', '''    ("robe8", "red robe (AI)", "red_robe", "puppet"),
    # The same with the robe's headdress (the turban): a 3D model of it (TRELLIS, made from the robe's photo; its front is
    # the photo itself) drawn on the head every frame (live_hat.py; assets/hats/<name>/hat3d.npz from hat_views.py).
    ("robe8h", "red robe + turban (AI)", "red_robe", "puppet"),
''')
a = s.index('AI_GARMENTS = {"robe8"}')
b = s.index("\n", a)
s = s[:a] + s[a:b].replace('AI_GARMENTS = {"robe8"}', 'AI_GARMENTS = {"robe8", "robe8h"}') + '''
HATS = {"robe8h": "turban"}  # garments with a headdress: its folder in assets/hats (live_hat.py)''' + s[b:]
if '_at = [k for k, c in enumerate(CATALOG) if c[0] == "robe8"][0] + 1' in s:  # (the other AI garments after it)
    once('_at = [k for k, c in enumerate(CATALOG) if c[0] == "robe8"][0] + 1',
         '_at = max(k for k, c in enumerate(CATALOG) if c[0] in ("robe8", "robe8h")) + 1')
a = s.index('        if kind == "puppet":\n            if key in AI_GARMENTS')
once('''        if kind == "puppet":
            if key in AI_GARMENTS''', '''        if kind == "puppet":
            if key in HATS and not os.path.isfile(os.path.join(ROOT, "assets", "hats", HATS[key], "hat3d.npz")):
                log.warning("skipping %s: assets/hats/%s/hat3d.npz not found", key, HATS[key])
            elif key in AI_GARMENTS''')
once('''            puppet = kind(self.puppet_folder[key], body, self.parser, FRAME_W, FRAME_H''', '''            if key in HATS:
                import live_hat

                kind = live_hat.make(kind, os.path.join(ROOT, "assets", "hats", HATS[key]))
            puppet = kind(self.puppet_folder[key], body, self.parser, FRAME_W, FRAME_H''')
open(p, "w").write(s)
print("patched", p)
