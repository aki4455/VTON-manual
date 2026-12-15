"""Adds key 10 (robe10, "red robe + turban (AI, 3D)") to a live_server.py that already has the turban (robe8h).
    python3 depth_patch.py <live_server.py>
The garment's code: live_ai.make(..., depth=True) (depth_code_patch.py) and live_shade.py; see README.md here."""
import sys

p = sys.argv[1]
s = open(p).read()
if '"robe10"' in s:
    sys.exit("already there: " + p)
if '"robe8h"' not in s:
    sys.exit("no turban garment (robe8h) in " + p + ": run gen/tools/hat/hat_patch.py first")


def once(old, new):
    global s
    assert s.count(old) == 1, "not found once: " + old[:80]
    s = s.replace(old, new)


once('''    ("robe8h", "red robe + turban (AI)", "red_robe", "puppet"),
''', '''    ("robe8h", "red robe + turban (AI)", "red_robe", "puppet"),
    # The same with 3D light and fixes for side views (live_ai.make(..., depth=True), live_shade.py): the sleeves stay on
    # raised arms, the robe's sides and sleeves are lit as rounded shapes, bare arms the robe does not reach stay, and the
    # "behind a table" guess is off while the person is turned (gen/tools/depth/README.md).
    ("robe10", "red robe + turban (AI, 3D)", "red_robe", "puppet"),
''')
once('AI_GARMENTS = {"robe8", "robe8h"}', 'AI_GARMENTS = {"robe8", "robe8h", "robe10"}')
a = s.index('HATS = {"robe8h": "turban"}')
b = s.index("\n", a)
s = (s[:a] + 'HATS = {"robe8h": "turban", "robe10": "turban"}  # garments with a headdress: its folder in assets/hats (live_hat.py)\n'
     + 'DEPTH_GARMENTS = {"robe10"}  # key 10: 3D light and side-view fixes (live_ai.make(..., depth=True), live_shade.py)' + s[b:])
once('''                kind = live_ai.make(live_puppet.LivePuppet)''', '''                kind = live_ai.make(live_puppet.LivePuppet, depth=key in DEPTH_GARMENTS)''')
old_at = '_at = max(k for k, c in enumerate(CATALOG) if c[0] in ("robe8", "robe8h")) + 1'
if old_at in s:  # (the staging server: other AI garments go after the red robes)
    once(old_at, '_at = max(k for k, c in enumerate(CATALOG) if c[0] in ("robe8", "robe8h", "robe10")) + 1')
open(p, "w").write(s)
print("patched", p)
