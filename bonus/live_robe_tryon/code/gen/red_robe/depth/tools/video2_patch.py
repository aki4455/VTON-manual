"""Adds key 11 (robe11) and key 12 (robe12) to a live_server.py: key 10 (red robe + turban, AI, 3D) with pictures that have
depth (assets/puppets/red_robe_video2: side and back pictures cut from the new AI video, deeper folds everywhere), and
the same with a deeper red (assets/puppets/red_robe_video2_deep). If they are there already, their lines are renewed.
In the staging copy (gen/out/garments/live_next, which looks up each AI garment's network by its pictures' folder),
--staging also lets the red_robe_* folders use the red robe's network (assets/ai_robe), in live_server.py and live_ai.py.
    python3 video2_patch.py <folder with live_server.py> [--staging]"""
import os
import re
import sys

folder = sys.argv[1]
staging = "--staging" in sys.argv[2:]
path = os.path.join(folder, "live_server.py")
s = open(path).read()
BLOCK = '''    # The same with pictures that have depth (gen/red_robe/depth/README.md): the side and back pictures are cut from a new
    # AI video with real light and folds (its starting pictures re-lit with Qwen Image 2.1, its clips made with MiniMax
    # H3 along the old video's outlines), and the velvet's folds are deeper on all pictures (front_folds.py).
    ("robe11", "red robe + turban (AI, 3D, folds)", "red_robe_video2", "puppet"),
    # The same with a deeper red velvet: darker, less bright red, like the robe in the new video (make_palette.py).
    ("robe12", "red robe + turban (AI, 3D, folds, deep red)", "red_robe_video2_deep", "puppet"),
'''
line = '    ("robe10", "red robe + turban (AI, 3D)", "red_robe", "puppet"),\n'
assert s.count(line) == 1, "robe10's line not found"
if '"robe11"' in s:  # renew the lines (between robe10's line and the next garment's)
    old = re.search(re.escape(line) + r'((?:    #[^\n]*\n)*    \("robe11"[^\n]*\n(?:    #[^\n]*\n)*    \("robe12"[^\n]*\n)', s)
    assert old, "robe11/robe12 lines not found after robe10's"
    s = s.replace(old.group(1), BLOCK)
    done = "renewed"
else:
    s = s.replace(line, line + BLOCK)
    done = "added"
for old, new in (('AI_GARMENTS = {"robe8", "robe8h", "robe10"}', 'AI_GARMENTS = {"robe8", "robe8h", "robe10", "robe11", "robe12"}'),
                 ('HATS = {"robe8h": "turban", "robe10": "turban"}',
                  'HATS = {"robe8h": "turban", "robe10": "turban", "robe11": "turban", "robe12": "turban"}'),
                 ('DEPTH_GARMENTS = {"robe10"}', 'DEPTH_GARMENTS = {"robe10", "robe11", "robe12"}')):
    if new in s:
        continue
    assert s.count(old) == 1, f"not found: {old}"
    s = s.replace(old, new)
if staging:
    old = 'if c[0] in ("robe8", "robe8h", "robe10")) + 1'
    if old in s:
        s = s.replace(old, 'if c[0] in ("robe8", "robe8h", "robe10", "robe11", "robe12")) + 1')
    old = 'return os.path.join(ROOT, "assets", "ai_robe") if puppet == "red_robe" else'
    if old in s:
        s = s.replace(old, 'return os.path.join(ROOT, "assets", "ai_robe") if puppet == "red_robe" or puppet.startswith("red_robe_") else')
    ai = os.path.join(folder, "live_ai.py")
    a = open(ai).read()
    old = 'return FOLDER if garment == "red_robe" else'
    if old in a:
        a = a.replace(old, 'return FOLDER if garment == "red_robe" or garment.startswith("red_robe_") else')
        compile(a, ai, "exec")
        open(ai, "w").write(a)
        print(f"{ai}: red_robe_* folders use the red robe's network")
compile(s, path, "exec")
open(path, "w").write(s)
print(f"{path}: robe11 and robe12 {done}")
