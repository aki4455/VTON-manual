"""Adds key 15 (robe15) and key 16 (robe16) to a live_server.py: the turning plan's final keys (task 10): task 6's 48
side and back pictures with task 7's options (assets/puppets/red_robe_turn, red_robe_turn_deep), their own networks
(assets/ai_robe_turn, ai_robe_turn_deep: trained on from task 4's) and task 8-9's turban (assets/hats/turban_v4, with
its option "steady"). Keys 1-14 stay as they are. If the lines are there already, they are renewed.
    python3 turn_final_patch.py <folder with live_server.py> [--staging]
--staging: the staging copy gen/out/garments/live_next (its AI catalog's place list too)."""
import re
import sys
import os

folder = sys.argv[1]
staging = "--staging" in sys.argv[2:]
path = os.path.join(folder, "live_server.py")
s = open(path).read()
BLOCK = '''    # Keys 15 and 16: the turning plan's final keys (gen/red_robe/turn_final/README.md): 48 side and back pictures
    # from the turning video, smoother turning and bent elbows (options.json in their pictures' folders), their own
    # networks trained with people seen from the side and back, the turban carved from the video, placed steadier.
    ("robe15", "red robe + turban (turning)", "red_robe_turn", "puppet"),
    ("robe16", "red robe + turban (turning, deep red)", "red_robe_turn_deep", "puppet"),
'''
line = '    ("robe14", "red robe + turban (AI trained, 3D, folds, deep red)", "red_robe_video2_deep", "puppet"),\n'
assert s.count(line) == 1, "robe14's line not found (keys 13 and 14 first: trained_patch.py)"
if '"robe15"' in s:
    old = re.search(re.escape(line) + r'((?:    #[^\n]*\n)*    \("robe15"[^\n]*\n(?:    #[^\n]*\n)*    \("robe16"[^\n]*\n)', s)
    assert old, "robe15/robe16 lines not found after robe14's"
    s = s.replace(old.group(1), BLOCK)
    done = "renewed"
else:
    s = s.replace(line, line + BLOCK)
    done = "added"


def add_to_set(text, name, keys):
    m = re.search(name + r" = \{([^}\n]*)\}", text)
    assert m, f"{name} not found"
    have = [k.strip() for k in m.group(1).split(",") if k.strip()]
    for k in keys:
        if f'"{k}"' not in have:
            have.append(f'"{k}"')
    return text[:m.start()] + f"{name} = {{" + ", ".join(have) + "}" + text[m.end():]


def add_to_dict(text, name, items):
    m = re.search(name + r" = \{([^}\n]*)\}", text)
    assert m, f"{name} not found"
    body = m.group(1)
    for k, v in items:
        if f'"{k}"' not in body:
            body = body + f', "{k}": "{v}"'
    return text[:m.start()] + f"{name} = {{" + body + "}" + text[m.end():]


s = add_to_set(s, "AI_GARMENTS", ["robe15", "robe16"])
s = add_to_set(s, "DEPTH_GARMENTS", ["robe15", "robe16"])
s = add_to_dict(s, "HATS", [("robe15", "turban_v4"), ("robe16", "turban_v4")])
s = add_to_dict(s, "AI_NETS", [("robe15", "ai_robe_turn"), ("robe16", "ai_robe_turn_deep")])
if staging:
    m = re.search(r'if c\[0\] in \(([^)]*)\)\) \+ 1', s)
    assert m, "the AI catalog's place list not found"
    if '"robe16"' not in m.group(1):
        s = s[:m.start(1)] + m.group(1) + ', "robe15", "robe16"' + s[m.end(1):]
compile(s, path, "exec")
open(path, "w").write(s)
print(f"{path}: robe15 and robe16 {done}")
