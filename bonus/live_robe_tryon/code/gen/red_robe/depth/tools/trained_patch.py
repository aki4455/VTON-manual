"""Adds key 13 (robe13) and key 14 (robe14) to a live_server.py: keys 11 and 12 (the red robe with deeper folds; with the
deeper red) with their OWN networks, trained the way of key 8 on the AI teacher's pictures of each look
(gen/red_robe/depth/README.md, "Training"). Keys 11 and 12 stay as they are (key 8's network), to compare.
The networks' folders: assets/ai_robe_video2 and assets/ai_robe_video2_deep (AI_NETS in live_server.py); a key whose
network is not there is left out of the menu by the server. If the lines are there already, they are renewed.
    python3 trained_patch.py <folder with live_server.py> [--staging]
--staging: the staging copy gen/out/garments/live_next (it looks up each AI garment's network in ai_folder())."""
import os
import re
import sys

folder = sys.argv[1]
staging = "--staging" in sys.argv[2:]
path = os.path.join(folder, "live_server.py")
s = open(path).read()
BLOCK = '''    # Keys 11 and 12 with their own networks: trained the way of key 8 on the AI teacher's pictures of each look, so the
    # network has seen these deeper folds and this red (gen/red_robe/depth/README.md, "Training"; AI_NETS below).
    # Keys 11 and 12 keep key 8's network, to compare.
    ("robe13", "red robe + turban (AI trained, 3D, folds)", "red_robe_video2", "puppet"),
    ("robe14", "red robe + turban (AI trained, 3D, folds, deep red)", "red_robe_video2_deep", "puppet"),
'''
line = '    ("robe12", "red robe + turban (AI, 3D, folds, deep red)", "red_robe_video2_deep", "puppet"),\n'
assert s.count(line) == 1, "robe12's line not found (run video2_patch.py first)"
if '"robe13"' in s:  # renew the lines (between robe12's line and the next garment's)
    old = re.search(re.escape(line) + r'((?:    #[^\n]*\n)*    \("robe13"[^\n]*\n(?:    #[^\n]*\n)*    \("robe14"[^\n]*\n)', s)
    assert old, "robe13/robe14 lines not found after robe12's"
    s = s.replace(old.group(1), BLOCK)
    done = "renewed"
else:
    s = s.replace(line, line + BLOCK)
    done = "added"
NETS = '''# AI garments with their own network: its folder in assets (the others use key 8's, assets/ai_robe)
AI_NETS = {"robe13": "ai_robe_video2", "robe14": "ai_robe_video2_deep"}
'''
for old, new in (('AI_GARMENTS = {"robe8", "robe8h", "robe10", "robe11", "robe12"}', 'AI_GARMENTS = {"robe8", "robe8h", "robe10", "robe11", "robe12", "robe13", "robe14"}'),
                 ('HATS = {"robe8h": "turban", "robe10": "turban", "robe11": "turban", "robe12": "turban"}',
                  'HATS = {"robe8h": "turban", "robe10": "turban", "robe11": "turban", "robe12": "turban", "robe13": "turban", "robe14": "turban"}'),
                 ('DEPTH_GARMENTS = {"robe10", "robe11", "robe12"}', 'DEPTH_GARMENTS = {"robe10", "robe11", "robe12", "robe13", "robe14"}')):
    if new in s:
        continue
    assert s.count(old) == 1, f"not found: {old}"
    s = s.replace(old, new)
if "AI_NETS = {" not in s:
    m = re.search(r'DEPTH_GARMENTS = \{[^\n]*\n', s)
    assert m, "DEPTH_GARMENTS line not found"
    s = s[:m.end()] + NETS + s[m.end():]


def swap(text, old, new, what):
    if new in text:
        return text
    assert text.count(old) == 1, f"not found: {what}"
    return text.replace(old, new)


if staging:
    s = swap(s, 'if c[0] in ("robe8", "robe8h", "robe10", "robe11", "robe12")) + 1',
             'if c[0] in ("robe8", "robe8h", "robe10", "robe11", "robe12", "robe13", "robe14")) + 1', "the AI catalog's place")
    s = swap(s, '''def ai_folder(puppet):
    """The network's folder of an AI garment (by its cut-out pictures' folder; the same as live_ai.folder_of)."""
    return ''', '''def ai_folder(puppet, key=None):
    """The network's folder of an AI garment: its own (AI_NETS, by its key), else by its cut-out pictures' folder (the
    same as live_ai.folder_of)."""
    if key in AI_NETS:
        return os.path.join(ROOT, "assets", AI_NETS[key])
    return ''', "ai_folder")
    s = swap(s, 'os.path.isfile(os.path.join(ai_folder(ckpt), "net.pt")):', 'os.path.isfile(os.path.join(ai_folder(ckpt, key), "net.pt")):', "the network check")
    s = swap(s, 'key, os.path.relpath(ai_folder(ckpt), ROOT))', 'key, os.path.relpath(ai_folder(ckpt, key), ROOT))', "the network check's message")
    s = swap(s, 'net = ai_folder(os.path.basename(self.puppet_folder[key]))', 'net = ai_folder(os.path.basename(self.puppet_folder[key]), key)', "the network's folder")
else:
    s = swap(s, '''            elif key in AI_GARMENTS and not os.path.isfile(os.path.join(ROOT, "assets", "ai_robe", "net.pt")):
                log.warning("skipping %s: assets/ai_robe/net.pt not found", key)
''', '''            elif key in AI_GARMENTS and not os.path.isfile(os.path.join(ROOT, "assets", AI_NETS.get(key, "ai_robe"), "net.pt")):
                log.warning("skipping %s: assets/%s/net.pt not found", key, AI_NETS.get(key, "ai_robe"))
''', "the network check")
    s = swap(s, '''            kind = live_puppet.LivePuppet
            if key in AI_GARMENTS:
                import live_ai

                kind = live_ai.make(live_puppet.LivePuppet, depth=key in DEPTH_GARMENTS)
''', '''            kind, extra = live_puppet.LivePuppet, {}
            if key in AI_GARMENTS:
                import live_ai

                kind = live_ai.make(live_puppet.LivePuppet, depth=key in DEPTH_GARMENTS)
                if key in AI_NETS:  # (its own network)
                    net = os.path.join(ROOT, "assets", AI_NETS[key])
                    extra = dict(weights=os.path.join(net, "net.pt"), engine=os.path.join(net, "net_fp16.engine"))
''', "the garment's class")
    s = swap(s, "            puppet = kind(self.puppet_folder[key], body, self.parser, FRAME_W, FRAME_H)\n",
             "            puppet = kind(self.puppet_folder[key], body, self.parser, FRAME_W, FRAME_H, **extra)\n", "the garment's start")
compile(s, path, "exec")
open(path, "w").write(s)
print(f"{path}: robe13 and robe14 {done}")
