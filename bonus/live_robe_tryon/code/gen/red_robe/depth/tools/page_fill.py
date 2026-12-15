"""Fills the numbers into the page gen/pages/key11_depth (index.template.html -> index.html): the 26-clip checks
(bench26_v2.log and bench26_v3.log, their MEAN lines), the light-and-shade measure (cmp_final/flatness.json) and the speed lines
(speed.json: [[clip label, key 10, key 11, key 12], ...]).
    python page_fill.py"""
import ast, json, os
D = "/home/user/projects/VTON-advanced/gen/red_robe/depth"; W = "/home/user/projects/VTON-advanced/gen/pages/key11_depth"
s = open(W + "/index.template.html").read()
def mean_of(log):
    line = [l for l in open(D + "/" + log, errors="ignore") if l.startswith("MEAN")][-1]
    return ast.literal_eval(line[len("MEAN"):].strip())


# bench26_v2: key 10, puppet_v2_sheen, puppet_v2_deep (key 12); bench26_v3: key 10, puppet_v2 (key 11)
m2, m3 = mean_of("bench26_v2.log"), mean_of("bench26_v3.log")
assert all(abs(m2["key 10"][f] - m3["key 10"][f]) < 0.02 for f in m2["key 10"]), "key 10 differs between the two runs"
for tag, m in (("10", m2["key 10"]), ("11", m3["new 1"]), ("12", m2["new 2"])):
    for t, f in (("H", "holes"), ("W", "holes_worst10"), ("O", "own"), ("S", "steady")):
        s = s.replace(f"@{t}{tag}@", "%.2f" % m[f])
fl = json.load(open(D + "/cmp_final/flatness.json"))["mean"]
for tag, key in (("10", "key 10"), ("11", "key 11"), ("12", "key 12")):
    s = s.replace(f"@F{tag}@", "%.1f" % fl[key][0]).replace(f"@R{tag}@", "%.2f" % fl[key][1])
rows = json.load(open(D + "/speed.json"))
s = s.replace("@SPEED@", "\n".join("  <tr><td>%s</td><td>%.1f</td><td>%.1f</td><td>%.1f</td></tr>" % tuple(r) for r in rows))
assert "@" not in s.replace("@media", ""), "a number is missing"
open(W + "/index.html", "w").write(s)
print("wrote", W + "/index.html")
