"""Step 2: merge and check the AI-written annotations.

annotations/parts/catalog_batch1..6.jsonl -> annotations/catalog.jsonl (300 garments, sentence + 5 tags)
annotations/parts/queries.jsonl           -> annotations/queries.jsonl (50 garments x uz/ru/en, with split)
Prints simple statistics for the report.
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtio import data, paths  # noqa: E402

VOCAB = {
    "type": "t-shirt, shirt, blouse, top, tank top, camisole, crop top, sweater, cardigan, hoodie, sweatshirt, polo shirt, bodysuit, tunic, jacket, vest, dress",
    "pattern": "solid, striped, checked, floral, graphic print, text print, polka dot, animal print, tie-dye, colour-block, lace, embroidered, sequined, other",
    "sleeve": "sleeveless, short, elbow-length, three-quarter, long",
    "neckline": "crew, v-neck, scoop, square, boat, collar, polo collar, turtleneck, high neck, off-shoulder, halter, henley, cowl, hooded, other",
}
VOCAB = {k: set(v.split(", ")) for k, v in VOCAB.items()}
COLOURS = set("white, off-white, cream, beige, black, grey, light grey, dark grey, navy, blue, light blue, teal, turquoise, "
              "green, olive, khaki, mint, yellow, mustard, orange, coral, red, burgundy, pink, light pink, hot pink, purple, "
              "lilac, brown, camel, gold, silver, multicolour".split(", "))

ids = data.ids()
items = {}
problems = []
for k in range(1, 7):
    for n, line in enumerate(open(paths.ANNOT / "parts" / f"catalog_batch{k}.jsonl", encoding="utf-8")):
        if not line.strip():
            continue
        it = json.loads(line)
        for key, vocab in VOCAB.items():
            if it[key] not in vocab:
                problems.append(f"batch{k}:{n + 1} {key}={it[key]!r}")
        if not all(c in COLOURS for c in it["colour"].split(" and ")):
            problems.append(f"batch{k}:{n + 1} colour={it['colour']!r}")
        items[it["id"]] = {k2: it[k2] for k2 in ["id", "sentence", "type", "colour", "pattern", "sleeve", "neckline"]}
missing = [i for i in ids if i not in items]
assert not missing, f"missing garments: {missing[:5]}"
with open(paths.ANNOT / "catalog.jsonl", "w", encoding="utf-8") as f:
    for i in ids:
        f.write(json.dumps(items[i], ensure_ascii=False) + "\n")

splits = data.splits()
qs = [json.loads(l) for l in open(paths.ANNOT / "parts" / "queries.jsonl", encoding="utf-8") if l.strip()]
assert [q["id"] for q in qs] == splits["query_targets"], "query ids differ from the target list"
with open(paths.ANNOT / "queries.jsonl", "w", encoding="utf-8") as f:
    for q in qs:
        q["split"] = "tune" if q["id"] in splits["tune"] else "test"
        f.write(json.dumps(q, ensure_ascii=False) + "\n")

print("catalog:", len(items), "garments | tag problems:", len(problems), problems[:10])
for key in ["type", "pattern", "sleeve", "neckline"]:
    print(f"  {key}:", Counter(v[key] for v in items.values()).most_common(8))
print("  colour:", Counter(v["colour"] for v in items.values()).most_common(8))
print("  sentence words: mean %.1f" % (sum(len(v["sentence"].split()) for v in items.values()) / len(items)))
for lang in ["uz", "ru", "en"]:
    print(f"queries {lang}: mean words %.1f" % (sum(len(q[lang].split()) for q in qs) / len(qs)))
