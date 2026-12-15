"""Step 3b (extra, not in the proposal): does a bigger meaning-search model help Uzbek and Russian?

multilingual-E5-small (118M parameters) against multilingual-E5-base (278M), same queries and protocol
as step 3 (the hybrid's fusion constant is tuned again for each model on the tuning queries).
Writes results/search_model_size.md and .json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtio import paths  # noqa: E402
from dtio.search.methods import BM25, Dense, doc_text, rrf  # noqa: E402

LANGS = ["uz", "ru", "en"]
K_GRID = [1, 2, 5, 10, 20, 30, 60, 100, 200]
catalog = [json.loads(l) for l in open(paths.ANNOT / "catalog.jsonl", encoding="utf-8")]
queries = [json.loads(l) for l in open(paths.ANNOT / "queries.jsonl", encoding="utf-8")]
pos = {c["id"]: n for n, c in enumerate(catalog)}
texts = [doc_text(c) for c in catalog]
bm25 = BM25(texts)


def rank(s, t):
    return 1 + np.sum(s > s[t]) + (np.sum(s == s[t]) - 1) / 2.0


out = {}
for name, d in [("e5-small", paths.MODELS / "multilingual-e5-small"), ("e5-base", paths.MODELS / "multilingual-e5-base")]:
    dense = Dense(texts, model_dir=d, threads=4)
    rows, lat = [], []
    for q in queries:
        for lang in LANGS:
            t0 = time.perf_counter()
            sd = dense.scores(q[lang])
            lat.append((time.perf_counter() - t0) * 1000)
            rows.append(dict(split=q["split"], lang=lang, t=pos[q["id"]], sb=bm25.scores(q[lang]), sd=sd))
    tune = [r for r in rows if r["split"] == "tune"]
    best_k = max(K_GRID, key=lambda k: (np.mean([1 / rank(rrf(r["sb"], r["sd"], k), r["t"]) for r in tune]), k))
    res = {"best_k": best_k, "latency_ms_median": float(np.median(lat))}
    for lang in LANGS:
        sel = [r for r in rows if r["split"] == "test" and r["lang"] == lang]
        rd = np.array([rank(r["sd"], r["t"]) for r in sel])
        rh = np.array([rank(rrf(r["sb"], r["sd"], best_k), r["t"]) for r in sel])
        res[lang] = {"dense_R@5": float(np.mean(rd <= 5)), "dense_MRR": float(np.mean(1 / rd)),
                     "hybrid_R@5": float(np.mean(rh <= 5)), "hybrid_MRR": float(np.mean(1 / rh))}
    out[name] = res
    print(name, json.dumps(res), flush=True)

(paths.RESULTS / "search_model_size.json").write_text(json.dumps(out, indent=1))
L = ["| Model | Uzbek R@5 (dense / hybrid) | Russian R@5 | English R@5 | CPU ms per query |", "|---|---|---|---|---|"]
for name, r in out.items():
    L.append(f"| multilingual-{name} | {r['uz']['dense_R@5']:.2f} / {r['uz']['hybrid_R@5']:.2f} | "
             f"{r['ru']['dense_R@5']:.2f} / {r['ru']['hybrid_R@5']:.2f} | {r['en']['dense_R@5']:.2f} / {r['en']['hybrid_R@5']:.2f} | "
             f"{r['latency_ms_median']:.0f} |")
(paths.RESULTS / "search_model_size.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
