"""Step 3: evaluate garment search (known-item search, 300-garment catalog).

Queries: 50 target garments x 3 languages (uz, ru, en). Split by garment: 17 tuning garments
(51 queries, used only to choose the fusion constant k) and 33 test garments (99 queries).
Metrics per language: Recall@1, Recall@5, MRR, with 95% bootstrap intervals; CPU latency per query.

Writes results/search_results.json, results/search_table.md and two figures.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtio import paths  # noqa: E402
from dtio.search.methods import BM25, Dense, doc_text, ranks_from_scores, rrf  # noqa: E402
from dtio.search.text import tokens  # noqa: E402

LANGS = ["uz", "ru", "en"]
K_GRID = [1, 2, 5, 10, 20, 30, 60, 100, 200]
rng = np.random.default_rng(2026)

catalog = [json.loads(l) for l in open(paths.ANNOT / "catalog.jsonl", encoding="utf-8")]
queries = [json.loads(l) for l in open(paths.ANNOT / "queries.jsonl", encoding="utf-8")]
splits = json.loads((paths.SUBSET / "splits.json").read_text())
ids = [c["id"] for c in catalog]
pos = {i: n for n, i in enumerate(ids)}
texts = [doc_text(c) for c in catalog]

bm25 = BM25(texts)
dense = Dense(texts, threads=4)


def target_rank(scores, t, retrieved=None):
    """Rank of the target; ties share the average place (an all-zero BM25 list gives the random rank)."""
    st = scores[t]
    if retrieved is not None and not retrieved[t]:
        return (len(scores) + 1 + (retrieved.sum())) / 2.0     # among the not-retrieved: average place
    greater = np.sum(scores > st)
    ties = np.sum(scores == st) - 1
    return 1 + greater + ties / 2.0


rows = []   # one per (query, method)
lat = {"bm25": [], "dense": [], "hybrid": []}
for q in queries:
    split = "tune" if q["id"] in splits["tune"] else "test"
    t = pos[q["id"]]
    for lang in LANGS:
        text = q[lang]
        t0 = time.perf_counter(); sb = bm25.scores(text); tb = time.perf_counter() - t0
        t0 = time.perf_counter(); sd = dense.scores(text); td = time.perf_counter() - t0
        lat["bm25"].append(tb * 1000); lat["dense"].append(td * 1000)
        t0 = time.perf_counter(); _ = rrf(sb, sd, 60.0); lat["hybrid"].append((time.perf_counter() - t0 + tb + td) * 1000)
        overlap = len(set(tokens(text)) & set(tokens(texts[t]))) > 0
        rows.append(dict(id=q["id"], lang=lang, split=split, text=text, sb=sb, sd=sd, overlap=overlap,
                         r_bm25=target_rank(sb, t), r_dense=target_rank(sd, t)))

# tune the fusion constant on the tuning queries (all languages together), by MRR
tune = [r for r in rows if r["split"] == "tune"]
curve = {}
for k in K_GRID:
    rr = [target_rank(rrf(r["sb"], r["sd"], k), pos[r["id"]]) for r in tune]
    curve[k] = float(np.mean([1 / x for x in rr]))
best_k = max(K_GRID, key=lambda k: (curve[k], k))
for r in rows:
    r["r_hybrid"] = target_rank(rrf(r["sb"], r["sd"], best_k), pos[r["id"]])


def metrics(rks):
    rks = np.asarray(rks, float)
    return {"R@1": float(np.mean(rks <= 1)), "R@5": float(np.mean(rks <= 5)), "MRR": float(np.mean(1 / rks))}


def boot(rks, n=2000):
    rks = np.asarray(rks, float)
    sm = [metrics(rks[rng.integers(0, len(rks), len(rks))]) for _ in range(n)]
    return {m: [float(np.percentile([s[m] for s in sm], 2.5)), float(np.percentile([s[m] for s in sm], 97.5))]
            for m in ["R@1", "R@5", "MRR"]}


res = {"best_k": best_k, "k_curve_tune_mrr": curve, "n_catalog": len(catalog), "per_split": {}}
for split in ["test", "tune"]:
    res["per_split"][split] = {}
    for lang in LANGS + ["all"]:
        sel = [r for r in rows if r["split"] == split and (lang == "all" or r["lang"] == lang)]
        res["per_split"][split][lang] = {
            "n": len(sel),
            "word_overlap_with_target": float(np.mean([r["overlap"] for r in sel])),
            **{m: {**metrics([r[f"r_{m}"] for r in sel]), "ci95": boot([r[f"r_{m}"] for r in sel])}
               for m in ["bm25", "dense", "hybrid"]}}
res["latency_ms"] = {m: {"median": float(np.median(v)), "p95": float(np.percentile(v, 95))} for m, v in lat.items()}
# paired comparison on the test queries: in how many queries is dense / hybrid better or worse than BM25 (top-5 hit)
cmp = {}
for lang in LANGS:
    sel = [r for r in rows if r["split"] == "test" and r["lang"] == lang]
    for m in ["dense", "hybrid"]:
        win = sum((r[f"r_{m}"] <= 5) and not (r["r_bm25"] <= 5) for r in sel)
        loss = sum((r["r_bm25"] <= 5) and not (r[f"r_{m}"] <= 5) for r in sel)
        # exact two-sided sign test on the discordant queries
        from math import comb
        n = win + loss
        p = min(1.0, 2 * sum(comb(n, i) for i in range(0, min(win, loss) + 1)) / 2 ** n) if n else 1.0
        cmp[f"{m}_vs_bm25_{lang}"] = {"wins": int(win), "losses": int(loss), "sign_test_p": float(p)}
res["top5_vs_bm25_test"] = cmp
res["examples"] = [{k: r[k] for k in ["id", "lang", "text", "r_bm25", "r_dense", "r_hybrid"]}
                   for r in rows if r["split"] == "test"][:12]
(paths.RESULTS / "search_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))

# markdown table
L = ["| Language | Method | Recall@1 | Recall@5 | MRR |", "|---|---|---|---|---|"]
names = {"bm25": "BM25 (keywords)", "dense": "Multilingual E5 (meaning)", "hybrid": f"Hybrid RRF (k={best_k})"}
for lang in LANGS + ["all"]:
    d = res["per_split"]["test"][lang]
    for m in ["bm25", "dense", "hybrid"]:
        v = d[m]
        L.append(f"| {lang} (n={d['n']}) | {names[m]} | {v['R@1']:.2f} | {v['R@5']:.2f} "
                 f"[{v['ci95']['R@5'][0]:.2f}-{v['ci95']['R@5'][1]:.2f}] | {v['MRR']:.3f} |")
L += ["", "CPU latency per query (ms, 4 threads): " + ", ".join(
    f"{m} median {v['median']:.1f} / p95 {v['p95']:.1f}" for m, v in res["latency_ms"].items())]
(paths.RESULTS / "search_table.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
print("best k", best_k, "curve", {k: round(v, 3) for k, v in curve.items()})
print(json.dumps(cmp, indent=0))

# figures
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=160)
x = np.arange(len(LANGS))
cols = {"bm25": "#9aa5b1", "dense": "#3b82c4", "hybrid": "#1f4e79"}
for j, m in enumerate(["bm25", "dense", "hybrid"]):
    vals = [res["per_split"]["test"][l][m]["R@5"] for l in LANGS]
    err = np.array([[vals[i] - res["per_split"]["test"][l][m]["ci95"]["R@5"][0],
                     res["per_split"]["test"][l][m]["ci95"]["R@5"][1] - vals[i]] for i, l in enumerate(LANGS)]).T
    ax.bar(x + (j - 1) * 0.26, vals, 0.25, yerr=err, capsize=2, color=cols[m], label=names[m],
           error_kw={"elinewidth": 0.8, "ecolor": "#444"})
ax.set_xticks(x, ["Uzbek", "Russian", "English"])
ax.set_ylabel("Recall@5 (test queries)")
ax.set_ylim(0, 1)
ax.legend(fontsize=7, frameon=False, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(paths.RESULTS / "figures" / "search_recall5.png")
fig, ax = plt.subplots(figsize=(4.2, 2.6), dpi=160)
ax.plot(K_GRID, [curve[k] for k in K_GRID], "o-", color="#1f4e79")
ax.set_xscale("log"); ax.set_xlabel("fusion constant k"); ax.set_ylabel("MRR (tuning queries)")
ax.axvline(best_k, color="#999", lw=0.8, ls="--")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(paths.RESULTS / "figures" / "search_k_tuning.png")
