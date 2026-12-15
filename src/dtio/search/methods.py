"""Three ways to rank the catalog for a query.

BM25    -- keyword search: scores a garment by the query words it shares with its text,
           weighting rare words higher (Robertson & Zaragoza, 2009). Our own implementation.
Dense   -- meaning search with multilingual-E5-small (Wang et al., 2024): the query and every
           garment text become 384-number vectors; similar meaning gives a similar vector, in about
           100 languages. Score = cosine similarity.
Hybrid  -- reciprocal rank fusion (Cormack et al., 2009): score = sum over the two lists of
           1 / (k + rank). A garment that BM25 did not retrieve (no shared word) gets nothing from BM25.
"""
import time

import numpy as np
import torch

from .. import paths
from .text import tokens


def doc_text(item):
    """The catalog text of one garment: the sentence plus the five tags."""
    return (f"{item['sentence']} Type: {item['type']}. Colour: {item['colour']}. Pattern: {item['pattern']}. "
            f"Sleeves: {item['sleeve']}. Neckline: {item['neckline']}.")


class BM25:
    def __init__(self, texts, k1=1.2, b=0.75):
        docs = [tokens(t) for t in texts]
        self.vocab = {w: i for i, w in enumerate(sorted({w for d in docs for w in d}))}
        tf = np.zeros((len(docs), len(self.vocab)), np.float32)
        for r, d in enumerate(docs):
            for w in d:
                tf[r, self.vocab[w]] += 1
        dl = tf.sum(1, keepdims=True)
        df = (tf > 0).sum(0)
        n = len(docs)
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        # the BM25 term weight of every (garment, word), computed once
        self.w = tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / dl.mean())) * self.idf

    def scores(self, query):
        ids = [self.vocab[w] for w in tokens(query) if w in self.vocab]
        if not ids:
            return np.zeros(self.w.shape[0], np.float32)
        return self.w[:, ids].sum(1)


class Dense:
    def __init__(self, texts, model_dir=paths.E5_DIR, threads=4):
        from transformers import AutoModel, AutoTokenizer
        torch.set_num_threads(threads)
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModel.from_pretrained(model_dir).eval()
        self.doc_vecs = self.encode(texts, "passage")

    @torch.no_grad()
    def encode(self, texts, kind, batch=32):
        out = []
        for i in range(0, len(texts), batch):
            b = self.tok([f"{kind}: {t}" for t in texts[i:i + batch]], padding=True, truncation=True,
                         max_length=128, return_tensors="pt")
            h = self.model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1)                      # mean pooling, as E5 prescribes
            out.append(torch.nn.functional.normalize(v, dim=-1))
        return torch.cat(out).numpy()

    def scores(self, query):
        return self.doc_vecs @ self.encode([query], "query")[0]


def ranks_from_scores(s, retrieved=None):
    """1-based rank of every garment (higher score = better). Garments outside `retrieved` get rank inf."""
    order = np.argsort(-s, kind="stable")
    r = np.empty(len(s), np.float64)
    r[order] = np.arange(1, len(s) + 1)
    if retrieved is not None:
        r[~retrieved] = np.inf
    return r


def rrf(bm25_scores, dense_scores, k=60.0):
    rb = ranks_from_scores(bm25_scores, retrieved=bm25_scores > 0)
    rd = ranks_from_scores(dense_scores)
    return 1.0 / (k + rb) + 1.0 / (k + rd)


class GarmentSearch:
    """What the demo app uses: search the catalog in any of the three languages."""

    def __init__(self, catalog, rrf_k=60.0):
        self.items = catalog
        texts = [doc_text(c) for c in catalog]
        self.bm25 = BM25(texts)
        self.dense = Dense(texts)
        self.rrf_k = rrf_k

    def score(self, query, method="hybrid"):
        if method == "bm25":
            return self.bm25.scores(query)
        if method == "dense":
            return self.dense.scores(query)
        return rrf(self.bm25.scores(query), self.dense.scores(query), self.rrf_k)

    def search(self, query, k=5, method="hybrid"):
        t0 = time.perf_counter()
        s = self.score(query, method)
        top = np.argsort(-s, kind="stable")[:k]
        ms = (time.perf_counter() - t0) * 1000
        return [(self.items[i]["id"], float(s[i])) for i in top], ms
