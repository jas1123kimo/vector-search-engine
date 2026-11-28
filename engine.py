"""BM25 + dense retrieval + rank fusion + optional cross-encoder reranking."""
import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass


def tokenize(text):
    return re.findall(r"[a-z0-9]+|[\u3400-\u9fff]", text.casefold())


@dataclass(frozen=True)
class Document:
    id: str
    text: str


def unit(vector):
    v = [float(x) for x in vector]
    n = math.sqrt(sum(x * x for x in v))
    if not v or not math.isfinite(n) or n == 0:
        raise ValueError("Expected a finite, nonzero vector")
    return [x / n for x in v]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.freq = [Counter(tokenize(d.text)) for d in docs]
        self.lengths = [sum(f.values()) for f in self.freq]
        self.avg = max(1, sum(self.lengths) / len(docs))
        df = Counter(t for f in self.freq for t in f)
        self.idf = {t: math.log(1 + (len(docs) - n + .5) / (n + .5)) for t, n in df.items()}

    def search(self, query, k):
        scores = []
        for d, f, length in zip(self.docs, self.freq, self.lengths):
            denom = self.k1 * (1 - self.b + self.b * length / self.avg)
            score = sum(self.idf.get(t, 0) * f[t] * (self.k1 + 1) / (f[t] + denom)
                        for t in set(tokenize(query)) if f[t])
            if score > 0:
                scores.append((d.id, score))
        return sorted(scores, key=lambda x: (-x[1], x[0]))[:k]


class HashEmbedder:
    """Offline lexical feature hashing, NOT a learned semantic embedding."""
    def __init__(self, dim=256):
        self.dim = dim

    def embed(self, texts):
        vectors = []
        for text in texts:
            v = [0.0] * self.dim
            for t in tokenize(text):
                i = int.from_bytes(hashlib.sha256(t.encode()).digest()[:8], "big") % self.dim
                v[i] += 1
            vectors.append(v)
        return vectors


class OpenAIEmbedder:
    def __init__(self, client, model="text-embedding-3-small"):
        self.client, self.model = client, model

    def embed(self, texts):
        vectors = []
        for start in range(0, len(texts), 32):
            batch = texts[start:start + 32]
            r = self.client.embeddings.create(model=self.model, input=batch)
            rows = sorted(r.data, key=lambda x: x.index)
            if [x.index for x in rows] != list(range(len(batch))):
                raise ValueError("Incomplete embedding response")
            vectors.extend(x.embedding for x in rows)
        return vectors


class ExactIndex:
    def __init__(self, ids, vectors):
        self.ids = list(ids)
        self.vectors = [unit(v) for v in vectors]
        if not self.ids or len(self.ids) != len(self.vectors):
            raise ValueError("IDs and vectors must match")
        self.dim = len(self.vectors[0])
        if any(len(v) != self.dim for v in self.vectors):
            raise ValueError("Inconsistent vector dimensions")

    def search(self, vector, k):
        q = unit(vector)
        if len(q) != self.dim:
            raise ValueError("Query dimension mismatch")
        scored = [(i, sum(a*b for a, b in zip(q, v))) for i, v in zip(self.ids, self.vectors)]
        return sorted(scored, key=lambda x: (-x[1], x[0]))[:k]


class FaissIndex(ExactIndex):
    """Exact cosine search via normalized inner products; optional FAISS dependency."""
    def __init__(self, ids, vectors):
        super().__init__(ids, vectors)
        import faiss
        import numpy as np
        self.np = np
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(np.asarray(self.vectors, dtype="float32"))

    def search(self, vector, k):
        q = unit(vector)
        if len(q) != self.dim:
            raise ValueError("Query dimension mismatch")
        scores, indexes = self.index.search(self.np.asarray([q], dtype="float32"), min(k, len(self.ids)))
        return sorted([(self.ids[int(i)], float(s)) for i, s in zip(indexes[0], scores[0]) if i >= 0],
                      key=lambda x: (-x[1], x[0]))


def rrf(rankings, constant=60):
    if constant <= 0:
        raise ValueError("RRF constant must be positive")
    scores = Counter()
    for ranking in rankings:
        for rank, doc_id in enumerate(dict.fromkeys(ranking), 1):
            scores[doc_id] += 1 / (constant + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


class CrossEncoderReranker:
    def __init__(self, model="cross-encoder/ms-marco-MiniLM-L6-v2"):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model)

    def score(self, query, docs):
        return [float(x) for x in self.model.predict([(query, d.text) for d in docs])]


class SearchEngine:
    def __init__(self, docs, embedder, index_cls=ExactIndex):
        docs = list(docs)
        self.docs = {d.id: d for d in docs}
        if not docs or len(self.docs) != len(docs) or any(not d.id or not tokenize(d.text) for d in docs):
            raise ValueError("Require unique IDs and nonempty tokenizable documents")
        self.bm25 = BM25(docs)
        self.embedder = embedder
        self.index = index_cls([d.id for d in docs], embedder.embed([d.text for d in docs]))

    def search(self, query, k=3, mode="hybrid", candidates=10, reranker=None):
        if not tokenize(query) or not 1 <= k <= candidates or mode not in {"sparse", "dense", "hybrid"}:
            raise ValueError("Invalid query, mode or candidate limits")
        sparse = self.bm25.search(query, candidates) if mode != "dense" else []
        dense = ([(i, s) for i, s in self.index.search(self.embedder.embed([query])[0], candidates) if s > 0]
                 if mode != "sparse" else [])
        ranked = (rrf([[i for i, _ in sparse], [i for i, _ in dense]]) if mode == "hybrid"
                  else sparse if mode == "sparse" else dense)
        ranked = ranked[:candidates]
        rerank_scores = {}
        if reranker and ranked:
            scores = reranker.score(query, [self.docs[i] for i, _ in ranked])
            if len(scores) != len(ranked) or any(not math.isfinite(s) for s in scores):
                raise ValueError("Invalid reranker scores")
            rerank_scores = {i: s for (i, _), s in zip(ranked, scores)}
            ranked.sort(key=lambda x: (-rerank_scores[x[0]], -x[1], x[0]))
        return [{"id": i, "text": self.docs[i].text, "retrieval_score": score,
                 "rerank_score": rerank_scores.get(i)} for i, score in ranked[:k]]
