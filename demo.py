"""Run a search or compare retrieval quality and latency on a tiny labelled corpus."""
import argparse
import json
import math
import os
import time
from engine import Document, SearchEngine, ExactIndex, FaissIndex, HashEmbedder, OpenAIEmbedder, CrossEncoderReranker

DOCS = [
    Document("reset", "After reset, fictional chip DEMO-01 requires a 10 ms wait before its first command."),
    Document("voltage", "DEMO-01 nominal core supply voltage is 0.8 V (fictional example)."),
    Document("timing", "Static timing analysis checks setup and hold slack across process and voltage corners."),
    Document("routing", "Physical routing assigns metal layers and resolves wire congestion and spacing violations."),
    Document("memory", "HBM uses stacked DRAM dies and a wide interface to provide high memory bandwidth."),
    Document("thermal", "Thermal management removes heat using heat sinks and airflow to avoid overheating."),
    Document("power", "Power integrity analysis estimates IR drop and electromigration risk in power grids."),
    Document("cache", "A CPU cache stores recently accessed data to reduce memory access latency."),
]
CASES = [("How long to wait after reset?", {"reset"}), ("core supply voltage", {"voltage"}),
         ("setup and hold slack", {"timing"}), ("stacked DRAM memory bandwidth", {"memory"}),
         ("routing congestion metal layers", {"routing"}), ("IR drop power grid", {"power"})]


def metrics(ids, relevant, k):
    if k <= 0 or not relevant:
        raise ValueError("k and relevance set must be nonempty")
    ids = list(dict.fromkeys(ids))[:k]
    hits = [int(i in relevant) for i in ids]
    dcg = sum(h / math.log2(rank + 2) for rank, h in enumerate(hits))
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(relevant))))
    return {"recall": sum(hits) / len(relevant),
            "mrr": next((1 / (rank + 1) for rank, h in enumerate(hits) if h), 0.0),
            "ndcg": dcg / ideal}


def evaluate(engine, mode, k, reranker=None):
    totals = {"recall": 0.0, "mrr": 0.0, "ndcg": 0.0}
    latencies = []
    for query, relevant in CASES:
        t = time.perf_counter()
        hits = engine.search(query, k=k, mode=mode, candidates=max(k, 10), reranker=reranker)
        latencies.append((time.perf_counter() - t) * 1000)
        for key, value in metrics([h["id"] for h in hits], relevant, k).items():
            totals[key] += value
    return {**{key: round(value / len(CASES), 4) for key, value in totals.items()},
            "mean_query_ms": round(sum(latencies) / len(latencies), 3), "queries": len(CASES), "k": k}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--query")
    p.add_argument("--mode", choices=["sparse", "dense", "hybrid"], default="hybrid")
    p.add_argument("--embedder", choices=["hash", "openai"], default="hash")
    p.add_argument("--index", choices=["exact", "faiss"], default="exact")
    p.add_argument("--rerank", action="store_true")
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--k", type=int, default=3)
    args = p.parse_args()
    if not 1 <= args.k <= len(DOCS) or (not args.query and not args.benchmark):
        p.error("Provide --query or --benchmark and k between 1 and corpus size")
    if args.embedder == "openai":
        from openai import OpenAI
        if not os.getenv("OPENAI_API_KEY"):
            p.error("Set OPENAI_API_KEY securely first")
        embedder = OpenAIEmbedder(OpenAI(timeout=30, max_retries=2))
    else:
        embedder = HashEmbedder()
    engine = SearchEngine(DOCS, embedder, FaissIndex if args.index == "faiss" else ExactIndex)
    reranker = CrossEncoderReranker() if args.rerank else None
    if args.benchmark:
        result = {m: evaluate(engine, m, args.k) for m in ["sparse", "dense", "hybrid"]}
        if reranker:
            result["hybrid_reranked"] = evaluate(engine, "hybrid", args.k, reranker)
    else:
        result = engine.search(args.query, args.k, args.mode, reranker=reranker)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
