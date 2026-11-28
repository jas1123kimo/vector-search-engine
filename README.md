# PJ3 — Vector Search Engine | Hybrid Retrieval and Reranking

A standalone Python retrieval engine designed to demonstrate the search subsystem of an enterprise RAG architecture. It is a standalone repository, independent of [PJ2 — Semiconductor RAG API](https://github.com/jas1123kimo/chip-manual-fastapi).

## Architecture

```mermaid
flowchart TD
    A[Document corpus] --> B[BM25 inverted statistics]
    A --> C[Embedding model]
    C --> D[Exact or FAISS vector index]
    Q[Query] --> B
    Q --> E[Query embedding]
    E --> D
    B --> F[Reciprocal Rank Fusion]
    D --> F
    F --> G[Optional cross-encoder reranking]
    G --> H[Top K ranked documents]
```

## Implemented features

- BM25 sparse keyword retrieval, implemented from scratch.
- OpenAI text-embedding-3-small for dense semantic retrieval.
- Exact cosine search and optional FAISS IndexFlatIP (normalized vectors, exact rather than ANN).
- Hybrid retrieval using reciprocal rank fusion (RRF).
- Optional cross-encoder reranking of a bounded candidate pool.
- Recall@K, MRR@K, nDCG@K and mean per-query latency.
- Semiconductor and EDA demonstration corpus with six labelled queries.
- Offline feature hashing for reproducible tests without credentials. This is a lexical baseline, not learned semantic search.

## Quick start (no API key or dependencies)

Python 3.10+. Run these commands from this repository's root directory (the Codespaces default). 

```bash
python demo.py --query "setup and hold slack" --mode hybrid
python demo.py --benchmark --k 3
python -m unittest -v test_engine
```

## Semantic embeddings and FAISS

```bash
python -m pip install -r requirements.txt
# Set OPENAI_API_KEY securely in the environment or Codespaces secrets.
python demo.py --query "What causes timing violations?" --embedder openai --index faiss
python demo.py --benchmark --embedder openai --index faiss --k 3
```

## Cross-encoder reranking

```bash
python -m pip install -r requirements-rerank.txt
python demo.py --benchmark --embedder openai --index faiss --rerank --k 3
```

The default cross-encoder is an English MS MARCO model. First run may download model weights; use an appropriate multilingual model for Chinese production workloads. Embedding requests incur API charges and transmit document/query text to the API provider.

## How ranking works

BM25 scores query term frequency, inverse document frequency and document length. Dense retrieval L2-normalizes embeddings and computes inner products, equivalent to cosine similarity. RRF combines rankings using the sum of 1/(60 + rank) so differently scaled scores are not added directly. The optional cross-encoder then scores query-document pairs and reorders the fused candidate set.

The benchmark reports actual measurements from the current run; latency includes query embedding and reranking when selected, but excludes index construction and model initialization. No claim of production-quality performance is made: the corpus has only eight synthetic/example documents and six simple labelled queries, and the offline baseline is not a semantic model.

## Files

- engine.py: tokenization, BM25, embedders, dense indexes, fusion and reranking.
- demo.py: demonstration data, search CLI and evaluation.
- test_engine.py: offline tests and optional FAISS test.

## Production limitations

This version is an in-memory retrieval prototype. It does not implement persistent FAISS indexes, distributed storage, ANN tuning, metadata filtering, authentication or concurrent serving. Qdrant persistence and HTTP serving are demonstrated separately in [PJ2 — Semiconductor RAG API](https://github.com/jas1123kimo/chip-manual-fastapi). Use a representative evaluation corpus and validate online embedding, FAISS, and real reranker behavior before deployment. All DEMO-01 specifications are fictional examples.
