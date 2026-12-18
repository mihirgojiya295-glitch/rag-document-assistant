# RAG Document Assistant — Hybrid Retrieval with Citations

A complete **Retrieval-Augmented Generation** pipeline built from scratch in pure Python — the same architecture used to ground LLM answers in real documents, with measured retrieval quality.

## Pipeline

```
documents → sentence-aware chunking (with overlap)
          → hybrid retrieval: BM25 + TF-IDF cosine
          → reciprocal rank fusion
          → reranking (title + exact-phrase boosts, query expansion)
          → extractive answer generation with [doc#chunk] citations
          → abstention when evidence is weak (no hallucinated answers)
```

- Knowledge base of 6 documents: ML, deep learning, LLMs/GenAI, RAG, agentic AI, AI careers
- Query expansion with synonyms (e.g. *temperature → randomness*)
- Confidence/coverage-based abstention for out-of-scope questions
- HTTP JSON API (`/ask`, `/evaluate`, `/health`) using only the standard library
- Evaluation harness with a labelled question set

## Results

| Metric | Value |
|---|---|
| Recall@3 | **1.00** |
| MRR | **1.00** |
| Evaluation questions | 10 |

Example:

```
$ python main.py --question "How does hybrid search improve RAG retrieval?"
Answer: Retrieval augmented generation, or RAG, combines document search
with language generation. [rag#0] Hybrid search combines keyword search
such as BM25 with semantic vector search for better recall. [rag#1]
```

Out-of-scope questions ("What is the capital of France?") correctly abstain instead of hallucinating.

## How to run

No dependencies — Python 3.10+ only.

```bash
python main.py --question "What is overfitting?"
python main.py --evaluate
python app.py   # API on http://localhost:8000
curl 'http://localhost:8000/ask?q=What+is+overfitting?'
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## Concepts used

Chunking · BM25 · TF-IDF · reciprocal rank fusion · reranking · query expansion · citations/grounding · abstention · Recall@k · MRR

## Future improvements

- Dense embeddings + vector database (FAISS/Chroma)
- LLM-based answer synthesis over retrieved chunks
- PDF/Word document ingestion

---

Built by [Mihir Gojiya](https://github.com/mihirgojiya295-glitch) — B.Tech CSE (AI), Parul University, 2026.
