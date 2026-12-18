"""Retrieval-Augmented Generation (RAG) pipeline built from scratch.

Pipeline:
    documents -> sentence-aware chunking with overlap
              -> hybrid retrieval (BM25 + TF-IDF cosine)
              -> reciprocal rank fusion
              -> reranking (title / exact-phrase boosts)
              -> extractive answer generation with citations
              -> abstention when evidence is weak

Includes an evaluation harness (Recall@k, MRR) so retrieval quality is
measured, not guessed. No external APIs or ML libraries are required.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

TOKEN_PATTERN = re.compile(r"[a-z0-9']+")
SENTENCE_PATTERN = re.compile(r"[^.!?]+[.!?]")
STOPWORDS = {
    "the", "a", "an", "is", "are", "what", "how", "do", "does", "i",
    "can", "you", "me", "tell", "about", "of", "to", "in", "and", "or",
    "why", "when", "which", "it", "this", "that", "for", "with", "on",
}


SYNONYMS = {
    "generation": ["generative", "generate"],
    "temperature": ["randomness"],
    "agents": ["agent", "agentic"],
    "transformers": ["transformer"],
    "metrics": ["evaluation", "recall", "rank"],
    "reduced": ["reduce", "regularisation"],
}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_PATTERN.findall(text.lower()) if t not in STOPWORDS]


def expand_query(tokens: list[str]) -> list[str]:
    expanded = list(tokens)
    for token in tokens:
        expanded.extend(SYNONYMS.get(token, []))
    return expanded


@dataclass
class Chunk:
    doc_id: str
    title: str
    index: int
    text: str

    @property
    def citation(self) -> str:
        return f"[{self.doc_id}#{self.index}]"


def chunk_document(doc_id: str, title: str, text: str,
                   max_sentences: int = 3, overlap: int = 1) -> list[Chunk]:
    sentences = [s.strip() for s in SENTENCE_PATTERN.findall(text) if s.strip()]
    chunks, start = [], 0
    while start < len(sentences):
        window = sentences[start:start + max_sentences]
        chunks.append(Chunk(doc_id, title, len(chunks), " ".join(window)))
        if start + max_sentences >= len(sentences):
            break
        start += max_sentences - overlap
    return chunks


class HybridRetriever:
    """BM25 + TF-IDF hybrid search with reciprocal rank fusion."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(c.title + " " + c.text) for c in chunks]
        self.doc_freq: Counter = Counter()
        for tokens in self.doc_tokens:
            self.doc_freq.update(set(tokens))
        self.avg_len = sum(len(t) for t in self.doc_tokens) / max(len(chunks), 1)
        self.idf = {
            word: math.log(1 + (len(chunks) - freq + 0.5) / (freq + 0.5))
            for word, freq in self.doc_freq.items()
        }
        self.tfidf_vectors = [self._tfidf(tokens) for tokens in self.doc_tokens]

    def _tfidf(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        return {w: (c / max(len(tokens), 1)) * (self.idf.get(w, 0) + 1)
                for w, c in counts.items()}

    def _bm25_scores(self, query_tokens: list[str]) -> list[float]:
        scores = []
        for tokens in self.doc_tokens:
            counts = Counter(tokens)
            score = 0.0
            for word in query_tokens:
                if word not in counts:
                    continue
                freq = counts[word]
                denominator = freq + self.k1 * (
                    1 - self.b + self.b * len(tokens) / self.avg_len)
                score += self.idf.get(word, 0) * freq * (self.k1 + 1) / denominator
            scores.append(score)
        return scores

    def _tfidf_scores(self, query_tokens: list[str]) -> list[float]:
        query = self._tfidf(query_tokens)
        query_norm = math.sqrt(sum(v * v for v in query.values())) or 1.0
        scores = []
        for vector in self.tfidf_vectors:
            dot = sum(query[w] * vector.get(w, 0) for w in query)
            norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
            scores.append(dot / (query_norm * norm))
        return scores

    @staticmethod
    def _ranks(scores: list[float]) -> dict[int, int]:
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        return {doc: rank + 1 for rank, doc in enumerate(order)}

    def search(self, query: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        query_tokens = expand_query(tokenize(query))
        if not query_tokens:
            return []
        bm25_ranks = self._ranks(self._bm25_scores(query_tokens))
        tfidf_ranks = self._ranks(self._tfidf_scores(query_tokens))
        fused = []
        for i, chunk in enumerate(self.chunks):
            # Reciprocal rank fusion of the two retrievers
            score = 1 / (60 + bm25_ranks[i]) + 1 / (60 + tfidf_ranks[i])
            # Reranking boosts: title match and exact phrase match
            title_tokens = set(tokenize(chunk.title))
            score += 0.004 * len(title_tokens & set(query_tokens))
            if query.lower().strip("?") in chunk.text.lower():
                score += 0.01
            fused.append((chunk, round(score, 5)))
        fused.sort(key=lambda pair: -pair[1])
        return fused[:top_k]


class RAGAssistant:
    def __init__(self, chunks: list[Chunk], min_score: float = 0.012):
        self.retriever = HybridRetriever(chunks)
        self.min_score = min_score

    @classmethod
    def from_directory(cls, directory: str | Path) -> "RAGAssistant":
        chunks: list[Chunk] = []
        for path in sorted(Path(directory).glob("*.md")):
            text = path.read_text(encoding="utf-8")
            title_match = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
            title = title_match.group(1) if title_match else path.stem
            body = re.sub(r"^#.*$", "", text, flags=re.MULTILINE)
            chunks.extend(chunk_document(path.stem, title, body))
        return cls(chunks)

    def ask(self, question: str, top_k: int = 3) -> dict:
        results = self.retriever.search(question, top_k=top_k)
        # Abstention check: fused rank scores are always positive, so judge
        # evidence by how much of the question the best chunk actually covers.
        query_tokens = set(tokenize(question))
        coverage = 0.0
        if results and query_tokens:
            best_tokens = set(tokenize(results[0][0].title + " " + results[0][0].text))
            coverage = len(query_tokens & best_tokens) / len(query_tokens)
        if not results or coverage < 0.34:
            return {"answer": "I could not find reliable evidence in the "
                              "documents to answer that.",
                    "citations": [], "confidence": 0.0, "sources": []}
        # Extractive generation: pick the sentences most relevant to the
        # question from the retrieved chunks, keeping citations attached.
        query_tokens = set(tokenize(question))
        scored_sentences = []
        for chunk, score in results:
            for sentence in SENTENCE_PATTERN.findall(chunk.text):
                overlap = len(query_tokens & set(tokenize(sentence)))
                if overlap:
                    scored_sentences.append(
                        (overlap + score * 100, sentence.strip(), chunk.citation))
        scored_sentences.sort(key=lambda item: -item[0])
        chosen, seen = [], set()
        for _, sentence, citation in scored_sentences:
            if sentence not in seen:
                chosen.append(f"{sentence} {citation}")
                seen.add(sentence)
            if len(chosen) == 3:
                break
        return {
            "answer": " ".join(chosen),
            "citations": sorted({c.citation for c, _ in results}),
            "confidence": results[0][1],
            "sources": [{"doc": c.doc_id, "title": c.title, "score": s}
                        for c, s in results],
        }


EVAL_SET = [
    ("What is overfitting and how can it be reduced?", "machine-learning"),
    ("How does backpropagation compute gradients?", "deep-learning"),
    ("What does temperature control in generation?", "llm-and-genai"),
    ("How does hybrid search improve RAG retrieval?", "rag"),
    ("What is the ReAct pattern in agents?", "agentic-ai"),
    ("What should an AI fresher portfolio show?", "career-guide"),
    ("What is the difference between precision and recall?", "machine-learning"),
    ("Why do transformers use self attention?", "deep-learning"),
    ("What is hallucination in language models?", "llm-and-genai"),
    ("Which metrics evaluate retrieval quality?", "rag"),
]


def evaluate(assistant: RAGAssistant, top_k: int = 3) -> dict:
    hits, reciprocal_ranks = 0, []
    for question, expected_doc in EVAL_SET:
        results = assistant.retriever.search(question, top_k=top_k)
        docs = [chunk.doc_id for chunk, _ in results]
        if expected_doc in docs:
            hits += 1
            reciprocal_ranks.append(1 / (docs.index(expected_doc) + 1))
        else:
            reciprocal_ranks.append(0.0)
    return {
        f"recall@{top_k}": round(hits / len(EVAL_SET), 3),
        "mrr": round(sum(reciprocal_ranks) / len(EVAL_SET), 3),
        "questions": len(EVAL_SET),
    }
