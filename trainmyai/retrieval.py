"""A small TF-IDF retriever — the retrieval half of retrieval-augmented generation."""
from __future__ import annotations

import math
import re
from collections import Counter


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class Retriever:
    def __init__(self) -> None:
        self.docs: list[dict] = []
        self._tf: list[Counter] = []
        self._df: Counter = Counter()

    def add(self, text: str, meta: dict | None = None) -> None:
        tf = Counter(tokenize(text))
        self.docs.append({"text": text, "meta": meta or {}})
        self._tf.append(tf)
        for term in tf:
            self._df[term] += 1

    def _idf(self, term: str) -> float:
        n = len(self.docs)
        return math.log((1 + n) / (1 + self._df.get(term, 0))) + 1.0

    def _tfidf(self, tf: Counter) -> dict[str, float]:
        return {t: c * self._idf(t) for t, c in tf.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        common = set(a) & set(b)
        dot = sum(a[t] * b[t] for t in common)
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / (na * nb) if na and nb else 0.0

    def search(self, query: str, k: int = 3) -> list[dict]:
        qv = self._tfidf(Counter(tokenize(query)))
        scored = []
        for i, tf in enumerate(self._tf):
            score = self._cosine(qv, self._tfidf(tf))
            if score > 0:
                scored.append({"score": score, **self.docs[i]})
        scored.sort(key=lambda d: d["score"], reverse=True)
        return scored[:k]
