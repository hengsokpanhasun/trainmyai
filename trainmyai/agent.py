"""
A small agent that combines tool use, retrieval-augmented generation, and
self-correction — the loop modern assistants run.
"""
from __future__ import annotations

import re

from .retrieval import Retriever
from .selfcorrect import self_correct, grounding_verifier


def safe_calc(expr: str):
    """Evaluate an arithmetic expression with no access to builtins."""
    if not re.fullmatch(r"[0-9+\-*/().\s]+", expr):
        raise ValueError("unsafe expression")
    return eval(expr, {"__builtins__": {}}, {})  # noqa: S307 (sanitized above)


def _best_sentence(question: str, docs: list[dict]) -> str:
    qwords = set(re.findall(r"[a-z0-9]+", question.lower()))
    best, best_overlap = "", -1
    for d in docs:
        for sent in re.split(r"(?<=[.!?])\s+", d["text"]):
            ov = len(qwords & set(re.findall(r"[a-z0-9]+", sent.lower())))
            if ov > best_overlap:
                best_overlap, best = ov, sent.strip()
    return best


class Agent:
    def __init__(self, retriever: Retriever | None = None):
        self.retriever = retriever or Retriever()
        self.tools = {"calc": safe_calc}

    def register_tool(self, name: str, fn) -> None:
        self.tools[name] = fn

    def answer(self, question: str) -> dict:
        # Tool use: arithmetic goes to the calculator.
        m = re.search(r"(?:what is|calculate|compute)\s+([-0-9+*/().\s]+)\??$", question.lower())
        if m:
            try:
                value = self.tools["calc"](m.group(1))
                return {"answer": str(value), "tool": "calc", "sources": [], "rounds": 1}
            except Exception:
                pass

        # Otherwise: retrieve, answer extractively, and self-correct for grounding.
        docs = self.retriever.search(question, k=3)
        context = " ".join(d["text"] for d in docs)

        def solve(_prompt: str) -> str:
            return _best_sentence(question, docs) or "I don't have grounded information on that."

        result = self_correct(question, solve, grounding_verifier(context, min_overlap=1), max_rounds=2)
        return {
            "answer": result["answer"],
            "tool": "retrieval",
            "sources": [d.get("meta", {}) for d in docs],
            "rounds": result["rounds"],
        }
