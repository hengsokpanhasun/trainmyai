"""
Self-correction: propose -> critique -> revise, until a verifier is satisfied.

The `solve` and `critique` callables are injected, so this is a general loop. Two
ready-made verifiers are provided (numeric and keyword grounding).
"""
from __future__ import annotations

import re
from typing import Callable

Solve = Callable[[str], str]
Critique = Callable[[str, str], tuple[bool, str]]


def self_correct(prompt: str, solve: Solve, critique: Critique,
                 max_rounds: int = 3) -> dict:
    history: list[dict] = []
    feedback = ""
    answer = ""
    for r in range(max_rounds):
        full = prompt if not feedback else f"{prompt}\n[feedback] {feedback}"
        answer = solve(full)
        ok, fb = critique(prompt, answer)
        history.append({"round": r, "answer": answer, "ok": ok, "feedback": fb})
        if ok:
            return {"answer": answer, "ok": True, "rounds": r + 1, "history": history}
        feedback = fb
    return {"answer": answer, "ok": False, "rounds": max_rounds, "history": history}


def numeric_verifier(expected: float, tol: float = 1e-6) -> Critique:
    """Accept when the answer contains a number equal to `expected`."""
    def critique(_prompt: str, answer: str) -> tuple[bool, str]:
        nums = re.findall(r"-?\d+(?:\.\d+)?", answer)
        for n in nums:
            if abs(float(n) - expected) <= tol:
                return True, ""
        return False, f"the expected value is {expected}; recompute carefully"
    return critique


def grounding_verifier(context: str, min_overlap: int = 2) -> Critique:
    """Accept when the answer shares enough content words with the context."""
    ctx = set(re.findall(r"[a-z0-9]+", context.lower()))
    def critique(_prompt: str, answer: str) -> tuple[bool, str]:
        words = set(re.findall(r"[a-z0-9]+", answer.lower()))
        overlap = len(words & ctx)
        if overlap >= min_overlap:
            return True, ""
        return False, "answer is not grounded in the retrieved context; cite it"
    return critique
