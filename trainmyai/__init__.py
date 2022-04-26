"""
TrainMyAI — a from-scratch language-model training and self-improvement framework.

A decoder-only transformer with its own autograd engine, plus the pieces modern
assistants are built from: retrieval-augmented generation, web search + crawl,
a self-correcting answer loop, and a self-learning training loop.
"""
__version__ = "0.4.0"

from .autograd import Tensor
from .nn import GPT
from .optim import Adam
from .tokenizer import CharTokenizer, BPETokenizer
from .retrieval import Retriever
from .selfcorrect import self_correct, numeric_verifier, grounding_verifier
from .selflearn import SelfLearner
from .agent import Agent

__all__ = [
    "Tensor", "GPT", "Adam", "CharTokenizer", "BPETokenizer", "Retriever",
    "self_correct", "numeric_verifier", "grounding_verifier", "SelfLearner", "Agent",
]
