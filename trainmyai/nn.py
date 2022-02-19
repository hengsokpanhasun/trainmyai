"""A decoder-only transformer (GPT-style) built on the from-scratch autograd."""
from __future__ import annotations

import numpy as np

from .autograd import Tensor, embedding, layernorm, cross_entropy


class Module:
    def parameters(self) -> list[Tensor]:
        ps: list[Tensor] = []
        for v in self.__dict__.values():
            if isinstance(v, Tensor) and v.requires_grad:
                ps.append(v)
            elif isinstance(v, Module):
                ps += v.parameters()
            elif isinstance(v, list):
                for it in v:
                    if isinstance(it, Module):
                        ps += it.parameters()
                    elif isinstance(it, Tensor) and it.requires_grad:
                        ps.append(it)
        return ps


class Linear(Module):
    def __init__(self, nin: int, nout: int, rng: np.random.Generator):
        self.W = Tensor(rng.standard_normal((nin, nout)) * (nin ** -0.5))
        self.b = Tensor(np.zeros(nout))

    def __call__(self, x: Tensor) -> Tensor:
        return x @ self.W + self.b


class LayerNorm(Module):
    def __init__(self, dim: int):
        self.g = Tensor(np.ones(dim))
        self.beta = Tensor(np.zeros(dim))

    def __call__(self, x: Tensor) -> Tensor:
        return layernorm(x, self.g, self.beta)


def _causal_mask(t: int) -> np.ndarray:
    m = np.triu(np.ones((t, t)), k=1)  # 1 above diagonal
    return m * -1e9


class CausalSelfAttention(Module):
    def __init__(self, n_embd: int, n_head: int, rng: np.random.Generator):
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.q = Linear(n_embd, n_embd, rng)
        self.k = Linear(n_embd, n_embd, rng)
        self.v = Linear(n_embd, n_embd, rng)
        self.proj = Linear(n_embd, n_embd, rng)

    def __call__(self, x: Tensor) -> Tensor:
        b, t, c = x.shape
        dh = c // self.n_head
        scale = dh ** -0.5

        def heads(lin: Linear) -> Tensor:
            return lin(x).reshape(b, t, self.n_head, dh).transpose(1, 2)  # (B,nh,T,dh)

        q, k, v = heads(self.q), heads(self.k), heads(self.v)
        scores = (q @ k.transpose(-1, -2)) * scale  # (B,nh,T,T)
        scores = scores + Tensor(_causal_mask(t), requires_grad=False)
        att = scores.softmax(axis=-1)
        y = att @ v  # (B,nh,T,dh)
        y = y.transpose(1, 2).reshape(b, t, c)
        return self.proj(y)


class MLP(Module):
    def __init__(self, n_embd: int, rng: np.random.Generator):
        self.fc = Linear(n_embd, 4 * n_embd, rng)
        self.proj = Linear(4 * n_embd, n_embd, rng)

    def __call__(self, x: Tensor) -> Tensor:
        return self.proj(self.fc(x).relu())


class Block(Module):
    def __init__(self, n_embd: int, n_head: int, rng: np.random.Generator):
        self.ln1 = LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, rng)
        self.ln2 = LayerNorm(n_embd)
        self.mlp = MLP(n_embd, rng)

    def __call__(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(Module):
    """A small decoder-only transformer. Defaults are toy-scale so it trains fast."""

    def __init__(self, vocab_size: int, block_size: int, n_embd: int = 32,
                 n_head: int = 2, n_layer: int = 2, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.wte = Tensor(rng.standard_normal((vocab_size, n_embd)) * 0.02)
        self.wpe = Tensor(rng.standard_normal((block_size, n_embd)) * 0.02)
        self.blocks = [Block(n_embd, n_head, rng) for _ in range(n_layer)]
        self.lnf = LayerNorm(n_embd)
        self.head = Linear(n_embd, vocab_size, rng)

    def __call__(self, idx: np.ndarray) -> Tensor:
        b, t = idx.shape
        tok = embedding(self.wte, idx)                 # (B,T,C)
        pos = embedding(self.wpe, np.arange(t))        # (T,C)
        x = tok + pos
        for blk in self.blocks:
            x = blk(x)
        x = self.lnf(x)
        return self.head(x)                            # (B,T,V)

    def loss(self, idx: np.ndarray, targets: np.ndarray) -> Tensor:
        logits = self(idx)
        b, t, v = logits.shape
        return cross_entropy(logits.reshape(b * t, v), targets.reshape(b * t))

    def generate(self, idx: np.ndarray, n_new: int, rng: np.random.Generator,
                 temperature: float = 1.0) -> np.ndarray:
        for _ in range(n_new):
            ctx = idx[:, -self.block_size:]
            logits = self(ctx).data[:, -1, :] / max(1e-6, temperature)
            logits -= logits.max(axis=-1, keepdims=True)
            p = np.exp(logits)
            p /= p.sum(axis=-1, keepdims=True)
            nxt = np.array([rng.choice(self.vocab_size, p=p[i]) for i in range(idx.shape[0])])
            idx = np.concatenate([idx, nxt[:, None]], axis=1)
        return idx
