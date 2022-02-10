"""
A tiny reverse-mode autograd engine over NumPy arrays.

Everything downstream (the transformer, the training loop) is built on this so the
project is genuinely "from scratch" — no deep-learning framework. Each op records a
local backward closure; `Tensor.backward()` runs reverse-topological accumulation.
"""
from __future__ import annotations

import numpy as np


def _unbroadcast(grad: np.ndarray, shape: tuple) -> np.ndarray:
    """Reduce `grad` back to `shape`, undoing NumPy broadcasting."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad.reshape(shape)


class Tensor:
    def __init__(self, data, _children=(), requires_grad=True):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad: np.ndarray | None = None
        self._backward = lambda: None
        self._prev = set(_children)
        self.requires_grad = requires_grad

    # --- helpers -------------------------------------------------------------
    @property
    def shape(self):
        return self.data.shape

    def _acc(self, g: np.ndarray):
        if self.grad is None:
            self.grad = np.zeros_like(self.data)
        self.grad += g

    # --- elementwise ---------------------------------------------------------
    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        out = Tensor(self.data + other.data, (self, other))

        def _backward():
            if self.requires_grad:
                self._acc(_unbroadcast(out.grad, self.data.shape))
            if other.requires_grad:
                other._acc(_unbroadcast(out.grad, other.data.shape))

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        out = Tensor(self.data * other.data, (self, other))

        def _backward():
            if self.requires_grad:
                self._acc(_unbroadcast(other.data * out.grad, self.data.shape))
            if other.requires_grad:
                other._acc(_unbroadcast(self.data * out.grad, other.data.shape))

        out._backward = _backward
        return out

    def __truediv__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        out = Tensor(self.data / other.data, (self, other))

        def _backward():
            if self.requires_grad:
                self._acc(_unbroadcast(out.grad / other.data, self.data.shape))
            if other.requires_grad:
                other._acc(_unbroadcast(-out.grad * self.data / (other.data ** 2), other.data.shape))

        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        return self + (-other)

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return (-self) + other

    # --- reductions & shape --------------------------------------------------
    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,))

        def _backward():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self._acc(np.ones_like(self.data) * g)

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    def reshape(self, *shape):
        out = Tensor(self.data.reshape(*shape), (self,))

        def _backward():
            self._acc(out.grad.reshape(self.data.shape))

        out._backward = _backward
        return out

    def transpose(self, ax1, ax2):
        out = Tensor(np.swapaxes(self.data, ax1, ax2), (self,))

        def _backward():
            self._acc(np.swapaxes(out.grad, ax1, ax2))

        out._backward = _backward
        return out

    def matmul(self, other):
        out = Tensor(self.data @ other.data, (self, other))

        def _backward():
            g = out.grad
            if self.requires_grad:
                self._acc(_unbroadcast(g @ np.swapaxes(other.data, -1, -2), self.data.shape))
            if other.requires_grad:
                other._acc(_unbroadcast(np.swapaxes(self.data, -1, -2) @ g, other.data.shape))

        out._backward = _backward
        return out

    def __matmul__(self, other):
        return self.matmul(other)

    # --- nonlinearities ------------------------------------------------------
    def relu(self):
        out = Tensor(np.maximum(0.0, self.data), (self,))

        def _backward():
            self._acc((self.data > 0) * out.grad)

        out._backward = _backward
        return out

    def sqrt(self):
        s = np.sqrt(self.data)
        out = Tensor(s, (self,))

        def _backward():
            self._acc(out.grad / (2.0 * s))

        out._backward = _backward
        return out

    def softmax(self, axis=-1):
        x = self.data - self.data.max(axis=axis, keepdims=True)
        e = np.exp(x)
        s = e / e.sum(axis=axis, keepdims=True)
        out = Tensor(s, (self,))

        def _backward():
            dot = (out.grad * s).sum(axis=axis, keepdims=True)
            self._acc(s * (out.grad - dot))

        out._backward = _backward
        return out

    # --- backprop ------------------------------------------------------------
    def backward(self):
        topo, visited = [], set()

        def build(v):
            if id(v) not in visited:
                visited.add(id(v))
                for c in v._prev:
                    build(c)
                topo.append(v)

        build(self)
        self.grad = np.ones_like(self.data)
        for v in reversed(topo):
            v._backward()


def embedding(weight: Tensor, idx: np.ndarray) -> Tensor:
    """Row lookup `weight[idx]` with a scatter-add backward."""
    out = Tensor(weight.data[idx], (weight,))

    def _backward():
        if weight.requires_grad:
            if weight.grad is None:
                weight.grad = np.zeros_like(weight.data)
            np.add.at(weight.grad, idx, out.grad)

    out._backward = _backward
    return out


def layernorm(x: Tensor, gamma: Tensor, beta: Tensor, eps: float = 1e-5) -> Tensor:
    """Composed from primitives, so it is differentiable end-to-end."""
    mu = x.mean(axis=-1, keepdims=True)
    xm = x - mu
    var = (xm * xm).mean(axis=-1, keepdims=True)
    std = (var + eps).sqrt()
    return (xm / std) * gamma + beta


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Fused softmax + negative-log-likelihood over the last axis. logits: (N, V)."""
    z = logits.data - logits.data.max(axis=-1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(axis=-1, keepdims=True)
    n = targets.shape[0]
    loss = -np.log(p[np.arange(n), targets] + 1e-12).mean()
    out = Tensor(loss, (logits,))

    def _backward():
        d = p.copy()
        d[np.arange(n), targets] -= 1.0
        d /= n
        logits._acc(d * out.grad)

    out._backward = _backward
    return out
