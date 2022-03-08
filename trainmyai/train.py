"""CLI: `python -m trainmyai.train --demo` trains the toy model in seconds."""
from __future__ import annotations

import argparse
import time

import numpy as np

from .tokenizer import CharTokenizer
from .nn import GPT
from .optim import Adam
from .data import CORPUS, get_batch


def train_demo(steps: int = 200, block_size: int = 16, batch: int = 16,
               lr: float = 3e-3, seed: int = 0, log_every: int = 50) -> dict:
    tok = CharTokenizer(CORPUS)
    ids = tok.encode(CORPUS)
    rng = np.random.default_rng(seed)
    model = GPT(tok.vocab_size, block_size, seed=seed)
    opt = Adam(model.parameters(), lr=lr)

    curve: list[float] = []
    t0 = time.time()
    for step in range(steps):
        x, y = get_batch(ids, block_size, batch, rng)
        loss = model.loss(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        curve.append(float(loss.data))
        if log_every and (step % log_every == 0 or step == steps - 1):
            print(f"step {step:4d}  loss {loss.data:.3f}")

    print(f"done in {time.time() - t0:.1f}s  first={curve[0]:.3f} final={curve[-1]:.3f}")
    sample = model.generate(tok.encode("the ")[None, :], 60, rng, temperature=0.8)
    print("sample:", repr(tok.decode(sample[0])))
    return {"model": model, "tokenizer": tok, "curve": curve}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="trainmyai.train")
    ap.add_argument("--demo", action="store_true", help="train the toy model")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    train_demo(steps=args.steps, seed=args.seed)


if __name__ == "__main__":
    main()
