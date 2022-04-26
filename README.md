# TrainMyAI

A **from‑scratch** language‑model training and self‑improvement framework. It has
its own automatic‑differentiation engine, a decoder‑only transformer built on top
of it, and the pieces modern assistants are made of: retrieval‑augmented
generation, web search + crawl, a self‑correcting answer loop, and a self‑learning
training loop.

Everything is NumPy‑only — no deep‑learning framework. The model is deliberately
**toy‑scale so it trains in seconds** (a real training run would take far too long
to be a useful demo); the architecture is the same one that scales.

> Python · NumPy only · own autograd (gradient‑checked) · stdlib tests · MIT

## What's inside

| Module | What it is |
|--------|------------|
| `autograd.py` | a tiny reverse‑mode autodiff engine over NumPy (matmul, broadcasting, softmax, layernorm, fused cross‑entropy) — **finite‑difference gradient‑checked** |
| `nn.py` | a decoder‑only transformer: causal self‑attention, MLP blocks, residual + layernorm, token/positional embeddings |
| `optim.py` · `tokenizer.py` · `data.py` | Adam, a char tokenizer **and a minimal byte‑pair tokenizer**, batching + a small embedded corpus |
| `retrieval.py` | a TF‑IDF retriever — the retrieval half of RAG |
| `websearch.py` | a `Fetcher`‑based web search + breadth‑first **crawler** (page/depth/domain budgets), HTML→text, a results parser |
| `selfcorrect.py` | a propose → critique → revise loop with pluggable verifiers (numeric, grounding) |
| `selflearn.py` | a self‑learning loop: study text (incl. crawled pages), train, measure improvement, keep a memory of lessons |
| `agent.py` | an agent that combines **tool use** (safe calculator), **retrieval**, and **self‑correction** |

## Quick start

```bash
pip install -r requirements.txt

# train the toy transformer from scratch (a few seconds) and sample from it
python -m trainmyai.train --demo
```

```
step    0  loss 3.865
step   50  loss 2.074
step  100  loss 0.927
step  149  loss 0.555
done in 3.0s  first=3.865 final=0.555
sample: 'the ... is power and cu...'
```

## Use the pieces

```python
import numpy as np
from trainmyai import GPT, Adam, CharTokenizer, Retriever, Agent, SelfLearner

# 1. train a model (next-token prediction, real backprop)
tok = CharTokenizer(text); model = GPT(tok.vocab_size, block_size=16)

# 2. retrieval-augmented, self-correcting agent with tool use
rag = Retriever(); rag.add("The moon orbits the earth once a month.")
print(Agent(rag).answer("what does the moon orbit"))   # grounded, extractive
print(Agent().answer("what is 6*7"))                    # routes to the calculator

# 3. self-learning loop that improves and remembers what it studied
learner = SelfLearner(base_text=text)
print(learner.study(new_text, steps=100))               # {loss_before, loss_after, improved}
```

## Self‑correction

```python
from trainmyai import self_correct, numeric_verifier
res = self_correct("2+3?", solve=my_model, critique=numeric_verifier(5))
# proposes, checks the answer, feeds back the error, and revises until correct
```

## Design notes

- **Correctness first.** The autograd engine is validated by a finite‑difference
  gradient check (`tests/test_autograd.py`) to ~1e‑9 before anything is built on
  it, so training is trustworthy rather than hopeful.
- **Offline‑testable I/O.** Web fetching is behind a `Fetcher` interface, so the
  crawler and search are fully covered by tests with a fake fetcher (no network).
- **Toy‑scale on purpose.** Defaults (`n_embd=32, n_head=2, n_layer=2`) keep the
  demo to seconds. Scale the same code up for real training.

## Tests

```bash
python -m unittest discover -s tests -t .   # 24 tests: autograd, model, RAG, crawl, agent, ...
```

## License

MIT © 2022 Sun Hengsokpanha
