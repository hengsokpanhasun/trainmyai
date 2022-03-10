import unittest

import numpy as np

from trainmyai.tokenizer import CharTokenizer
from trainmyai.nn import GPT
from trainmyai.optim import Adam
from trainmyai.data import CORPUS, get_batch


class TestModel(unittest.TestCase):
    def test_forward_shape(self):
        tok = CharTokenizer(CORPUS)
        model = GPT(tok.vocab_size, block_size=8, n_embd=16, n_head=2, n_layer=1, seed=0)
        idx = tok.encode(CORPUS)[:16].reshape(2, 8)
        logits = model(idx)
        self.assertEqual(logits.shape, (2, 8, tok.vocab_size))

    def test_training_reduces_loss(self):
        tok = CharTokenizer(CORPUS)
        ids = tok.encode(CORPUS)
        rng = np.random.default_rng(0)
        model = GPT(tok.vocab_size, block_size=16, n_embd=32, n_head=2, n_layer=2, seed=0)
        opt = Adam(model.parameters(), lr=3e-3)
        first = None
        last = None
        for step in range(80):
            x, y = get_batch(ids, 16, 16, rng)
            loss = model.loss(x, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if first is None:
                first = float(loss.data)
            last = float(loss.data)
        self.assertLess(last, first * 0.6)  # clear learning

    def test_generate_length(self):
        tok = CharTokenizer(CORPUS)
        model = GPT(tok.vocab_size, block_size=16, seed=0)
        rng = np.random.default_rng(1)
        out = model.generate(tok.encode("the ")[None, :], 10, rng)
        self.assertEqual(out.shape[1], 4 + 10)


if __name__ == "__main__":
    unittest.main()
