import unittest

import numpy as np

from trainmyai.autograd import Tensor, layernorm, cross_entropy


class TestAutograd(unittest.TestCase):
    def test_gradient_check(self):
        """Finite-difference check across matmul, bias broadcast, relu, layernorm, CE."""
        rng = np.random.default_rng(0)
        X = rng.standard_normal((5, 4))
        targets = np.array([0, 2, 1, 2, 0])
        params = {
            "W": Tensor(rng.standard_normal((4, 6)) * 0.5),
            "b": Tensor(rng.standard_normal((6,)) * 0.5),
            "g": Tensor(np.ones(6)),
            "bt": Tensor(np.zeros(6)),
            "W2": Tensor(rng.standard_normal((6, 3)) * 0.5),
        }

        def forward(p):
            x = Tensor(X, requires_grad=False)
            h = (x @ p["W"] + p["b"]).relu()
            h = layernorm(h, p["g"], p["bt"])
            return cross_entropy(h @ p["W2"], targets)

        for k in params:
            params[k].grad = None
        forward(params).backward()
        analytic = {k: params[k].grad.copy() for k in params}

        eps = 1e-6
        worst = 0.0
        for k, P in params.items():
            it = np.nditer(P.data, flags=["multi_index"])
            for _ in it:
                idx = it.multi_index
                orig = P.data[idx]
                P.data[idx] = orig + eps
                lp = forward(params).data
                P.data[idx] = orig - eps
                lm = forward(params).data
                P.data[idx] = orig
                num = (lp - lm) / (2 * eps)
                denom = max(1e-8, abs(analytic[k][idx]) + abs(num))
                worst = max(worst, abs(analytic[k][idx] - num) / denom)
        self.assertLess(worst, 1e-4)

    def test_broadcast_add_backward(self):
        a = Tensor(np.ones((3, 4)))
        b = Tensor(np.ones((4,)))
        (a + b).sum().backward()
        self.assertEqual(a.grad.shape, (3, 4))
        self.assertEqual(b.grad.shape, (4,))
        self.assertTrue(np.allclose(b.grad, 3.0))  # summed over the broadcast axis


if __name__ == "__main__":
    unittest.main()
