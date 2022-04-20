import unittest

from trainmyai.selfcorrect import self_correct, numeric_verifier, grounding_verifier


class TestSelfCorrect(unittest.TestCase):
    def test_corrects_after_feedback(self):
        def solve(prompt: str) -> str:
            return "the answer is 5" if "feedback" in prompt.lower() else "the answer is 4"

        res = self_correct("2+3?", solve, numeric_verifier(5), max_rounds=3)
        self.assertTrue(res["ok"])
        self.assertEqual(res["rounds"], 2)
        self.assertIn("5", res["answer"])

    def test_gives_up_after_max_rounds(self):
        res = self_correct("q", lambda _p: "nope", numeric_verifier(5), max_rounds=2)
        self.assertFalse(res["ok"])
        self.assertEqual(res["rounds"], 2)

    def test_grounding_verifier(self):
        crit = grounding_verifier("plants convert light into energy", min_overlap=2)
        ok, _ = crit("q", "plants use light")
        self.assertTrue(ok)
        bad, fb = crit("q", "bananas are yellow")
        self.assertFalse(bad)
        self.assertTrue(fb)


if __name__ == "__main__":
    unittest.main()
