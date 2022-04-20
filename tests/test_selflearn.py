import unittest

from trainmyai.selflearn import SelfLearner
from trainmyai.data import CORPUS


class TestSelfLearn(unittest.TestCase):
    def test_study_improves_and_records_lesson(self):
        sl = SelfLearner(CORPUS, block_size=16, n_embd=16, n_head=2, n_layer=1)
        lesson = sl.study(CORPUS, steps=60, source="corpus")
        self.assertTrue(lesson["improved"])
        self.assertLess(lesson["loss_after"], lesson["loss_before"])
        self.assertEqual(len(sl.memory), 1)
        self.assertEqual(sl.memory[0]["source"], "corpus")

    def test_rejects_too_short_text(self):
        sl = SelfLearner(CORPUS, block_size=16)
        with self.assertRaises(ValueError):
            sl.study("hi", steps=1)


if __name__ == "__main__":
    unittest.main()
