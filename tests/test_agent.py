import unittest

from trainmyai.agent import Agent, safe_calc
from trainmyai.retrieval import Retriever


class TestAgent(unittest.TestCase):
    def test_calc_tool(self):
        r = Agent().answer("what is 6*7")
        self.assertEqual(r["tool"], "calc")
        self.assertEqual(r["answer"], "42")

    def test_safe_calc_rejects_code(self):
        with self.assertRaises(ValueError):
            safe_calc("__import__('os').system('echo hi')")

    def test_retrieval_answer_is_grounded(self):
        rt = Retriever()
        rt.add("The moon orbits the earth once a month.", {"id": "moon"})
        rt.add("Plants use sunlight for energy.", {"id": "plants"})
        r = Agent(rt).answer("what does the moon orbit")
        self.assertEqual(r["tool"], "retrieval")
        self.assertIn("moon", r["answer"].lower())


if __name__ == "__main__":
    unittest.main()
