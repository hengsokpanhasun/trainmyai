import unittest

from trainmyai.retrieval import Retriever


class TestRetrieval(unittest.TestCase):
    def setUp(self):
        self.r = Retriever()
        self.r.add("The sun is a star at the center of the solar system.", {"id": "sun"})
        self.r.add("Photosynthesis lets plants convert light into chemical energy.", {"id": "photo"})
        self.r.add("The moon orbits the earth about once every month.", {"id": "moon"})

    def test_ranks_relevant_doc_first(self):
        hits = self.r.search("how do plants use light energy", k=2)
        self.assertEqual(hits[0]["meta"]["id"], "photo")

    def test_empty_on_no_overlap(self):
        self.assertEqual(self.r.search("quantum chromodynamics lagrangian"), [])

    def test_scores_sorted(self):
        hits = self.r.search("the earth and the moon", k=3)
        scores = [h["score"] for h in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))


if __name__ == "__main__":
    unittest.main()
