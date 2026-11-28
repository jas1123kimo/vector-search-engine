import importlib.util
import unittest
from engine import Document, ExactIndex, FaissIndex, HashEmbedder, SearchEngine, rrf
from demo import DOCS, metrics, evaluate


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = SearchEngine(DOCS, HashEmbedder())

    def test_sparse(self):
        self.assertEqual(self.engine.search("setup hold slack", mode="sparse")[0]["id"], "timing")

    def test_dense(self):
        idx = ExactIndex(["a", "b"], [[3, 0], [0, 5]])
        self.assertEqual(idx.search([1, 0], 1), [("a", 1.0)])
        with self.assertRaises(ValueError):
            idx.search([1], 1)

    def test_rrf(self):
        self.assertEqual(rrf([["a", "b"], ["c", "b"]])[0][0], "b")
        self.assertEqual(rrf([["a", "a"]]), [("a", 1 / 61)])

    def test_hybrid(self):
        hits = self.engine.search("stacked DRAM memory bandwidth", k=2)
        self.assertEqual(hits[0]["id"], "memory")
        self.assertEqual(len({h["id"] for h in hits}), len(hits))

    def test_rerank(self):
        class FakeReranker:
            def score(self, query, docs):
                return [10 if d.id == "cache" else 0 for d in docs]
        hits = self.engine.search("memory cache bandwidth", k=1, reranker=FakeReranker())
        self.assertEqual(hits[0]["id"], "cache")
        self.assertEqual(hits[0]["rerank_score"], 10)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self.engine.search("  ")
        with self.assertRaises(ValueError):
            SearchEngine([Document("a", "one"), Document("a", "two")], HashEmbedder())

    def test_metrics(self):
        m = metrics(["x", "a", "a"], {"a", "b"}, 3)
        self.assertEqual(m["recall"], .5)
        self.assertEqual(m["mrr"], .5)
        self.assertTrue(0 < m["ndcg"] < 1)
        self.assertEqual(evaluate(self.engine, "hybrid", 3)["queries"], 6)

    @unittest.skipUnless(importlib.util.find_spec("faiss"), "optional FAISS not installed")
    def test_faiss(self):
        idx = FaissIndex(["a", "b"], [[3, 0], [0, 5]])
        self.assertEqual(idx.search([1, 0], 1)[0][0], "a")


if __name__ == "__main__":
    unittest.main()
