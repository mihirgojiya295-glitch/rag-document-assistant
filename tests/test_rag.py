import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from rag import RAGAssistant, chunk_document, evaluate  # noqa: E402


class TestRAG(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assistant = RAGAssistant.from_directory(
            Path(__file__).parent.parent / "data")

    def test_chunking_with_overlap(self):
        chunks = chunk_document("doc", "Title",
                                "One. Two. Three. Four. Five.",
                                max_sentences=3, overlap=1)
        self.assertEqual(len(chunks), 2)
        self.assertIn("Three.", chunks[1].text)  # overlap sentence repeated

    def test_retrieves_relevant_document(self):
        results = self.assistant.retriever.search("What is overfitting?")
        self.assertEqual(results[0][0].doc_id, "machine-learning")

    def test_answer_has_citations(self):
        result = self.assistant.ask("How does hybrid search improve RAG?")
        self.assertTrue(result["citations"])
        self.assertIn("[rag#", result["answer"])

    def test_abstains_on_unrelated_question(self):
        result = self.assistant.ask("What is the capital of France?")
        self.assertEqual(result["citations"], [])

    def test_evaluation_metrics_are_strong(self):
        metrics = evaluate(self.assistant)
        self.assertGreaterEqual(metrics["recall@3"], 0.9)
        self.assertGreaterEqual(metrics["mrr"], 0.8)


if __name__ == "__main__":
    unittest.main()
