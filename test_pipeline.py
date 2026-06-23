"""
Integration tests for the Call Transcript Analyzer pipeline.

All LLM calls are mocked – no real API keys required.
"""
import os
import sys
import unittest
from unittest.mock import patch

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
import ingestion
import graph


# ---------------------------------------------------------------------------
# Mock LLM responses keyed on system instruction keywords
# ---------------------------------------------------------------------------
def _mock_llm(prompt: str, system_instruction: str = "") -> str:
    si = system_instruction.lower()
    if "summariser" in si or "summary" in si:
        return (
            '{"summary": "Customer called about an unprocessed $50 billing refund '
            'promised during a previous call.", '
            '"action_items": ["Verify refund status", "Email customer confirmation"]}'
        )
    if "analyst" in si or "sentiment" in si or "repeat" in si:
        return (
            '{"sentiment": "Negative", '
            '"tags": ["Billing", "Complaint", "Repeat Call"], '
            '"is_repeat_call": true, '
            '"repeat_call_reason": "Refund approved last week but not processed"}'
        )
    if "audit" in si or "question" in si or "answer" in si:
        return (
            '{"answer": "The customer is calling because a $50 refund approved in a '
            'previous call was never applied to their invoice.", '
            '"quotes": ["I called last week and you guys promised to refund me $50"]}'
        )
    return '{"answer": "ok", "quotes": []}'


SAMPLE_TRANSCRIPT = (
    "Agent: Hello, welcome to customer care. My name is Sarah.\n"
    "Customer: Hello. I am calling because my billing is incorrect. "
    "I called last week and you guys promised to refund me $50, "
    "but I still see it on my invoice.\n"
    "Agent: I'm sorry to hear that. Let me look into this. "
    "I see the refund was approved but not processed. I will process it right now.\n"
    "Customer: Thank you. Please make sure it's done this time.\n"
    "Agent: It is completed. You will see it in 2-3 business days.\n"
    "Customer: No, that's all. Thank you."
)


class TestIngestionAndRetrieval(unittest.TestCase):

    def setUp(self):
        self.test_path = os.path.join(config.TRANSCRIPTS_DIR, "test_call.txt")
        with open(self.test_path, "w", encoding="utf-8") as f:
            f.write(SAMPLE_TRANSCRIPT)

    def tearDown(self):
        if os.path.exists(self.test_path):
            try:
                os.remove(self.test_path)
            except Exception:
                pass

    def test_ingest_creates_chunks(self):
        name = ingestion.ingest_transcript(self.test_path)
        self.assertEqual(name, "test_call.txt")

    def test_retrieval_finds_relevant_chunk(self):
        ingestion.ingest_transcript(self.test_path)
        chunks = ingestion.query_transcript("refund $50", "test_call.txt", k=2)
        self.assertTrue(len(chunks) > 0, "Expected at least one chunk returned")
        joined = " ".join(chunks).lower()
        self.assertIn("refund", joined)


class TestAnalysisGraph(unittest.TestCase):

    def setUp(self):
        self.test_path = os.path.join(config.TRANSCRIPTS_DIR, "test_call.txt")
        with open(self.test_path, "w", encoding="utf-8") as f:
            f.write(SAMPLE_TRANSCRIPT)

    def tearDown(self):
        if os.path.exists(self.test_path):
            try:
                os.remove(self.test_path)
            except Exception:
                pass

    @patch("agents.call_llm", side_effect=_mock_llm)
    def test_analysis_flow(self, _mock):
        result = graph.run_analysis(SAMPLE_TRANSCRIPT, "test_call.txt")

        self.assertEqual(result["sentiment"], "Negative", result.get("errors"))
        self.assertIn("Billing", result["tags"])
        self.assertIn("Repeat Call", result["tags"])
        self.assertIn("Customer called about", result["summary"])
        self.assertEqual(len(result["action_items"]), 2)
        self.assertEqual(result["errors"], [])

    @patch("agents.call_llm", side_effect=_mock_llm)
    def test_qa_flow(self, _mock):
        ingestion.ingest_transcript(self.test_path)
        result = graph.run_qa("Why is the customer calling?", "test_call.txt")

        self.assertIn("refund", result["response"].lower(), result.get("errors"))
        self.assertIn("Key Quotes", result["response"])
        self.assertEqual(result["errors"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
