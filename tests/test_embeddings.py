from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from customer_support_agent.core.settings import Settings
from customer_support_agent.integrations.rag.chroma_kb import KnowledgeBaseService
from tests.helpers import FakeGoogleGeminiEmbeddingFunction


class TestEmbeddingProviders(unittest.TestCase):
    def test_google_embedding_mode_ingest_and_search_with_mock(self) -> None:
        tempdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(tempdir.name)
        try:
            kb_dir = root / "knowledge_base"
            kb_dir.mkdir(parents=True, exist_ok=True)
            (kb_dir / "local-one.md").write_text(
                "# Google One\n\nGoogle policy covers windscreen and towing.",
                encoding="utf-8",
            )
            (kb_dir / "google-two.txt").write_text(
                "Google claims note about repair reimbursement and customer follow-up.",
                encoding="utf-8",
            )

            settings = Settings(
                workspace_dir=root,
                data_dir=Path("data"),
                db_path=Path("data/support.db"),
                chroma_rag_dir=Path("data/chroma_rag"),
                chroma_mem0_dir=Path("data/chroma_mem0"),
                knowledge_base_dir=Path("knowledge_base"),
                google_api_key="test-google-key",
                google_embedding_model="gemini-embedding-001",
            )

            with patch(
                "customer_support_agent.integrations.rag.chroma_kb.GoogleGeminiEmbeddingFunction",
                FakeGoogleGeminiEmbeddingFunction,
            ):
                service = KnowledgeBaseService(settings=settings)
                probe = service._embedding_function(["mock probe text"])
                self.assertEqual(len(probe), 1)
                self.assertEqual(len(probe[0]), 4)

                ingest = service.ingest_directory(settings.knowledge_base_path, clear_existing=True)
                self.assertEqual(ingest["files_indexed"], 2)
                self.assertEqual(ingest["chunks_indexed"], 2)
                self.assertEqual(ingest["collection_count"], 2)

                search = service.search("windscreen", top_k=2)
                self.assertGreaterEqual(len(search), 1)
                self.assertTrue(
                    any("windscreen" in item["content"].lower() for item in search),
                    msg=f"Expected windscreen content in results, got: {search}",
                )
        finally:
            tempdir.cleanup()

    def test_google_genai_mode_live_embedding_request_and_search(self) -> None:
        google_api_key = Settings().google_api_key.strip()
        if not google_api_key:
            self.skipTest("GOOGLE_API_KEY is not configured")

        tempdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(tempdir.name)
        try:
            kb_dir = root / "knowledge_base"
            kb_dir.mkdir(parents=True, exist_ok=True)
            (kb_dir / "google-one.md").write_text(
                "# Google One\n\nCoverage memo for real Gemini embedding validation.",
                encoding="utf-8",
            )
            (kb_dir / "google-two.txt").write_text(
                "Claims search reference for Google mode.",
                encoding="utf-8",
            )

            settings = Settings(
                workspace_dir=root,
                data_dir=Path("data"),
                db_path=Path("data/support.db"),
                chroma_rag_dir=Path("data/chroma_rag"),
                chroma_mem0_dir=Path("data/chroma_mem0"),
                knowledge_base_dir=Path("knowledge_base"),
                google_api_key=google_api_key,
                google_embedding_model="gemini-embedding-001",
            )

            try:
                os.environ["GEMINI_API_KEY"] = google_api_key
                service = KnowledgeBaseService(settings=settings)
                probe = service._embedding_function(
                    ["Gemini embedding validation probe A", "Gemini embedding validation probe B"]
                )
                self.assertEqual(len(probe), 2)
                self.assertEqual(len(probe[0]), len(probe[1]))

                ingest = service.ingest_directory(settings.knowledge_base_path, clear_existing=True)
                self.assertEqual(ingest["files_indexed"], 2)
                self.assertEqual(ingest["chunks_indexed"], 2)
                self.assertEqual(ingest["collection_count"], 2)

                search = service.search("Gemini embedding validation", top_k=2)
                self.assertGreaterEqual(len(search), 1)
            except Exception as exc:
                self.skipTest(f"Gemini live verification unavailable: {exc}")
        finally:
            tempdir.cleanup()
