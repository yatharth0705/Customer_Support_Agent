from __future__ import annotations

import gc
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from customer_support_agent.api import dependencies as api_deps
from customer_support_agent.api.app_factory import create_app
from customer_support_agent.core import settings as core_settings
from customer_support_agent.core.settings import Settings
from customer_support_agent.repositories.sqlite import base as sqlite_base
from customer_support_agent.repositories.sqlite.customer import CustomersRepository
from customer_support_agent.repositories.sqlite.drafts import DraftsRepository
from customer_support_agent.repositories.sqlite.tickets import TicketsRepository
from customer_support_agent.services.draft_service import DraftService
from customer_support_agent.services.knowledge_service import KnowledgeService
from tests.helpers import FakeGoogleGeminiEmbeddingFunction


class FakeCopilot:
    def __init__(self) -> None:
        self._memories: dict[str, list[dict[str, object]]] = {}

    @staticmethod
    def _scope_keys(customer_email: str, customer_company: str | None) -> list[str]:
        keys = [customer_email.strip().lower()]
        if customer_company:
            normalized = "".join(
                ch if ch.isalnum() else "-" for ch in customer_company.strip().lower()
            ).strip("-")
            if normalized:
                keys.append(f"company::{normalized}")
        return list(dict.fromkeys(keys))

    def generate_draft(self, ticket: dict, customer: dict) -> dict[str, object]:
        draft_text = (
            f"Draft for {customer.get('email')} regarding ticket {ticket.get('id')}: "
            f"{ticket.get('subject')}"
        )
        return {
            "draft": draft_text,
            "context_used": {
                "version": 2,
                "ticket": {
                    "id": ticket.get("id"),
                    "subject": ticket.get("subject"),
                    "priority": ticket.get("priority"),
                    "status": ticket.get("status"),
                },
                "customer": {
                    "id": customer.get("id"),
                    "email": customer.get("email"),
                    "name": customer.get("name"),
                    "company": customer.get("company"),
                },
                "signals": {
                    "memory_hit_count": 0,
                    "knowledge_hit_count": 0,
                    "tool_call_count": 0,
                    "tool_error_count": 0,
                    "knowledge_sources": [],
                },
                "highlights": {"memory": [], "knowledge": [], "tools": []},
                "memory_hits": [],
                "knowledge_hits": [],
                "tool_calls": [],
                "errors": [],
            },
        }

    def save_accepted_resolution(
        self,
        customer_email: str,
        customer_company: str | None,
        ticket_subject: str,
        ticket_description: str,
        draft_content: str,
        context_used: dict | None = None,
    ) -> None:
        memory = {
            "memory": (
                f"Approved recommendation for {ticket_subject}: {draft_content}"
            ),
            "score": 1.0,
            "metadata": {
                "ticket_subject": ticket_subject,
                "ticket_description": ticket_description,
                "context_used": context_used or {},
            },
        }
        for key in self._scope_keys(customer_email, customer_company):
            self._memories.setdefault(key, []).append(memory)

    def list_customer_memories(
        self,
        customer_email: str,
        customer_company: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, object]]:
        hits = self._collect(customer_email, customer_company)
        return hits[: max(1, limit)]

    def search_customer_memories(
        self,
        customer_email: str,
        query: str,
        customer_company: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, object]]:
        query_lower = query.strip().lower()
        if not query_lower:
            return []
        hits = [
            item
            for item in self._collect(customer_email, customer_company)
            if query_lower in str(item.get("memory", "")).lower()
        ]
        return hits[: max(1, limit)]

    def _collect(
        self,
        customer_email: str,
        customer_company: str | None,
    ) -> list[dict[str, object]]:
        collected: list[dict[str, object]] = []
        seen: set[str] = set()
        for key in self._scope_keys(customer_email, customer_company):
            for item in self._memories.get(key, []):
                memory_text = str(item.get("memory", "")).strip()
                if not memory_text or memory_text.lower() in seen:
                    continue
                seen.add(memory_text.lower())
                collected.append(item)
        return collected


class ApiHarnessTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmpdir.name)
        self.kb_dir = self.root / "knowledge_base"
        self.kb_dir.mkdir(parents=True, exist_ok=True)
        (self.kb_dir / "policy-one.md").write_text(
            "# Policy One\n\nCoverage includes repair, towing, and rental support.",
            encoding="utf-8",
        )
        (self.kb_dir / "policy-two.txt").write_text(
            "Customer support notes about documentation and claims processing.",
            encoding="utf-8",
        )

        self.settings = Settings(
            workspace_dir=self.root,
            data_dir=Path("data"),
            db_path=Path("data/support.db"),
            chroma_rag_dir=Path("data/chroma_rag"),
            chroma_mem0_dir=Path("data/chroma_mem0"),
            knowledge_base_dir=Path("knowledge_base"),
            google_api_key="test-google-key",
            google_embedding_model="gemini-embedding-001",
            groq_api_key="test-groq-key",
            groq_model="llama-3.1-8b-instant",
            llm_temperature=0.2,
            rag_top_k=3,
            mem0_top_k=3,
        )

        self.patchers = [
            patch.object(core_settings, "get_settings", return_value=self.settings),
            patch.object(sqlite_base, "get_settings", return_value=self.settings),
            patch.object(api_deps, "get_settings", return_value=self.settings),
            patch(
                "customer_support_agent.integrations.rag.chroma_kb.GoogleGeminiEmbeddingFunction",
                FakeGoogleGeminiEmbeddingFunction,
            ),
        ]
        for patcher in self.patchers:
            patcher.start()

        self.fake_copilot = FakeCopilot()
        self.draft_service = DraftService()
        self.knowledge_service = KnowledgeService(settings=self.settings)
        self.customers_repo = CustomersRepository()
        self.tickets_repo = TicketsRepository()
        self.drafts_repo = DraftsRepository()

        self.app = create_app(self.settings)
        self.app.dependency_overrides[api_deps.get_customers_repository] = lambda: self.customers_repo
        self.app.dependency_overrides[api_deps.get_tickets_repository] = lambda: self.tickets_repo
        self.app.dependency_overrides[api_deps.get_drafts_repository] = lambda: self.drafts_repo
        self.app.dependency_overrides[api_deps.get_draft_service] = lambda: self.draft_service
        self.app.dependency_overrides[api_deps.get_knowledge_service] = lambda: self.knowledge_service
        self.app.dependency_overrides[api_deps.get_copilot_or_503] = lambda: self.fake_copilot
        self.app.dependency_overrides[api_deps.get_copilot] = lambda: self.fake_copilot

        self.client = TestClient(self.app)
        self.client.__enter__()

    def tearDown(self) -> None:
        self.client.__exit__(None, None, None)
        self.app.dependency_overrides.clear()
        del self.knowledge_service
        del self.drafts_repo
        del self.tickets_repo
        del self.customers_repo
        del self.fake_copilot
        del self.draft_service
        gc.collect()
        for patcher in reversed(self.patchers):
            patcher.stop()
        gc.collect()
        self.tmpdir.cleanup()

    def _ticket_payload(self) -> dict[str, object]:
        return {
            "customer_email": "alex@example.com",
            "customer_name": "Alex Rivera",
            "customer_company": "Acme Logistics",
            "subject": "Windshield claim",
            "description": "The windshield was damaged during a storm and needs review.",
            "priority": "high",
            "auto_generate": False,
        }


class TestOpenApiCoverage(ApiHarnessTestCase):
    def test_openapi_matches_expected_endpoints(self) -> None:
        response = self.client.get("/openapi.json")
        self.assertEqual(response.status_code, 200)
        openapi = response.json()

        actual = {
            (path, method)
            for path, methods in openapi["paths"].items()
            for method in methods.keys()
            if method in {"get", "post", "patch"}
        }
        expected = {
            ("/health", "get"),
            ("/api/tickets", "get"),
            ("/api/tickets", "post"),
            ("/api/tickets/{ticket_id}", "get"),
            ("/api/tickets/{ticket_id}/generate-draft", "post"),
            ("/api/drafts/{ticket_id}", "get"),
            ("/api/drafts/{draft_id}", "patch"),
            ("/api/knowledge/ingest", "post"),
            ("/api/customers/{customer_id}/memories", "get"),
            ("/api/customers/{customer_id}/memory-search", "get"),
        }

        self.assertEqual(actual, expected)


class TestEndpointHappyPaths(ApiHarnessTestCase):
    def test_health_ticket_and_draft_flow(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

        response = self.client.get("/api/tickets")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [])

        payload = self._ticket_payload()
        created = self.client.post("/api/tickets", json=payload)
        self.assertEqual(created.status_code, 200)
        ticket = created.json()
        self.assertEqual(ticket["customer_email"], payload["customer_email"])
        self.assertEqual(ticket["subject"], payload["subject"])
        self.assertEqual(ticket["status"], "open")

        ticket_id = int(ticket["id"])
        customer_id = int(ticket["customer_id"])

        duplicate = self.client.post("/api/tickets", json=payload)
        self.assertEqual(duplicate.status_code, 200)
        duplicate_ticket = duplicate.json()
        self.assertNotEqual(int(duplicate_ticket["id"]), ticket_id)
        self.assertEqual(int(duplicate_ticket["customer_id"]), customer_id)

        listed = self.client.get("/api/tickets")
        self.assertEqual(listed.status_code, 200)
        listed_tickets = listed.json()
        self.assertEqual(len(listed_tickets), 2)

        retrieved = self.client.get(f"/api/tickets/{ticket_id}")
        self.assertEqual(retrieved.status_code, 200)
        self.assertEqual(retrieved.json()["id"], ticket["id"])
        self.assertEqual(retrieved.json()["subject"], payload["subject"])

    def test_complete_business_flow(self) -> None:
        payload = self._ticket_payload()

        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        self.assertEqual(self.client.get("/api/tickets").json(), [])

        created = self.client.post("/api/tickets", json=payload).json()
        ticket_id = int(created["id"])
        customer_id = int(created["customer_id"])

        retrieved_ticket = self.client.get(f"/api/tickets/{ticket_id}")
        self.assertEqual(retrieved_ticket.status_code, 200)
        self.assertEqual(retrieved_ticket.json()["id"], created["id"])

        ingest = self.client.post("/api/knowledge/ingest", json={"clear_existing": False})
        self.assertEqual(ingest.status_code, 200)
        ingest_body = ingest.json()
        self.assertEqual(ingest_body["files_indexed"], 2)
        self.assertEqual(ingest_body["chunks_indexed"], 2)
        self.assertEqual(ingest_body["collection_count"], 2)

        memories_before = self.client.get(f"/api/customers/{customer_id}/memories")
        self.assertEqual(memories_before.status_code, 200)
        self.assertEqual(memories_before.json()["memories"], [])

        memory_search_before = self.client.get(
            f"/api/customers/{customer_id}/memory-search",
            params={"query": "Windshield", "limit": 5},
        )
        self.assertEqual(memory_search_before.status_code, 200)
        self.assertEqual(memory_search_before.json()["results"], [])

        generated = self.client.post(f"/api/tickets/{ticket_id}/generate-draft")
        self.assertEqual(generated.status_code, 200)
        generated_body = generated.json()
        self.assertEqual(generated_body["ticket_id"], ticket_id)
        draft = generated_body["draft"]
        self.assertTrue(draft["content"])
        draft_id = int(draft["id"])

        persisted_draft = self.drafts_repo.get_by_id(draft_id)
        self.assertIsNotNone(persisted_draft)
        self.assertEqual(int(persisted_draft["ticket_id"]), ticket_id)

        fetched_draft = self.client.get(f"/api/drafts/{ticket_id}")
        self.assertEqual(fetched_draft.status_code, 200)
        self.assertEqual(int(fetched_draft.json()["id"]), draft_id)
        self.assertEqual(fetched_draft.json()["content"], draft["content"])

        updated_content = draft["content"] + "\n\nApproved by adjuster."
        updated = self.client.patch(
            f"/api/drafts/{draft_id}",
            json={"content": updated_content, "status": "accepted"},
        )
        self.assertEqual(updated.status_code, 200)
        updated_body = updated.json()
        self.assertEqual(updated_body["content"], updated_content)
        self.assertEqual(updated_body["status"], "accepted")

        resolved_ticket = self.client.get(f"/api/tickets/{ticket_id}")
        self.assertEqual(resolved_ticket.status_code, 200)
        self.assertEqual(resolved_ticket.json()["status"], "resolved")

        refreshed_draft = self.client.get(f"/api/drafts/{ticket_id}")
        self.assertEqual(refreshed_draft.status_code, 200)
        self.assertEqual(refreshed_draft.json()["content"], updated_content)
        self.assertEqual(refreshed_draft.json()["status"], "accepted")

        memories_after = self.client.get(f"/api/customers/{customer_id}/memories")
        self.assertEqual(memories_after.status_code, 200)
        self.assertGreaterEqual(len(memories_after.json()["memories"]), 1)

        memory_search_after = self.client.get(
            f"/api/customers/{customer_id}/memory-search",
            params={"query": "Approved recommendation", "limit": 5},
        )
        self.assertEqual(memory_search_after.status_code, 200)
        self.assertGreaterEqual(len(memory_search_after.json()["results"]), 1)
        self.assertIn(
            "Approved recommendation",
            memory_search_after.json()["results"][0]["memory"],
        )

    def test_knowledge_ingest_clear_existing_modes(self) -> None:
        first = self.client.post("/api/knowledge/ingest", json={"clear_existing": False})
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json()["collection_count"], 2)

        (self.kb_dir / "policy-three.md").write_text(
            "# Policy Three\n\nAdditional policy guidance for repairs and claims.",
            encoding="utf-8",
        )

        second = self.client.post("/api/knowledge/ingest", json={"clear_existing": False})
        self.assertEqual(second.status_code, 200)
        self.assertEqual(second.json()["files_indexed"], 3)
        self.assertEqual(second.json()["chunks_indexed"], 3)
        self.assertEqual(second.json()["collection_count"], 3)

        (self.kb_dir / "policy-two.txt").unlink()

        third = self.client.post("/api/knowledge/ingest", json={"clear_existing": True})
        self.assertEqual(third.status_code, 200)
        self.assertEqual(third.json()["files_indexed"], 2)
        self.assertEqual(third.json()["chunks_indexed"], 2)
        self.assertEqual(third.json()["collection_count"], 2)


class TestEndpointValidationAndErrorPaths(ApiHarnessTestCase):
    def test_ticket_validation_and_not_found_paths(self) -> None:
        missing_required = self.client.post(
            "/api/tickets",
            json={"customer_email": "alex@example.com", "subject": "Too short"},
        )
        self.assertEqual(missing_required.status_code, 422)

        invalid_priority = self.client.post(
            "/api/tickets",
            json={**self._ticket_payload(), "priority": "super-high"},
        )
        self.assertEqual(invalid_priority.status_code, 422)

        invalid_ticket_id = self.client.get("/api/tickets/not-an-int")
        self.assertEqual(invalid_ticket_id.status_code, 422)

        missing_ticket = self.client.get("/api/tickets/999999")
        self.assertEqual(missing_ticket.status_code, 404)

    def test_draft_validation_and_not_found_paths(self) -> None:
        payload = self._ticket_payload()
        created = self.client.post("/api/tickets", json=payload).json()
        ticket_id = int(created["id"])

        missing_draft = self.client.get(f"/api/drafts/{ticket_id}")
        self.assertEqual(missing_draft.status_code, 404)

        missing_generate_ticket = self.client.post("/api/tickets/999999/generate-draft")
        self.assertEqual(missing_generate_ticket.status_code, 404)

        invalid_generate_ticket = self.client.post("/api/tickets/not-an-int/generate-draft")
        self.assertEqual(invalid_generate_ticket.status_code, 422)

        generated = self.client.post(f"/api/tickets/{ticket_id}/generate-draft")
        self.assertEqual(generated.status_code, 200)
        draft_id = int(generated.json()["draft"]["id"])

        invalid_status = self.client.patch(
            f"/api/drafts/{draft_id}",
            json={"status": "maybe"},
        )
        self.assertEqual(invalid_status.status_code, 422)

        missing_draft_id = self.client.patch("/api/drafts/999999", json={"status": "accepted"})
        self.assertEqual(missing_draft_id.status_code, 404)

        invalid_draft_id = self.client.patch("/api/drafts/not-an-int", json={"status": "accepted"})
        self.assertEqual(invalid_draft_id.status_code, 422)

    def test_memory_validation_and_not_found_paths(self) -> None:
        payload = self._ticket_payload()
        created = self.client.post("/api/tickets", json=payload).json()
        customer_id = int(created["customer_id"])

        missing_customer = self.client.get("/api/customers/999999/memories")
        self.assertEqual(missing_customer.status_code, 404)

        missing_customer_search = self.client.get(
            "/api/customers/999999/memory-search",
            params={"query": "test", "limit": 5},
        )
        self.assertEqual(missing_customer_search.status_code, 404)

        empty_query = self.client.get(
            f"/api/customers/{customer_id}/memory-search",
            params={"query": "   ", "limit": 5},
        )
        self.assertEqual(empty_query.status_code, 400)

        invalid_limit = self.client.get(
            f"/api/customers/{customer_id}/memory-search",
            params={"query": "test", "limit": "abc"},
        )
        self.assertEqual(invalid_limit.status_code, 422)

        negative_limit = self.client.get(
            f"/api/customers/{customer_id}/memory-search",
            params={"query": "test", "limit": -10},
        )
        self.assertEqual(negative_limit.status_code, 200)
        self.assertLessEqual(len(negative_limit.json()["results"]), 1)

    def test_knowledge_ingest_validation(self) -> None:
        invalid_body = self.client.post("/api/knowledge/ingest")
        self.assertEqual(invalid_body.status_code, 422)
