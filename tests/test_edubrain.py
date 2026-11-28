"""Comprehensive Enterprise RAG Test Suite for EduBrain-AI.

Covers:
1. Two-stage hybrid Markdown chunking & structured page/header metadata
2. Multi-workspace isolation & Document Manager (list/delete/clear)
3. SHA-256 content-hash deduplication
4. Hybrid Retrieval (Vector + BM25 + exact code/formula/acronym boost + RRF)
5. RAG Evaluator (Grounding %, Citation Coverage %, Confidence Bands, Abstention Guardrail)
6. Resilient Vision Extractor (Markdown/TXT ingestion, Poppler auto-discovery, pypdf fallback)
7. Shared RAG Engine (grounded answer & zero-LLM abstention short-circuit)
8. Local stdio JSON-RPC 2.0 MCP Server (direct dispatch & live stdio subprocess pipe)
9. Module syntax compilation check across all .py files
"""

from __future__ import annotations

import json
import os
import py_compile
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mcp_server
import rag_engine
import rag_evaluator
import vector_store
import vision_extractor


SAMPLE_COURSE_MD = """# Bilgisayar Mühendisliği Ders Notları

## Sayfa 1

### BLM302 Veri Yapıları ve Algoritmalar
BLM302 dersinde Dijkstra en kısa yol algoritması, negatif olmayan kenar ağırlıklarına sahip
graf yapılarında en kısa yolu bulmak için kullanılır. Zaman karmaşıklığı binary heap ile
O((V + E) log V) olarak ifade edilir. Ders kredisi 6 AKTS ve başarı notu alt sınırı 60 puandır.

## Sayfa 2

### MAT-204 Lineer Cebir Özdeğerler
Bir A matrisi için özdeğer denklemi det(A - lambda*I) = 0 şeklindedir.
Eigenvalue ve eigenvector kavramları PCA boyut indirgeme yönteminin temelini oluşturur.
"""

SAMPLE_CORP_MD = """# Kurumsal Bilgi Güvenliği Politikası

## Sayfa 1

### ISO-27001 Şifreleme ve SLA Politikası
Tüm müşteri verileri bekleme durumunda AES-256 ve aktarım sırasında TLS 1.3 ile şifrelenmelidir.
Kritik güvenlik ihlallerinde SLA yanıt süresi en fazla 15 dakikadır.
KVKK Madde 12 kapsamında erişim logları en az 2 yıl saklanır.
"""


class TestHybridChunkingAndMetadata(unittest.TestCase):
    def test_markdown_headers_and_page_numbers_preserved(self) -> None:
        chunks = vector_store.split_markdown_hybrid(
            SAMPLE_COURSE_MD,
            source_file="blm302_notlar.md",
            workspace="ders_notlari",
            chunk_size=350,
            chunk_overlap=40,
        )
        self.assertGreaterEqual(len(chunks), 2)
        pages = {c.metadata["page_num"] for c in chunks}
        self.assertIn(1, pages)
        self.assertIn(2, pages)

        page1_chunks = [c for c in chunks if c.metadata["page_num"] == 1]
        self.assertTrue(
            any("BLM302" in c.metadata["header_3"] for c in page1_chunks),
            "Expected Header 3 metadata to preserve BLM302 section title",
        )
        for c in chunks:
            self.assertEqual(c.metadata["source_file"], "blm302_notlar.md")
            self.assertEqual(c.metadata["workspace"], "ders_notlari")
            self.assertTrue(len(c.metadata["doc_hash"]) == 64)
            self.assertTrue(c.metadata["ingested_at"])

    def test_recursive_splitting_respects_chunk_size(self) -> None:
        long_text = "# Uzun Bölüm\n\n" + ("Yapay zeka sistemlerinde veri kalitesi kritiktir. " * 60)
        chunks = vector_store.split_markdown_hybrid(
            long_text,
            source_file="uzun.md",
            chunk_size=300,
            chunk_overlap=50,
        )
        self.assertGreater(len(chunks), 3)
        for c in chunks:
            self.assertLessEqual(len(c.content), 340)


class TestKnowledgeStoreAndHybridRetrieval(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.store = vector_store.KnowledgeStore(
            db_path=self._tmpdir.name,
            use_remote_embeddings=False,
            enable_chroma_sync=False,
        )

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_sha256_deduplication_blocks_duplicate_chunks(self) -> None:
        res1 = self.store.ingest_markdown(
            SAMPLE_COURSE_MD, source_file="notlar_v1.md", workspace="ders_notlari"
        )
        self.assertEqual(res1.status, "indexed")
        self.assertFalse(res1.skipped)
        self.assertGreater(res1.chunks_added, 0)

        # Uploading identical content under a different filename must still deduplicate!
        res2 = self.store.ingest_markdown(
            SAMPLE_COURSE_MD, source_file="notlar_v1_kopya.md", workspace="ders_notlari"
        )
        self.assertEqual(res2.status, "duplicate")
        self.assertTrue(res2.skipped)
        self.assertEqual(res2.chunks_added, 0)

        docs = self.store.list_indexed_documents("ders_notlari")
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]["chunk_count"], res1.chunks_added)

    def test_multi_workspace_isolation_and_document_manager(self) -> None:
        self.store.ingest_markdown(
            SAMPLE_COURSE_MD, source_file="dersler.md", workspace="ders_notlari"
        )
        self.store.ingest_markdown(
            SAMPLE_CORP_MD, source_file="guvenlik_politikasi.md", workspace="kurumsal_dokumanlar"
        )

        # Ensure workspaces never bleed across each other
        edu_hits = self.store.hybrid_search("ISO-27001 SLA 15 dakika", workspace="ders_notlari")
        corp_hits = self.store.hybrid_search("ISO-27001 SLA 15 dakika", workspace="kurumsal_dokumanlar")

        self.assertTrue(corp_hits)
        self.assertEqual(corp_hits[0].source_file, "guvenlik_politikasi.md")
        self.assertGreater(corp_hits[0].hybrid_score, 0.5)
        if edu_hits:
            self.assertLess(edu_hits[0].hybrid_score, 0.20)

        # Delete document cleanly
        deleted = self.store.delete_document("guvenlik_politikasi.md", workspace="kurumsal_dokumanlar")
        self.assertGreater(deleted, 0)
        self.assertEqual(self.store.list_indexed_documents("kurumsal_dokumanlar"), [])
        # Other workspace remains intact
        self.assertEqual(len(self.store.list_indexed_documents("ders_notlari")), 1)

    def test_hybrid_reranking_prioritizes_exact_course_codes_and_formulas(self) -> None:
        self.store.ingest_markdown(
            SAMPLE_COURSE_MD, source_file="dersler.md", workspace="ders_notlari"
        )
        self.store.ingest_markdown(
            SAMPLE_CORP_MD, source_file="politika.md", workspace="ders_notlari"
        )

        hits_blm = self.store.hybrid_search(
            "BLM302 Dijkstra zaman karmaşıklığı ve 6 AKTS", workspace="ders_notlari", k=3
        )
        self.assertTrue(hits_blm)
        self.assertIn("BLM302", hits_blm[0].content)
        self.assertGreater(hits_blm[0].lexical_score, 0.5)
        self.assertGreater(hits_blm[0].hybrid_score, 0.5)

        hits_iso = self.store.hybrid_search(
            "ISO-27001 AES-256 TLS 1.3 SLA", workspace="ders_notlari", k=3
        )
        self.assertTrue(hits_iso)
        self.assertIn("ISO-27001", hits_iso[0].content)
        self.assertEqual(hits_iso[0].source_file, "politika.md")


class TestRAGEvaluatorAndGuardrails(unittest.TestCase):
    def test_abstention_guardrail_on_empty_or_irrelevant_hits(self) -> None:
        abstain_empty, reason_empty = rag_evaluator.should_abstain([])
        self.assertTrue(abstain_empty)
        self.assertTrue(reason_empty)

        low_hit = vector_store.RetrievalHit(
            chunk_id="c1",
            content="Tamamen alakasız içerik.",
            metadata={"source_file": "a.md", "page_num": 1},
            vector_score=0.05,
            lexical_score=0.0,
            rrf_score=0.01,
            hybrid_score=0.04,
        )
        abstain_low, _ = rag_evaluator.should_abstain([low_hit])
        self.assertTrue(abstain_low)

        ev = rag_evaluator.evaluate_rag_response(
            query="Mars koloni bütçesi nedir?",
            answer=rag_evaluator.build_abstention_message("Mars", "default", "Düşük alaka"),
            hits=[low_hit],
            latency_ms=12.4,
            abstained=True,
            abstention_reason="Düşük alaka",
        )
        self.assertTrue(ev.abstained)
        self.assertEqual(ev.confidence_band, rag_evaluator.CONFIDENCE_LOW)
        self.assertEqual(ev.citation_coverage, 0.0)

    def test_high_grounding_and_unsupported_number_penalty(self) -> None:
        strong_hit = vector_store.RetrievalHit(
            chunk_id="c1",
            content=(
                "ISO-27001 politikasına göre tüm müşteri verileri AES-256 ile şifrelenir "
                "ve kritik güvenlik ihlallerinde SLA yanıt süresi en fazla 15 dakikadır."
            ),
            metadata={"source_file": "politika.md", "page_num": 1},
            vector_score=0.84,
            lexical_score=0.91,
            rrf_score=0.016,
            hybrid_score=0.90,
        )

        grounded_answer = (
            "ISO-27001 politikasına göre müşteri verileri AES-256 ile şifrelenir ve "
            "SLA yanıt süresi en fazla 15 dakikadır [Kaynak 1]."
        )
        ev_good = rag_evaluator.evaluate_rag_response(
            query="ISO-27001 SLA süresi nedir?",
            answer=grounded_answer,
            hits=[strong_hit],
            latency_ms=42.0,
        )
        self.assertFalse(ev_good.abstained)
        self.assertGreaterEqual(ev_good.grounding_score, 70.0)
        self.assertEqual(ev_good.confidence_band, rag_evaluator.CONFIDENCE_HIGH)
        self.assertEqual(ev_good.citation_coverage, 100.0)
        self.assertEqual(ev_good.unsupported_numbers, [])

        hallucinated_answer = (
            "Politikaya göre SLA süresi 999 saat ve ceza 450000 TL olarak belirlenmiştir."
        )
        ev_bad = rag_evaluator.evaluate_rag_response(
            query="ISO-27001 SLA süresi nedir?",
            answer=hallucinated_answer,
            hits=[strong_hit],
            latency_ms=45.0,
        )
        self.assertGreater(len(ev_bad.unsupported_numbers), 0)
        self.assertLess(ev_bad.grounding_score, ev_good.grounding_score)


class TestRAGEngineAndExtractor(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.store = vector_store.KnowledgeStore(
            db_path=self._tmpdir.name,
            use_remote_embeddings=False,
            enable_chroma_sync=False,
        )
        self.store.ingest_markdown(
            SAMPLE_COURSE_MD, source_file="blm302.md", workspace="ders_notlari"
        )

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_abstention_short_circuits_before_llm_call(self) -> None:
        llm_called = {"flag": False}

        def fake_llm(prompt, key, models):
            llm_called["flag"] = True
            return "Uydurma cevap", "fake-model"

        resp = rag_engine.answer_question(
            question="Osmanlı mutfağında hünkar beğendi nasıl pişirilir?",
            store=self.store,
            workspace="ders_notlari",
            llm_fn=fake_llm,
        )
        self.assertTrue(resp.evaluation.abstained)
        self.assertFalse(llm_called["flag"], "LLM must NOT be called when abstention guardrail triggers!")
        self.assertEqual(resp.model_used, "abstention-guardrail")

    def test_grounded_answer_with_mock_llm(self) -> None:
        def fake_llm(prompt, key, models):
            return (
                "BLM302 dersinde Dijkstra algoritmasının zaman karmaşıklığı binary heap ile "
                "O((V + E) log V) olup ders kredisi 6 AKTS ve başarı alt sınırı 60 puandır [Kaynak 1].",
                "gemini-2.5-flash",
            )

        resp = rag_engine.answer_question(
            question="BLM302 Dijkstra zaman karmaşıklığı ve AKTS kredisi nedir?",
            store=self.store,
            workspace="ders_notlari",
            llm_fn=fake_llm,
        )
        self.assertFalse(resp.evaluation.abstained)
        self.assertEqual(resp.model_used, "gemini-2.5-flash")
        self.assertGreaterEqual(resp.evaluation.grounding_score, 65.0)
        self.assertTrue(resp.hits)

    def test_extractor_direct_markdown_and_poppler_discovery(self) -> None:
        md_file = Path(self._tmpdir.name) / "not.md"
        md_file.write_text("# Başlık\n\nTürkçe içerik: ğüşiöç", encoding="utf-8")
        doc = vision_extractor.extract_document(md_file)
        self.assertEqual(doc.file_type, "markdown")
        self.assertEqual(doc.extraction_method, "direct_text")
        self.assertIn("Türkçe içerik", doc.full_markdown)
        self.assertEqual(len(doc.doc_hash), 64)

        # Poppler discovery should return None (PATH), path string, or "" without raising
        poppler = vision_extractor.discover_poppler_path()
        self.assertTrue(poppler is None or isinstance(poppler, str))


class TestMCPServerJSONRPC(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.store = vector_store.KnowledgeStore(
            db_path=self._tmpdir.name,
            use_remote_embeddings=False,
            enable_chroma_sync=False,
        )
        self.store.ingest_markdown(
            SAMPLE_CORP_MD, source_file="iso_policy.md", workspace="kurumsal_dokumanlar"
        )

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_mcp_initialize_list_and_tool_calls(self) -> None:
        init_resp = mcp_server.handle_request(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            store=self.store,
        )
        self.assertIsNotNone(init_resp)
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "edubrain-ai")

        list_resp = mcp_server.handle_request(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            store=self.store,
        )
        tool_names = {t["name"] for t in list_resp["result"]["tools"]}
        self.assertEqual(
            tool_names,
            {"list_workspaces_and_docs", "search_knowledge_base", "ask_grounded_rag"},
        )

        # Call list_workspaces_and_docs
        ws_resp = mcp_server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "list_workspaces_and_docs", "arguments": {"workspace": "kurumsal_dokumanlar"}},
            },
            store=self.store,
        )
        self.assertFalse(ws_resp["result"]["isError"])
        ws_payload = json.loads(ws_resp["result"]["content"][0]["text"])
        self.assertEqual(ws_payload["workspaces"][0]["documents"][0]["source_file"], "iso_policy.md")

        # Call search_knowledge_base
        search_resp = mcp_server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "search_knowledge_base",
                    "arguments": {
                        "query": "ISO-27001 AES-256 SLA 15 dakika",
                        "workspace": "kurumsal_dokumanlar",
                        "top_k": 3,
                    },
                },
            },
            store=self.store,
        )
        search_payload = json.loads(search_resp["result"]["content"][0]["text"])
        self.assertGreaterEqual(search_payload["result_count"], 1)
        self.assertEqual(search_payload["results"][0]["source_file"], "iso_policy.md")

        # Call ask_grounded_rag (offline deterministic mode in unit test)
        prev_offline = os.environ.get("EDUBRAIN_OFFLINE")
        os.environ["EDUBRAIN_OFFLINE"] = "1"
        try:
            ask_resp = mcp_server.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "ask_grounded_rag",
                        "arguments": {
                            "question": "KVKK Madde 12 erişim logları kaç yıl saklanır?",
                            "workspace": "kurumsal_dokumanlar",
                        },
                    },
                },
                store=self.store,
            )
        finally:
            if prev_offline is None:
                os.environ.pop("EDUBRAIN_OFFLINE", None)
            else:
                os.environ["EDUBRAIN_OFFLINE"] = prev_offline
        ask_payload = json.loads(ask_resp["result"]["content"][0]["text"])
        self.assertIn("evaluation", ask_payload)
        self.assertFalse(ask_payload["evaluation"]["abstained"])

    def test_mcp_live_stdio_subprocess(self) -> None:
        requests = [
            {"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 11, "method": "tools/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "search_knowledge_base",
                    "arguments": {"query": "AES-256 TLS 1.3", "workspace": "kurumsal_dokumanlar"},
                },
            },
        ]
        stdin_data = "\n".join(json.dumps(r) for r in requests) + "\n"
        env = os.environ.copy()
        env["EDUBRAIN_DB_PATH"] = self._tmpdir.name
        env["EDUBRAIN_OFFLINE"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "mcp_server.py")],
            input=stdin_data,
            text=True,
            encoding="utf-8",
            capture_output=True,
            env=env,
            timeout=20,
            check=True,
        )
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 3, f"Expected 3 JSON-RPC responses, got: {lines}")
        responses = [json.loads(ln) for ln in lines]
        self.assertEqual([r["id"] for r in responses], [10, 11, 12])
        call_payload = json.loads(responses[2]["result"]["content"][0]["text"])
        self.assertGreaterEqual(call_payload["result_count"], 1)


class TestModuleCompilation(unittest.TestCase):
    def test_all_python_modules_compile_cleanly(self) -> None:
        py_files = [
            REPO_ROOT / "app.py",
            REPO_ROOT / "chat_assistant.py",
            REPO_ROOT / "mcp_server.py",
            REPO_ROOT / "rag_engine.py",
            REPO_ROOT / "rag_evaluator.py",
            REPO_ROOT / "vector_store.py",
            REPO_ROOT / "vision_extractor.py",
        ]
        for path in py_files:
            self.assertTrue(path.is_file(), f"Missing module: {path}")
            py_compile.compile(str(path), doraise=True)


if __name__ == "__main__":
    unittest.main()
