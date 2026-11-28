"""Shared Enterprise Grounded RAG Engine for EduBrain-AI.

Used uniformly by Streamlit UI (app.py), CLI (chat_assistant.py), and MCP Server (mcp_server.py).
Combines:
- Multi-workspace Hybrid Retrieval (Vector + BM25/Lexical + RRF)
- Strict Low-Relevance Abstention Guardrail (anti-hallucination)
- Resilient Gemini LLM Fallback Chain (gemini-2.5-flash -> gemini-2.0-flash)
- Deterministic RAG Quality Telemetry (Grounding %, Citation Coverage %, Confidence, Latency ms)
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from rag_evaluator import (
    DEFAULT_MIN_RELEVANCE,
    RAGEvaluation,
    build_abstention_message,
    evaluate_rag_response,
    should_abstain,
)
from vector_store import KnowledgeStore, RetrievalHit, sanitize_workspace_name
from vision_extractor import resolve_api_key

logger = logging.getLogger(__name__)

DEFAULT_CHAT_MODELS: Tuple[str, ...] = ("gemini-2.5-flash", "gemini-2.0-flash")

SYSTEM_GROUNDING_INSTRUCTION = """Sen kurumsal ve akademik dokümanlara dayalı, objektif ve yüksek doğruluklu bir RAG bilgi asistanısın (EduBrain-AI).
KESİN KURALLAR:
1. Cevabını YALNIZCA aşağıda numaralandırılmış "BAĞLAM KAYNAKLARI" bölümündeki doğrulanmış bilgilere dayandır.
2. Bağlamda yer almayan hiçbir bilgiyi, sayıyı, kodu veya tarihi UYDURMA.
3. Cevap bağlamda yoksa açıkça: "Bu bilgi seçili dokümanlarda bulunmuyor." de.
4. Kullandığın her önemli bilgi parçasının yanında ilgili kaynak numarasını [Kaynak 1], [Kaynak 2] biçiminde belirt.
5. Kullanıcının dilinde (Türkçe veya İngilizce) net, yapılandırılmış ve profesyonel yanıt ver."""


@dataclass
class RAGResponse:
    """Complete enterprise RAG response with citations and quality telemetry."""

    answer: str
    workspace: str
    hits: List[RetrievalHit]
    evaluation: RAGEvaluation
    model_used: str
    used_llm: bool = True
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "workspace": self.workspace,
            "answer": self.answer,
            "model_used": self.model_used,
            "used_llm": self.used_llm,
            "evaluation": self.evaluation.to_dict(),
            "sources": [h.to_dict() for h in self.hits],
            "warnings": list(self.warnings),
        }


def format_context_for_prompt(hits: Sequence[RetrievalHit]) -> str:
    """Format retrieved chunks with numbered citation tags, filenames, pages, and sections."""
    blocks: List[str] = []
    for idx, hit in enumerate(hits, start=1):
        header = (
            f"[Kaynak {idx}] Dosya: {hit.source_file} | Sayfa: {hit.page_num} | "
            f"Bölüm: {hit.section_path} | Alaka: %{hit.hybrid_score * 100:.1f}"
        )
        blocks.append(f"{header}\n{hit.content.strip()}")
    return "\n\n---\n\n".join(blocks)


def build_grounded_prompt(
    question: str,
    hits: Sequence[RetrievalHit],
    chat_history: Optional[Sequence[Dict[str, str]]] = None,
) -> str:
    """Construct the full grounded RAG prompt including recent conversation turns."""
    history_lines: List[str] = []
    if chat_history:
        for turn in list(chat_history)[-6:]:
            role = "Kullanıcı" if turn.get("role") == "user" else "Asistan"
            content = str(turn.get("content", "")).strip()
            if content:
                history_lines.append(f"{role}: {content[:600]}")

    history_section = (
        "\n\nSOHBET GEÇMİŞİ (Özet):\n" + "\n".join(history_lines)
        if history_lines
        else ""
    )
    context_section = format_context_for_prompt(hits)

    return (
        f"{SYSTEM_GROUNDING_INSTRUCTION}"
        f"{history_section}\n\n"
        f"BAĞLAM KAYNAKLARI:\n{context_section}\n\n"
        f"KULLANICI SORUSU:\n{question.strip()}\n\n"
        f"KAYNAKLI YANIT:"
    )


def generate_with_gemini_fallback(
    prompt: str,
    api_key: str,
    models: Sequence[str] = DEFAULT_CHAT_MODELS,
    temperature: float = 0.0,
) -> Tuple[str, str]:
    """Generate grounded response using google-genai SDK with resilient model fallback.

    Falls back to legacy google-generativeai if google-genai is not installed.
    Returns (answer_text, model_used).
    """
    errors: List[str] = []

    try:
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore

        client = genai.Client(api_key=api_key)
        for model_name in models:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=temperature),
                )
                text = getattr(response, "text", None) or ""
                if text.strip():
                    return text.strip(), model_name
                errors.append(f"{model_name}: empty response")
            except Exception as exc:  # pragma: no cover - network dependent
                errors.append(f"{model_name}: {exc}")
                logger.warning("Chat model %s failed, trying fallback: %s", model_name, exc)
        raise RuntimeError("Tüm Gemini sohbet modelleri başarısız oldu: " + " | ".join(errors))
    except ImportError:
        pass

    try:
        import google.generativeai as legacy_genai  # type: ignore

        legacy_genai.configure(api_key=api_key)
        for model_name in models:
            try:
                model = legacy_genai.GenerativeModel(model_name)
                response = model.generate_content(prompt)
                text = getattr(response, "text", None) or ""
                if text.strip():
                    return text.strip(), model_name
                errors.append(f"{model_name}: empty response")
            except Exception as exc:  # pragma: no cover - network dependent
                errors.append(f"{model_name}: {exc}")
        raise RuntimeError("Legacy Gemini sohbet modelleri başarısız oldu: " + " | ".join(errors))
    except ImportError as exc:
        raise RuntimeError(
            "Ne 'google-genai' ne de 'google-generativeai' paketi kurulu."
        ) from exc


def _build_extractive_fallback_answer(hits: Sequence[RetrievalHit], note: str) -> str:
    """Create a grounded extractive answer from retrieved passages when LLM is offline."""
    lines = [
        f"*(Not: {note} — Aşağıda hibrit arama ile doğrulanan en alakalı kaynak kesitleri sunulmuştur.)*",
        "",
    ]
    for idx, hit in enumerate(hits[:3], start=1):
        snippet = hit.content.strip().replace("\n", " ")
        if len(snippet) > 360:
            snippet = snippet[:357].rstrip() + "..."
        lines.append(
            f"- **[Kaynak {idx} — {hit.source_file}, Sayfa {hit.page_num}]** {snippet}"
        )
    return "\n".join(lines)


def answer_question(
    question: str,
    store: KnowledgeStore,
    workspace: str = "default",
    k: int = 5,
    alpha: float = 0.55,
    min_relevance: float = DEFAULT_MIN_RELEVANCE,
    chat_history: Optional[Sequence[Dict[str, str]]] = None,
    api_key: Optional[str] = None,
    models: Sequence[str] = DEFAULT_CHAT_MODELS,
    llm_fn: Optional[Callable[[str, str, Sequence[str]], Tuple[str, str]]] = None,
) -> RAGResponse:
    """Execute the full Enterprise Grounded RAG pipeline end-to-end."""
    started = time.perf_counter()
    ws = sanitize_workspace_name(workspace)
    warnings: List[str] = []

    hits = store.hybrid_search(query=question, workspace=ws, k=k, alpha=alpha)

    # Strict Low-Relevance Abstention Guardrail (runs BEFORE LLM call!)
    abstain, reason = should_abstain(hits, min_relevance=min_relevance)
    if abstain:
        latency_ms = (time.perf_counter() - started) * 1000.0
        answer = build_abstention_message(query=question, workspace=ws, reason=reason)
        evaluation = evaluate_rag_response(
            query=question,
            answer=answer,
            hits=hits,
            latency_ms=latency_ms,
            abstained=True,
            abstention_reason=reason,
        )
        return RAGResponse(
            answer=answer,
            workspace=ws,
            hits=hits,
            evaluation=evaluation,
            model_used="abstention-guardrail",
            used_llm=False,
            warnings=warnings,
        )

    prompt = build_grounded_prompt(question=question, hits=hits, chat_history=chat_history)
    offline_mode = os.getenv("EDUBRAIN_OFFLINE", "").strip().lower() in {"1", "true", "yes"}
    resolved_key = None if (offline_mode and api_key is None) else resolve_api_key(api_key)
    used_llm = False
    model_used = "extractive-fallback"

    if llm_fn is not None:
        answer, model_used = llm_fn(prompt, resolved_key or "", models)
        used_llm = True
    elif resolved_key:
        try:
            answer, model_used = generate_with_gemini_fallback(
                prompt=prompt, api_key=resolved_key, models=models
            )
            used_llm = True
        except Exception as exc:  # pragma: no cover - network dependent
            warnings.append(f"Gemini LLM çağrısı başarısız oldu ({exc}); kaynak özet moduna geçildi.")
            answer = _build_extractive_fallback_answer(
                hits, note="Gemini API geçici olarak erişilemedi"
            )
    else:
        warnings.append(
            "GEMINI_API_KEY tanımlı değil; hibrit arama tabanlı kaynak kesit yanıtı üretildi."
        )
        answer = _build_extractive_fallback_answer(
            hits, note="GEMINI_API_KEY yapılandırılmadığı için LLM kapalı"
        )

    latency_ms = (time.perf_counter() - started) * 1000.0
    evaluation = evaluate_rag_response(
        query=question,
        answer=answer,
        hits=hits,
        latency_ms=latency_ms,
        abstained=False,
    )

    return RAGResponse(
        answer=answer,
        workspace=ws,
        hits=hits,
        evaluation=evaluation,
        model_used=model_used,
        used_llm=used_llm,
        warnings=warnings,
    )
