"""Deterministic RAG quality telemetry and hallucination abstention guardrails.

Provides per-answer evaluation without requiring extra LLM calls:
- Grounding / Relevance Score (0-100%)
- Citation Coverage (0-100%)
- Confidence Band ("Yüksek", "Orta", "Düşük — Yetersiz Kaynak")
- Strict Low-Relevance Abstention Guardrail to prevent hallucinations
- Latency (ms) tracking
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# Turkish + English stopwords ignored during grounding/lexical overlap scoring
STOPWORDS: Set[str] = {
    # Turkish
    "ve", "veya", "ile", "bir", "bu", "şu", "o", "de", "da", "ki", "mi", "mı",
    "mu", "mü", "ne", "nedir", "nasıl", "neden", "niçin", "hangi", "kim",
    "için", "gibi", "kadar", "daha", "en", "çok", "az", "her", "hiç", "bazı",
    "tüm", "bütün", "olan", "olarak", "ise", "ama", "fakat", "ancak", "çünkü",
    "eğer", "ya", "hem", "ben", "sen", "biz", "siz", "onlar", "bana", "sana",
    "var", "yok", "olur", "oldu", "olan", "etmek", "edilir", "yapılır", "üzerine",
    "hakkında", "ilgili", "göre", "sonra", "önce", "arasında", "içinde", "dışında",
    "bunun", "şunun", "onun", "bunlar", "şunlar", "bunu", "şunu", "onu", "birkaç",
    # English
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "will", "would", "could", "should", "have", "has", "had", "not", "but",
    "what", "when", "where", "which", "who", "why", "how", "can", "all", "any",
    "into", "about", "than", "then", "also", "been", "being", "their", "there",
    "these", "those", "such", "only", "more", "most", "some", "very", "just",
    "your", "our", "its", "they", "them", "you", "she", "him", "her",
}

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9çğıöşüÇĞİÖŞÜ][a-zA-Z0-9çğıöşüÇĞİÖŞÜ_\-/\.]{1,}", re.UNICODE)
CODE_OR_NUMBER_PATTERN = re.compile(
    r"\b(?:[A-ZÇĞİÖŞÜ]{2,}[-\s]?\d{1,5}|\d+(?:[.,]\d+)?%?)\b"
)
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+|\n+")

CONFIDENCE_HIGH = "Yüksek"
CONFIDENCE_MEDIUM = "Orta"
CONFIDENCE_LOW = "Düşük — Yetersiz Kaynak"

DEFAULT_MIN_RELEVANCE = 0.20
DEFAULT_MIN_LEXICAL_OR_SEMANTIC = 0.14


@dataclass
class RAGEvaluation:
    """Structured RAG quality telemetry attached to every assistant response."""

    grounding_score: float
    relevance_score: float
    citation_coverage: float
    confidence_band: str
    latency_ms: float
    sources_used: int
    abstained: bool = False
    abstention_reason: str = ""
    supported_claim_ratio: float = 0.0
    unsupported_numbers: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "grounding_score": round(self.grounding_score, 1),
            "relevance_score": round(self.relevance_score, 1),
            "citation_coverage": round(self.citation_coverage, 1),
            "confidence_band": self.confidence_band,
            "latency_ms": round(self.latency_ms, 1),
            "sources_used": self.sources_used,
            "abstained": self.abstained,
            "abstention_reason": self.abstention_reason,
            "supported_claim_ratio": round(self.supported_claim_ratio, 1),
            "unsupported_numbers": list(self.unsupported_numbers),
        }


def normalize_turkish_lower(text: str) -> str:
    """Lowercase text cleanly handling Turkish dotted/dotless I."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def tokenize_text(text: str, remove_stopwords: bool = True) -> List[str]:
    """Tokenize text while preserving Turkish characters, course codes, and numeric identifiers."""
    if not text:
        return []
    lowered = normalize_turkish_lower(text)
    raw_tokens = TOKEN_PATTERN.findall(lowered)
    tokens: List[str] = []
    for tok in raw_tokens:
        cleaned = tok.strip("._-/")
        if len(cleaned) < 2:
            continue
        if remove_stopwords and cleaned in STOPWORDS:
            continue
        tokens.append(cleaned)
    return tokens


def extract_key_identifiers(text: str) -> Set[str]:
    """Extract course codes, policy numbers, percentages, and standalone numeric tokens."""
    if not text:
        return set()
    matches = CODE_OR_NUMBER_PATTERN.findall(text)
    return {m.strip().lower() for m in matches if m.strip()}


def _get_hit_attr(hit: Any, name: str, default: Any = None) -> Any:
    if isinstance(hit, dict):
        return hit.get(name, default)
    return getattr(hit, name, default)


def should_abstain(
    hits: Sequence[Any],
    min_relevance: float = DEFAULT_MIN_RELEVANCE,
    min_signal: float = DEFAULT_MIN_LEXICAL_OR_SEMANTIC,
) -> Tuple[bool, str]:
    """Strict low-relevance abstention guardrail to prevent hallucination.

    Triggers abstention when:
    1. No chunks were retrieved from the workspace.
    2. Top hybrid score is below `min_relevance`.
    3. Both top semantic vector score AND top lexical score are below `min_signal`.
    """
    if not hits:
        return (
            True,
            "Seçili çalışma alanında bu soruyla eşleşen indekslenmiş bir kaynak bulunamadı.",
        )

    top_hybrid = max(float(_get_hit_attr(h, "hybrid_score", 0.0) or 0.0) for h in hits)
    top_vector = max(float(_get_hit_attr(h, "vector_score", 0.0) or 0.0) for h in hits)
    top_lexical = max(float(_get_hit_attr(h, "lexical_score", 0.0) or 0.0) for h in hits)

    if top_hybrid < min_relevance:
        return (
            True,
            f"En yüksek kaynak alaka düzeyi (%{top_hybrid * 100:.1f}) güvenlik eşiğinin "
            f"(%{min_relevance * 100:.0f}) altında kaldı.",
        )

    if top_vector < min_signal and top_lexical < min_signal:
        return (
            True,
            "Hem anlamsal hem de anahtar kelime eşleşme puanları güvenilir yanıt üretmek "
            "için yetersiz.",
        )

    return False, ""


def build_abstention_message(
    query: str,
    workspace: str,
    reason: str = "",
) -> str:
    """Build a transparent, hallucination-free abstention answer."""
    base = (
        f"Bu bilgi **'{workspace}'** çalışma alanındaki yüklü dokümanlarda yeterli güven "
        "düzeyinde bulunmuyor."
    )
    if reason:
        base += f"\n\n> 🛡️ **Güvenlik Eşiği (Abstention Guardrail):** {reason}"
    base += (
        "\n\n*Öneri:* Doğru çalışma alanını seçtiğinizden emin olun, ilgili dokümanı "
        "yükleyin veya sorunuzu belgedeki terimlerle yeniden ifade edin."
    )
    return base


def classify_confidence(score: float, abstained: bool = False) -> str:
    """Map 0-100 grounding score to human-readable enterprise confidence band."""
    if abstained or score < 40.0:
        return CONFIDENCE_LOW
    if score >= 70.0:
        return CONFIDENCE_HIGH
    return CONFIDENCE_MEDIUM


def _sentence_grounding_stats(
    answer: str,
    context_tokens: Set[str],
    hit_token_sets: List[Set[str]],
) -> Tuple[float, float, float]:
    """Compute token overlap ratio, supported sentence ratio, and source citation coverage."""
    answer_tokens = tokenize_text(answer, remove_stopwords=True)
    if not answer_tokens or not context_tokens:
        return 0.0, 0.0, 0.0

    # 1. Token-level grounding: share of unique content tokens in the answer present in context
    unique_ans = set(answer_tokens)
    matched_tokens = sum(
        1
        for tok in unique_ans
        if tok in context_tokens
        or any(len(tok) >= 4 and (ctx.startswith(tok[:4]) or tok.startswith(ctx[:4])) for ctx in context_tokens)
    )
    token_grounding = matched_tokens / max(len(unique_ans), 1)

    # 2. Sentence-level claim support
    sentences = [s.strip() for s in SENTENCE_SPLIT_PATTERN.split(answer) if len(s.strip()) >= 12]
    if not sentences:
        sentence_support = token_grounding
    else:
        supported = 0
        for sent in sentences:
            s_toks = set(tokenize_text(sent, remove_stopwords=True))
            if not s_toks:
                supported += 1
                continue
            overlap = len(s_toks & context_tokens) / len(s_toks)
            if overlap >= 0.30:
                supported += 1
        sentence_support = supported / len(sentences)

    # 3. Citation coverage: proportion of retrieved hits contributing terms OR explicit [Kaynak N] refs
    explicit_refs = {
        int(m) for m in re.findall(r"\[(?:Kaynak|Source)\s*(\d+)\]", answer, flags=re.IGNORECASE)
    }
    used_sources = 0
    for idx, h_tokens in enumerate(hit_token_sets, start=1):
        if idx in explicit_refs:
            used_sources += 1
        elif h_tokens and len(unique_ans & h_tokens) >= 2:
            used_sources += 1
    citation_coverage = (used_sources / max(len(hit_token_sets), 1)) * 100.0

    return token_grounding, sentence_support, min(100.0, citation_coverage)


def evaluate_rag_response(
    query: str,
    answer: str,
    hits: Sequence[Any],
    latency_ms: float = 0.0,
    abstained: bool = False,
    abstention_reason: str = "",
) -> RAGEvaluation:
    """Evaluate a RAG answer for grounding, retrieval relevance, citation coverage, and confidence."""
    if abstained or not hits:
        top_rel = (
            max((float(_get_hit_attr(h, "hybrid_score", 0.0) or 0.0) for h in hits), default=0.0)
            * 100.0
        )
        return RAGEvaluation(
            grounding_score=round(min(top_rel, 25.0), 1),
            relevance_score=round(top_rel, 1),
            citation_coverage=0.0,
            confidence_band=CONFIDENCE_LOW,
            latency_ms=max(0.0, float(latency_ms)),
            sources_used=len(hits),
            abstained=True,
            abstention_reason=abstention_reason or "Yeterli kaynak bulunamadı.",
            supported_claim_ratio=0.0,
            unsupported_numbers=[],
        )

    hybrid_scores = [float(_get_hit_attr(h, "hybrid_score", 0.0) or 0.0) for h in hits]
    # Weight top-1 heavily plus top-3 average for calibrated relevance
    top_1 = max(hybrid_scores)
    top_3 = sum(sorted(hybrid_scores, reverse=True)[:3]) / min(len(hybrid_scores), 3)
    relevance_score = min(100.0, (0.65 * top_1 + 0.35 * top_3) * 100.0)

    hit_texts = [str(_get_hit_attr(h, "content", "") or "") for h in hits]
    hit_token_sets = [set(tokenize_text(txt, remove_stopwords=True)) for txt in hit_texts]
    context_tokens: Set[str] = set().union(*hit_token_sets) if hit_token_sets else set()

    token_grounding, sentence_support, citation_coverage = _sentence_grounding_stats(
        answer, context_tokens, hit_token_sets
    )

    # Numeric/code faithfulness penalty if answer invents codes/numbers absent from context & query
    context_ids = extract_key_identifiers(" ".join(hit_texts) + " " + query)
    answer_ids = extract_key_identifiers(answer)
    # Ignore small citation indices like "1", "2" when checking unsupported numbers
    unsupported = sorted(
        ident
        for ident in answer_ids
        if ident not in context_ids and not (ident.isdigit() and int(ident) <= len(hits) + 1)
    )
    numeric_penalty = min(20.0, len(unsupported) * 5.0)

    # Combined Grounding Score (0-100%)
    raw_grounding = (
        0.45 * relevance_score
        + 0.35 * (token_grounding * 100.0)
        + 0.20 * (sentence_support * 100.0)
        - numeric_penalty
    )
    grounding_score = max(0.0, min(100.0, raw_grounding))
    confidence = classify_confidence(grounding_score, abstained=False)

    return RAGEvaluation(
        grounding_score=round(grounding_score, 1),
        relevance_score=round(relevance_score, 1),
        citation_coverage=round(citation_coverage, 1),
        confidence_band=confidence,
        latency_ms=round(max(0.0, float(latency_ms)), 1),
        sources_used=len(hits),
        abstained=False,
        abstention_reason="",
        supported_claim_ratio=round(sentence_support * 100.0, 1),
        unsupported_numbers=unsupported,
    )
