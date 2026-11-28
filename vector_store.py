"""Enterprise Multi-Workspace Hybrid Vector Store for EduBrain-AI.

Features:
- Multi-workspace isolation (e.g., default, ders_notlari, kurumsal_dokumanlar, custom)
- SHA-256 content-hash deduplication (prevents duplicate chunks across re-uploads)
- Two-stage hybrid chunking (Markdown headers #/##/### + Recursive character chunking)
- Document Manager APIs: list_indexed_documents(), delete_document(), clear_workspace()
- Hybrid Retrieval: Semantic vector cosine similarity + Okapi BM25 & exact-code lexical
  scoring combined with Reciprocal Rank Fusion (RRF)
- Dual persistence: Native ChromaDB vector sync when installed + built-in SQLite & NumPy
  persistent store (works cleanly on Python 3.10-3.14 and offline environments)
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from dotenv import load_dotenv

from rag_evaluator import (
    extract_key_identifiers,
    normalize_turkish_lower,
    tokenize_text,
)

load_dotenv(override=False)
logger = logging.getLogger(__name__)

DEFAULT_WORKSPACES: Tuple[str, ...] = (
    "default",
    "ders_notlari",
    "kurumsal_dokumanlar",
)
DEFAULT_EMBEDDING_MODELS: Tuple[str, ...] = (
    "gemini-embedding-001",
    "models/gemini-embedding-001",
    "text-embedding-004",
)
LOCAL_EMBEDDING_MODEL = "local-hash-384"
LOCAL_EMBEDDING_DIM = 384

HEADER_PATTERN = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
PAGE_HEADER_PATTERN = re.compile(r"^(?:Sayfa|Page)\s+(\d+)\b", re.IGNORECASE)


@dataclass
class TextChunk:
    """Single chunk produced by the two-stage hybrid Markdown/recursive splitter."""

    chunk_id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class IngestResult:
    """Result metadata returned when indexing a document into a workspace."""

    workspace: str
    source_file: str
    doc_hash: str
    status: str  # "indexed", "duplicate", "empty"
    chunks_added: int
    skipped: bool = False
    message: str = ""
    embedding_model: str = ""


@dataclass
class RetrievalHit:
    """Single ranked document chunk returned by hybrid search."""

    chunk_id: str
    content: str
    metadata: Dict[str, Any]
    vector_score: float
    lexical_score: float
    rrf_score: float
    hybrid_score: float

    @property
    def source_file(self) -> str:
        return str(self.metadata.get("source_file", "Bilinmeyen Kaynak"))

    @property
    def page_num(self) -> int:
        return int(self.metadata.get("page_num", 1) or 1)

    @property
    def section_path(self) -> str:
        parts = [
            str(self.metadata.get(k, "")).strip()
            for k in ("header_1", "header_2", "header_3")
            if str(self.metadata.get(k, "")).strip()
        ]
        return " > ".join(parts) if parts else "Genel"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source_file": self.source_file,
            "page_num": self.page_num,
            "section": self.section_path,
            "vector_score": round(self.vector_score, 4),
            "lexical_score": round(self.lexical_score, 4),
            "rrf_score": round(self.rrf_score, 4),
            "hybrid_score": round(self.hybrid_score, 4),
            "content": self.content,
            "metadata": dict(self.metadata),
        }


def sanitize_workspace_name(workspace: Optional[str]) -> str:
    """Normalize workspace name to safe identifier [a-z0-9_-]{1,48}."""
    if not workspace or not str(workspace).strip():
        return "default"
    text = normalize_turkish_lower(str(workspace).strip())
    trans = str.maketrans("çğıöşü", "cgiosu")
    text = text.translate(trans)
    text = re.sub(r"[^a-z0-9_-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_-")
    if not text:
        return "default"
    return text[:48]


def compute_content_hash(content: str | bytes) -> str:
    """Compute SHA-256 content hash for deduplication."""
    if isinstance(content, bytes):
        data = content
    else:
        normalized = re.sub(r"\r\n?", "\n", content).strip()
        data = normalized.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _recursive_split_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
) -> List[str]:
    """Split text recursively along paragraph, line, sentence, and word boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    separators = ["\n\n", "\n", ". ", "? ", "! ", "; ", " "]

    def _split_segment(segment: str, sep_idx: int) -> List[str]:
        if len(segment) <= chunk_size:
            return [segment.strip()] if segment.strip() else []
        if sep_idx >= len(separators):
            # Hard slice fallback for very long uninterrupted tokens
            step = max(1, chunk_size - chunk_overlap)
            return [
                segment[i : i + chunk_size].strip()
                for i in range(0, len(segment), step)
                if segment[i : i + chunk_size].strip()
            ]

        sep = separators[sep_idx]
        if sep not in segment:
            return _split_segment(segment, sep_idx + 1)

        pieces = segment.split(sep)
        chunks: List[str] = []
        current = ""
        for idx, piece in enumerate(pieces):
            piece_with_sep = piece if idx == len(pieces) - 1 else piece + sep
            if len(piece_with_sep) > chunk_size:
                if current.strip():
                    chunks.append(current.strip())
                    current = ""
                chunks.extend(_split_segment(piece_with_sep, sep_idx + 1))
                continue

            if len(current) + len(piece_with_sep) <= chunk_size:
                current += piece_with_sep
            else:
                if current.strip():
                    chunks.append(current.strip())
                overlap_tail = current[-chunk_overlap:] if chunk_overlap > 0 and current else ""
                candidate = (overlap_tail + piece_with_sep).lstrip()
                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    current = piece_with_sep
        if current.strip():
            chunks.append(current.strip())
        return chunks

    return _split_segment(cleaned, 0)


def split_markdown_hybrid(
    markdown_text: str,
    source_file: str = "document.md",
    doc_hash: Optional[str] = None,
    workspace: str = "default",
    ingested_at: Optional[str] = None,
    file_type: str = "markdown",
    extraction_method: str = "direct_text",
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
    default_page_num: int = 1,
) -> List[TextChunk]:
    """Two-stage hybrid splitter: Markdown header hierarchy + recursive character chunking."""
    if not markdown_text or not markdown_text.strip():
        return []

    ws = sanitize_workspace_name(workspace)
    resolved_hash = doc_hash or compute_content_hash(markdown_text)
    timestamp = ingested_at or datetime.now(timezone.utc).isoformat()

    # Stage 1: Parse Markdown headers (#, ##, ###) and page markers
    header_state: Dict[str, str] = {"header_1": "", "header_2": "", "header_3": ""}
    current_page = default_page_num
    sections: List[Tuple[str, Dict[str, Any]]] = []
    buffer: List[str] = []

    def _flush() -> None:
        text = "\n".join(buffer).strip()
        buffer.clear()
        if text:
            sections.append(
                (
                    text,
                    {
                        "header_1": header_state["header_1"],
                        "header_2": header_state["header_2"],
                        "header_3": header_state["header_3"],
                        "page_num": current_page,
                    },
                )
            )

    for raw_line in markdown_text.replace("\r\n", "\n").split("\n"):
        match = HEADER_PATTERN.match(raw_line.strip())
        if match:
            _flush()
            level = len(match.group(1))
            title = match.group(2).strip()
            page_match = PAGE_HEADER_PATTERN.match(title)
            if page_match:
                current_page = int(page_match.group(1))
            if level == 1:
                header_state["header_1"] = title
                header_state["header_2"] = ""
                header_state["header_3"] = ""
            elif level == 2:
                header_state["header_2"] = title
                header_state["header_3"] = ""
            else:
                header_state["header_3"] = title
            # Keep header line inside buffer so lexical search matches titles too
            buffer.append(raw_line.strip())
        else:
            buffer.append(raw_line)
    _flush()

    # Stage 2: Recursive character splitting within each semantic header section
    final_chunks: List[TextChunk] = []
    chunk_index = 0
    for section_text, sec_meta in sections:
        sub_chunks = _recursive_split_text(
            section_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        for sub in sub_chunks:
            chunk_id = f"{ws}:{resolved_hash[:12]}:{chunk_index}"
            meta = {
                "workspace": ws,
                "source_file": source_file,
                "page_num": sec_meta["page_num"],
                "doc_hash": resolved_hash,
                "ingested_at": timestamp,
                "chunk_index": chunk_index,
                "header_1": sec_meta["header_1"],
                "header_2": sec_meta["header_2"],
                "header_3": sec_meta["header_3"],
                "file_type": file_type,
                "extraction_method": extraction_method,
            }
            final_chunks.append(TextChunk(chunk_id=chunk_id, content=sub, metadata=meta))
            chunk_index += 1

    return final_chunks


def local_hash_embed(text: str, dim: int = LOCAL_EMBEDDING_DIM) -> np.ndarray:
    """Deterministic unit-normalized local feature-hashing vector (word + char 3-gram).

    Provides reliable offline / test semantic-lexical cosine similarity without network calls.
    """
    vec = np.zeros(dim, dtype=np.float32)
    tokens = tokenize_text(text, remove_stopwords=True)
    if not tokens:
        return vec

    features: List[Tuple[str, float]] = []
    for tok in tokens:
        features.append((f"w:{tok}", 2.0))
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                features.append((f"c:{tok[i:i+3]}", 0.5))

    for idx in range(len(tokens) - 1):
        features.append((f"b:{tokens[idx]}_{tokens[idx+1]}", 1.5))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest[:4], "little")
        bucket = val % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


class EmbeddingProvider:
    """Hybrid embedding provider: Gemini remote embeddings with deterministic local fallback."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        use_remote: bool = True,
        models: Sequence[str] = DEFAULT_EMBEDDING_MODELS,
    ) -> None:
        self.api_key = self._resolve_key(api_key)
        self.use_remote = use_remote and bool(self.api_key)
        self.models = tuple(models)
        self._active_remote_model: Optional[str] = None

    @staticmethod
    def _resolve_key(api_key: Optional[str]) -> Optional[str]:
        if api_key and api_key.strip():
            return api_key.strip()
        load_dotenv(override=False)
        for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            val = os.getenv(env_name, "").strip()
            if val and val != "your_gemini_api_key_here":
                return val
        return None

    def _embed_remote(self, texts: Sequence[str]) -> Tuple[List[np.ndarray], str]:
        assert self.api_key
        from google import genai  # type: ignore

        client = genai.Client(api_key=self.api_key)
        candidate_models = (
            [self._active_remote_model]
            + [m for m in self.models if m != self._active_remote_model]
            if self._active_remote_model
            else list(self.models)
        )
        last_err: Optional[Exception] = None
        for model_name in candidate_models:
            try:
                vectors: List[np.ndarray] = []
                # Batch in groups of 32 for reliability
                for start in range(0, len(texts), 32):
                    batch = list(texts[start : start + 32])
                    response = client.models.embed_content(
                        model=model_name,
                        contents=batch,
                    )
                    embs = getattr(response, "embeddings", None) or []
                    for emb in embs:
                        arr = np.asarray(emb.values, dtype=np.float32)
                        norm = float(np.linalg.norm(arr))
                        if norm > 0:
                            arr /= norm
                        vectors.append(arr)
                if len(vectors) == len(texts):
                    self._active_remote_model = model_name
                    return vectors, model_name
            except Exception as exc:  # pragma: no cover - network dependent
                last_err = exc
                logger.warning("Remote embedding model %s failed: %s", model_name, exc)
        raise RuntimeError(f"Remote Gemini embedding failed: {last_err}")

    def embed_texts(
        self,
        texts: Sequence[str],
        force_local: bool = False,
    ) -> Tuple[List[np.ndarray], str]:
        if not texts:
            return [], LOCAL_EMBEDDING_MODEL
        if self.use_remote and not force_local:
            try:
                return self._embed_remote(texts)
            except Exception as exc:  # pragma: no cover - network dependent
                logger.warning("Falling back to local hash embeddings: %s", exc)
        return [local_hash_embed(t) for t in texts], LOCAL_EMBEDDING_MODEL


class KnowledgeStore:
    """Persistent multi-workspace knowledge store with hybrid retrieval and deduplication."""

    def __init__(
        self,
        db_path: str | Path = "./chroma_db",
        api_key: Optional[str] = None,
        use_remote_embeddings: bool = True,
        enable_chroma_sync: bool = True,
        embed_fn: Optional[Callable[[Sequence[str]], Tuple[List[np.ndarray], str]]] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.mkdir(parents=True, exist_ok=True)
        self.sqlite_path = self.db_path / "edubrain_store.db"
        self.embedding_provider = EmbeddingProvider(
            api_key=api_key, use_remote=use_remote_embeddings
        )
        self._custom_embed_fn = embed_fn
        self._chroma_client: Any = None
        self.backend_name = "sqlite-numpy"

        if enable_chroma_sync:
            self._init_chroma()
        self._init_sqlite()

    def _init_chroma(self) -> None:
        """Optionally initialize ChromaDB client when chromadb is installed."""
        try:
            import chromadb  # type: ignore

            self._chroma_client = chromadb.PersistentClient(path=str(self.db_path))
            self.backend_name = "chromadb+sqlite"
        except Exception:
            self._chroma_client = None
            self.backend_name = "sqlite-numpy"

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.sqlite_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_sqlite(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS workspaces (
                    name TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    workspace TEXT NOT NULL,
                    doc_hash TEXT NOT NULL,
                    source_file TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    extraction_method TEXT NOT NULL,
                    page_count INTEGER NOT NULL DEFAULT 1,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    ingested_at TEXT NOT NULL,
                    PRIMARY KEY (workspace, doc_hash)
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    workspace TEXT NOT NULL,
                    doc_hash TEXT NOT NULL,
                    source_file TEXT NOT NULL,
                    page_num INTEGER NOT NULL DEFAULT 1,
                    chunk_index INTEGER NOT NULL DEFAULT 0,
                    header_1 TEXT NOT NULL DEFAULT '',
                    header_2 TEXT NOT NULL DEFAULT '',
                    header_3 TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    embedding_model TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_ws_hash
                    ON chunks(workspace, doc_hash);
                CREATE INDEX IF NOT EXISTS idx_chunks_ws_source
                    ON chunks(workspace, source_file);
                """
            )
            now = datetime.now(timezone.utc).isoformat()
            for ws in DEFAULT_WORKSPACES:
                conn.execute(
                    "INSERT OR IGNORE INTO workspaces(name, created_at) VALUES (?, ?)",
                    (ws, now),
                )

    def _embed(
        self, texts: Sequence[str], force_local: bool = False
    ) -> Tuple[List[np.ndarray], str]:
        if self._custom_embed_fn is not None:
            return self._custom_embed_fn(texts)
        return self.embedding_provider.embed_texts(texts, force_local=force_local)

    # --- Workspace Management ---
    def ensure_workspace(self, workspace: str) -> str:
        ws = sanitize_workspace_name(workspace)
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO workspaces(name, created_at) VALUES (?, ?)",
                (ws, now),
            )
        return ws

    def list_workspaces(self) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT name FROM workspaces ORDER BY name ASC").fetchall()
        names = [r["name"] for r in rows]
        ordered = [ws for ws in DEFAULT_WORKSPACES if ws in names]
        ordered.extend(sorted(n for n in names if n not in ordered))
        return ordered

    # --- Deduplication & Ingestion ---
    def has_document_hash(self, doc_hash: str, workspace: str = "default") -> bool:
        ws = sanitize_workspace_name(workspace)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM documents WHERE workspace = ? AND doc_hash = ? LIMIT 1",
                (ws, doc_hash),
            ).fetchone()
        return row is not None

    def ingest_markdown(
        self,
        markdown_text: str,
        source_file: str = "document.md",
        workspace: str = "default",
        doc_hash: Optional[str] = None,
        file_type: str = "markdown",
        extraction_method: str = "direct_text",
        page_count: int = 1,
        ingested_at: Optional[str] = None,
        chunk_size: int = 1000,
        chunk_overlap: int = 100,
    ) -> IngestResult:
        """Index Markdown text into a workspace with SHA-256 content-hash deduplication."""
        ws = self.ensure_workspace(workspace)
        if not markdown_text or not markdown_text.strip():
            return IngestResult(
                workspace=ws,
                source_file=source_file,
                doc_hash=doc_hash or "",
                status="empty",
                chunks_added=0,
                skipped=True,
                message="Dokümandan indekslenecek metin bulunamadı.",
            )

        resolved_hash = doc_hash or compute_content_hash(markdown_text)
        if self.has_document_hash(resolved_hash, workspace=ws):
            return IngestResult(
                workspace=ws,
                source_file=source_file,
                doc_hash=resolved_hash,
                status="duplicate",
                chunks_added=0,
                skipped=True,
                message=f"'{source_file}' bu çalışma alanında zaten indekslenmiş (SHA-256 eşleşmesi); tekrar eklenmedi.",
            )

        timestamp = ingested_at or datetime.now(timezone.utc).isoformat()
        chunks = split_markdown_hybrid(
            markdown_text=markdown_text,
            source_file=source_file,
            doc_hash=resolved_hash,
            workspace=ws,
            ingested_at=timestamp,
            file_type=file_type,
            extraction_method=extraction_method,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not chunks:
            return IngestResult(
                workspace=ws,
                source_file=source_file,
                doc_hash=resolved_hash,
                status="empty",
                chunks_added=0,
                skipped=True,
                message="Metin parçalara ayrılamadı.",
            )

        detected_pages = max(
            page_count,
            max((int(c.metadata.get("page_num", 1)) for c in chunks), default=1),
        )
        vectors, emb_model = self._embed([c.content for c in chunks])

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents(
                    workspace, doc_hash, source_file, file_type,
                    extraction_method, page_count, chunk_count, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ws,
                    resolved_hash,
                    source_file,
                    file_type,
                    extraction_method,
                    detected_pages,
                    len(chunks),
                    timestamp,
                ),
            )
            for chunk, vec in zip(chunks, vectors):
                arr = np.asarray(vec, dtype=np.float32)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO chunks(
                        chunk_id, workspace, doc_hash, source_file, page_num,
                        chunk_index, header_1, header_2, header_3, content,
                        embedding, embedding_dim, embedding_model, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        ws,
                        resolved_hash,
                        source_file,
                        int(chunk.metadata.get("page_num", 1)),
                        int(chunk.metadata.get("chunk_index", 0)),
                        str(chunk.metadata.get("header_1", "")),
                        str(chunk.metadata.get("header_2", "")),
                        str(chunk.metadata.get("header_3", "")),
                        chunk.content,
                        arr.tobytes(),
                        int(arr.shape[0]),
                        emb_model,
                        json.dumps(chunk.metadata, ensure_ascii=False),
                    ),
                )

        # Optional mirror into ChromaDB collection if installed
        self._sync_chroma_add(ws, chunks, vectors)

        return IngestResult(
            workspace=ws,
            source_file=source_file,
            doc_hash=resolved_hash,
            status="indexed",
            chunks_added=len(chunks),
            skipped=False,
            message=f"'{source_file}' başarıyla indekslendi ({len(chunks)} parça).",
            embedding_model=emb_model,
        )

    def ingest_extracted_document(
        self,
        extracted_doc: Any,
        workspace: str = "default",
        chunk_size: int = 1000,
        chunk_overlap: int = 100,
    ) -> IngestResult:
        """Index an ExtractedDocument returned by vision_extractor.py."""
        return self.ingest_markdown(
            markdown_text=extracted_doc.full_markdown,
            source_file=extracted_doc.source_file,
            workspace=workspace,
            doc_hash=extracted_doc.doc_hash,
            file_type=extracted_doc.file_type,
            extraction_method=extracted_doc.extraction_method,
            page_count=max(1, len(extracted_doc.pages)),
            ingested_at=extracted_doc.ingested_at,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def _sync_chroma_add(
        self, workspace: str, chunks: Sequence[TextChunk], vectors: Sequence[np.ndarray]
    ) -> None:
        if self._chroma_client is None:
            return
        try:
            col = self._chroma_client.get_or_create_collection(
                name=f"edubrain_{workspace}",
                metadata={"hnsw:space": "cosine"},
            )
            col.upsert(
                ids=[c.chunk_id for c in chunks],
                documents=[c.content for c in chunks],
                embeddings=[np.asarray(v, dtype=float).tolist() for v in vectors],
                metadatas=[
                    {k: (str(v) if not isinstance(v, (str, int, float, bool)) else v) for k, v in c.metadata.items()}
                    for c in chunks
                ],
            )
        except Exception as exc:  # pragma: no cover
            logger.warning("ChromaDB mirror upsert skipped: %s", exc)

    # --- Document Manager APIs ---
    def list_indexed_documents(self, workspace: str = "default") -> List[Dict[str, Any]]:
        """List all indexed documents in a workspace with chunk/page metadata."""
        ws = sanitize_workspace_name(workspace)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT workspace, doc_hash, source_file, file_type,
                       extraction_method, page_count, chunk_count, ingested_at
                FROM documents
                WHERE workspace = ?
                ORDER BY ingested_at DESC, source_file ASC
                """,
                (ws,),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_document(self, source_name: str, workspace: str = "default") -> int:
        """Delete a document (by source_file or doc_hash) from a workspace.

        Returns the number of deleted chunks.
        """
        ws = sanitize_workspace_name(workspace)
        with self._connect() as conn:
            chunk_rows = conn.execute(
                """
                SELECT chunk_id FROM chunks
                WHERE workspace = ? AND (source_file = ? OR doc_hash = ?)
                """,
                (ws, source_name, source_name),
            ).fetchall()
            chunk_ids = [r["chunk_id"] for r in chunk_rows]
            if not chunk_ids:
                return 0

            conn.execute(
                """
                DELETE FROM chunks
                WHERE workspace = ? AND (source_file = ? OR doc_hash = ?)
                """,
                (ws, source_name, source_name),
            )
            conn.execute(
                """
                DELETE FROM documents
                WHERE workspace = ? AND (source_file = ? OR doc_hash = ?)
                """,
                (ws, source_name, source_name),
            )

        if self._chroma_client is not None:
            try:
                col = self._chroma_client.get_or_create_collection(name=f"edubrain_{ws}")
                col.delete(ids=chunk_ids)
            except Exception as exc:  # pragma: no cover
                logger.warning("ChromaDB mirror delete skipped: %s", exc)

        return len(chunk_ids)

    def clear_workspace(self, workspace: str = "default") -> int:
        """Delete all documents and chunks in a workspace. Returns deleted chunk count."""
        ws = sanitize_workspace_name(workspace)
        with self._connect() as conn:
            count_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM chunks WHERE workspace = ?", (ws,)
            ).fetchone()
            deleted = int(count_row["cnt"]) if count_row else 0
            conn.execute("DELETE FROM chunks WHERE workspace = ?", (ws,))
            conn.execute("DELETE FROM documents WHERE workspace = ?", (ws,))

        if self._chroma_client is not None:
            try:
                self._chroma_client.delete_collection(name=f"edubrain_{ws}")
            except Exception:
                pass
        return deleted

    def get_workspace_stats(self, workspace: str = "default") -> Dict[str, Any]:
        """Return quick KPI summary for a workspace."""
        ws = sanitize_workspace_name(workspace)
        with self._connect() as conn:
            doc_cnt = conn.execute(
                "SELECT COUNT(*) AS c FROM documents WHERE workspace = ?", (ws,)
            ).fetchone()["c"]
            chunk_cnt = conn.execute(
                "SELECT COUNT(*) AS c FROM chunks WHERE workspace = ?", (ws,)
            ).fetchone()["c"]
        return {
            "workspace": ws,
            "document_count": int(doc_cnt),
            "chunk_count": int(chunk_cnt),
            "backend": self.backend_name,
        }

    # --- Hybrid Retrieval (Vector Similarity + Okapi BM25 + Exact Code Boost + RRF) ---
    def hybrid_search(
        self,
        query: str,
        workspace: str = "default",
        k: int = 5,
        alpha: float = 0.55,
        rrf_k: int = 60,
    ) -> List[RetrievalHit]:
        """Perform Hybrid Retrieval combining semantic vectors and BM25/lexical reranking."""
        ws = sanitize_workspace_name(workspace)
        if not query or not query.strip():
            return []

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT chunk_id, content, embedding, embedding_dim, embedding_model, metadata_json
                FROM chunks
                WHERE workspace = ?
                """,
                (ws,),
            ).fetchall()

        if not rows:
            return []

        n_docs = len(rows)
        alpha = max(0.0, min(1.0, float(alpha)))

        # 1. Prepare query vectors matched per stored embedding model/dimension
        models_present = {r["embedding_model"] for r in rows}
        query_vecs: Dict[str, np.ndarray] = {}
        for model_name in models_present:
            if model_name == LOCAL_EMBEDDING_MODEL:
                query_vecs[model_name] = local_hash_embed(query)
            else:
                vecs, used_model = self._embed([query], force_local=False)
                if vecs and used_model == model_name:
                    query_vecs[model_name] = vecs[0]
                else:
                    # Graceful dimension mismatch fallback -> lexical dominates cleanly
                    query_vecs[model_name] = np.zeros(0, dtype=np.float32)

        # 2. Compute semantic cosine similarity per chunk
        vector_scores: List[float] = []
        for row in rows:
            q_vec = query_vecs.get(row["embedding_model"])
            c_vec = np.frombuffer(row["embedding"], dtype=np.float32)
            if q_vec is not None and q_vec.shape == c_vec.shape and q_vec.size > 0:
                cos = float(np.dot(q_vec, c_vec))
                # Clamp to [0, 1] since negative cosine similarity indicates non-relevance
                vector_scores.append(max(0.0, min(1.0, cos)))
            else:
                vector_scores.append(0.0)

        # 3. Compute Okapi BM25 + exact code/formula/acronym lexical score
        query_tokens = tokenize_text(query, remove_stopwords=True)
        if not query_tokens:
            query_tokens = tokenize_text(query, remove_stopwords=False)
        query_unique = set(query_tokens)
        query_codes = extract_key_identifiers(query)
        query_lower = normalize_turkish_lower(query)

        doc_tokens_list = [tokenize_text(r["content"], remove_stopwords=True) for r in rows]
        doc_lens = [len(toks) for toks in doc_tokens_list]
        avg_dl = sum(doc_lens) / max(n_docs, 1)

        # Document frequency for query terms
        df: Dict[str, int] = {}
        for qt in query_unique:
            df[qt] = sum(1 for toks in doc_tokens_list if qt in toks)

        k1 = 1.5
        b = 0.75
        lexical_scores: List[float] = []
        for idx, row in enumerate(rows):
            toks = doc_tokens_list[idx]
            dl = max(doc_lens[idx], 1)
            tf_counts = Counter(toks)
            raw_bm25 = 0.0
            matched_q_terms = 0

            for qt in query_unique:
                tf = tf_counts.get(qt, 0)
                if tf > 0:
                    matched_q_terms += 1
                    idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                    denom = tf + k1 * (1.0 - b + b * (dl / max(avg_dl, 1.0)))
                    raw_bm25 += idf * ((tf * (k1 + 1.0)) / max(denom, 1e-6))
                elif len(qt) >= 5:
                    # Mild Turkish suffix/prefix stem match (e.g., "algoritmalar" vs "algoritma")
                    prefix = qt[:5]
                    if any(t.startswith(prefix) for t in tf_counts):
                        matched_q_terms += 0.65
                        raw_bm25 += 0.45

            coverage = matched_q_terms / max(len(query_unique), 1)
            bm25_norm = raw_bm25 / (raw_bm25 + 2.2) if raw_bm25 > 0 else 0.0

            # Exact code/formula/acronym boost (e.g., CS101, MAT-204, ISO-27001, SLA)
            content_lower = normalize_turkish_lower(row["content"])
            code_boost = 0.0
            if query_codes:
                matched_codes = sum(1 for code in query_codes if code in content_lower)
                if matched_codes > 0:
                    code_boost = 0.35 * (matched_codes / len(query_codes))

            # Exact phrase boost for short multi-word technical queries
            phrase_boost = 0.12 if (len(query_lower) >= 6 and query_lower in content_lower) else 0.0

            lex_score = min(1.0, 0.55 * bm25_norm + 0.45 * coverage + code_boost + phrase_boost)
            lexical_scores.append(lex_score)

        # 4. Reciprocal Rank Fusion (RRF) + Calibrated Hybrid Score
        vec_order = sorted(range(n_docs), key=lambda i: vector_scores[i], reverse=True)
        lex_order = sorted(range(n_docs), key=lambda i: lexical_scores[i], reverse=True)
        vec_ranks = {doc_idx: rank + 1 for rank, doc_idx in enumerate(vec_order)}
        lex_ranks = {doc_idx: rank + 1 for rank, doc_idx in enumerate(lex_order)}

        max_rrf = (alpha / (rrf_k + 1)) + ((1.0 - alpha) / (rrf_k + 1))
        hits: List[RetrievalHit] = []
        for idx, row in enumerate(rows):
            v_sc = vector_scores[idx]
            l_sc = lexical_scores[idx]
            rrf_raw = (alpha / (rrf_k + vec_ranks[idx])) + (
                (1.0 - alpha) / (rrf_k + lex_ranks[idx])
            )
            rrf_norm = rrf_raw / max_rrf if max_rrf > 0 else 0.0

            # Calibrated hybrid score preserves zero-signal rejection while rewarding RRF consensus
            weighted = alpha * v_sc + (1.0 - alpha) * l_sc
            max_signal = max(v_sc, l_sc)
            consensus_bonus = 0.15 * rrf_norm * max_signal
            hybrid_sc = min(1.0, weighted + consensus_bonus)

            metadata = json.loads(row["metadata_json"])
            hits.append(
                RetrievalHit(
                    chunk_id=row["chunk_id"],
                    content=row["content"],
                    metadata=metadata,
                    vector_score=v_sc,
                    lexical_score=l_sc,
                    rrf_score=rrf_raw,
                    hybrid_score=hybrid_sc,
                )
            )

        hits.sort(key=lambda h: (h.hybrid_score, h.lexical_score, h.vector_score), reverse=True)
        return hits[: max(1, int(k))]


# --- Module-level convenience functions for clean ergonomics & backward compatibility ---
def get_store(
    db_path: Optional[str | Path] = None,
    api_key: Optional[str] = None,
    use_remote_embeddings: bool = True,
) -> KnowledgeStore:
    resolved_path = db_path or os.getenv("EDUBRAIN_DB_PATH", "./chroma_db")
    return KnowledgeStore(
        db_path=resolved_path,
        api_key=api_key,
        use_remote_embeddings=use_remote_embeddings,
    )


def list_indexed_documents(
    workspace: str = "default",
    db_path: str | Path = "./chroma_db",
) -> List[Dict[str, Any]]:
    store = KnowledgeStore(db_path=db_path, use_remote_embeddings=False)
    return store.list_indexed_documents(workspace=workspace)


def delete_document(
    source_name: str,
    workspace: str = "default",
    db_path: str | Path = "./chroma_db",
) -> int:
    store = KnowledgeStore(db_path=db_path, use_remote_embeddings=False)
    return store.delete_document(source_name=source_name, workspace=workspace)


def process_and_store(
    markdown_text: str,
    db_path: str = "./chroma_db",
    collection_name: str = "default",
    source_file: str = "uploaded_document.md",
    api_key: Optional[str] = None,
) -> Optional[KnowledgeStore]:
    """Backward-compatible wrapper returning a KnowledgeStore after indexing Markdown."""
    if not markdown_text or not markdown_text.strip():
        return None
    store = KnowledgeStore(db_path=db_path, api_key=api_key)
    res = store.ingest_markdown(
        markdown_text=markdown_text,
        source_file=source_file,
        workspace=collection_name,
    )
    if res.status in {"indexed", "duplicate"}:
        return store
    return None
