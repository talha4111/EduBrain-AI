"""Resilient multimodal document extractor for EduBrain-AI.

Supports:
- PDF files via pdf2image + Poppler + Gemini Vision with automatic pure-Python
  pypdf fallback when Poppler/pdf2image or Vision API is unavailable.
- Images (.png, .jpg, .jpeg, .webp) via Gemini Vision with model fallback chain.
- Markdown and plain text (.md, .txt) direct ingestion with UTF-8/Turkish encoding support.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from dotenv import load_dotenv
from PIL import Image

logger = logging.getLogger(__name__)

# Load environment variables without overwriting already-exported runtime values.
load_dotenv(override=False)

DEFAULT_VISION_MODELS: Tuple[str, ...] = ("gemini-2.5-flash", "gemini-2.0-flash")
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
SUPPORTED_TEXT_EXTENSIONS = {".md", ".markdown", ".txt"}
SUPPORTED_PDF_EXTENSIONS = {".pdf"}
SUPPORTED_EXTENSIONS = (
    SUPPORTED_PDF_EXTENSIONS | SUPPORTED_IMAGE_EXTENSIONS | SUPPORTED_TEXT_EXTENSIONS
)

IMAGE_EXTRACTION_PROMPT = (
    "Bu görseldeki tüm metinleri, başlıkları, tabloları, matematiksel formülleri "
    "ve diyagramları eksiksiz analiz et. Hiyerarşik ve temiz Markdown formatında "
    "(#, ##, ### başlıkları ve Markdown tabloları kullanarak) yapılandırılmış olarak aktar."
)

PDF_PAGE_EXTRACTION_PROMPT = (
    "Bu PDF sayfasındaki tüm yazıları, tabloları, formülleri ve görsel ögeleri "
    "detaylıca analiz ederek tam metni ve hiyerarşik yapıyı temiz Markdown formatında aktar."
)


@dataclass
class ExtractedPage:
    """Represents a single extracted page or logical document section."""

    page_num: int
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractedDocument:
    """Structured output returned by the multimodal extractor."""

    source_file: str
    file_type: str
    doc_hash: str
    ingested_at: str
    extraction_method: str
    model_used: str
    pages: List[ExtractedPage] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def full_markdown(self) -> str:
        """Assemble all extracted pages into a single Markdown document."""
        if not self.pages:
            return ""
        if len(self.pages) == 1 and self.file_type in {"markdown", "text"}:
            return self.pages[0].content.strip()
        sections: List[str] = []
        for page in self.pages:
            text = (page.content or "").strip()
            if not text:
                continue
            if self.file_type == "pdf" and not text.lstrip().startswith(f"## Sayfa {page.page_num}"):
                sections.append(f"## Sayfa {page.page_num}\n\n{text}")
            else:
                sections.append(text)
        return "\n\n".join(sections).strip()

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "source_file": self.source_file,
            "file_type": self.file_type,
            "doc_hash": self.doc_hash,
            "ingested_at": self.ingested_at,
            "extraction_method": self.extraction_method,
            "model_used": self.model_used,
            "page_count": len(self.pages),
        }


def compute_file_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 hex digest for a file on disk."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def compute_bytes_sha256(data: bytes) -> str:
    """Compute SHA-256 hex digest for raw bytes."""
    return hashlib.sha256(data).hexdigest()


def resolve_api_key(api_key: Optional[str] = None) -> Optional[str]:
    """Resolve Gemini API key dynamically from argument or environment."""
    if api_key and api_key.strip():
        return api_key.strip()
    load_dotenv(override=False)
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.getenv(env_name, "").strip()
        if val and val != "your_gemini_api_key_here":
            return val
    return None


def discover_poppler_path(explicit_path: Optional[str] = None) -> Optional[str]:
    """Auto-discover Poppler binary directory across Windows, Linux, macOS, and Docker.

    Returns:
        Path to directory containing pdftoppm/pdfinfo if a custom path is needed,
        or None if pdftoppm is already available on system PATH (Linux/Docker).
        Returns "" (empty string) if Poppler could not be located anywhere.
    """
    candidates: List[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))

    env_poppler = os.getenv("POPPLER_PATH", "").strip()
    if env_poppler:
        candidates.append(Path(env_poppler))

    repo_dir = Path(__file__).resolve().parent
    candidates.extend(
        [
            repo_dir / "poppler_bin" / "bin",
            repo_dir / "poppler_bin" / "Library" / "bin",
            Path.cwd() / "poppler_bin" / "bin",
            Path(r"C:\Program Files\poppler\Library\bin"),
            Path(r"C:\Program Files\poppler\bin"),
            Path(r"C:\poppler\Library\bin"),
            Path(r"C:\poppler\bin"),
        ]
    )

    exe_names = ("pdftoppm.exe", "pdftoppm")
    for candidate in candidates:
        if candidate.is_dir():
            for exe in exe_names:
                if (candidate / exe).is_file():
                    return str(candidate)

    # Check system PATH (standard on Linux / macOS / Docker with poppler-utils)
    if shutil.which("pdftoppm"):
        return None  # pdf2image uses system PATH directly when poppler_path=None

    return ""


def _generate_with_vision_sdk(
    prompt: str,
    image: Image.Image,
    api_key: str,
    models: Sequence[str] = DEFAULT_VISION_MODELS,
) -> Tuple[str, str]:
    """Call Gemini Vision using modern google-genai SDK with resilient model fallback.

    Falls back to legacy google-generativeai if google-genai is unavailable.
    Returns (extracted_text, model_used).
    """
    errors: List[str] = []

    # 1. Preferred modern SDK: google-genai
    try:
        from google import genai  # type: ignore

        client = genai.Client(api_key=api_key)
        for model_name in models:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[prompt, image],
                )
                text = getattr(response, "text", None) or ""
                if text.strip():
                    return text.strip(), model_name
                errors.append(f"{model_name}: empty response")
            except Exception as exc:  # pragma: no cover - network dependent
                errors.append(f"{model_name}: {exc}")
                logger.warning("Vision model %s failed, trying fallback: %s", model_name, exc)
        raise RuntimeError("All Gemini Vision models failed: " + " | ".join(errors))
    except ImportError:
        pass

    # 2. Legacy SDK fallback: google-generativeai
    try:
        import google.generativeai as legacy_genai  # type: ignore

        legacy_genai.configure(api_key=api_key)
        for model_name in models:
            try:
                model = legacy_genai.GenerativeModel(model_name)
                response = model.generate_content([prompt, image])
                text = getattr(response, "text", None) or ""
                if text.strip():
                    return text.strip(), model_name
                errors.append(f"{model_name}: empty response")
            except Exception as exc:  # pragma: no cover - network dependent
                errors.append(f"{model_name}: {exc}")
        raise RuntimeError("All legacy Gemini Vision models failed: " + " | ".join(errors))
    except ImportError as exc:
        raise RuntimeError(
            "Neither 'google-genai' nor 'google-generativeai' is installed."
        ) from exc


def extract_text_file(
    file_path: str | Path,
    source_name: Optional[str] = None,
) -> ExtractedDocument:
    """Directly ingest Markdown (.md) or plain text (.txt) files with encoding fallback."""
    path = Path(file_path)
    source = source_name or path.name
    raw_bytes = path.read_bytes()
    doc_hash = compute_bytes_sha256(raw_bytes)
    ingested_at = datetime.now(timezone.utc).isoformat()

    text = ""
    for encoding in ("utf-8-sig", "utf-8", "cp1254", "latin-1"):
        try:
            text = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    ext = path.suffix.lower()
    file_type = "markdown" if ext in {".md", ".markdown"} else "text"

    page = ExtractedPage(
        page_num=1,
        content=text.strip(),
        metadata={
            "source_file": source,
            "page_num": 1,
            "doc_hash": doc_hash,
            "ingested_at": ingested_at,
            "file_type": file_type,
            "extraction_method": "direct_text",
        },
    )
    return ExtractedDocument(
        source_file=source,
        file_type=file_type,
        doc_hash=doc_hash,
        ingested_at=ingested_at,
        extraction_method="direct_text",
        model_used="local",
        pages=[page] if text.strip() else [],
    )


def extract_pdf_text_pypdf(
    pdf_path: str | Path,
    source_name: Optional[str] = None,
) -> ExtractedDocument:
    """Pure-Python PDF extraction fallback using pypdf (works without Poppler or API key)."""
    from pypdf import PdfReader

    path = Path(pdf_path)
    source = source_name or path.name
    doc_hash = compute_file_sha256(path)
    ingested_at = datetime.now(timezone.utc).isoformat()

    reader = PdfReader(str(path))
    pages: List[ExtractedPage] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if not extracted:
            continue
        pages.append(
            ExtractedPage(
                page_num=idx,
                content=extracted,
                metadata={
                    "source_file": source,
                    "page_num": idx,
                    "doc_hash": doc_hash,
                    "ingested_at": ingested_at,
                    "file_type": "pdf",
                    "extraction_method": "pypdf_fallback",
                },
            )
        )

    warnings: List[str] = []
    if not pages:
        warnings.append(
            "PDF içerisinde seçilebilir metin bulunamadı (taranmış/görsel PDF olabilir). "
            "Gemini Vision OCR için Poppler ve GEMINI_API_KEY gereklidir."
        )

    return ExtractedDocument(
        source_file=source,
        file_type="pdf",
        doc_hash=doc_hash,
        ingested_at=ingested_at,
        extraction_method="pypdf_fallback",
        model_used="local-pypdf",
        pages=pages,
        warnings=warnings,
    )


def extract_image_document(
    image_path: str | Path,
    source_name: Optional[str] = None,
    api_key: Optional[str] = None,
    models: Sequence[str] = DEFAULT_VISION_MODELS,
    vision_fn: Optional[Callable[[str, Image.Image, str, Sequence[str]], Tuple[str, str]]] = None,
) -> ExtractedDocument:
    """Extract structured Markdown and page metadata from an image using Gemini Vision."""
    path = Path(image_path)
    source = source_name or path.name
    doc_hash = compute_file_sha256(path)
    ingested_at = datetime.now(timezone.utc).isoformat()
    resolved_key = resolve_api_key(api_key)

    if not resolved_key:
        raise ValueError(
            "Görsel analizi (OCR/Vision) için geçerli bir GEMINI_API_KEY gereklidir."
        )

    caller = vision_fn or _generate_with_vision_sdk
    with Image.open(path) as img:
        rgb_img = img.convert("RGB")
        text, used_model = caller(IMAGE_EXTRACTION_PROMPT, rgb_img, resolved_key, models)

    page = ExtractedPage(
        page_num=1,
        content=text,
        metadata={
            "source_file": source,
            "page_num": 1,
            "doc_hash": doc_hash,
            "ingested_at": ingested_at,
            "file_type": "image",
            "extraction_method": "gemini_vision",
            "model_used": used_model,
        },
    )
    return ExtractedDocument(
        source_file=source,
        file_type="image",
        doc_hash=doc_hash,
        ingested_at=ingested_at,
        extraction_method="gemini_vision",
        model_used=used_model,
        pages=[page] if text.strip() else [],
    )


def extract_pdf_document(
    pdf_path: str | Path,
    source_name: Optional[str] = None,
    api_key: Optional[str] = None,
    poppler_path: Optional[str] = None,
    prefer_vision: bool = True,
    models: Sequence[str] = DEFAULT_VISION_MODELS,
    vision_fn: Optional[Callable[[str, Image.Image, str, Sequence[str]], Tuple[str, str]]] = None,
) -> ExtractedDocument:
    """Extract structured Markdown from a PDF with Vision-first + pypdf fallback.

    Automatically discovers Poppler on Windows/Linux/Docker. If Poppler, pdf2image,
    or GEMINI_API_KEY is unavailable (or if Vision extraction fails), falls back
    gracefully to pure-Python pypdf extraction.
    """
    path = Path(pdf_path)
    source = source_name or path.name
    doc_hash = compute_file_sha256(path)
    ingested_at = datetime.now(timezone.utc).isoformat()
    resolved_key = resolve_api_key(api_key)
    warnings: List[str] = []

    if prefer_vision and resolved_key:
        discovered_poppler = discover_poppler_path(poppler_path)
        if discovered_poppler == "":
            warnings.append(
                "Poppler bulunamadı; saf Python pypdf metin çıkarımına geçildi."
            )
        else:
            try:
                from pdf2image import convert_from_path  # type: ignore

                kwargs: Dict[str, Any] = {}
                if discovered_poppler is not None:
                    kwargs["poppler_path"] = discovered_poppler
                images = convert_from_path(str(path), **kwargs)
                caller = vision_fn or _generate_with_vision_sdk

                pages: List[ExtractedPage] = []
                used_model = models[0]
                for idx, img in enumerate(images, start=1):
                    text, used_model = caller(
                        PDF_PAGE_EXTRACTION_PROMPT, img, resolved_key, models
                    )
                    if text.strip():
                        pages.append(
                            ExtractedPage(
                                page_num=idx,
                                content=text.strip(),
                                metadata={
                                    "source_file": source,
                                    "page_num": idx,
                                    "doc_hash": doc_hash,
                                    "ingested_at": ingested_at,
                                    "file_type": "pdf",
                                    "extraction_method": "gemini_vision",
                                    "model_used": used_model,
                                },
                            )
                        )
                if pages:
                    return ExtractedDocument(
                        source_file=source,
                        file_type="pdf",
                        doc_hash=doc_hash,
                        ingested_at=ingested_at,
                        extraction_method="gemini_vision",
                        model_used=used_model,
                        pages=pages,
                        warnings=warnings,
                    )
                warnings.append("Gemini Vision boş çıktı döndürdü; pypdf yedeği deneniyor.")
            except ImportError:
                warnings.append(
                    "pdf2image paketi yüklü değil; saf Python pypdf metin çıkarımına geçildi."
                )
            except Exception as exc:
                warnings.append(
                    f"PDF Vision çıkarımı başarısız oldu ({exc}); pypdf yedeğine geçildi."
                )
    elif prefer_vision and not resolved_key:
        warnings.append(
            "GEMINI_API_KEY tanımlı olmadığı için PDF metni yerel pypdf motoruyla çıkarıldı."
        )

    fallback_doc = extract_pdf_text_pypdf(path, source_name=source)
    fallback_doc.warnings = warnings + fallback_doc.warnings
    return fallback_doc


def extract_document(
    file_path: str | Path,
    source_name: Optional[str] = None,
    api_key: Optional[str] = None,
    poppler_path: Optional[str] = None,
    prefer_vision: bool = True,
) -> ExtractedDocument:
    """Unified entry point supporting PDF, Images (.png/.jpg/.jpeg/.webp), and Markdown/Text (.md/.txt)."""
    path = Path(file_path)
    ext = path.suffix.lower()
    source = source_name or path.name

    if ext in SUPPORTED_PDF_EXTENSIONS:
        return extract_pdf_document(
            path,
            source_name=source,
            api_key=api_key,
            poppler_path=poppler_path,
            prefer_vision=prefer_vision,
        )
    if ext in SUPPORTED_IMAGE_EXTENSIONS:
        return extract_image_document(path, source_name=source, api_key=api_key)
    if ext in SUPPORTED_TEXT_EXTENSIONS:
        return extract_text_file(path, source_name=source)

    raise ValueError(
        f"Desteklenmeyen dosya formatı: '{ext}'. Desteklenen uzantılar: "
        f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    )


# --- Backward-compatible legacy helpers ---
def extract_from_image(image_path: str, api_key: Optional[str] = None) -> Optional[str]:
    """Legacy wrapper returning extracted Markdown string from an image."""
    try:
        doc = extract_image_document(image_path, api_key=api_key)
        return doc.full_markdown or None
    except Exception as exc:
        logger.error("Görsel işlenirken hata oluştu: %s", exc)
        return None


def extract_from_pdf(
    pdf_path: str,
    api_key: Optional[str] = None,
    prefer_vision: bool = True,
) -> Optional[str]:
    """Legacy wrapper returning extracted Markdown string from a PDF."""
    try:
        doc = extract_pdf_document(pdf_path, api_key=api_key, prefer_vision=prefer_vision)
        return doc.full_markdown or None
    except Exception as exc:
        logger.error("PDF işlenirken hata oluştu: %s", exc)
        return None


if __name__ == "__main__":
    discovered = discover_poppler_path()
    poppler_status = (
        "Sistem PATH üzerinde mevcut"
        if discovered is None
        else (discovered if discovered else "Bulunamadı (pypdf fallback aktif)")
    )
    print(f"EduBrain-AI Vision Extractor hazır. Modeller: {' -> '.join(DEFAULT_VISION_MODELS)}")
    print(f"Poppler durumu: {poppler_status}")
