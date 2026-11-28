<div align="center">
  <h1>🧠 EduBrain-AI</h1>
  <p><strong>Enterprise Multimodal RAG &amp; Knowledge Platform</strong><br>
  <em>Kurumsal ve Akademik Dokümanlar için Çoklu Çalışma Alanlı, Hibrit Aramalı, Grounding Telemetrili &amp; MCP Destekli Multimodal RAG Platformu</em></p>

  [![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
  [![Streamlit](https://img.shields.io/badge/Streamlit-Enterprise_UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
  [![Gemini API](https://img.shields.io/badge/Google_Gemini-2.5_Flash_%26_Embeddings-8E75B2?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
  [![MCP Server](https://img.shields.io/badge/MCP-JSON--RPC_2.0_stdio-0F766E?style=for-the-badge)](https://modelcontextprotocol.io/)
  [![Docker](https://img.shields.io/badge/Docker-Ready_(Poppler)-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
</div>

---

## 🌍 English Overview

**EduBrain-AI** is an enterprise-ready **Multimodal Retrieval-Augmented Generation (RAG) & Knowledge Platform** designed for internal corporate documentation, SOPs, engineering manuals, and academic course materials (PDFs, scanned slides, handwritten notes, images, Markdown, and text).

Unlike basic vector-only RAG demos, EduBrain-AI ships with production-grade guardrails and observability:
- **🗂️ Multi-Workspace Isolation (`vector_store.py`):** Segregate knowledge bases into isolated workspaces (`default`, `ders_notlari`, `kurumsal_dokumanlar`, or custom project/department workspaces) so documents never leak across teams.
- **🔒 SHA-256 Content-Hash Deduplication & Document Manager:** Re-uploading the same PDF, image, or Markdown file never duplicates chunks. Inspect indexed documents (page/chunk counts, extraction method) and delete individual files cleanly via UI or CLI.
- **🔎 Hybrid Retrieval (Semantic Vector + Okapi BM25 + Exact Code Boost + RRF):** Combines dense semantic vector similarity with lexical BM25 and exact identifier boosting (course codes like `BLM302`, policies like `ISO-27001`, formulas, article numbers) via **Reciprocal Rank Fusion (RRF)**.
- **🛡️ Deterministic RAG Quality Telemetry & Hallucination Abstention Guardrail (`rag_evaluator.py`):** Every answer reports **Grounding Score (0–100%)**, **Citation Coverage (0–100%)**, **Confidence Band (`Yüksek` / `Orta` / `Düşük — Yetersiz Kaynak`)**, unsupported numeric-claim warnings, and **Latency (ms)**. Low-relevance queries trigger an automatic **pre-LLM abstention guardrail** to prevent hallucinations.
- **👁️ Resilient Multimodal Extractor (`vision_extractor.py`):** Extracts PDFs (`pdf2image` + smart Poppler auto-discovery across Windows/Linux/Docker + automatic pure-Python **`pypdf` fallback**), Images (`.png`, `.jpg`, `.jpeg`, `.webp`) via **Gemini `2.5-flash` -> `2.0-flash`** resilient model fallback, and direct `.md`/`.txt` ingestion with structured page-level metadata.
- **🔌 Zero-Dependency Local `stdio` MCP Server (`mcp_server.py`):** Standard JSON-RPC 2.0 MCP server exposing `list_workspaces_and_docs`, `search_knowledge_base`, and `ask_grounded_rag` for **Claude Desktop**, **Cursor**, and **Tencent WorkBuddy**.
- **🐳 Production Docker Image (`Dockerfile`):** Pre-installed with `poppler-utils` and healthcheck for one-command deployment.

---

## 🇹🇷 Türkçe Genel Bakış

**EduBrain-AI**, kurumsal dokümanlar (SOP, teknik kılavuz, sözleşme, politika belgeleri) ve akademik materyaller (PDF, el yazısı ders notları, tablolar, diyagramlar, Markdown/metin) için geliştirilmiş **Kurumsal Seviye Multimodal RAG ve Bilgi Platformudur**.

- **🗂️ Çoklu Çalışma Alanı İzolasyonu (`vector_store.py`):** `default`, `ders_notlari`, `kurumsal_dokumanlar` veya kullanıcı tanımlı çalışma alanları sayesinde departman/proje dokümanları birbirine karışmaz.
- **🔒 SHA-256 İçerik Tekilleştirme ve Doküman Yöneticisi:** Aynı PDF veya görsel tekrar yüklendiğinde yinelenen parça (chunk) oluşturulmaz. İndekslenen tüm belgeler arayüzden veya CLI'dan görüntülenip tek tıkla silinebilir.
- **🔎 Hibrit Arama (Anlamsal Vektör + Okapi BM25 + Kesin Kod Eşleşmesi + RRF):** Anlamsal vektör aramasını BM25 anahtar kelime puanlaması ve kesin kod/formül/kısaltma eşleşmesiyle (`BLM302`, `MAT-204`, `ISO-27001`, `KVKK`, `SLA`) birleştirir.
- **🛡️ Halüsinasyon Önleme Kalkanı & Canlı RAG Kalite Telemetrisi (`rag_evaluator.py`):** Her yanıtta **Grounding Puanı (%0–100)**, **Kaynak Kapsamı (%0–100)**, **Güven Bandı (`Yüksek` / `Orta` / `Düşük — Yetersiz Kaynak`)** ve **Gecikme (ms)** hesaplanır. Yeterli kaynak bulunamadığında LLM çağrılmadan güvenli ret (abstention) uygulanır.
- **👁️ Dayanıklı Multimodal Çıkarıcı (`vision_extractor.py`):** PDF (`pdf2image` + otomatik Poppler algılama + Poppler/API yoksa saf Python `pypdf` yedeği), Görsel (`.png`, `.jpg`, `.jpeg`, `.webp` için `gemini-2.5-flash` -> `gemini-2.0-flash` fallback) ve doğrudan `.md`/`.txt` yüklemeyi destekler.
- **🔌 Yerel `stdio` MCP Sunucusu (`mcp_server.py`):** Ek kütüphane gerektirmeyen JSON-RPC 2.0 MCP sunucusu ile bilgi tabanınızı **Claude Desktop**, **Cursor** veya **Tencent WorkBuddy** ajanlarına bağlayın.

---

## 🏗️ System Architecture / Sistem Mimarisi

```mermaid
flowchart LR
    subgraph Ingest["1. Multimodal Ingestion"]
        Files["PDF / PNG / JPG / WEBP / MD / TXT"] --> Hash["SHA-256 Deduplication"]
        Hash --> Vision["vision_extractor.py<br/>Gemini 2.5/2.0 Vision + pypdf Fallback"]
        Vision --> Split["Two-Stage Hybrid Splitter<br/>Markdown Headers + Recursive Chunks"]
    end

    subgraph Storage["2. Multi-Workspace Knowledge Store"]
        Split --> Store["vector_store.py<br/>Isolated Workspaces<br/>ChromaDB + SQLite/NumPy"]
    end

    subgraph Retrieval["3. Hybrid RAG & Guardrails"]
        Query["User / Agent Query"] --> Hybrid["Hybrid Retrieval<br/>Cosine Vector + Okapi BM25 + RRF"]
        Store --> Hybrid
        Hybrid --> Guard{"Abstention Guardrail<br/>rag_evaluator.py"}
        Guard -- "Low Relevance" --> Abstain["Safe Abstention<br/>(Zero LLM Hallucination)"]
        Guard -- "Grounded Context" --> LLM["rag_engine.py<br/>Gemini 2.5 -> 2.0 Flash"]
        LLM --> Eval["RAG Quality Telemetry<br/>Grounding % · Coverage % · Latency"]
    end

    subgraph Surfaces["4. Enterprise Interfaces"]
        Eval --> UI["Streamlit Web UI (app.py)"]
        Eval --> CLI["Enterprise CLI (chat_assistant.py)"]
        Eval --> MCP["stdio MCP Server (mcp_server.py)"]
    end
```

---

## 🚀 Quick Start / Kurulum ve Çalıştırma

### 1. Clone & Install / Klonlama ve Kurulum
```bash
git clone https://github.com/talha4111/EduBrain-AI.git
cd EduBrain-AI
pip install -r requirements.txt
```

### 2. Configure Environment / Ortam Değişkenleri (`.env`)
Copy `.env.example` to `.env` and add your Gemini API key (or enter it directly in the Streamlit sidebar at runtime):
```bash
cp .env.example .env
```
```env
GEMINI_API_KEY=your_gemini_api_key_here
EDUBRAIN_DB_PATH=./chroma_db
EDUBRAIN_DEFAULT_WORKSPACE=default
```

### 3. Run Streamlit Web UI / Web Arayüzü
```bash
streamlit run app.py
```

### 4. Run Enterprise CLI / Komut Satırı Arayüzü
```bash
# Interactive multi-workspace REPL
python chat_assistant.py --workspace ders_notlari

# One-shot commands
python chat_assistant.py --workspace kurumsal_dokumanlar --ingest ./politika.pdf
python chat_assistant.py --workspace kurumsal_dokumanlar --list-docs
python chat_assistant.py --workspace kurumsal_dokumanlar --search "ISO-27001 SLA"
python chat_assistant.py --workspace kurumsal_dokumanlar --ask "Kritik ihlallerde SLA süresi nedir?"
python chat_assistant.py --workspace kurumsal_dokumanlar --delete-doc politika.pdf
```

---

## 🔌 MCP Server Integration (`mcp.json`)

Connect **EduBrain-AI** directly to **Claude Desktop**, **Cursor**, or **Tencent WorkBuddy** via standard `stdio` JSON-RPC 2.0:

```json
{
  "mcpServers": {
    "edubrain-ai": {
      "command": "python",
      "args": ["/absolute/path/to/EduBrain-AI/mcp_server.py"],
      "env": {
        "EDUBRAIN_DB_PATH": "/absolute/path/to/EduBrain-AI/chroma_db",
        "GEMINI_API_KEY": "your_gemini_api_key_here"
      }
    }
  }
}
```

**Exposed MCP Tools:**
| Tool Name | Purpose |
| :--- | :--- |
| `list_workspaces_and_docs` | Lists workspaces, chunk/document KPIs, and indexed file metadata |
| `search_knowledge_base` | Runs Hybrid Retrieval (Vector + BM25 + RRF) with score breakdown |
| `ask_grounded_rag` | Answers strictly from workspace documents with abstention guardrail & quality telemetry |

---

## 🐳 Docker Deployment (Poppler Included)

The included `Dockerfile` bundles `poppler-utils` so high-resolution PDF-to-Vision OCR works out of the box on Linux and Cloud platforms:

```bash
docker build -t edubrain-ai:latest .
docker run -d \
  --name edubrain-ai \
  -p 8501:8501 \
  --env-file .env \
  -v $(pwd)/chroma_db:/app/data/chroma_db \
  edubrain-ai:latest
```

---

## 🧪 Automated Testing / Otomatik Testler

Run the full deterministic test suite (no external network calls required):
```bash
python -m unittest discover -s tests -v
```

---

## 📂 Project Structure / Proje Dosya Yapısı

```text
EduBrain-AI/
├── app.py                  # Enterprise Streamlit UI (Workspaces, Doc Manager, Telemetry, Citations)
├── chat_assistant.py       # Interactive & one-shot Enterprise CLI assistant
├── rag_engine.py           # Shared grounded RAG pipeline with Gemini 2.5 -> 2.0 Flash fallback
├── rag_evaluator.py        # Deterministic Grounding/Citation telemetry & Abstention Guardrail
├── vector_store.py         # Multi-workspace KnowledgeStore, SHA-256 dedup, Hybrid Vector+BM25+RRF
├── vision_extractor.py     # Resilient PDF/Image/MD/TXT extractor (Gemini Vision + pypdf fallback)
├── mcp_server.py           # Zero-dependency JSON-RPC 2.0 stdio MCP Server
├── tests/
│   └── test_edubrain.py    # Comprehensive unittest suite (Hybrid RAG, Guardrails, MCP stdio)
├── Dockerfile              # Production container image with poppler-utils
├── requirements.txt        # Clean modern Python dependencies
├── .env.example            # Environment variable template
└── .gitignore              # Keeps .env, local stores, and media untracked
```

---

## 👨‍💻 Author / Geliştirici
**Talha Gürler** — [GitHub (@talha4111)](https://github.com/talha4111)
