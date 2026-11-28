"""EduBrain-AI — Enterprise Multimodal RAG & Knowledge Platform (Streamlit Web UI).

Features:
- Multi-workspace isolation (default, ders_notlari, kurumsal_dokumanlar, or custom)
- Multi-format document ingestion (PDF, PNG/JPG/JPEG/WEBP, Markdown, TXT)
- SHA-256 content-hash deduplication & per-workspace Document Manager (list/delete)
- Hybrid Retrieval (Semantic Vector + BM25/Lexical + RRF)
- Live RAG Quality & Groundedness Telemetry Strip (Grounding %, Citation Coverage %, Confidence, Latency ms)
- Clickable Source Citation Expanders (exact file, page, header section, relevance scores)
- Graceful operation even when GEMINI_API_KEY is not yet configured in .env
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st
from dotenv import load_dotenv

import rag_engine
import rag_evaluator
import vector_store
import vision_extractor

load_dotenv(override=False)

st.set_page_config(
    page_title="EduBrain-AI | Enterprise Multimodal RAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _get_db_path() -> str:
    return os.getenv("EDUBRAIN_DB_PATH", "./chroma_db")


def _init_session_state() -> None:
    if "api_key_override" not in st.session_state:
        st.session_state.api_key_override = ""
    if "active_workspace" not in st.session_state:
        st.session_state.active_workspace = vector_store.sanitize_workspace_name(
            os.getenv("EDUBRAIN_DEFAULT_WORKSPACE", "default")
        )
    if "chat_histories" not in st.session_state:
        # Per-workspace chat history: {workspace: [msg_dict, ...]}
        st.session_state.chat_histories = {}
    if "top_k" not in st.session_state:
        st.session_state.top_k = 5
    if "hybrid_alpha" not in st.session_state:
        st.session_state.hybrid_alpha = 0.55


def _resolve_active_api_key() -> Optional[str]:
    override = str(st.session_state.get("api_key_override", "")).strip()
    if override:
        return override
    return vision_extractor.resolve_api_key()


def _get_store(api_key: Optional[str]) -> vector_store.KnowledgeStore:
    return vector_store.KnowledgeStore(
        db_path=_get_db_path(),
        api_key=api_key,
        use_remote_embeddings=bool(api_key),
    )


def _confidence_badge(band: str) -> str:
    if band == rag_evaluator.CONFIDENCE_HIGH:
        return f"🟢 {band}"
    if band == rag_evaluator.CONFIDENCE_MEDIUM:
        return f"🟡 {band}"
    return f"🔴 {band}"


def _render_telemetry_strip(evaluation: Dict[str, Any], model_used: str) -> None:
    """Render the per-answer RAG Quality & Groundedness telemetry strip."""
    c1, c2, c3, c4, c5 = st.columns([1.2, 1.2, 1.8, 1.0, 1.3])
    c1.metric("Grounding", f"%{evaluation.get('grounding_score', 0.0):.1f}")
    c2.metric("Kaynak Kapsamı", f"%{evaluation.get('citation_coverage', 0.0):.1f}")
    c3.metric("Güven Bandı", _confidence_badge(str(evaluation.get("confidence_band", "-"))))
    c4.metric("Gecikme", f"{evaluation.get('latency_ms', 0.0):.0f} ms")
    c5.metric("Model", model_used)

    unsupported = evaluation.get("unsupported_numbers") or []
    if unsupported:
        st.caption(
            "⚠️ Doğrulanamayan sayı/kod uyarısı: " + ", ".join(str(x) for x in unsupported[:5])
        )


def _render_sources_expander(sources: List[Dict[str, Any]]) -> None:
    """Render clickable source citation expanders with exact metadata and scores."""
    if not sources:
        return
    with st.expander(f"📚 Yararlanılan Kaynaklar ({len(sources)} parça)", expanded=False):
        for idx, src in enumerate(sources, start=1):
            fname = src.get("source_file", "Bilinmeyen")
            page = src.get("page_num", 1)
            section = src.get("section", "Genel")
            h_score = float(src.get("hybrid_score", 0.0)) * 100.0
            v_score = float(src.get("vector_score", 0.0)) * 100.0
            l_score = float(src.get("lexical_score", 0.0)) * 100.0
            st.markdown(
                f"**[Kaynak {idx}] `{fname}`** · Sayfa `{page}` · Bölüm: *{section}*  \n"
                f"Hibrit Alaka: **%{h_score:.1f}** (Vektör: %{v_score:.1f} | BM25/Anahtar Kelime: %{l_score:.1f})"
            )
            content = str(src.get("content", "")).strip()
            preview = content[:650] + ("..." if len(content) > 650 else "")
            st.info(preview)


def _ingest_uploaded_files(
    uploaded_files: List[Any],
    store: vector_store.KnowledgeStore,
    workspace: str,
    api_key: Optional[str],
    prefer_vision: bool,
) -> None:
    progress_bar = st.progress(0)
    status_text = st.empty()
    total = len(uploaded_files)
    indexed_count = 0
    duplicate_count = 0

    for idx, uploaded_file in enumerate(uploaded_files):
        file_name = uploaded_file.name
        status_text.text(f"İşleniyor ({idx + 1}/{total}): {file_name} ...")
        suffix = Path(file_name).suffix.lower() or ".txt"
        raw_bytes = uploaded_file.getvalue()

        # Fast pre-check SHA-256 deduplication BEFORE invoking Vision API!
        raw_hash = vision_extractor.compute_bytes_sha256(raw_bytes)
        if store.has_document_hash(raw_hash, workspace=workspace):
            duplicate_count += 1
            st.info(f"⏭️ Atlandı (SHA-256 tekilleştirme): `{file_name}` zaten '{workspace}' alanında mevcut.")
            progress_bar.progress((idx + 1) / total)
            continue

        temp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(raw_bytes)
                temp_path = tmp.name

            extracted = vision_extractor.extract_document(
                file_path=temp_path,
                source_name=file_name,
                api_key=api_key,
                prefer_vision=prefer_vision,
            )
            for warn in extracted.warnings:
                st.warning(f"({file_name}) {warn}")

            result = store.ingest_extracted_document(extracted, workspace=workspace)
            if result.status == "indexed":
                indexed_count += 1
                st.success(
                    f"✅ `{file_name}` indekslendi ({result.chunks_added} parça · yöntem: `{extracted.extraction_method}`)."
                )
            elif result.status == "duplicate":
                duplicate_count += 1
                st.info(f"⏭️ {result.message}")
            else:
                st.error(f"❌ `{file_name}` işlenemedi: {result.message}")
        except Exception as exc:
            st.error(f"❌ İşleme Hatası (`{file_name}`): {exc}")
        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass

        progress_bar.progress((idx + 1) / total)

    status_text.text("Doküman işleme tamamlandı.")
    if indexed_count > 0:
        st.toast(f"{indexed_count} yeni doküman '{workspace}' alanına eklendi!", icon="✅")
    elif duplicate_count > 0:
        st.toast("Tüm dosyalar zaten indekslenmişti (yinelenen kayıt engellendi).", icon="ℹ️")


def main() -> None:
    _init_session_state()

    # --- Sidebar ---
    with st.sidebar:
        st.title("🧠 EduBrain-AI")
        st.caption("Enterprise Multimodal RAG & Knowledge Platform")

        # 1. API Key Management (never crashes if .env is empty)
        with st.expander("🔑 API Yapılandırması", expanded=not bool(_resolve_active_api_key())):
            env_key_present = bool(vision_extractor.resolve_api_key())
            if env_key_present:
                st.success("🟢 `.env` üzerinden GEMINI_API_KEY yüklü")
            else:
                st.warning("🟠 `.env` içinde GEMINI_API_KEY bulunamadı")
            entered_key = st.text_input(
                "Gemini API Anahtarı (İsteğe bağlı geçersiz kılma)",
                value=st.session_state.api_key_override,
                type="password",
                placeholder="AIza...",
                help="Anahtar sadece mevcut oturumda bellekte tutulur, diske yazılmaz.",
            )
            st.session_state.api_key_override = entered_key.strip()

        active_api_key = _resolve_active_api_key()
        store = _get_store(active_api_key)

        st.divider()

        # 2. Multi-Workspace Selector & Creator
        st.subheader("🗂️ Çalışma Alanı (Workspace)")
        workspaces = store.list_workspaces()
        if st.session_state.active_workspace not in workspaces:
            workspaces.append(st.session_state.active_workspace)

        selected_ws = st.selectbox(
            "Aktif çalışma alanı",
            options=workspaces,
            index=workspaces.index(st.session_state.active_workspace),
            help="Her çalışma alanı izole bir bilgi tabanıdır; dokümanlar projeler arasında karışmaz.",
        )
        st.session_state.active_workspace = selected_ws

        with st.form("create_workspace_form", clear_on_submit=True):
            new_ws_raw = st.text_input(
                "Yeni çalışma alanı oluştur",
                placeholder="örn. hukuk_sozlesmeleri",
            )
            create_ws_btn = st.form_submit_button("➕ Oluştur ve Geç", use_container_width=True)
            if create_ws_btn and new_ws_raw.strip():
                created_ws = store.ensure_workspace(new_ws_raw.strip())
                st.session_state.active_workspace = created_ws
                st.rerun()

        active_ws = st.session_state.active_workspace

        st.divider()

        # 3. Document Uploader
        st.subheader("📂 Doküman Yükle")
        uploaded_files = st.file_uploader(
            "PDF, Görsel, Markdown veya Metin seçin",
            type=["pdf", "png", "jpg", "jpeg", "webp", "md", "txt"],
            accept_multiple_files=True,
        )
        prefer_vision = st.toggle(
            "PDF için Gemini Vision OCR kullan",
            value=bool(active_api_key),
            help="Kapalıysa veya Poppler yoksa saf Python pypdf metin çıkarımı kullanılır.",
        )
        if st.button("🚀 Yükle ve İndeksle", type="primary", use_container_width=True):
            if uploaded_files:
                _ingest_uploaded_files(
                    uploaded_files=uploaded_files,
                    store=store,
                    workspace=active_ws,
                    api_key=active_api_key,
                    prefer_vision=prefer_vision,
                )
            else:
                st.warning("Lütfen indekslemek için en az bir dosya seçin.")

        st.divider()

        # 4. Document Manager (List & Delete)
        st.subheader("📑 Doküman Yöneticisi")
        indexed_docs = store.list_indexed_documents(workspace=active_ws)
        if not indexed_docs:
            st.caption(f"`{active_ws}` alanında henüz indekslenmiş doküman yok.")
        else:
            for doc in indexed_docs:
                col_info, col_del = st.columns([3.5, 1.2])
                col_info.markdown(
                    f"**{doc['source_file']}**  \n"
                    f"<small>{doc['chunk_count']} parça · {doc['page_count']} syf · `{doc['file_type']}`</small>",
                    unsafe_allow_html=True,
                )
                if col_del.button(
                    "🗑️",
                    key=f"del_{active_ws}_{doc['doc_hash'][:10]}",
                    help=f"'{doc['source_file']}' dokümanını sil",
                ):
                    deleted = store.delete_document(doc["doc_hash"], workspace=active_ws)
                    st.toast(f"'{doc['source_file']}' silindi ({deleted} parça).", icon="🗑️")
                    st.rerun()

        st.divider()

        # 5. Retrieval Settings & Maintenance
        with st.expander("⚙️ Arama ve Sohbet Ayarları", expanded=False):
            st.session_state.top_k = st.slider(
                "Getirilecek kaynak sayısı (Top-K)", min_value=2, max_value=12, value=int(st.session_state.top_k)
            )
            st.session_state.hybrid_alpha = st.slider(
                "Hibrit Ağırlık (0=BM25/Anahtar Kelime, 1=Vektör)",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state.hybrid_alpha),
                step=0.05,
            )
            if st.button("🧹 Sohbet Geçmişini Temizle", use_container_width=True):
                st.session_state.chat_histories[active_ws] = []
                st.rerun()

    # --- Main Area ---
    stats = store.get_workspace_stats(active_ws)
    st.title("🧠 EduBrain-AI · Kurumsal Multimodal RAG Platformu")
    st.markdown(
        "Çoklu çalışma alanı izolasyonu, **Hibrit Arama (Vektör + BM25/RRF)**, "
        "**Halüsinasyon Önleme Kalkanı** ve **Canlı Grounding Telemetrisi** ile kaynaklı doküman asistanı."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Aktif Çalışma Alanı", active_ws)
    k2.metric("İndekslenen Doküman", stats["document_count"])
    k3.metric("Toplam Bilgi Parçası", stats["chunk_count"])
    k4.metric("API Durumu", "🟢 Bağlı" if active_api_key else "🟡 Çevrimdışı Özet Modu")

    if not active_api_key:
        st.info(
            "💡 `GEMINI_API_KEY` henüz girilmedi. `.md`, `.txt` ve metin tabanlı `.pdf` "
            "dosyalarını yükleyip hibrit arama yapabilirsiniz; Gemini LLM yanıtları ve Görsel OCR "
            "için sol menüdeki **API Yapılandırması** alanından anahtarınızı girebilirsiniz."
        )

    tab_chat, tab_search = st.tabs(["💬 Kaynaklı RAG Sohbeti", "🔎 Hibrit Arama Laboratuvarı"])

    with tab_chat:
        history: List[Dict[str, Any]] = st.session_state.chat_histories.setdefault(active_ws, [])

        for msg in history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("evaluation"):
                    _render_telemetry_strip(msg["evaluation"], msg.get("model_used", "-"))
                if msg["role"] == "assistant" and msg.get("sources"):
                    _render_sources_expander(msg["sources"])

        if prompt_text := st.chat_input(
            f"'{active_ws}' çalışma alanındaki dokümanlara soru sorun..."
        ):
            history.append({"role": "user", "content": prompt_text})
            with st.chat_message("user"):
                st.markdown(prompt_text)

            with st.chat_message("assistant"):
                with st.spinner("Hibrit arama ve doğrulama çalışıyor..."):
                    rag_resp = rag_engine.answer_question(
                        question=prompt_text,
                        store=store,
                        workspace=active_ws,
                        k=int(st.session_state.top_k),
                        alpha=float(st.session_state.hybrid_alpha),
                        chat_history=history[:-1],
                        api_key=active_api_key,
                    )
                    st.markdown(rag_resp.answer)
                    eval_dict = rag_resp.evaluation.to_dict()
                    sources_list = [h.to_dict() for h in rag_resp.hits]
                    _render_telemetry_strip(eval_dict, rag_resp.model_used)
                    _render_sources_expander(sources_list)
                    for warn in rag_resp.warnings:
                        st.caption(f"ℹ️ {warn}")

            history.append(
                {
                    "role": "assistant",
                    "content": rag_resp.answer,
                    "evaluation": eval_dict,
                    "sources": sources_list,
                    "model_used": rag_resp.model_used,
                }
            )

    with tab_search:
        st.subheader(f"🔎 '{active_ws}' İçinde Doğrudan Hibrit Arama")
        st.caption(
            "Vektör benzerliği ile BM25/anahtar kelime ve ders/ürün kodu eşleşmesini RRF ile test edin."
        )
        search_q = st.text_input(
            "Arama sorgusu (ders kodu, formül, kavram, madde numarası)",
            placeholder="örn. BLM302 veya ISO-27001 şifreleme standardı",
            key="hybrid_lab_query",
        )
        if search_q.strip():
            hits = store.hybrid_search(
                query=search_q.strip(),
                workspace=active_ws,
                k=int(st.session_state.top_k),
                alpha=float(st.session_state.hybrid_alpha),
            )
            if not hits:
                st.warning("Bu çalışma alanında eşleşen parça bulunamadı.")
            else:
                abstain, reason = rag_evaluator.should_abstain(hits)
                if abstain:
                    st.warning(f"🛡️ Halüsinasyon Kalkanı Uyarısı: {reason}")
                else:
                    st.success(f"✅ {len(hits)} ilgili kaynak parçası bulundu.")
                for idx, h in enumerate(hits, start=1):
                    with st.container(border=True):
                        st.markdown(
                            f"**#{idx} `{h.source_file}`** · Sayfa `{h.page_num}` · *{h.section_path}*  \n"
                            f"Hibrit: **%{h.hybrid_score * 100:.1f}** · Vektör: %{h.vector_score * 100:.1f} · "
                            f"BM25/Lexical: %{h.lexical_score * 100:.1f}"
                        )
                        st.write(h.content)


if __name__ == "__main__":
    main()
