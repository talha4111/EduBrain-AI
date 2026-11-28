"""Enterprise CLI Assistant for EduBrain-AI.

Supports:
- One-shot CLI commands: --ingest, --list-docs, --delete-doc, --search, --ask
- Interactive multi-workspace REPL with /workspace, /docs, /delete, /search, /help
- Hybrid retrieval, abstention guardrail, numbered citations, and quality telemetry
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv

import rag_engine
import vector_store
import vision_extractor

load_dotenv(override=False)


def _print_response(resp: rag_engine.RAGResponse) -> None:
    ev = resp.evaluation
    print("\n" + "=" * 68)
    print(f"ASİSTAN YANITI  [Workspace: {resp.workspace} | Model: {resp.model_used}]")
    print("=" * 68)
    print(resp.answer)

    print("\n" + "-" * 68)
    print(
        f"📊 RAG KALİTE TELEMETRİSİ | Grounding: %{ev.grounding_score:.1f} | "
        f"Kaynak Kapsamı: %{ev.citation_coverage:.1f} | Güven: {ev.confidence_band} | "
        f"Gecikme: {ev.latency_ms:.0f} ms"
    )
    print("-" * 68)

    if resp.hits:
        print("📚 DAYANILAN KAYNAKLAR:")
        for idx, hit in enumerate(resp.hits, start=1):
            snippet = hit.content.strip().replace("\n", " ")
            if len(snippet) > 220:
                snippet = snippet[:217] + "..."
            print(
                f"  [{idx}] {hit.source_file} (Syf {hit.page_num} | {hit.section_path}) "
                f"[Hibrit: %{hit.hybrid_score * 100:.1f} | Vek: %{hit.vector_score * 100:.1f} | "
                f"Lex: %{hit.lexical_score * 100:.1f}]"
            )
            print(f"      {snippet}")
    else:
        print("Herhangi bir kaynak bulunamadı.")


def _ingest_file_cli(
    file_path: str,
    store: vector_store.KnowledgeStore,
    workspace: str,
    api_key: Optional[str],
    prefer_vision: bool,
) -> None:
    path = Path(file_path)
    if not path.is_file():
        print(f"❌ Dosya bulunamadı: {file_path}")
        return
    extracted = vision_extractor.extract_document(
        path, api_key=api_key, prefer_vision=prefer_vision
    )
    for w in extracted.warnings:
        print(f"⚠️ Uyarı: {w}")
    res = store.ingest_extracted_document(extracted, workspace=workspace)
    print(f"[{res.status.upper()}] {res.message}")


def _list_docs_cli(store: vector_store.KnowledgeStore, workspace: str) -> None:
    docs = store.list_indexed_documents(workspace=workspace)
    stats = store.get_workspace_stats(workspace=workspace)
    print(
        f"\n🗂️ Çalışma Alanı: {stats['workspace']} "
        f"({stats['document_count']} doküman, {stats['chunk_count']} parça, backend={stats['backend']})"
    )
    if not docs:
        print("  (Henüz indekslenmiş doküman yok)")
        return
    for d in docs:
        print(
            f"  - {d['source_file']} | {d['chunk_count']} parça | {d['page_count']} syf | "
            f"{d['file_type']} ({d['extraction_method']}) | hash={d['doc_hash'][:10]}"
        )


def run_terminal_interface(
    workspace: str = "default",
    db_path: str = "./chroma_db",
    top_k: int = 5,
    alpha: float = 0.55,
) -> None:
    api_key = vision_extractor.resolve_api_key()
    store = vector_store.KnowledgeStore(
        db_path=db_path, api_key=api_key, use_remote_embeddings=bool(api_key)
    )
    active_ws = store.ensure_workspace(workspace)
    chat_history: List[Dict[str, str]] = []

    print("=" * 68)
    print("🧠 EduBrain-AI Enterprise CLI Asistanı")
    print(f"   Çalışma Alanı: {active_ws} | Veritabanı: {store.db_path} ({store.backend_name})")
    print(f"   Gemini API: {'Bağlı' if api_key else 'Yapılandırılmamış (Çevrimdışı Özet Modu)'}")
    print("   Komutlar: /workspace <ad>, /docs, /ingest <dosya>, /delete <ad>, /search <sorgu>, /help, çıkış")
    print("=" * 68)

    while True:
        try:
            user_input = input(f"\n[{active_ws}] Soru veya komut > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAsistan sonlandırılıyor. İyi günler!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"çıkış", "cikis", "exit", "quit"}:
            print("Asistan sonlandırılıyor. İyi günler!")
            break

        if user_input.startswith("/help"):
            print("Kullanılabilir komutlar:")
            print("  /workspace <ad>   : Çalışma alanını değiştir veya oluştur")
            print("  /docs             : Aktif çalışma alanındaki dokümanları listele")
            print("  /ingest <yol>     : PDF/Görsel/MD/TXT dosyasını indeksle")
            print("  /delete <dosya>   : Dokümanı çalışma alanından sil")
            print("  /search <sorgu>   : Doğrudan hibrit arama (LLM çağrısı olmadan)")
            print("  /clear            : Sohbet geçmişini sıfırla")
            print("  çıkış             : Programdan çık")
            continue

        if user_input.startswith("/workspace"):
            parts = user_input.split(maxsplit=1)
            if len(parts) == 1:
                print("Mevcut çalışma alanları:", ", ".join(store.list_workspaces()))
            else:
                active_ws = store.ensure_workspace(parts[1])
                chat_history.clear()
                print(f"✅ Aktif çalışma alanı değiştirildi: {active_ws}")
            continue

        if user_input.startswith("/docs"):
            _list_docs_cli(store, active_ws)
            continue

        if user_input.startswith("/ingest "):
            target = user_input[len("/ingest ") :].strip().strip('"').strip("'")
            _ingest_file_cli(target, store, active_ws, api_key, prefer_vision=bool(api_key))
            continue

        if user_input.startswith("/delete "):
            target = user_input[len("/delete ") :].strip()
            deleted = store.delete_document(target, workspace=active_ws)
            print(f"🗑️ Silinen parça sayısı: {deleted}")
            continue

        if user_input.startswith("/search "):
            q = user_input[len("/search ") :].strip()
            hits = store.hybrid_search(q, workspace=active_ws, k=top_k, alpha=alpha)
            if not hits:
                print("Eşleşen sonuç bulunamadı.")
            for idx, h in enumerate(hits, start=1):
                print(
                    f"[{idx}] {h.source_file} (Syf {h.page_num} | {h.section_path}) "
                    f"Hibrit=%{h.hybrid_score * 100:.1f} (Vek=%{h.vector_score * 100:.1f}, Lex=%{h.lexical_score * 100:.1f})"
                )
                print(f"    {h.content[:240].replace(chr(10), ' ')}")
            continue

        if user_input.startswith("/clear"):
            chat_history.clear()
            print("🧹 Sohbet geçmişi temizlendi.")
            continue

        resp = rag_engine.answer_question(
            question=user_input,
            store=store,
            workspace=active_ws,
            k=top_k,
            alpha=alpha,
            chat_history=chat_history,
            api_key=api_key,
        )
        _print_response(resp)
        chat_history.append({"role": "user", "content": user_input})
        chat_history.append({"role": "assistant", "content": resp.answer})


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="EduBrain-AI Enterprise Multimodal RAG CLI"
    )
    parser.add_argument(
        "--workspace",
        default=os.getenv("EDUBRAIN_DEFAULT_WORKSPACE", "default"),
        help="Hedef çalışma alanı (varsayılan: default)",
    )
    parser.add_argument(
        "--db-path",
        default=os.getenv("EDUBRAIN_DB_PATH", "./chroma_db"),
        help="Bilgi tabanı dizini (varsayılan: ./chroma_db)",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Getirilecek kaynak sayısı")
    parser.add_argument("--alpha", type=float, default=0.55, help="Hibrit vektör ağırlığı (0-1)")
    parser.add_argument("--ingest", help="Tek seferlik dosya indeksle (PDF/Görsel/MD/TXT)")
    parser.add_argument("--list-docs", action="store_true", help="İndekslenen dokümanları listele")
    parser.add_argument("--delete-doc", help="Belirtilen dokümanı (dosya adı veya hash) sil")
    parser.add_argument("--search", help="Tek seferlik hibrit arama yap")
    parser.add_argument("--ask", help="Tek seferlik kaynaklı RAG sorusu sor")
    parser.add_argument(
        "--no-vision",
        action="store_true",
        help="PDF için Vision OCR yerine hızlı pypdf metin çıkarımı kullan",
    )

    args = parser.parse_args(argv)
    api_key = vision_extractor.resolve_api_key()
    store = vector_store.KnowledgeStore(
        db_path=args.db_path, api_key=api_key, use_remote_embeddings=bool(api_key)
    )
    ws = store.ensure_workspace(args.workspace)

    did_one_shot = False
    if args.ingest:
        _ingest_file_cli(
            args.ingest, store, ws, api_key, prefer_vision=not args.no_vision and bool(api_key)
        )
        did_one_shot = True
    if args.delete_doc:
        deleted = store.delete_document(args.delete_doc, workspace=ws)
        print(f"🗑️ '{args.delete_doc}' silindi ({deleted} parça).")
        did_one_shot = True
    if args.list_docs:
        _list_docs_cli(store, ws)
        did_one_shot = True
    if args.search:
        hits = store.hybrid_search(args.search, workspace=ws, k=args.top_k, alpha=args.alpha)
        for idx, h in enumerate(hits, start=1):
            print(
                f"[{idx}] {h.source_file} (Syf {h.page_num}) Hibrit=%{h.hybrid_score * 100:.1f} | "
                f"{h.content[:220].replace(chr(10), ' ')}"
            )
        did_one_shot = True
    if args.ask:
        resp = rag_engine.answer_question(
            question=args.ask,
            store=store,
            workspace=ws,
            k=args.top_k,
            alpha=args.alpha,
            api_key=api_key,
        )
        _print_response(resp)
        did_one_shot = True

    if not did_one_shot:
        run_terminal_interface(
            workspace=ws, db_path=args.db_path, top_k=args.top_k, alpha=args.alpha
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
