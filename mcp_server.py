"""Zero-extra-dependency local stdio JSON-RPC 2.0 MCP Server for EduBrain-AI.

Compatible with Claude Desktop, Cursor, Tencent WorkBuddy, and any MCP client
supporting the standard stdio JSON-RPC 2.0 transport.

Exposed MCP Tools:
1. list_workspaces_and_docs: Inspect workspaces, document counts, and indexed files.
2. search_knowledge_base: Run Hybrid Retrieval (Vector + BM25/Lexical + RRF).
3. ask_grounded_rag: Ask a grounded question with abstention guardrail & quality telemetry.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Optional

from rag_engine import answer_question
from vector_store import KnowledgeStore, sanitize_workspace_name

SERVER_INFO = {
    "name": "edubrain-ai",
    "version": "2.0.0",
}
PROTOCOL_VERSION = "2024-11-05"

TOOLS_SPEC: List[Dict[str, Any]] = [
    {
        "name": "list_workspaces_and_docs",
        "description": (
            "List all EduBrain-AI workspaces and their indexed documents "
            "(filename, page count, chunk count, SHA-256 hash, extraction method)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace": {
                    "type": "string",
                    "description": (
                        "Optional workspace name to filter results "
                        "(e.g., 'default', 'ders_notlari', 'kurumsal_dokumanlar'). "
                        "Omit to list all workspaces."
                    ),
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "search_knowledge_base",
        "description": (
            "Search indexed documents inside a workspace using Hybrid Retrieval "
            "(Semantic Vector Similarity + Okapi BM25 / Exact-Code Lexical Reranking + RRF)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query, course code, formula, or topic.",
                },
                "workspace": {
                    "type": "string",
                    "description": "Target workspace name (default: 'default').",
                    "default": "default",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Maximum number of ranked chunks to return (1-20).",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 20,
                },
                "alpha": {
                    "type": "number",
                    "description": "Vector weight between 0.0 (lexical only) and 1.0 (vector only).",
                    "default": 0.55,
                    "minimum": 0.0,
                    "maximum": 1.0,
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ask_grounded_rag",
        "description": (
            "Ask a question against a workspace with Hybrid Retrieval, strict low-relevance "
            "abstention guardrail, grounded citations, and deterministic RAG quality telemetry "
            "(grounding score, citation coverage, confidence band, latency)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "User question to answer strictly from indexed workspace documents.",
                },
                "workspace": {
                    "type": "string",
                    "description": "Target workspace name (default: 'default').",
                    "default": "default",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of context chunks to retrieve (1-15).",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 15,
                },
            },
            "required": ["question"],
            "additionalProperties": False,
        },
    },
]


def _make_store(db_path: Optional[str] = None) -> KnowledgeStore:
    resolved = db_path or os.getenv("EDUBRAIN_DB_PATH", "./chroma_db")
    use_remote = os.getenv("EDUBRAIN_OFFLINE", "").strip().lower() not in {"1", "true", "yes"}
    return KnowledgeStore(db_path=resolved, use_remote_embeddings=use_remote)


def _jsonrpc_result(req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _execute_tool(
    tool_name: str,
    arguments: Dict[str, Any],
    store: KnowledgeStore,
) -> Dict[str, Any]:
    """Execute one of the 3 registered EduBrain-AI MCP tools."""
    if tool_name == "list_workspaces_and_docs":
        ws_filter = arguments.get("workspace")
        if ws_filter:
            ws = sanitize_workspace_name(ws_filter)
            workspaces = [ws]
        else:
            workspaces = store.list_workspaces()

        payload = {
            "backend": store.backend_name,
            "db_path": str(store.db_path),
            "workspaces": [
                {
                    "workspace": ws,
                    "stats": store.get_workspace_stats(ws),
                    "documents": store.list_indexed_documents(ws),
                }
                for ws in workspaces
            ],
        }
        return payload

    if tool_name == "search_knowledge_base":
        query = str(arguments.get("query", "")).strip()
        if not query:
            raise ValueError("Missing required parameter: 'query'")
        ws = sanitize_workspace_name(arguments.get("workspace", "default"))
        top_k = max(1, min(20, int(arguments.get("top_k", 5))))
        alpha = max(0.0, min(1.0, float(arguments.get("alpha", 0.55))))

        hits = store.hybrid_search(query=query, workspace=ws, k=top_k, alpha=alpha)
        return {
            "workspace": ws,
            "query": query,
            "result_count": len(hits),
            "results": [h.to_dict() for h in hits],
        }

    if tool_name == "ask_grounded_rag":
        question = str(arguments.get("question", "")).strip()
        if not question:
            raise ValueError("Missing required parameter: 'question'")
        ws = sanitize_workspace_name(arguments.get("workspace", "default"))
        top_k = max(1, min(15, int(arguments.get("top_k", 5))))

        response = answer_question(
            question=question,
            store=store,
            workspace=ws,
            k=top_k,
        )
        return response.to_dict()

    raise KeyError(f"Unknown tool: {tool_name}")


def handle_request(
    request: Dict[str, Any],
    store: Optional[KnowledgeStore] = None,
) -> Optional[Dict[str, Any]]:
    """Process a single JSON-RPC 2.0 request and return the response dict (or None for notifications)."""
    if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
        return _jsonrpc_error(None, -32600, "Invalid Request: expected JSON-RPC 2.0 object")

    req_id = request.get("id")
    method = request.get("method")
    params = request.get("params") or {}

    if not isinstance(method, str):
        return _jsonrpc_error(req_id, -32600, "Invalid Request: missing method string")

    # Notifications carry no id and expect no reply
    if method.startswith("notifications/"):
        return None

    if method == "initialize":
        client_version = params.get("protocolVersion") or PROTOCOL_VERSION
        return _jsonrpc_result(
            req_id,
            {
                "protocolVersion": client_version,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        )

    if method == "ping":
        return _jsonrpc_result(req_id, {})

    if method == "tools/list":
        return _jsonrpc_result(req_id, {"tools": TOOLS_SPEC})

    if method == "tools/call":
        tool_name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(tool_name, str) or not isinstance(arguments, dict):
            return _jsonrpc_error(
                req_id, -32602, "Invalid params: 'name' (str) and 'arguments' (object) required"
            )
        active_store = store or _make_store()
        try:
            tool_result = _execute_tool(tool_name, arguments, active_store)
            return _jsonrpc_result(
                req_id,
                {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(tool_result, ensure_ascii=False, indent=2),
                        }
                    ],
                    "isError": False,
                },
            )
        except KeyError as exc:
            return _jsonrpc_error(req_id, -32601, str(exc))
        except ValueError as exc:
            return _jsonrpc_error(req_id, -32602, str(exc))
        except Exception as exc:
            return _jsonrpc_result(
                req_id,
                {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)}, ensure_ascii=False)}],
                    "isError": True,
                },
            )

    return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")


def run_stdio_server(db_path: Optional[str] = None) -> None:
    """Run the MCP JSON-RPC 2.0 server over stdin/stdout (newline-delimited JSON)."""
    store = _make_store(db_path=db_path)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        # Ignore optional LSP-style Content-Length headers gracefully if sent
        if line.lower().startswith("content-length:"):
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            err_resp = _jsonrpc_error(None, -32700, f"Parse error: {exc}")
            sys.stdout.write(json.dumps(err_resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            continue

        response = handle_request(payload, store=store)
        if response is not None:
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    run_stdio_server()
