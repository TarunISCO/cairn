"""MCP server exposing the Cairn knowledge layer to agents (Claude, Copilot, Cursor, custom agents).

It is a thin client of the Cairn REST API: tenancy, permissions and logging are enforced server-side, so the
same API key semantics apply to agents as to any other integration.

Environment:
  CAIRN_API_URL     Base URL of the Cairn API (default http://localhost:8000)
  CAIRN_API_KEY     API key (reader/writer/admin, or a 'service' key combined with the two below)
  CAIRN_MCP_USER    Optional: end-user id to act on behalf of (service keys only)
  CAIRN_MCP_GROUPS  Optional: comma-separated groups of that end user
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Literal

import httpx

INSTRUCTIONS = (
    "Use search_knowledge to find passages in the organisation's documents (manuals, procedures, policies). "
    "Always cite sources using the citation labels returned. Use read_context to read around a hit before "
    "relying on procedures or tables, and answer_question for a cited, generated answer. If nothing relevant is "
    "found, say so rather than guessing."
)


def _fmt_citation(c: dict[str, Any]) -> str:
    pages = ""
    if c.get("page_start"):
        pages = f", p. {c['page_start']}" + (f"-{c['page_end']}" if c.get("page_end") and c["page_end"] != c["page_start"] else "")
    section = f" — {c['section']}" if c.get("section") else ""
    return f"{c.get('title', '')}{pages}{section}"


def _raise_for(resp: httpx.Response) -> None:
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail")
        except Exception:
            detail = resp.text[:300]
        raise RuntimeError(f"Cairn API error {resp.status_code}: {detail}")


def build_server(http: httpx.Client):
    from mcp.server.mcpserver import MCPServer

    mcp = MCPServer("cairn-knowledge", instructions=INSTRUCTIONS)

    @mcp.tool()
    def search_knowledge(
        query: str,
        top_k: int = 8,
        mode: Literal["hybrid", "dense", "sparse"] = "hybrid",
        doc_ids: list[str] | None = None,
    ) -> str:
        """Search the document knowledge base. Returns ranked passages with citations (document, page, section)
        and chunk ids that can be passed to read_context. Use mode='sparse' for exact codes/part numbers."""
        resp = http.post("/v1/search", json={"query": query, "top_k": top_k, "mode": mode, "doc_ids": doc_ids})
        _raise_for(resp)
        data = resp.json()
        if not data["hits"]:
            return f"No results for '{query}' in the documents you have access to."
        parts = [f"query_id: {data['query_id']}"]
        for h in data["hits"]:
            c = h["citation"]
            note = f"\n(includes AI-generated image description by {', '.join(h['generated_by'])})" if h.get("generated_by") else ""
            parts.append(
                f"[{h['rank']}] {_fmt_citation(c)}\n(doc_id={c['doc_id']}, chunk_id={c['chunk_id']}, score={h['score']:.3f}){note}\n{h['text']}"
            )
        return "\n\n---\n\n".join(parts)

    @mcp.tool()
    def answer_question(question: str, top_k: int = 6) -> str:
        """Answer a question using only the knowledge base, with numbered citations. Abstains when the
        documents do not contain the answer."""
        resp = http.post("/v1/answer", json={"query": question, "top_k": top_k})
        _raise_for(resp)
        data = resp.json()
        if data["abstained"]:
            return data["answer"]
        cites = "\n".join(f"- {_fmt_citation(c)} (chunk_id={c['chunk_id']})" for c in data["citations"])
        return f"{data['answer']}\n\nSources:\n{cites}"

    @mcp.tool()
    def read_context(chunk_id: str, window: int = 1) -> str:
        """Read a retrieved passage together with its neighbouring passages in the same document."""
        resp = http.get(f"/v1/chunks/{chunk_id}", params={"window": window})
        _raise_for(resp)
        data = resp.json()
        chunks = sorted([data["chunk"], *data["neighbours"]], key=lambda c: c["chunk_index"])
        return "\n\n".join(
            f"{'>> ' if c['id'] == chunk_id else ''}[{_fmt_citation(c)}] (chunk {c['chunk_index']})\n{c['text']}" for c in chunks
        )

    @mcp.tool()
    def list_documents() -> str:
        """List documents in the knowledge base that you are permitted to access."""
        resp = http.get("/v1/documents")
        _raise_for(resp)
        docs = resp.json()
        if not docs:
            return "No documents available."
        return "\n".join(
            f"- {d['title']} (doc_id={d['id']}, file={d['filename']}, status={d['status']}, chunks={d['chunk_count']}"
            + (f", pages={d['page_count']}" if d.get("page_count") else "")
            + ")"
            for d in docs
        )

    @mcp.tool()
    def read_document(doc_id: str, start: int = 0, limit: int = 20) -> str:
        """Read a document sequentially, chunk by chunk (paginate with start/limit)."""
        resp = http.get(f"/v1/documents/{doc_id}/chunks", params={"start": start, "limit": limit})
        _raise_for(resp)
        chunks = resp.json()
        if not chunks:
            return "No more content."
        body = "\n\n".join(f"[{_fmt_citation(c)}] (chunk {c['chunk_index']})\n{c['text']}" for c in chunks)
        return body + f"\n\n(next: start={start + len(chunks)})"

    @mcp.tool()
    def send_feedback(query_id: str, helpful: bool, comment: str | None = None) -> str:
        """Report whether search results for a query_id were helpful. Improves retrieval quality monitoring."""
        resp = http.post("/v1/feedback", json={"query_id": query_id, "rating": 1 if helpful else -1, "comment": comment})
        _raise_for(resp)
        return "Feedback recorded."

    return mcp


def make_http_client(base_url: str, api_key: str, user: str | None = None, groups: str | None = None) -> httpx.Client:
    headers = {"X-API-Key": api_key}
    if user:
        headers["X-Cairn-User"] = user
        headers["X-Cairn-Groups"] = groups or ""
    return httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=120)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Cairn MCP server")
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    api_key = os.environ.get("CAIRN_API_KEY")
    if not api_key:
        raise SystemExit("CAIRN_API_KEY is required")
    http = make_http_client(
        os.environ.get("CAIRN_API_URL", "http://localhost:8000"), api_key, os.environ.get("CAIRN_MCP_USER"), os.environ.get("CAIRN_MCP_GROUPS")
    )
    server = build_server(http)
    if args.transport == "stdio":
        server.run("stdio")
    else:
        server.run("streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
