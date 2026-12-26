"""Deterministic OpenAI / Cohere-compatible model server for integration tests (stdlib only).

POST /v1/embeddings          OpenAI embeddings (feature-hashed, normalised; honours `dimensions`)
POST /v1/chat/completions    OpenAI chat: image input -> JSON figure transcription; LLM-rerank prompt -> JSON grades;
                             anything else -> an answer that cites source [1]
POST /v1/rerank, /rerank     Cohere rerank v2 (token-overlap relevance)
GET  /health, /v1/models
"""

import hashlib
import json
import math
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DIM = int(os.environ.get("MOCK_EMBED_DIM", "64"))
FIGURE = {
    "type": "chart",
    "title": "Pump pressure vs flow rate",
    "description": "Line chart showing outlet pressure falling as flow rate rises; the alarm threshold of 2.5 bar is marked.",
    "data_table": "| Flow (L/min) | Pressure (bar) |\n|---|---|\n| 0 | 4.0 |\n| 20 | 2.4 |",
    "visible_text": ["ALARM 2.5 bar"],
    "entities": ["VP-300"],
}


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def embed(text, dim):
    vec = [0.0] * dim
    for w in words(text):
        h = int.from_bytes(hashlib.blake2b(w.encode(), digest_size=8).digest(), "little")
        vec[h % dim] += 1.0 if (h >> 63) == 0 else -1.0
    n = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / n for v in vec]


def overlap(query, doc):
    q = set(words(query))
    return len(q & set(words(doc))) / (len(q) or 1)


def text_of(content):
    if isinstance(content, str):
        return content
    return " ".join(p.get("text", "") for p in content or [] if isinstance(p, dict))


def chat(body):
    msgs = body.get("messages", [])
    for m in msgs:
        if isinstance(m.get("content"), list) and any(p.get("type") == "image_url" for p in m["content"]):
            return json.dumps(FIGURE)
    system = " ".join(text_of(m.get("content")) for m in msgs if m.get("role") == "system")
    user = " ".join(text_of(m.get("content")) for m in msgs if m.get("role") == "user")
    if "grade search results" in system:
        query = user.split("Passages:")[0]
        passages = re.findall(r"\[(\d+)\] (.*?)(?=\n\n\[\d+\] |\Z)", user, re.S)
        return json.dumps({n: round(10 * overlap(query, p)) for n, p in passages})
    first = re.search(r'<source id="1"[^>]*>\s*(.*?)\s*</source>', user, re.S)
    if not first:
        return "INSUFFICIENT_EVIDENCE"
    return f"Mock answer: {first.group(1)[:200].strip()} [1]"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/health", "/healthz"):
            return self._send(200, {"status": "ok"})
        if self.path.rstrip("/") == "/v1/models":
            models = ("mock-chat", "mock-embed", "mock-rerank")
            return self._send(200, {"object": "list", "data": [{"id": m, "object": "model"} for m in models]})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        path = self.path.split("?")[0].rstrip("/")
        if path.endswith("/embeddings"):
            inputs = body.get("input", [])
            inputs = [inputs] if isinstance(inputs, str) else inputs
            dim = int(body.get("dimensions") or DIM)
            return self._send(200, {
                "object": "list", "model": body.get("model"),
                "data": [{"object": "embedding", "index": i, "embedding": embed(t, dim)} for i, t in enumerate(inputs)],
                "usage": {"prompt_tokens": 0, "total_tokens": 0},
            })
        if path.endswith("/chat/completions"):
            content = chat(body)
            return self._send(200, {
                "id": "chatcmpl-mock", "object": "chat.completion", "model": body.get("model"),
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            })
        if path.endswith("/rerank"):
            docs = [d if isinstance(d, str) else d.get("text", "") for d in body.get("documents", [])]
            results = sorted(
                ({"index": i, "relevance_score": overlap(body.get("query", ""), d)} for i, d in enumerate(docs)),
                key=lambda r: r["relevance_score"], reverse=True,
            )[: body.get("top_n") or len(docs)]
            return self._send(200, {"id": "rerank-mock", "results": results})
        self._send(404, {"error": f"unknown path {self.path}"})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("PORT", "8080"))), Handler).serve_forever()
