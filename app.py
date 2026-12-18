"""HTTP API for the RAG assistant using only the Python standard library.

Run:  python app.py            (serves on http://localhost:8000)
Try:  curl 'http://localhost:8000/ask?q=What+is+overfitting?'
      curl 'http://localhost:8000/health'
"""
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).parent / "src"))
from rag import RAGAssistant, evaluate  # noqa: E402

ASSISTANT = RAGAssistant.from_directory(Path(__file__).parent / "data")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 - stdlib API
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            payload = {"status": "ok", "chunks": len(ASSISTANT.retriever.chunks)}
        elif parsed.path == "/ask":
            question = parse_qs(parsed.query).get("q", [""])[0]
            payload = ASSISTANT.ask(question) if question else {"error": "missing q"}
        elif parsed.path == "/evaluate":
            payload = evaluate(ASSISTANT)
        else:
            payload = {"error": "not found", "routes": ["/health", "/ask?q=...", "/evaluate"]}
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # keep the console clean
        pass


if __name__ == "__main__":
    print("RAG API listening on http://localhost:8000")
    HTTPServer(("localhost", 8000), Handler).serve_forever()
