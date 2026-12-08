"""`mle_grep_env.llm` sends the request body OpenAI-compatible servers (sglang, vLLM) expect."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from mle_grep_env.llm import chat, make_client


def test_chat_request_body_and_reply_fields():
    bodies: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            bodies.append({"path": self.path, "body": json.loads(self.rfile.read(int(self.headers["Content-Length"])))})
            msg = {"role": "assistant", "content": "hi", "reasoning_content": "thought"}
            out = json.dumps(
                {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                 "choices": [{"index": 0, "finish_reason": "stop", "message": msg}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = make_client(f"http://127.0.0.1:{server.server_port}/v1", "k", max_retries=0)
        msg = chat(
            client,
            "m",
            [{"role": "user", "content": "q"}],
            temperature=0.6,
            top_p=None,
            max_tokens=32,
            chat_template_kwargs={"reasoning_effort": "medium"},
        )
    finally:
        server.shutdown()

    assert msg["content"] == "hi" and msg["reasoning_content"] == "thought"
    assert bodies[0]["path"] == "/v1/chat/completions"
    assert bodies[0]["body"] == {
        "model": "m",
        "messages": [{"role": "user", "content": "q"}],
        "temperature": 0.6,
        "max_tokens": 32,
        "chat_template_kwargs": {"reasoning_effort": "medium"},
    }
