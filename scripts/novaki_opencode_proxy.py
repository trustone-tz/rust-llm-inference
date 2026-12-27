#!/usr/bin/env python3
"""Lets opencode use Novaki's tool calls: a proxy on this machine between opencode and rli-server.

usage: python3 scripts/novaki_opencode_proxy.py <server url> [--port 18990] [--verbose]

Novaki calls no tool for a short request unless it has seen some calls first
(docs/novaki-tool-training.md), and opencode has no setting for that. So the proxy puts a few example
exchanges before the conversation, and offers only the tools they show: read and write. The rest
passes through unchanged (rli-server does the same itself with --tool-examples), the API key too, which it neither keeps nor prints. --verbose prints each
request's tools and the calls in its reply.

Point opencode at http://127.0.0.1:18990/v1. Novaki writes the wrong file or claims work it hasn't
done often enough that opencode should ask before each write ("permission": {"edit": "ask"}).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Request, call (tool, arguments), its result, reply; or request and reply.
EXAMPLES: list[tuple] = [
    ("Create notes.txt that says buy milk",
     "write", {"path": "notes.txt", "content": "buy milk"}, "Created file successfully: notes.txt", "I created notes.txt."),
    ("What is a variable?", "A variable is a name for a value."),
    ("What colour is set in theme.json?",
     "read", {"path": "theme.json"}, '1: {"colour": "green", "size": 12}', "The colour in theme.json is green."),
    ("Write a file double.py with a function that doubles a number",
     "write", {"path": "double.py", "content": "def double(x):\n    return x * 2\n"}, "Created file successfully: double.py",
     "I created double.py with the function double(x)."),
    ("Delete old.txt", "I can't delete files. You can run: rm old.txt"),
    ("Fungua faili orodha.txt",
     "read", {"path": "orodha.txt"}, "1: mchele\n2: sukari", "Faili orodha.txt lina: mchele, sukari."),
    ("Thanks!", "You're welcome."),
]
TOOLS = {"read", "write"}


def example_messages() -> list[dict]:
    out: list[dict] = []
    for i, x in enumerate(EXAMPLES):
        out.append({"role": "user", "content": x[0]})
        if len(x) == 5:
            _, name, arguments, result, _ = x
            function = {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}
            out.append({"role": "assistant", "content": None,
                        "tool_calls": [{"id": f"example{i}", "type": "function", "function": function}]})
            out.append({"role": "tool", "tool_call_id": f"example{i}", "content": result})
        out.append({"role": "assistant", "content": x[-1]})
    return out


def with_examples(body: dict) -> dict:
    """The request with only the tools of the examples, and the examples after its system messages.
    One that offers neither tool stays as it is."""
    offered = [t for t in body.get("tools") or [] if t.get("function", {}).get("name") in TOOLS]
    if not offered:
        return body
    messages = body["messages"]
    start = next((i for i, m in enumerate(messages) if m["role"] != "system"), len(messages))
    # A server with --tool-examples would add them a second time.
    return {**body, "tools": offered, "tool_examples": False,
            "messages": messages[:start] + example_messages() + messages[start:]}


class Proxy(BaseHTTPRequestHandler):
    server_url = ""
    verbose = False

    def log_message(self, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        self.forward(None)

    def do_POST(self) -> None:
        data = self.rfile.read(int(self.headers.get("content-length") or 0))
        if self.path == "/v1/chat/completions":
            try:
                body = with_examples(json.loads(data))
            except (ValueError, KeyError, TypeError, AttributeError):
                pass  # Not a request this understands: the server says what is wrong with it.
            else:
                data = json.dumps(body).encode()
                if self.verbose:
                    print("tools:", [t["function"]["name"] for t in body.get("tools") or []], file=sys.stderr)
        self.forward(data)

    def forward(self, data: bytes | None) -> None:
        headers = {k: v for k in ("content-type", "authorization") if (v := self.headers.get(k))}
        request = urllib.request.Request(self.server_url + self.path, data, headers, method=self.command)
        try:
            response = urllib.request.urlopen(request, timeout=300)
        except urllib.error.HTTPError as e:
            response = e
        except OSError as e:
            message = json.dumps({"error": {"message": f"the proxy can't reach {self.server_url}: {e}"}}).encode()
            self.send_response(502)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(message)
            return
        seen = b""
        with response:
            self.send_response(response.status)
            self.send_header("content-type", response.headers.get("content-type", "application/json"))
            self.end_headers()
            # As it arrives, so that replies still stream.
            while chunk := response.read1(65536):
                self.wfile.write(chunk)
                self.wfile.flush()
                if self.verbose:
                    seen += chunk
        if self.verbose:
            print(" ", response.status, "calls:", re.findall(r'"name":"(\w+)"', seen.decode(errors="replace")), file=sys.stderr)


def main() -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    p.add_argument("url", help="rli-server's address, without /v1")
    p.add_argument("--port", type=int, default=18990)
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    Proxy.server_url, Proxy.verbose = a.url.rstrip("/").removesuffix("/v1"), a.verbose
    print(f"opencode -> http://127.0.0.1:{a.port}/v1 -> {Proxy.server_url} (Ctrl+C stops it)", file=sys.stderr)
    try:
        ThreadingHTTPServer(("127.0.0.1", a.port), Proxy).serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
