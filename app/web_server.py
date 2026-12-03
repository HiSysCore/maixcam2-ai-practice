"""Serve the board-owned conversation to LAN browsers."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from queue import Queue
import socket
from threading import Lock, Thread
from urllib.parse import urlsplit

from conversation import BusyError, ModelUnavailable


PORT = 8765
MAX_BODY_BYTES = 24 * 1024
MAX_MESSAGES = 17
ASSETS = Path(__file__).resolve().parent / "assets"
ROUTES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/chat.css": ("chat.css", "text/css; charset=utf-8"),
    "/chat.js": ("chat.js", "text/javascript; charset=utf-8"),
    "/icon.png": ("icon.png", "image/png"),
}


def validate_messages(body):
    messages = body.get("messages") if isinstance(body, dict) else None
    if not isinstance(messages, list) or len(messages) not in range(1, MAX_MESSAGES + 1, 2):
        raise ValueError("发送有效的对话消息。")
    cleaned = []
    for index, message in enumerate(messages):
        role = "assistant" if index % 2 else "user"
        if not isinstance(message, dict) or message.get("role") != role:
            raise ValueError("对话消息顺序无效。")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("消息不能为空。")
        content.encode("utf-8")
        cleaned.append({"role": role, "content": content.strip()})
    return cleaned


class ChatServer(ThreadingHTTPServer):
    def __init__(self, address, handler):
        self._clients = set()
        self._clients_lock = Lock()
        super().__init__(address, handler)

    def get_request(self):
        sock, address = super().get_request()
        sock.settimeout(10)
        with self._clients_lock:
            self._clients.add(sock)
        return sock, address

    def close_request(self, request):
        with self._clients_lock:
            self._clients.discard(request)
        super().close_request(request)

    def stop(self):
        self.shutdown()
        self.server_close()
        with self._clients_lock:
            for client in self._clients:
                try:
                    client.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass


def start(ip, conversation, port=PORT):
    authority = f"{ip}:{port}"
    origin = f"http://{authority}"
    content = {url: ((ASSETS / name).read_bytes(), mime) for url, (name, mime) in ROUTES.items()}

    class Handler(BaseHTTPRequestHandler):
        def _headers(self, status, mime, size=None, etag=None):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
            self.send_header("Connection", "close")
            if size is not None:
                self.send_header("Content-Length", str(size))
            if etag is not None:
                self.send_header("ETag", etag)
            self.end_headers()

        def _json(self, status, value, etag=None):
            data = json.dumps(value, ensure_ascii=False).encode("utf-8")
            self._headers(status, "application/json; charset=utf-8", len(data), etag)
            self.wfile.write(data)

        def _allowed(self):
            if self.headers.get("Host") != authority or self.headers.get("Origin") not in (None, origin):
                self._json(403, {"error": "请直接打开设备屏幕上显示的网址。"})
                return False
            return True

        def do_GET(self):
            if not self._allowed():
                return
            path = urlsplit(self.path).path
            if path == "/api/status":
                engine = conversation.engine
                self._json(200, {"state": engine.status(), **getattr(engine, "deployment_info", {})})
                return
            if path == "/api/conversation":
                state = conversation.snapshot()
                etag = f'"{id(conversation):x}-{state["revision"]}-{state["model"]}"'
                if self.headers.get("If-None-Match") == etag:
                    self._headers(304, "application/json", 0, etag)
                else:
                    self._json(200, state, etag)
                return
            if path.startswith("/api/frame/"):
                jpeg = conversation.frame(path.removeprefix("/api/frame/"))
                if jpeg is None:
                    self.send_error(404)
                    return
                self._headers(200, "image/jpeg", len(jpeg))
                self.wfile.write(jpeg)
                return
            asset = content.get(path)
            if asset is None:
                self.send_error(404)
                return
            data, mime = asset
            self._headers(200, mime, len(data))
            self.wfile.write(data)

        def do_POST(self):
            if not self._allowed():
                return
            if self.path not in ("/api/chat", "/api/clear"):
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_BODY_BYTES:
                    raise ValueError("请求过长或为空。")
                if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
                    raise ValueError("对话请求需要 JSON。")
                body = json.loads(self.rfile.read(size))
                if self.path == "/api/clear":
                    conversation.clear()
                    self._json(200, {"cleared": True})
                    return
                if not isinstance(body, dict):
                    raise ValueError("发送有效的对话消息。")
                if "text" in body:
                    conversation.submit(body["text"])
                    self._json(202, {"accepted": True})
                    return
                messages = validate_messages(body)
                events = Queue()
                conversation.submit(messages[-1]["content"], events)
            except (ValueError, TimeoutError) as exc:
                self._json(400, {"error": str(exc)})
                return
            except BusyError as exc:
                self._json(409, {"error": str(exc)})
                return
            except ModelUnavailable as exc:
                self._json(503, {"error": str(exc)})
                return
            self._stream(events)

        def _stream(self, events):
            self._headers(200, "application/x-ndjson; charset=utf-8")
            try:
                while (event := events.get()) is not None:
                    self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
                    self.wfile.flush()
            except OSError:
                pass  # The shared conversation keeps receiving the reply.

        def log_message(self, *_):
            pass

    server = ChatServer((ip, port), Handler)
    Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True).start()
    return server
