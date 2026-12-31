"""Loopback-published click proposals. No request or image logging."""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from urllib.request import urlopen

from .point import BACKEND, propose, request_point

slot = Lock()
MAX_BODY = 24 * 1024 * 1024


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def reply(self, status, result):
        data = json.dumps(result, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/health":
            return self.reply(404, {"error": "unknown endpoint"})
        try:
            with urlopen(BACKEND + "/health", timeout=2) as f:
                if json.load(f).get("status") != "ok":
                    raise ValueError()
        except (OSError, ValueError, AttributeError):
            return self.reply(503, {"status": "unavailable"})
        self.reply(200, {"status": "ok"})

    def do_POST(self):
        if self.path != "/v1/point":
            return self.reply(404, {"error": "unknown endpoint"})
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "expected application/json"})
        if not slot.acquire(blocking=False):
            return self.reply(429, {"error": "busy"})
        try:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY:
                    return self.reply(413, {"error": "invalid request size"})
                args = request_point(json.loads(self.rfile.read(length)))
            except (ValueError, TypeError, RecursionError, OSError):
                return self.reply(400, {"error": "invalid screenshot, target or plan"})
            try:
                result = propose(*args)
            except (
                OSError,
                ValueError,
                TypeError,
                KeyError,
                IndexError,
                AttributeError,
            ):
                return self.reply(502, {"error": "no valid response from GUI-Owl"})
            self.reply(200, result)
        finally:
            slot.release()


if __name__ == "__main__":
    address = (
        os.getenv("OWL_POINT_HOST", "127.0.0.1"),
        int(os.getenv("OWL_POINT_PORT", "8081")),
    )
    ThreadingHTTPServer(address, Handler).serve_forever()
