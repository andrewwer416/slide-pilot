"""Optional private HTTPS service for a single, read-only Slide Pilot library."""

import argparse
import base64
import hashlib
import hmac
import io
import json
import ssl
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from package_model import read_library
from slide_core import SourceError, render_pdf


class Library:
    def __init__(self, snapshot):
        if snapshot.get("format") != "pdf-v1":
            raise ValueError("Use a 3.0 _data.py file.")
        self.pages = {(r["source"], r["page"]) for r in snapshot["slides"]}
        if not self.pages:
            raise ValueError("Empty library.")
        self.files = {}
        for digest, payload in snapshot["sources"].items():
            pdf = base64.b64decode(payload, validate=True)
            if hashlib.sha256(pdf).hexdigest() != digest:
                raise ValueError("Corrupt source PDF.")
            self.files[digest] = pdf

    def render(self, params):
        if not isinstance(params, dict) or set(params) != {
            "source",
            "page",
            "pixels",
            "region",
        }:
            raise SourceError("Invalid arguments.")
        key, page = params["source"], params["page"]
        if not isinstance(key, str) or type(page) is not int:
            raise SourceError("Invalid source.")
        if (key, page) not in self.pages:
            raise LookupError
        with render_pdf(
            self.files[key], page, params["pixels"], params["region"]
        ) as image:
            buffer = io.BytesIO()
            image.save(buffer, "PNG")
            return buffer.getvalue()

    def check(self):
        key, page = next(iter(self.pages))
        with render_pdf(self.files[key], page, 512):
            return b"OK"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        # Do not log request lines, headers or document identifiers.
        pass

    def reply(self, status, body=b"", kind="text/plain"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if not hmac.compare_digest(
            self.headers.get("Authorization", "").encode(), self.server.auth
        ):
            return self.reply(401)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 1 <= length <= 2048 or self.headers.get("Transfer-Encoding"):
                return self.reply(413)
            payload = json.loads(self.rfile.read(length))
            if self.path == "/check" and payload == {}:
                return self.reply(200, self.server.library.check())
            if self.path == "/render":
                return self.reply(200, self.server.library.render(payload), "image/png")
            return self.reply(404)
        except SourceError:
            return self.reply(400)
        except LookupError:
            return self.reply(409)
        except (TypeError, ValueError, RecursionError):
            return self.reply(400)
        except (ConnectionError, TimeoutError):
            return
        except Exception:
            return self.reply(500)


class RenderServer(HTTPServer):
    # Keep PDFium access and peak memory bounded. Limit TLS and request reads.
    request_queue_size = 16

    def get_request(self):
        conn, addr = super().get_request()
        conn.settimeout(10)
        try:
            return self.context.wrap_socket(conn, server_side=True), addr
        except Exception:
            conn.close()
            raise

    def handle_error(self, request, client_address):
        pass


def server(address, library, token, cert, key):
    if len(token) < 32 or not token.isascii() or any(c.isspace() for c in token):
        raise ValueError("Use a private random ASCII token of at least 32 characters.")
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    app = RenderServer(address, Handler)
    app.context = context
    app.library = library
    app.auth = ("Bearer " + token).encode()
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--token", type=Path, required=True)
    parser.add_argument("--cert", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--port", type=int, default=8443)
    args = parser.parse_args()
    library = Library(read_library(args.library))
    library.check()
    with server(
        ("0.0.0.0", args.port),
        library,
        args.token.read_text().strip(),
        args.cert,
        args.key,
    ) as app:
        print(
            f"Slide Pilot renderer ready · {len(library.pages)} visible pages · HTTPS port {args.port}",
            flush=True,
        )
        app.serve_forever()


if __name__ == "__main__":
    main()
