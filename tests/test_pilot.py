"""Run in the supplied container to include actual LibreOffice and Tesseract."""

import base64
import io
import json
import os
import shutil
import ssl
import subprocess
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import httpx
from PIL import Image

import documents
import engine
import models
import package_model
import pipe
import reports
import slides


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append(data)
        if self.path == "/v1/embeddings":
            assert self.headers.get("Authorization") == "Bearer emb"
            text = data["input"][0]
            v = [1, 0] if "quartz" in text.lower() else [0, 1]
            response = {"data": [{"embedding": v}]}
        elif self.path == "/v1/chat/completions":
            assert self.headers.get("Authorization") == "Bearer chat"
            # Check plumbing only. The fake uses the known fixture slide number.
            parts = data["messages"][0]["content"]
            for part in parts:
                if part["type"] == "image_url":
                    url = part["image_url"]["url"]
                    Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))).verify()
            answer = (
                "Archive [S1]"
                if "number 2" in parts[1].get("text", "")
                else "Quartz [S1]"
            )
            if "[S2]" in str(parts):
                answer = "Fixture [S1] and [S2]"
            response = {"choices": [{"message": {"content": answer}}]}
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(response).encode())


class Pilot(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        for mod in (engine, documents, reports):
            m = patch.object(mod, "DATA", self.root)
            m.start()
            self.addCleanup(m.stop)
        engine.read_vector.cache_clear()
        server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        server.calls = []
        self.calls = server.calls
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = "http://127.0.0.1:" + str(server.server_port) + "/v1"
        env = patch.dict(
            os.environ,
            EMBED_MODEL="fake-nemotron",
            CHAT_MODEL="fake-inkling",
            EMBED_BASE=base,
            CHAT_BASE=base,
            EMBED_KEY="emb",
            EMBED_USE_CHAT_KEY="0",
            EMBED_URL="",
            CHAT_KEY="chat",
            EMBED_STYLE="prefix",
            IMAGE_EMBED="0",
            OCR_LANG="eng",
        )
        env.start()
        self.addCleanup(env.stop)

    def test_hidden_order(self):
        pptx = self.root / "hidden.pptx"
        with ZipFile("examples/flows.pptx") as src, ZipFile(pptx, "w") as dest:
            for name in src.namelist():
                body = src.read(name)
                if name == "ppt/slides/slide2.xml":
                    body = body.replace(b"<p:sld ", b'<p:sld show="0" ')
                dest.writestr(name, body)
        self.assertEqual(documents.visible_numbers(pptx), [1, 3, 4])
        if shutil.which("soffice"):
            documents.build(pptx, True, True)
            snapshot = package_model.snapshot(self.root)
            self.assertEqual(
                [(r["slide"], r["page"]) for r in snapshot["slides"]],
                [(1, 1), (3, 2), (4, 3)],
            )
            self.assertEqual(
                [
                    s["slide"]
                    for s in json.loads((self.root / "index.json").read_bytes())[
                        "slides"
                    ]
                ],
                [1, 3, 4],
            )

    @unittest.skipUnless(
        shutil.which("soffice") and shutil.which("tesseract"),
        "container integration test",
    )
    def test_dense_preview(self):
        documents.build(Path("examples/routing.pptx"), lexical=True)
        result, selected = engine.run(
            "At Canyon depot, where does Saffron route a label mismatch?",
            lexical=True,
            preview=True,
            top=1,
        )
        self.assertEqual(result["status"], "preview")
        self.assertEqual(result["candidates"][0]["slide"], 2)
        self.assertEqual(len(selected), 1)
        self.assertFalse(self.calls)
        self.assertIn(
            "Prepared images", reports.save_report(result, selected).read_text()
        )
        row = engine.search("Canyon", lexical=True)[0]
        with documents.render_pdf(self.root / row["path"], row["page"], 2400) as im:
            with Image.open(
                io.BytesIO(base64.b64decode(selected[0].split(",")[1]))
            ) as received:
                self.assertEqual(received.size, im.size)
                self.assertEqual(received.tobytes(), im.tobytes())
        self.assertNotIn("diagram", row)

    def test_protocol(self):
        self.assertEqual(models.embed("abc", "query"), [0, 1])
        self.assertEqual(self.calls[-1]["input"], ["query: abc"])
        with patch.dict(os.environ, EMBED_STYLE="nim", IMAGE_EMBED="1"):
            models.embed("data:image/png;base64,abc", image=True)
            self.assertEqual(self.calls[-1]["input_type"], "passage")
            self.assertEqual(self.calls[-1]["modality"], "image")
        with patch.object(
            models, "post", return_value={"data": [{"embedding": [0, 0]}]}
        ):
            with self.assertRaises(ValueError):
                models.embed("zero")
        with self.assertRaises(ValueError):
            models.cosine([1], [2, 3])

    def test_shared_gateway(self):
        base = "https://private.example.test/team/v1"
        with (
            patch.dict(
                os.environ,
                EMBED_BASE=base,
                CHAT_BASE=base + "/chat/completions",
                EMBED_USE_CHAT_KEY="1",
                CHAT_KEY="Bearer private-token",
            ),
            patch.object(
                httpx,
                "post",
                side_effect=[
                    httpx.Response(200, json={"data": [{"embedding": [1, 2]}]}),
                    httpx.Response(
                        200, json={"choices": [{"message": {"content": "blue"}}]}
                    ),
                ],
            ) as post,
            redirect_stdout(io.StringIO()) as log,
        ):
            self.assertTrue(models.check_endpoints())
            self.assertEqual(
                [str(call.args[0]) for call in post.call_args_list],
                [base + "/embeddings", base + "/chat/completions"],
            )
            for call in post.call_args_list:
                self.assertEqual(
                    call.kwargs["headers"], {"Authorization": "Bearer private-token"}
                )
            self.assertIn("tokens: match", log.getvalue())
            self.assertIn("same origin and API prefix", log.getvalue())
            self.assertNotIn("private", log.getvalue())

    def test_share_refuses_other_origin(self):
        for other in (
            "https://other.test/v1",
            "http://gateway.test/v1",
            "https://gateway.test:9443/v1",
        ):
            with (
                self.subTest(url=other),
                patch.dict(
                    os.environ,
                    CHAT_BASE="https://gateway.test/v1",
                    EMBED_URL=other,
                    EMBED_USE_CHAT_KEY="1",
                ),
                patch.object(httpx, "post") as post,
            ):
                with self.assertRaisesRegex(models.ModelError, "another origin"):
                    models.embed("example")
                post.assert_not_called()

    def test_custom_vector_url(self):
        alias = "https://private.test/deployment/invoke/?api-version=1"
        original = models.settings()
        with (
            patch.dict(os.environ, EMBED_URL=alias),
            patch.object(
                httpx,
                "post",
                return_value=httpx.Response(
                    200, json={"data": [{"embedding": [1, 0]}]}
                ),
            ) as post,
        ):
            self.assertNotEqual(original, models.settings())
            self.assertEqual(models.embed("example"), [1, 0])
            self.assertEqual(str(post.call_args.args[0]), alias)
            self.assertEqual(
                post.call_args.kwargs["headers"], {"Authorization": "Bearer emb"}
            )
            self.assertIn("input", post.call_args.kwargs["json"])

    def test_embedding_auth_challenge(self):
        with patch.object(
            httpx,
            "post",
            return_value=httpx.Response(
                401,
                headers={
                    "WWW-Authenticate": 'Bearer realm="private", error="invalid_token", error_description="secret"'
                },
                text="secret",
            ),
        ) as post:
            with self.assertRaisesRegex(models.ModelError, "invalid_token") as err:
                models.embed("example")
            self.assertNotIn("secret", str(err.exception))
            self.assertNotIn("private", str(err.exception))
            with patch.dict(os.environ, EMBED_KEY=""):
                with self.assertRaisesRegex(models.ModelError, "No Bearer token"):
                    models.embed("example")
                self.assertEqual(post.call_args.kwargs["headers"], {})

    def test_gateway_errors_are_sanitized(self):
        sentinel = "do-not-log-this"
        for status in (302, 400, 401, 403, 404, 429, 503):
            with (
                self.subTest(status=status),
                patch.object(
                    httpx, "post", return_value=httpx.Response(status, text=sentinel)
                ) as post,
                patch.dict(os.environ, CHAT_KEY=sentinel, EMBED_KEY=sentinel),
                redirect_stdout(io.StringIO()) as log,
            ):
                self.assertFalse(models.check_endpoints())
                self.assertEqual(post.call_count, 2)
                self.assertIn(f"HTTP {status}", log.getvalue())
                self.assertNotIn(sentinel, log.getvalue())
                self.assertFalse(post.call_args.kwargs["follow_redirects"])

    @unittest.skipUnless(
        shutil.which("openssl"), "generates disposable TLS certificate"
    )
    def test_gateway_ca_and_bearer(self):
        cert = self.root / "test.pem"
        key = self.root / "test.key"
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-days",
                "1",
                "-subj",
                "/CN=localhost",
                "-addext",
                "subjectAltName=DNS:localhost",
                "-out",
                str(cert),
                "-keyout",
                str(key),
            ],
            check=True,
            capture_output=True,
        )
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
        srv.calls = []
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        self.addCleanup(models.tls_context.cache_clear)
        models.tls_context.cache_clear()
        url = f"https://localhost:{srv.server_port}/v1"
        with patch.dict(
            os.environ,
            EMBED_BASE=url + "/embeddings/",
            CHAT_BASE=url + "/chat/completions",
            CHAT_KEY="Bearer chat",
        ):
            with (
                patch.object(models, "MODEL_CA", self.root / "absent"),
                redirect_stdout(io.StringIO()) as log,
            ):
                self.assertFalse(models.check_endpoints())
                self.assertEqual(
                    log.getvalue().count("TLS certificate verification failed"), 2
                )
                self.assertFalse(srv.calls)
            models.tls_context.cache_clear()
            with (
                patch.object(models, "MODEL_CA", cert),
                redirect_stdout(io.StringIO()) as log,
            ):
                self.assertTrue(models.check_endpoints(), log.getvalue())
                self.assertEqual(len(srv.calls), 2)
                self.assertIn("CHAT OK", log.getvalue())
                self.assertIn("EMBED OK", log.getvalue())
                with (
                    patch.dict(
                        os.environ, CHAT_BASE=url.replace("localhost", "127.0.0.1")
                    ),
                    self.assertRaisesRegex(models.ModelError, "hostname mismatch"),
                ):
                    models.chat([])
            self.assertEqual(len(srv.calls), 2)

    def test_guardrails(self):
        for answer, status in [
            ("Yes [S3]", "invalid_citations"),
            ("No", "invalid_citations"),
            ("UNSUPPORTED: too small", "unsupported"),
        ]:
            with patch.object(models, "chat", return_value=(answer, {})):
                self.assertEqual(engine.interpret("q", [[]], [{"slide": 1}])[0], status)
        with self.assertRaises(ValueError):
            engine.run("x", top=3)
        with self.assertRaises(ValueError):
            engine.run("x", slides=[1, 2, 3])

    @unittest.skipUnless(
        shutil.which("soffice") and shutil.which("tesseract"),
        "container integration test",
    )
    def test_end_to_end(self):
        deck = Path("examples/flows.pptx")
        documents.build(deck, lexical=True)
        slides.example(True)
        self.assertFalse(self.calls)
        with patch.object(
            documents, "export", side_effect=AssertionError("duplicate render")
        ):
            documents.build(deck)
            count = len(self.calls)
            self.assertGreaterEqual(count, 3)
            documents.build(deck)
            self.assertEqual(len(self.calls), count)
        self.assertTrue(self.calls[0]["input"][0].startswith("passage: "))
        slides.example(False)
        result, views = engine.run("Compare Quartz and Archive")
        self.assertEqual(len(views), 2)
        self.assertEqual(result["status"], "answered")
        self.assertEqual([r["slide"] for r in result["candidates"][:2]], [2, 3])
        result["question"] = "<script>alert(1)</script>"
        html = reports.save_report(result, views).read_text()
        self.assertNotIn("<script>", html)
        self.assertEqual(html.count("data:image/png;base64,"), 2)
        with patch.dict(os.environ, INDEX_TAG="new"):
            with self.assertRaises(ValueError):
                engine.search("Quartz")
            with patch.object(models, "embed", side_effect=RuntimeError("interrupted")):
                with self.assertRaises(RuntimeError):
                    documents.build(deck)
        self.assertTrue(engine.search("Quartz"))
        with patch.dict(os.environ, EMBED_STYLE="nim", IMAGE_EMBED="1"):
            documents.build(deck)
            self.assertIn("image", engine.search("Quartz")[0]["scores"])
        documents.build(deck)

    def test_folder_streams_source_and_preserves_hybrid_rankings(self):
        decks = self.root / "input"
        decks.mkdir()
        Image.new("RGB", (800, 400), "white").save(decks / "Quartz.pdf")
        shutil.copyfile(decks / "Quartz.pdf", decks / "Archive.pdf")
        read = Path.read_bytes

        def guard(path):
            self.assertNotIn(path.suffix, (".pptx", ".pdf"))
            return read(path)

        with (
            patch.dict(os.environ, EMBED_STYLE="nim", IMAGE_EMBED="1"),
            patch.object(Path, "read_bytes", guard),
        ):
            documents.build(decks, no_ocr=True)
            folder = self.root / "project_library"
            package_model.export_folder(
                self.root, self.root / "project", "Project", "project"
            )
            self.assertEqual(len(list(folder.glob("*.pdf"))), 1)
            library = package_model.read_library(folder)
            self.assertTrue(library["vectors"])
            self.assertTrue(all(v.itemsize == 4 for v in library["vectors"].values()))
            self.assertIn("image_vector", library["slides"][0])
            selected = pipe.select_rows(library, "topic", None, None, [1, 0], 2)
            self.assertEqual(selected[0]["deck"], "Quartz.pdf")
            self.assertIn("image", selected[0]["scores"])
            before = (folder / "library.json").read_bytes()
            with (
                patch.object(
                    package_model, "publish_pdf", side_effect=OSError("full disk")
                ),
                self.assertRaises(OSError),
            ):
                package_model.export_folder(
                    self.root, self.root / "project", "Project", "project"
                )
            self.assertEqual((folder / "library.json").read_bytes(), before)
        self.assertEqual(
            selected,
            pipe.select_rows(
                package_model.snapshot(self.root), "topic", None, None, [1, 0], 2
            ),
        )

    def test_source_cache_deduplicates_pdf_and_reuses_all_embeddings(self):
        source = self.root / "documents"
        source.mkdir()
        Image.new("RGB", (800, 400), "white").save(source / "A.pdf")
        shutil.copyfile(source / "A.pdf", source / "B.pdf")
        with patch.dict(os.environ, EMBED_STYLE="nim", IMAGE_EMBED="1"):
            documents.build(source, no_ocr=True)
            original = package_model.snapshot(self.root)
            self.assertEqual(len(original["sources"]), 1)
            self.assertNotIn("images", original)
            self.assertFalse(list(self.root.rglob("*.png")))
            self.assertTrue(self.calls)
            before = len(self.calls)
            with (
                patch.object(
                    documents, "export", side_effect=AssertionError("cache missed")
                ),
                patch.object(
                    documents,
                    "render_pdf",
                    side_effect=AssertionError("cached vectors need no rendering"),
                ),
            ):
                documents.build(source, no_ocr=True)
                self.assertEqual(len(self.calls), before)
                self.assertEqual(package_model.snapshot(self.root), original)
