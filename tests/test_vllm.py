"""Probe vLLM without real slides, network calls or provider credentials."""

import base64
import io
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import httpx
from PIL import Image

import models
from slide_core import embedding_vector, vllm_path


class VLLM(unittest.TestCase):
    def setUp(self):
        self.base = "http://private.example.test/team/v1"
        env = patch.dict(
            os.environ,
            EMBED_STYLE="vllm",
            EMBED_BASE=self.base,
            EMBED_URL="",
            EMBED_MODEL="private-model",
            EMBED_USE_CHAT_KEY="0",
            EMBED_KEY="private-key",
            IMAGE_EMBED="1",
        )
        env.start()
        self.addCleanup(env.stop)

    def probe(self, vectors, listing=None):
        responses = [
            httpx.Response(200, json={"embeddings": {"float": [v]}})
            if isinstance(v, list)
            else v
            for v in vectors
        ]
        with (
            patch.object(
                httpx,
                "get",
                return_value=listing
                or httpx.Response(200, json={"data": [{"id": "private-model"}]}),
            ) as get,
            patch.object(httpx, "post", side_effect=responses) as post,
            redirect_stdout(io.StringIO()) as out,
        ):
            success = models.check_embed()
        self.assertNotIn("private", out.getvalue())
        self.assertEqual(str(get.call_args.args[0]), self.base + "/models")
        self.assertFalse(get.call_args.kwargs["follow_redirects"])
        return success, out.getvalue(), post.call_args_list

    def test_check_v2(self):
        success, log, calls = self.probe([[1, 0], [1, 0], [1, 0], [0, 1]])
        self.assertTrue(success)
        self.assertIn("VISUAL MATCH OK", log)
        self.assertEqual(len(calls), 4)
        for idx, call in enumerate(calls):
            self.assertEqual(
                str(call.args[0]), "http://private.example.test/team/v2/embed"
            )
            self.assertFalse(call.kwargs["follow_redirects"])
            self.assertEqual(
                call.kwargs["headers"]["Authorization"], "Bearer private-key"
            )
            body = call.kwargs["json"]
            self.assertEqual(body["input_type"], "query" if idx == 1 else "document")
            self.assertEqual(body["embedding_types"], ["float"])
            block = body["inputs"][0]["content"][0]
            if idx < 2:
                self.assertEqual(block["type"], "text")
            else:
                self.assertEqual(block["type"], "image_url")
                uri = block["image_url"]["url"]
                self.assertTrue(uri.startswith("data:image/png;base64,"))
                with Image.open(io.BytesIO(base64.b64decode(uri.split(",")[1]))) as im:
                    im.verify()

    def test_check_no_visual_signal(self):
        for red, blue, expected in (
            ([1, 0], [1, 0], "identical"),
            ([0, 1], [1, 0], "VISUAL MATCH REVIEW"),
            ([0, 1], [1, 0, 0], "dimensions changed"),
        ):
            with self.subTest(expected):
                success, log, _ = self.probe([[1, 0], [1, 0], red, blue])
                self.assertFalse(success)
                self.assertIn(expected, log)

    def test_404(self):
        for response, expected in (
            ({"detail": "Not Found"}, "gateway route"),
            (
                {"error": {"message": "The model 'private' does not exist."}},
                "unknown model",
            ),
            ({"error": {"code": "model_not_found"}}, "unknown model"),
        ):
            with self.subTest(expected):
                success, log, calls = self.probe(
                    [httpx.Response(404, json=response)], httpx.Response(404)
                )
                self.assertFalse(success)
                self.assertEqual(len(calls), 1)
                self.assertIn("Testing embeddings directly", log)
                self.assertIn(expected, log)

    def test_v1_messages(self):
        with (
            patch.dict(os.environ, EMBED_STYLE="vllm-v1"),
            patch.object(
                httpx,
                "post",
                return_value=httpx.Response(
                    200, json={"data": [{"embedding": [3, 4]}]}
                ),
            ) as post,
        ):
            self.assertEqual(models.embed("red", "query"), [0.6, 0.8])
            self.assertEqual(str(post.call_args.args[0]), self.base + "/embeddings")
            messages = post.call_args.kwargs["json"]["messages"]
            self.assertEqual(messages[0], {"role": "system", "content": "query:"})
            self.assertEqual(messages[1]["content"], [{"type": "text", "text": "red"}])
            models.embed("data:image/png;base64,test", image=True)
            messages = post.call_args.kwargs["json"]["messages"]
            self.assertEqual(messages[0]["content"], "passage:")
            self.assertEqual(messages[1]["content"][0]["type"], "image_url")

    def test_exact_override_and_validation(self):
        for suffix in ("", "/", "/v1/", "/v1/embeddings", "/v2", "/v2/embed"):
            self.assertEqual(vllm_path("/team" + suffix), "/team/v2/embed")
        with patch.dict(os.environ, EMBED_URL="https://private.test/alias"):
            self.assertEqual(
                str(models.endpoint("EMBED", models.embedding_route())),
                "https://private.test/alias",
            )
        for invalid in (
            {},
            {"embeddings": {"float": [[0, 0]]}},
            {"embeddings": {"float": [[1, 0], [0, 1]]}},
        ):
            with self.assertRaises(ValueError):
                embedding_vector(invalid, "vllm")
