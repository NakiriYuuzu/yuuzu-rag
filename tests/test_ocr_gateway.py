"""Unit tests for docker/ocr_gateway.py compliance and direct vlm_api routing.

Run with:
    uv run --with pillow --with starlette python -m unittest tests/test_ocr_gateway.py -v
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


def _load_gateway():
    """Import docker/ocr_gateway.py without requiring docling_serve to be installed."""
    fake_docling_serve = types.ModuleType("docling_serve")
    fake_app_mod = types.ModuleType("docling_serve.app")
    fake_app_mod.create_app = lambda: (lambda scope, receive, send: None)
    sys.modules.setdefault("docling_serve", fake_docling_serve)
    sys.modules.setdefault("docling_serve.app", fake_app_mod)

    if "starlette.responses" not in sys.modules:
        fake_starlette = types.ModuleType("starlette")
        fake_responses = types.ModuleType("starlette.responses")

        class _DummyJSONResponse:
            def __init__(self, content, status_code=200):
                self.content = content
                self.status_code = status_code

        fake_responses.JSONResponse = _DummyJSONResponse
        sys.modules["starlette"] = fake_starlette
        sys.modules["starlette.responses"] = fake_responses

    path = Path(__file__).resolve().parents[1] / "docker" / "ocr_gateway.py"
    spec = importlib.util.spec_from_file_location("yuuzu_ocr_gateway_test", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gw = _load_gateway()


class _VlmStubServer:
    def __init__(self, handler_fn):
        self.requests: list[tuple[dict[str, str], dict]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                outer.requests.append((hdrs, body))
                status, payload = handler_fn(len(outer.requests) - 1, hdrs, body)
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1/chat/completions"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class ComplianceTests(unittest.TestCase):
    def test_builtin_engine_banned_even_with_vlm_custom_provider(self):
        err = gw._check_compliance(
            {
                "ocr_engine": ["rapidocr"],
                "vlm_custom_provider": ["true"],
            }
        )
        self.assertIsNotNone(err)
        self.assertIn("rapidocr", err)

    def test_vlm_api_checks_only_params_model_when_not_custom(self):
        # URL, header, and prompt mention banned substrings, but params.model is compliant
        payload = json.dumps(
            {
                "url": "https://qwen-proxy.internal/paddle/v1/chat/completions",
                "headers": {"X-Note": "no-deepseek-here"},
                "prompt": "do not mention qwen",
                "params": {"model": "gpt-4.1", "max_completion_tokens": 4096},
            }
        )
        self.assertIsNone(
            gw._check_compliance(
                {
                    "ocr_engine": ["vlm_api"],
                    "vlm_pipeline_model_api": [payload],
                    "vlm_custom_provider": ["false"],
                }
            )
        )

    def test_vlm_api_blocks_banned_model_unless_custom_provider_enabled(self):
        payload = json.dumps(
            {
                "url": "http://127.0.0.1:11434/v1/chat/completions",
                "params": {"model": "qwen2.5-vl-72b", "max_completion_tokens": 4096},
            }
        )
        blocked = gw._check_compliance(
            {
                "ocr_engine": ["vlm_api"],
                "vlm_pipeline_model_api": [payload],
                "vlm_custom_provider": ["false"],
            }
        )
        self.assertIsNotNone(blocked)
        self.assertIn("qwen", blocked)

        allowed = gw._check_compliance(
            {
                "ocr_engine": ["vlm_api"],
                "vlm_pipeline_model_api": [payload],
                "vlm_custom_provider": ["true"],
            }
        )
        self.assertIsNone(allowed)

    def test_malformed_vlm_json_cannot_bypass_compliance(self):
        blocked = gw._check_compliance(
            {
                "ocr_engine": ["vlm_api"],
                "vlm_pipeline_model_api": ["{bad-json qwen2.5-vl"],
            }
        )
        self.assertIsNotNone(blocked)

    def test_vlm_api_is_registered_in_custom_engines(self):
        self.assertIn("vlm_api", gw.CUSTOM_ENGINES)


class VlmTranscribeTests(unittest.TestCase):
    def _sample_image(self):
        from PIL import Image

        return Image.new("RGB", (64, 48), color=(255, 255, 255))

    def _sample_png_bytes(self) -> bytes:
        buf = io.BytesIO()
        self._sample_image().save(buf, format="PNG")
        return buf.getvalue()

    def test_max_completion_tokens_falls_back_to_max_tokens_on_400(self):
        def handler(idx, hdrs, body):
            if "max_completion_tokens" in body:
                return 400, {"error": "unknown field: max_completion_tokens"}
            self.assertEqual(body.get("max_tokens"), 4096)
            self.assertEqual(hdrs.get("x-tenant"), "demo")
            return 200, {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "# 標題\n\n測試內文"},
                    }
                ]
            }

        stub = _VlmStubServer(handler)
        try:
            opts = {
                "url": stub.url,
                "headers": {"X-Tenant": "demo"},
                "params": {"model": "gemma3:12b", "max_completion_tokens": 4096},
                "prompt": "transcribe",
                "concurrency": 1,
                "timeout": 10,
            }
            out = gw._vlm_transcribe(opts, {1: self._sample_image()}, strict=True)
            self.assertEqual(out, {1: "# 標題\n\n測試內文"})
            self.assertEqual(len(stub.requests), 2)
            self.assertIn("max_completion_tokens", stub.requests[0][1])
            self.assertIn("max_tokens", stub.requests[1][1])
            self.assertNotIn("max_completion_tokens", stub.requests[1][1])
        finally:
            stub.close()

    def test_strict_raises_on_remote_error_while_hybrid_preserves_local(self):
        stub = _VlmStubServer(lambda idx, hdrs, body: (500, {"error": "upstream down"}))
        try:
            opts = {
                "url": stub.url,
                "params": {"model": "gpt-4.1", "max_completion_tokens": 4096},
                "prompt": "transcribe",
                "concurrency": 1,
                "timeout": 10,
            }
            # hybrid (strict=False) omits failed page so local OCR survives
            self.assertEqual(gw._vlm_transcribe(opts, {1: self._sample_image()}, strict=False), {})
            # vlm_api (strict=True) raises explicitly instead of producing a blank page
            with self.assertRaises(RuntimeError) as ctx:
                gw._vlm_transcribe(opts, {1: self._sample_image()}, strict=True)
            self.assertIn("HTTP 500", str(ctx.exception))
        finally:
            stub.close()

    def test_run_vlm_api_sync_produces_docling_document(self):
        stub = _VlmStubServer(
            lambda idx, hdrs, body: (
                200,
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": [
                                    {"type": "text", "text": "## 測試章節\n\n| 欄位 | 值 |\n| --- | --- |\n| 編號 | A-01 |"}
                                ]
                            },
                        }
                    ]
                },
            )
        )
        try:
            opts = {
                "url": stub.url,
                "params": {"model": "gpt-4.1", "max_completion_tokens": 4096},
                "prompt": "transcribe",
                "concurrency": 1,
                "timeout": 10,
            }
            payload = gw._run_vlm_api_sync("note.png", self._sample_png_bytes(), 2.0, opts)
            self.assertEqual(payload["status"], "success")
            self.assertEqual(payload["vlm_pages"], [1])
            doc = payload["document"]["json_content"]
            self.assertEqual(len(doc["texts"]), 1)
            self.assertEqual(doc["texts"][0]["label"], "section_header")
            self.assertEqual(doc["texts"][0]["text"], "測試章節")
            self.assertEqual(len(doc["tables"]), 1)
            self.assertEqual(doc["tables"][0]["data"]["num_rows"], 2)
        finally:
            stub.close()

    def test_vlm_api_options_requires_remote_services_env(self):
        prev = os.environ.pop("DOCLING_SERVE_ENABLE_REMOTE_SERVICES", None)
        try:
            with self.assertRaises(RuntimeError) as ctx:
                gw._vlm_api_options(
                    {"vlm_pipeline_model_api": [json.dumps({"url": "http://127.0.0.1/v1/chat/completions"})]},
                    "vlm_api",
                )
            self.assertIn("DOCLING_SERVE_ENABLE_REMOTE_SERVICES", str(ctx.exception))
        finally:
            if prev is not None:
                os.environ["DOCLING_SERVE_ENABLE_REMOTE_SERVICES"] = prev


class HybridLimitsTests(unittest.TestCase):
    def test_parse_page_range_and_hybrid_min_conf(self):
        self.assertIsNone(gw._parse_page_range({}))
        self.assertEqual(gw._parse_page_range({"page_range": ["1", "12"]}), (1, 12))
        self.assertEqual(gw._parse_page_range({"page_range": ["3-5"]}), (3, 5))
        self.assertEqual(gw._parse_page_range({"page_range": ["[2, 4]"]}), (2, 4))
        with self.assertRaises(ValueError):
            gw._parse_page_range({"page_range": ["5", "2"]})
        with self.assertRaises(ValueError):
            gw._parse_page_range({"page_range": ["0", "3"]})

        self.assertIsNone(gw._parse_hybrid_min_conf({}))
        self.assertAlmostEqual(gw._parse_hybrid_min_conf({"hybrid_min_conf": ["0.95"]}), 0.95)
        for bad in ("-0.1", "1.2", "nan"):
            with self.assertRaises(ValueError):
                gw._parse_hybrid_min_conf({"hybrid_min_conf": [bad]})

    def test_append_markdown_aligns_to_local_ocr_bboxes(self):
        doc = gw._new_docling_doc("receipt.pdf")
        local_boxes = [
            ("發票抬頭與公司統編 12345678", {"l": 60.0, "t": 40.0, "r": 320.0, "b": 85.0, "coord_origin": "TOPLEFT"}),
            ("品名 筆記型電腦 金額 45000", {"l": 50.0, "t": 300.0, "r": 540.0, "b": 420.0, "coord_origin": "TOPLEFT"}),
        ]
        md = "## 發票抬頭與公司統編 12345678\n\n| 品名 | 金額 |\n| --- | --- |\n| 筆記型電腦 | 45000 |"
        gw._append_markdown(doc, md, page_no=3, w_pt=595.0, h_pt=842.0, local_boxes=local_boxes)

        heading_bbox = doc["texts"][0]["prov"][0]["bbox"]
        table_bbox = doc["tables"][0]["prov"][0]["bbox"]
        self.assertEqual(doc["texts"][0]["prov"][0]["page_no"], 3)
        self.assertEqual((heading_bbox["l"], heading_bbox["t"], heading_bbox["r"], heading_bbox["b"]), (60.0, 40.0, 320.0, 85.0))
        self.assertEqual((table_bbox["l"], table_bbox["t"], table_bbox["r"], table_bbox["b"]), (50.0, 300.0, 540.0, 420.0))

    def test_append_markdown_trims_margins_and_splits_ink_bands_without_local_boxes(self):
        from PIL import Image, ImageDraw

        # White page with wide margins and two dark ink bands (top heading + bottom paragraph)
        img = Image.new("RGB", (400, 600), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([80, 90, 320, 140], fill=(20, 20, 20))
        draw.rectangle([80, 360, 320, 460], fill=(20, 20, 20))

        doc = gw._new_docling_doc("handwritten.png")
        gw._append_markdown(doc, "## 第一段標題\n\n這是下半頁的內文段落", page_no=2, w_pt=400.0, h_pt=600.0, img=img)

        b0 = doc["texts"][0]["prov"][0]["bbox"]
        b1 = doc["texts"][1]["prov"][0]["bbox"]
        # Margins trimmed (not full-page 0..400 / 0..600)
        self.assertGreater(b0["l"], 50.0)
        self.assertLess(b0["r"], 350.0)
        self.assertGreater(b0["t"], 60.0)
        self.assertLess(b1["b"], 500.0)
        # Heading bbox sits cleanly above paragraph bbox
        self.assertLess(b0["b"], b1["t"] + 10.0)

    def test_run_vlm_api_sync_preserves_true_page_numbers_with_page_range(self):
        from PIL import Image

        calls: list[int] = []
        orig_render = gw._render_file_pages

        def fake_render(filename, data, scale, page_range=None):
            all_pages = [
                (1, Image.new("RGB", (100, 100), (255, 255, 255)), 595.0, 842.0),
                (2, Image.new("RGB", (100, 100), (255, 255, 255)), 595.0, 842.0),
                (3, Image.new("RGB", (100, 100), (255, 255, 255)), 595.0, 842.0),
            ]
            return [all_pages[i] for i in gw._page_indices(len(all_pages), page_range)]

        def handler(idx, hdrs, body):
            calls.append(idx)
            return 200, {"choices": [{"finish_reason": "stop", "message": {"content": f"頁面內容 #{idx}"}}]}

        stub = _VlmStubServer(handler)
        try:
            gw._render_file_pages = fake_render
            opts = {
                "url": stub.url,
                "params": {"model": "gpt-4.1", "max_completion_tokens": 4096},
                "prompt": "transcribe",
                "concurrency": 1,
                "timeout": 10,
            }
            payload = gw._run_vlm_api_sync("multi.pdf", b"%PDF", 2.0, opts, page_range=(2, 3))
            self.assertEqual(payload["vlm_pages"], [2, 3])
            pages_map = payload["document"]["json_content"]["pages"]
            self.assertEqual(sorted(pages_map.keys()), ["2", "3"])
            prov_pages = sorted(t["prov"][0]["page_no"] for t in payload["document"]["json_content"]["texts"])
            self.assertEqual(prov_pages, [2, 3])
        finally:
            gw._render_file_pages = orig_render
            stub.close()


if __name__ == "__main__":
    unittest.main()
