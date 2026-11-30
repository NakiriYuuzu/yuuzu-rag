#!/usr/bin/env python3
"""Drive a real yuuzu-rag binary against a disposable Qdrant container.

Subcommands: launch, doctor, drive, cleanup (and the internal `stub` provider).
Run from the repo root:
    uv run python .agents/skills/verify/scripts/verify.py launch --run-id <id> --evidence-dir <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import zlib
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

if sys.version_info < (3, 11):
    sys.exit("verify.py needs Python 3.11 or newer")

REPO_ROOT = Path(__file__).resolve().parents[4]
IS_WINDOWS = os.name == "nt"
QDRANT_IMAGE = "qdrant/qdrant:latest"
COLLECTION = "yuuzu_rag_verify"
DIM = 64
STUB_API_KEY = "verify-stub-key"
NO_EVIDENCE_ANSWER = "查無符合權限與相關度門檻的知識庫內容，無法回答此問題。"
STUB_ANSWER = "根據參考片段 [1]，退換貨須於期限內申請 [1]。[99] 是越界編號，應被忽略。"

FINANCE_KB = "kb-finance"
HR_KB = "kb-hr"
FINANCE_PDF = "財務退換貨規範_2026.pdf"
HR_MD = "人資請假辦法_2026.md"
FINANCE_QUERY = "RMA-2026 退換貨"
HR_QUERY = "特休假 天數"
PATCH_KEYWORD = "ZEBRA-7788"

HR_V1 = (
    "# 人資請假辦法\n\n## 特休假\n\n員工到職滿半年享有特休假三日，特休假須於系統提前申請。\n\n"
    "| 年資 | 特休天數 |\n| --- | --- |\n| 半年 | 3 |\n| 一年 | 7 |\n\n"
    "## 病假\n\n病假一年內合計不得超過三十日，需檢附醫療證明。\n\n"
    "## 婚假\n\n員工結婚可請婚假八日。\n"
)
HR_V2 = "# 人資請假辦法\n\n## 特休假\n\n員工到職滿半年享有特休假三日。\n"

# Every variable src/config.rs reads. The child process gets none of them from
# the caller's environment, only the values this script sets.
CONFIG_KEYS = [
    "BIND_ADDR", "COMPUTE_DEVICE", "PARSER_PROVIDER", "PARSER_MAX_CHUNK_CHARS",
    "PARSER_CHUNK_OVERLAP_CHARS", "DOCLING_SERVE_URL", "DOCLING_SERVE_API_KEY",
    "DOCLING_CONNECT_TIMEOUT_SECS", "DOCLING_TIMEOUT_SECS", "DOCLING_DO_OCR",
    "DOCLING_OCR_ENGINE", "DOCLING_OCR_LANG", "DOCLING_DO_TABLE_STRUCTURE",
    "DOCLING_TABLE_MODE", "LLM_PROVIDER", "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL",
    "LLM_TEMPERATURE", "LLM_CONNECT_TIMEOUT_SECS", "LLM_TIMEOUT_SECS", "LLM_EXTRA_HEADERS",
    "EMBEDDING_PROVIDER", "EMBEDDING_BASE_URL", "EMBEDDING_API_KEY", "EMBEDDING_MODEL",
    "EMBEDDING_DIM", "EMBEDDING_BATCH_SIZE", "EMBEDDING_CONNECT_TIMEOUT_SECS",
    "EMBEDDING_TIMEOUT_SECS", "EMBEDDING_SEND_DIMENSIONS", "EMBEDDING_CACHE_DIR",
    "SPARSE_PROVIDER", "RERANKER_PROVIDER", "RERANKER_BASE_URL", "RERANKER_API_KEY",
    "RERANKER_MODEL", "RERANKER_CONNECT_TIMEOUT_SECS", "RERANKER_TIMEOUT_SECS",
    "RERANKER_SCORE_THRESHOLD", "RERANKER_CACHE_DIR", "QDRANT_URL", "QDRANT_API_KEY",
    "QDRANT_COLLECTION", "QDRANT_CONNECT_TIMEOUT_SECS", "QDRANT_TIMEOUT_SECS",
    "MAX_CONCURRENT_INGEST", "MAX_UPLOAD_BYTES", "RATE_LIMIT_RPS", "RATE_LIMIT_BURST",
    "QUERY_EMBED_CACHE_CAPACITY", "QUERY_EMBED_CACHE_TTL_SECS",
    "CIRCUIT_BREAKER_FAILURE_THRESHOLD", "CIRCUIT_BREAKER_COOLDOWN_SECS", "HTTP_MAX_RETRIES",
    "HTTP_RETRY_BASE_DELAY_MS", "HTTP_RETRY_MAX_DELAY_MS",
]

FEATURES = ["health", "ingest-idempotent", "acl-and-kb", "chunk-patch-and-delete"]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message: str) -> None:
    print(f"[verify {datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


# --------------------------------------------------------------------- tokens


ALNUM = re.compile(r"[A-Za-z0-9]+(?:[-_/.][A-Za-z0-9]+)*")
ARTICLE = re.compile(r"第[0-9一二三四五六七八九十百千]+[條項款目章節]")


def is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (0x2E80 <= code <= 0x9FFF or 0xAC00 <= code <= 0xD7AF or 0xF900 <= code <= 0xFAFF
            or 0x20000 <= code <= 0x3FFFF)


def tokens(text: str) -> set[str]:
    """Approximates the cjk_ngram sparse tokenizer: compound codes, article numbers, CJK bigrams."""
    found: set[str] = set()
    for match in ALNUM.finditer(text):
        word = match.group(0).lower()
        found.add(word)
        found.update(part for part in re.split(r"[-_/.]", word) if part)
    found.update(match.group(0) for match in ARTICLE.finditer(text))
    run = ""
    for ch in text + " ":
        if is_cjk(ch):
            run += ch
            continue
        if len(run) == 1:
            found.add(run)
        else:
            found.update(run[i:i + 2] for i in range(len(run) - 1))
        run = ""
    return found


def embed(text: str) -> list[float]:
    vector = [0.0] * DIM
    for token in tokens(text):
        vector[zlib.crc32(token.encode("utf-8")) % DIM] += 1.0
    if not any(vector):
        vector[0] = 1.0
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector]


def overlap_score(query: str, document: str) -> float:
    wanted = tokens(query)
    return len(wanted & tokens(document)) / len(wanted) if wanted else 0.0


# ----------------------------------------------------------------- stub server


class StubState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.stats: dict[str, Any] = {
            "embedding_calls": 0, "embedding_inputs": 0, "chat_calls": 0, "rerank_calls": 0,
            "last_chat_user_message": None, "last_rerank": None,
        }


def make_handler(state: StubState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stdout.write(f"{now()} {self.command} {self.path} {fmt % args}\n")
            sys.stdout.flush()

        def reply(self, status: int, body: Any) -> None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/__stats":
                with state.lock:
                    self.reply(200, dict(state.stats))
            else:
                self.reply(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.headers.get("Authorization") != f"Bearer {STUB_API_KEY}":
                self.reply(401, {"error": "missing or wrong bearer token"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            path = self.path.rstrip("/")
            if path.endswith("/embeddings"):
                inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
                with state.lock:
                    state.stats["embedding_calls"] += 1
                    state.stats["embedding_inputs"] += len(inputs)
                data = [{"index": i, "embedding": embed(text)} for i, text in enumerate(inputs)]
                self.reply(200, {"object": "list", "data": data, "model": body.get("model")})
            elif path.endswith("/chat/completions"):
                user = next((m["content"] for m in body["messages"] if m["role"] == "user"), "")
                with state.lock:
                    state.stats["chat_calls"] += 1
                    state.stats["last_chat_user_message"] = user
                self.reply(200, {"choices": [{"index": 0, "message": {
                    "role": "assistant", "content": STUB_ANSWER}}]})
            elif path.endswith("/rerank"):
                docs = body["documents"]
                scored = [{"index": i, "relevance_score": overlap_score(body["query"], doc)}
                          for i, doc in enumerate(docs)]
                scored.sort(key=lambda item: item["relevance_score"], reverse=True)
                with state.lock:
                    state.stats["rerank_calls"] += 1
                    state.stats["last_rerank"] = {"query": body["query"], "documents": len(docs),
                                                  "scores": [s["relevance_score"] for s in scored]}
                self.reply(200, {"results": scored[: body.get("top_n") or len(scored)]})
            else:
                self.reply(404, {"error": f"no stub route for {self.path}"})

    return Handler


def cmd_stub(args: argparse.Namespace) -> int:
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(StubState()))
    print(f"{now()} stub provider listening on 127.0.0.1:{args.port}", flush=True)
    server.serve_forever()
    return 0


# ----------------------------------------------------------------- PDF fixture


def build_pdf(cjk: str) -> bytes:
    """Two-page digital PDF: Helvetica headings, a Type0/Identity-H CJK line with ToUnicode, a ruled table."""
    chars = list(cjk)
    cjk_hex = "".join(f"{cid:04X}" for cid in range(1, len(chars) + 1))
    bfchar = "".join(f"<{i + 1:04X}> <{ord(c):04X}>\n" for i, c in enumerate(chars))
    cmap = (
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n1 begincodespacerange\n<0000> <FFFF>\n"
        f"endcodespacerange\n{len(chars)} beginbfchar\n{bfchar}endbfchar\nendcmap\n"
        "CMapName currentdict /CMap defineresource pop\nend\nend\n"
    )
    table = ""
    for i, (a, b) in enumerate([("Item", "Qty"), ("SKU-A", "10"), ("SKU-B", "20")]):
        baseline = 600.0 - i * 24.0 - 17.0
        table += (f"BT /F1 11 Tf 78 {baseline} Td ({a}) Tj ET "
                  f"BT /F1 11 Tf 198 {baseline} Td ({b}) Tj ET\n")
    page1 = (
        "BT /F1 20 Tf 72 780 Td (Return Policy) Tj ET\n"
        "BT /F1 11 Tf 72 740 Td (RMA-2026 refund within 30 days.) Tj ET\n"
        f"BT /F2 12 Tf 72 700 Td <{cjk_hex}> Tj ET\n0.5 w\n72 528 240 72 re S\n"
        "72 576 m 312 576 l S\n72 552 m 312 552 l S\n192 528 m 192 600 l S\n" + table
    )
    page2 = ("BT /F1 20 Tf 72 780 Td (Return Process) Tj ET\n"
             "BT /F1 11 Tf 72 740 Td (Ship the unit back with the RMA number.) Tj ET\n")
    fonts = "/Font << /F1 5 0 R /F2 6 0 R >>"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << {fonts} >> /Contents 10 0 R >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << {fonts} >> /Contents 11 0 R >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        "<< /Type /Font /Subtype /Type0 /BaseFont /MingLiU /Encoding /Identity-H "
        "/DescendantFonts [7 0 R] /ToUnicode 9 0 R >>",
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /MingLiU /CIDSystemInfo << /Registry (Adobe) "
        "/Ordering (Identity) /Supplement 0 >> /FontDescriptor 8 0 R /DW 1000 /CIDToGIDMap /Identity >>",
        "<< /Type /FontDescriptor /FontName /MingLiU /Flags 4 /FontBBox [0 -200 1000 900] /ItalicAngle 0 "
        "/Ascent 880 /Descent -120 /CapHeight 700 /StemV 80 >>",
        f"<< /Length {len(cmap)} >>\nstream\n{cmap}endstream",
        f"<< /Length {len(page1)} >>\nstream\n{page1}endstream",
        f"<< /Length {len(page2)} >>\nstream\n{page2}endstream",
    ]
    out = bytearray(b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n")
    offsets = []
    for i, body in enumerate(objects):
        offsets.append(len(out))
        out += f"{i + 1} 0 obj\n{body}\nendobj\n".encode("ascii")
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")
    for offset in offsets:
        out += f"{offset:010} 00000 n \n".encode("ascii")
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n"
            .encode("ascii"))
    return bytes(out)


FINANCE_PDF_BYTES = build_pdf("退換貨須於三十日內申請並附發票")


# ---------------------------------------------------------------------- state


def state_dir(args: argparse.Namespace) -> Path:
    root = Path(args.state_root) if args.state_root else Path(tempfile.gettempdir()) / "yuuzu-rag-verify"
    return (root / args.run_id).resolve()


def load_state(args: argparse.Namespace) -> dict[str, Any]:
    path = state_dir(args) / "state.json"
    if not path.exists():
        sys.exit(f"no run state at {path}; run launch --run-id {args.run_id} first")
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(state: dict[str, Any]) -> None:
    write_json(Path(state["state_dir"]) / "state.json", state)


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", **kwargs)


# ------------------------------------------------------------------ processes


def spawn(cmd: list[str], log_path: Path, cwd: Path, env: dict[str, str]) -> subprocess.Popen[bytes]:
    log_file = open(log_path, "ab")
    kwargs: dict[str, Any] = {"stdout": log_file, "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL,
                              "cwd": str(cwd), "env": env}
    if IS_WINDOWS:
        base = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        try:
            # uv runs Python inside a kill-on-close job object; break away so the
            # children outlive this launch command.
            return subprocess.Popen(cmd, creationflags=base | subprocess.CREATE_BREAKAWAY_FROM_JOB, **kwargs)
        except OSError:
            return subprocess.Popen(cmd, creationflags=base, **kwargs)
    return subprocess.Popen(cmd, start_new_session=True, **kwargs)


def process_image(pid: int) -> str | None:
    """Executable name of a live PID, or None when no such process exists."""
    if IS_WINDOWS:
        out = run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"]).stdout.strip()
        if not out.startswith('"'):
            return None
        return out.split('","')[0].strip('"')
    try:
        return Path(os.readlink(f"/proc/{pid}/exe")).name
    except OSError:
        out = run(["ps", "-p", str(pid), "-o", "comm="]).stdout.strip()
        return Path(out).name if out else None


def pid_is_ours(record: dict[str, Any]) -> bool:
    image = process_image(record["pid"])
    return image is not None and image.lower() == record["image"].lower()


def kill_pid(record: dict[str, Any]) -> str:
    if not pid_is_ours(record):
        return "not running"
    if IS_WINDOWS:
        result = run(["taskkill", "/PID", str(record["pid"]), "/T", "/F"])
        outcome = "killed" if result.returncode == 0 else f"taskkill failed: {result.stdout}{result.stderr}"
    else:
        os.kill(record["pid"], signal.SIGINT)
        outcome = "stopped with SIGINT"
        for _ in range(50):
            if not pid_is_ours(record):
                break
            time.sleep(0.1)
        else:
            os.kill(record["pid"], signal.SIGKILL)
            outcome = "killed with SIGKILL"
    for _ in range(50):
        if not pid_is_ours(record):
            return outcome
        time.sleep(0.1)
    return f"{outcome}; process still alive"


def listening_pid(port: int) -> int | None:
    if IS_WINDOWS:
        for line in run(["netstat", "-ano", "-p", "TCP"]).stdout.splitlines():
            parts = line.split()
            if len(parts) == 5 and parts[3] == "LISTENING" and parts[1].endswith(f":{port}"):
                return int(parts[4])
        return None
    if shutil.which("lsof"):
        out = run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"]).stdout.split()
        return int(out[0]) if out else None
    return None


# ----------------------------------------------------------------------- http


class Http:
    def __init__(self, base: str, timeout: float = 60.0) -> None:
        self.base = base.rstrip("/")
        self.timeout = timeout

    def request(self, method: str, path: str, body: Any = None, raw: bytes | None = None,
                content_type: str | None = None) -> tuple[int, Any]:
        data = raw
        headers = {}
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if content_type:
            headers["Content-Type"] = content_type
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                status, payload = resp.status, resp.read()
        except urllib.error.HTTPError as error:
            status, payload = error.code, error.read()
        text = payload.decode("utf-8", errors="replace")
        try:
            return status, json.loads(text) if text else None
        except json.JSONDecodeError:
            return status, text


def multipart(fields: dict[str, str], file_field: tuple[str, str, bytes]) -> tuple[bytes, str]:
    boundary = f"----yuuzu-verify-{uuid.uuid4().hex}"
    out = bytearray()
    for name, value in fields.items():
        out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n"
                f"{value}\r\n").encode("utf-8")
    name, filename, content = file_field
    out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\n"
            "Content-Type: application/octet-stream\r\n\r\n").encode("utf-8")
    out += content + f"\r\n--{boundary}--\r\n".encode("utf-8")
    return bytes(out), f"multipart/form-data; boundary={boundary}"


def wait_for(description: str, probe: Callable[[], bool], timeout: float,
             alive: Callable[[], bool] | None = None) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if alive is not None and not alive():
            raise RuntimeError(f"{description}: process exited before becoming ready")
        try:
            if probe():
                return
        except (OSError, ValueError):
            pass
        time.sleep(0.5)
    raise RuntimeError(f"{description}: not ready after {timeout:.0f}s")


# --------------------------------------------------------------------- launch


def app_env(state: dict[str, Any]) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key not in CONFIG_KEYS}
    stub = f"http://127.0.0.1:{state['ports']['stub']}"
    env.update({
        "RUST_LOG": "info,yuuzu_rag=debug",
        "BIND_ADDR": f"127.0.0.1:{state['ports']['app']}",
        "COMPUTE_DEVICE": "cpu",
        "PARSER_PROVIDER": "native",
        "SPARSE_PROVIDER": "cjk_ngram",
        "LLM_PROVIDER": "openai_compatible",
        "LLM_BASE_URL": f"{stub}/v1",
        "LLM_API_KEY": STUB_API_KEY,
        "LLM_MODEL": "verify-stub-chat",
        "LLM_TIMEOUT_SECS": "30",
        "EMBEDDING_PROVIDER": "openai_compatible",
        "EMBEDDING_BASE_URL": f"{stub}/v1",
        "EMBEDDING_API_KEY": STUB_API_KEY,
        "EMBEDDING_MODEL": "verify-hash-embedding",
        "EMBEDDING_DIM": str(DIM),
        "RERANKER_PROVIDER": "custom_api",
        "RERANKER_BASE_URL": stub,
        "RERANKER_API_KEY": STUB_API_KEY,
        "RERANKER_MODEL": "verify-overlap-rerank",
        "RERANKER_SCORE_THRESHOLD": "0.35",
        "QDRANT_URL": f"http://127.0.0.1:{state['ports']['qdrant_grpc']}",
        "QDRANT_COLLECTION": COLLECTION,
        "QUERY_EMBED_CACHE_CAPACITY": "0",
        "RATE_LIMIT_RPS": "0",
        "HTTP_MAX_RETRIES": "0",
    })
    return env


def dotenv_ancestors(start: Path) -> list[str]:
    return [str(directory / ".env") for directory in [start, *start.parents] if (directory / ".env").exists()]


def cmd_launch(args: argparse.Namespace) -> int:
    sdir = state_dir(args)
    if (sdir / "state.json").exists():
        sys.exit(f"{sdir / 'state.json'} exists: run cleanup --run-id {args.run_id} before relaunching")
    evidence = Path(args.evidence_dir).resolve()
    evidence.mkdir(parents=True, exist_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)
    ports = {"qdrant_http": args.qdrant_http_port, "qdrant_grpc": args.qdrant_grpc_port,
             "app": args.app_port, "stub": args.stub_port}
    busy = {name: port for name, port in ports.items() if port_in_use(port)}
    if busy:
        sys.exit(f"ports already in use {busy}: another run or service owns them; pick other --*-port flags")
    if found := dotenv_ancestors(sdir):
        sys.exit(f"dotenvy would load {found} into yuuzu-rag; use --state-root outside that tree")
    container_name = f"yuuzu-rag-verify-qdrant-{args.run_id}"
    if run(["docker", "inspect", container_name]).returncode == 0:
        sys.exit(f"container {container_name} already exists; run cleanup --run-id {args.run_id}")

    state: dict[str, Any] = {
        "run_id": args.run_id, "started_at": now(), "state_dir": str(sdir), "evidence_dir": str(evidence),
        "repo_root": str(REPO_ROOT), "ports": ports, "collection": COLLECTION, "dim": DIM,
        "qdrant_data_dir": str(sdir / "qdrant-storage"), "container": None, "processes": {},
        "urls": {"app": f"http://127.0.0.1:{ports['app']}", "stub": f"http://127.0.0.1:{ports['stub']}",
                 "qdrant_http": f"http://127.0.0.1:{ports['qdrant_http']}",
                 "qdrant_grpc": f"http://127.0.0.1:{ports['qdrant_grpc']}"},
    }
    save_state(state)
    try:
        launch_steps(state, container_name)
    except Exception as error:  # noqa: BLE001 - any failure rolls the run back
        log(f"launch failed: {error}")
        write_json(evidence / "launch.json", {"ok": False, "error": str(error), "state": state})
        log("rolling back what this launch started")
        cleanup(state)
        return 1
    return 0


def launch_steps(state: dict[str, Any], container_name: str) -> None:
    evidence = Path(state["evidence_dir"])
    sdir = Path(state["state_dir"])
    ports = state["ports"]

    log("cargo build --bin yuuzu-rag")
    with open(evidence / "cargo-build.log", "wb") as build_log:
        build = subprocess.run(["cargo", "build", "--bin", "yuuzu-rag"], cwd=REPO_ROOT,
                               stdout=build_log, stderr=subprocess.STDOUT)
    if build.returncode != 0:
        raise RuntimeError(f"cargo build exited {build.returncode}; see {evidence / 'cargo-build.log'}")
    binary = REPO_ROOT / "target" / "debug" / ("yuuzu-rag.exe" if IS_WINDOWS else "yuuzu-rag")
    if not binary.exists():
        raise RuntimeError(f"cargo build succeeded but {binary} is missing")
    state["binary"] = str(binary)
    state["binary_mtime"] = datetime.fromtimestamp(binary.stat().st_mtime, timezone.utc).isoformat()

    data_dir = Path(state["qdrant_data_dir"])
    if data_dir.exists() and any(data_dir.iterdir()):
        raise RuntimeError(f"{data_dir} is not empty")
    data_dir.mkdir(parents=True, exist_ok=True)
    log(f"docker run {container_name} on 127.0.0.1:{ports['qdrant_http']}/{ports['qdrant_grpc']}")
    started = run(["docker", "run", "-d", "--name", container_name,
                   "--label", f"yuuzu-rag-verify.run-id={state['run_id']}",
                   "-p", f"127.0.0.1:{ports['qdrant_http']}:6333", "-p", f"127.0.0.1:{ports['qdrant_grpc']}:6334",
                   "-v", f"{data_dir}:/qdrant/storage", QDRANT_IMAGE])
    if started.returncode != 0:
        raise RuntimeError(f"docker run failed: {started.stderr.strip()}")
    state["container"] = {"id": started.stdout.strip(), "name": container_name, "image": QDRANT_IMAGE}
    save_state(state)
    qdrant = Http(state["urls"]["qdrant_http"], timeout=5)
    wait_for("qdrant /readyz", lambda: qdrant.request("GET", "/readyz")[0] == 200, 90)
    status, collections = qdrant.request("GET", "/collections")
    names = [c["name"] for c in collections["result"]["collections"]]
    if names:
        raise RuntimeError(f"fresh Qdrant already has collections {names}")
    state["qdrant_version"] = qdrant.request("GET", "/")[1].get("version")

    log(f"stub provider on 127.0.0.1:{ports['stub']}")
    stub = spawn([sys.executable, str(Path(__file__).resolve()), "stub", "--port", str(ports["stub"])],
                 evidence / "stub-provider.log", sdir, dict(os.environ))
    state["processes"]["stub"] = {"pid": stub.pid, "image": process_image(stub.pid) or Path(sys.executable).name}
    save_state(state)
    stub_http = Http(state["urls"]["stub"], timeout=5)
    wait_for("stub /__stats", lambda: stub_http.request("GET", "/__stats")[0] == 200, 30,
             alive=lambda: stub.poll() is None)

    log(f"yuuzu-rag on {state['urls']['app']}")
    app = spawn([str(binary)], evidence / "yuuzu-rag.log", sdir, app_env(state))
    state["processes"]["app"] = {"pid": app.pid, "image": binary.name}
    save_state(state)
    app_http = Http(state["urls"]["app"], timeout=5)
    health: dict[str, Any] = {}

    def healthy() -> bool:
        nonlocal health
        status, health = app_http.request("GET", "/api/v1/health")
        return status == 200 and health.get("status") == "ok" and health["qdrant"]["dim_ok"] is True

    wait_for("yuuzu-rag /api/v1/health", healthy, 120, alive=lambda: app.poll() is None)
    state["ready_at"] = now()
    save_state(state)
    write_json(evidence / "launch.json", {"ok": True, "state": state, "health": health})
    log(f"ready: resolved_device={health['resolved_device']} collection={health['qdrant']['collection']} "
        f"dim={health['qdrant']['actual_dim']}")
    print(json.dumps({"ok": True, "state_file": str(sdir / "state.json"), "urls": state["urls"]}, indent=2))


# --------------------------------------------------------------------- doctor


def doctor_report(state: dict[str, Any]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, detail: Any = None) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    for role in ("stub", "app"):
        record = state["processes"].get(role)
        check(f"{role} process alive", record is not None and pid_is_ours(record), record)
    owner = listening_pid(state["ports"]["app"])
    app_pid = state["processes"].get("app", {}).get("pid")
    if owner is not None:
        check("app port owned by recorded PID", owner == app_pid, {"port": state["ports"]["app"], "owner": owner})
    container = state.get("container") or {}
    inspect = run(["docker", "inspect", "--format", "{{.State.Running}} {{.Name}}", container.get("id", "-")])
    check("qdrant container running", inspect.stdout.strip() == f"true /{container.get('name')}",
          inspect.stdout.strip() or inspect.stderr.strip())
    try:
        status, _ = Http(state["urls"]["qdrant_http"], timeout=5).request("GET", "/readyz")
        check("qdrant /readyz", status == 200, status)
    except OSError as error:
        check("qdrant /readyz", False, str(error))
    try:
        status, stats = Http(state["urls"]["stub"], timeout=5).request("GET", "/__stats")
        check("stub /__stats", status == 200, stats)
    except OSError as error:
        check("stub /__stats", False, str(error))
    try:
        status, health = Http(state["urls"]["app"], timeout=10).request("GET", "/api/v1/health")
        ok = (status == 200 and isinstance(health, dict) and health.get("service") == "yuuzu-rag"
              and health.get("status") == "ok" and bool(health.get("resolved_device"))
              and health["qdrant"]["connected"] and health["qdrant"]["dim_ok"])
        check("yuuzu-rag /api/v1/health", ok, {"http": status, "body": health})
    except OSError as error:
        check("yuuzu-rag /api/v1/health", False, str(error))
    binary = Path(state.get("binary", ""))
    if binary.exists():
        mtime = datetime.fromtimestamp(binary.stat().st_mtime, timezone.utc).isoformat()
        check("binary unchanged since launch", mtime == state.get("binary_mtime"),
              {"launched": state.get("binary_mtime"), "now": mtime})
    return {"run_id": state["run_id"], "at": now(), "healthy": all(c["ok"] for c in checks), "checks": checks}


def cmd_doctor(args: argparse.Namespace) -> int:
    state = load_state(args)
    report = doctor_report(state)
    write_json(Path(state["evidence_dir"]) / "doctor.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["healthy"] else 1


# ---------------------------------------------------------------------- drive


class Journey:
    """Records every request, response and assertion of one feature run."""

    def __init__(self, feature: str, state: dict[str, Any]) -> None:
        self.feature = feature
        self.app = Http(state["urls"]["app"])
        self.stub = Http(state["urls"]["stub"])
        self.qdrant = Http(state["urls"]["qdrant_http"])
        self.steps: list[dict[str, Any]] = []
        self.assertions: list[dict[str, Any]] = []

    def call(self, label: str, method: str, path: str, body: Any = None, *, http: Http | None = None,
             raw: bytes | None = None, content_type: str | None = None, request_note: Any = None) -> tuple[int, Any]:
        client = http or self.app
        started = time.monotonic()
        status, response = client.request(method, path, body=body, raw=raw, content_type=content_type)
        self.steps.append({
            "label": label, "method": method, "url": client.base + path,
            "request": body if body is not None else request_note, "status": status,
            "elapsed_ms": round((time.monotonic() - started) * 1000, 1), "response": response,
        })
        return status, response

    def check(self, name: str, ok: bool, detail: Any = None) -> bool:
        self.assertions.append({"name": name, "ok": bool(ok), "detail": detail})
        log(f"  {'PASS' if ok else 'FAIL'} {name}")
        return bool(ok)

    def stats(self, label: str) -> dict[str, Any]:
        return self.call(f"stub stats: {label}", "GET", "/__stats", http=self.stub)[1]

    def upload(self, label: str, kb_id: str, filename: str, content: bytes, acl: list[str],
               replace_existing: bool = True) -> tuple[int, Any]:
        fields = {"acl_groups": json.dumps(acl, ensure_ascii=False), "template_type": "policy",
                  "effective_date": "2026-01-01", "replace_existing": "true" if replace_existing else "false"}
        body, ctype = multipart(fields, ("file", filename, content))
        note = {**fields, "file": {"filename": filename, "bytes": len(content),
                                   "sha256": hashlib.sha256(content).hexdigest()}}
        return self.call(label, "POST", f"/api/v1/kbs/{kb_id}/documents", raw=body, content_type=ctype,
                         request_note=note)

    def list_chunks(self, label: str, kb_id: str, doc_id: str | None = None) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        offset = 0
        while True:
            query = f"?limit=200&offset={offset}" + (f"&doc_id={doc_id}" if doc_id else "")
            status, page = self.call(f"{label} (offset {offset})", "GET", f"/api/v1/kbs/{kb_id}/chunks{query}")
            if status != 200:
                raise RuntimeError(f"list chunks returned HTTP {status}: {page}")
            items.extend(page["items"])
            if not page["has_more"]:
                return items
            offset += len(page["items"])

    def retrieve(self, label: str, query: str, groups: list[str], kb_ids: list[str] | None = None,
                 **extra: Any) -> tuple[int, Any]:
        body: dict[str, Any] = {"query": query, "user_groups": groups, **extra}
        if kb_ids is not None:
            body["kb_ids"] = kb_ids
        return self.call(label, "POST", "/api/v1/retrieval/test", body)

    def chat(self, label: str, query: str, groups: list[str], kb_ids: list[str] | None = None) -> tuple[int, Any]:
        body: dict[str, Any] = {"query": query, "user_groups": groups}
        if kb_ids is not None:
            body["kb_ids"] = kb_ids
        return self.call(label, "POST", "/api/v1/chat", body)

    def seed(self) -> dict[str, Any]:
        status_f, finance = self.upload("seed finance PDF", FINANCE_KB, FINANCE_PDF, FINANCE_PDF_BYTES, ["finance"])
        status_h, hr = self.upload("seed HR markdown", HR_KB, HR_MD, HR_V1.encode("utf-8"), ["hr"])
        if status_f != 200 or status_h != 200:
            raise RuntimeError(f"seed upload failed: finance HTTP {status_f} {finance}, hr HTTP {status_h} {hr}")
        return {"finance": finance, "hr": hr}


def feature_health(j: Journey) -> None:
    status, health = j.call("GET health", "GET", "/api/v1/health")
    j.check("health returns HTTP 200", status == 200, status)
    j.check("status is ok", health.get("status") == "ok", health.get("status"))
    j.check("service is yuuzu-rag", health.get("service") == "yuuzu-rag", health.get("service"))
    j.check("requested and resolved device are cpu",
            health.get("requested_device") == "cpu" and health.get("resolved_device") == "cpu",
            [health.get("requested_device"), health.get("resolved_device")])
    j.check("default build reports local_models_compiled=false", health.get("local_models_compiled") is False)
    q = health.get("qdrant", {})
    j.check("qdrant connected and dimension verified",
            q.get("connected") is True and q.get("dim_ok") is True and q.get("expected_dim") == DIM
            and q.get("actual_dim") == DIM and q.get("collection") == COLLECTION, q)
    kinds = {p["role"]: (p["kind"], p["circuit"]) for p in health.get("providers", [])}
    j.check("providers report configured kinds with closed circuits", kinds == {
        "parser": ("native", None), "llm": ("openai_compatible", "closed"),
        "embedding": ("openai_compatible", "closed"), "sparse": ("cjk_ngram", None),
        "reranker": ("custom_api", "closed")}, kinds)

    status, info = j.call("Qdrant collection schema", "GET", f"/collections/{COLLECTION}", http=j.qdrant)
    params = info["result"]["config"]["params"]
    dense = params["vectors"]["text-dense"]
    j.check("text-dense is Cosine with EMBEDDING_DIM", dense["size"] == DIM and dense["distance"] == "Cosine", dense)
    j.check("text-sparse vector exists", "text-sparse" in (params.get("sparse_vectors") or {}),
            params.get("sparse_vectors"))
    schema = info["result"]["payload_schema"]
    types = {field: schema[field]["data_type"] for field in schema}
    j.check("six payload indexes exist", types == {
        "kb_id": "keyword", "acl_groups": "keyword", "enabled": "bool", "doc_id": "keyword",
        "filename": "keyword", "chunk_index": "integer"}, types)
    j.check("kb_id index has is_tenant=true", schema["kb_id"].get("params", {}).get("is_tenant") is True,
            schema["kb_id"])

    status, body = j.call("unknown route", "GET", "/api/v1/does-not-exist")
    j.check("unknown route is 404 with error envelope",
            status == 404 and isinstance(body, dict) and body.get("error", {}).get("code") == "NOT_FOUND", body)


def feature_ingest(j: Journey) -> None:
    status, first = j.upload("upload finance PDF", FINANCE_KB, FINANCE_PDF, FINANCE_PDF_BYTES, ["finance"])
    j.check("PDF upload returns 200", status == 200, first)
    j.check("UTF-8 Chinese filename preserved", first.get("filename") == FINANCE_PDF, first.get("filename"))
    j.check("source_hash is SHA-256 of the bytes",
            first.get("source_hash") == hashlib.sha256(FINANCE_PDF_BYTES).hexdigest(), first.get("source_hash"))
    j.check("parser is native", first.get("parser") == "native", first.get("parser"))
    chunks = j.list_chunks("read back finance chunks", FINANCE_KB)
    j.check("Qdrant holds exactly chunk_count finance chunks", len(chunks) == first["chunk_count"] > 0,
            {"stored": len(chunks), "chunk_count": first["chunk_count"]})
    joined = "\n".join(c["content"] for c in chunks)
    j.check("Type0 CJK text decoded", "退換貨須於三十日內申請並附發票" in joined)
    j.check("PDF table rendered as Markdown", "SKU-A" in joined and "|" in joined)
    with_boxes = [c["metadata"] for c in chunks if c["metadata"]["bboxes"]]
    j.check("PDF chunks carry page_no and BOTTOMLEFT bboxes",
            bool(with_boxes) and all(m["page_no"] == m["bboxes"][0]["page_no"] and
                                     m["bboxes"][0]["coord_origin"] == "BOTTOMLEFT" for m in with_boxes),
            [{"page_no": m["page_no"], "bboxes": m["bboxes"]} for m in with_boxes])
    j.check("both PDF pages represented", {m["page_no"] for m in with_boxes} >= {1, 2},
            sorted({m["page_no"] for m in with_boxes}))
    j.check("headings captured", any(c["metadata"]["headings"] for c in chunks),
            [c["metadata"]["headings"] for c in chunks])
    j.check("metadata carries ACL, template and date", all(
        c["metadata"]["acl_groups"] == ["finance"] and c["metadata"]["template_type"] == "policy"
        and c["metadata"]["effective_date"] == "2026-01-01" and c["metadata"]["enabled"] for c in chunks))

    status, again = j.upload("re-upload identical PDF", FINANCE_KB, FINANCE_PDF, FINANCE_PDF_BYTES, ["finance"])
    j.check("identical re-upload keeps doc_id and replaces nothing",
            status == 200 and again["doc_id"] == first["doc_id"] and again["replaced_chunk_count"] == 0
            and again["chunk_count"] == first["chunk_count"], again)
    j.check("chunk total unchanged after identical re-upload",
            len(j.list_chunks("read back after identical re-upload", FINANCE_KB)) == first["chunk_count"])

    status, v1 = j.upload("upload HR v1", HR_KB, HR_MD, HR_V1.encode("utf-8"), ["hr"])
    j.check("HR v1 upload returns 200", status == 200, v1)
    j.check("HR v1 stored", len(j.list_chunks("read back HR v1", HR_KB)) == v1["chunk_count"])
    status, v2 = j.upload("upload shorter HR v2, replace_existing=true", HR_KB, HR_MD, HR_V2.encode("utf-8"), ["hr"])
    j.check("HR v2 is shorter", status == 200 and v2["chunk_count"] < v1["chunk_count"],
            {"v1": v1["chunk_count"], "v2": v2.get("chunk_count")})
    j.check("v2 replaced every v1 chunk", v2.get("replaced_chunk_count") == v1["chunk_count"] and
            v2["doc_id"] != v1["doc_id"], v2)
    after = j.list_chunks("read back after v2", HR_KB)
    j.check("kb-hr converged to exactly the v2 chunks",
            len(after) == v2["chunk_count"] and {c["metadata"]["doc_id"] for c in after} == {v2["doc_id"]},
            {"stored": len(after), "doc_ids": sorted({c["metadata"]["doc_id"] for c in after})})
    j.check("v1-only content is gone", not any("婚假" in c["content"] for c in after))
    status, restored = j.upload("restore HR v1", HR_KB, HR_MD, HR_V1.encode("utf-8"), ["hr"])
    j.check("restoring v1 replaces the v2 chunks", status == 200 and restored["replaced_chunk_count"] == v2["chunk_count"]
            and restored["doc_id"] == v1["doc_id"], restored)

    body, ctype = multipart({"replace_existing": "true"}, ("file", HR_MD, HR_V1.encode("utf-8")))
    status, missing = j.call("upload without acl_groups", "POST", f"/api/v1/kbs/{HR_KB}/documents", raw=body,
                             content_type=ctype, request_note={"replace_existing": "true", "file": HR_MD})
    j.check("upload without acl_groups is 400", status == 400 and missing["error"]["code"] == "BAD_REQUEST", missing)


def feature_acl(j: Journey) -> None:
    seeded = j.seed()
    finance_doc = seeded["finance"]["doc_id"]

    status, ok = j.retrieve("finance user, finance query", FINANCE_QUERY, ["finance"])
    j.check("authorized retrieval hits finance chunks", status == 200 and ok["total_hits"] > 0 and all(
        c["metadata"]["kb_id"] == FINANCE_KB and "finance" in c["metadata"]["acl_groups"] for c in ok["chunks"]),
        [(c["metadata"]["kb_id"], c["score"]) for c in ok.get("chunks", [])])

    before = j.stats("before unauthorized")
    status, denied = j.retrieve("guest user, finance query", FINANCE_QUERY, ["guest"])
    j.check("unauthorized retrieval returns 0 hits", status == 200 and denied["total_hits"] == 0 and denied["chunks"] == [],
            denied)
    status, denied_chat = j.chat("guest user chat", FINANCE_QUERY, ["guest"])
    j.check("unauthorized chat does not call the LLM",
            status == 200 and denied_chat["llm_called"] is False and denied_chat["citations"] == []
            and denied_chat["retrieved_count"] == 0 and denied_chat["answer"] == NO_EVIDENCE_ANSWER, denied_chat)
    after = j.stats("after unauthorized")
    j.check("stub saw zero chat calls for unauthorized requests", after["chat_calls"] == before["chat_calls"],
            {"before": before["chat_calls"], "after": after["chat_calls"]})

    status, hr_only = j.retrieve("hr user, finance query", FINANCE_QUERY, ["hr"])
    j.check("hr group never sees finance chunks", status == 200 and not any(
        c["metadata"]["kb_id"] == FINANCE_KB for c in hr_only["chunks"]), hr_only)

    before = j.stats("before empty access")
    status, blank = j.retrieve("blank user_groups", FINANCE_QUERY, ["  "])
    j.check("blank user_groups short-circuits to 0", status == 200 and blank["total_hits"] == 0, blank)
    status, empty_kb = j.retrieve("kb_ids=[]", FINANCE_QUERY, ["finance", "hr"], kb_ids=[])
    j.check("kb_ids=[] short-circuits to 0 without suggest_expand_kb",
            status == 200 and empty_kb["total_hits"] == 0 and empty_kb["suggest_expand_kb"] is False, empty_kb)
    after = j.stats("after empty access")
    j.check("short-circuits made no embedding calls", after["embedding_calls"] == before["embedding_calls"],
            {"before": before["embedding_calls"], "after": after["embedding_calls"]})

    status, locked = j.retrieve("kb_ids=[kb-hr], HR query", HR_QUERY, ["finance", "hr"], kb_ids=[HR_KB])
    j.check("kb lock returns only kb-hr chunks", status == 200 and locked["total_hits"] > 0 and all(
        c["metadata"]["kb_id"] == HR_KB for c in locked["chunks"]),
        [(c["metadata"]["kb_id"], c["score"]) for c in locked.get("chunks", [])])

    before = j.stats("before below-threshold")
    status, below = j.retrieve("kb_ids=[kb-hr], finance query", FINANCE_QUERY, ["finance", "hr"], kb_ids=[HR_KB])
    j.check("no chunk above threshold sets suggest_expand_kb=true",
            status == 200 and below["total_hits"] == 0 and below["suggest_expand_kb"] is True, below)
    status, below_chat = j.chat("kb_ids=[kb-hr] chat, finance query", FINANCE_QUERY, ["finance", "hr"], kb_ids=[HR_KB])
    j.check("below-threshold chat skips the LLM and suggests expanding",
            status == 200 and below_chat["llm_called"] is False and below_chat["suggest_expand_kb"] is True, below_chat)
    after = j.stats("after below-threshold")
    j.check("candidates were reranked then dropped by the threshold",
            after["rerank_calls"] > before["rerank_calls"] and max(after["last_rerank"]["scores"], default=0) < 0.35,
            after["last_rerank"])
    j.check("stub saw zero chat calls below threshold", after["chat_calls"] == before["chat_calls"],
            {"before": before["chat_calls"], "after": after["chat_calls"]})

    before = j.stats("before authorized chat")
    status, answer = j.chat("finance user chat", FINANCE_QUERY, ["finance"])
    after = j.stats("after authorized chat")
    j.check("authorized chat calls the LLM once", status == 200 and answer["llm_called"] is True
            and after["chat_calls"] == before["chat_calls"] + 1, answer)
    citations = answer.get("citations", [])
    j.check("out-of-range [99] ignored and citations deduplicated",
            len(citations) == 1 and citations[0]["index"] == 1 and 1 <= answer["retrieved_count"] < 99, citations)
    stored = {c["metadata"]["chunk_id"]: c["metadata"] for c in j.list_chunks("read back cited chunks", FINANCE_KB)}
    j.check("every citation maps to a stored chunk with the same provenance", bool(citations) and all(
        c["chunk_id"] in stored and stored[c["chunk_id"]]["kb_id"] == c["kb_id"] == FINANCE_KB
        and stored[c["chunk_id"]]["doc_id"] == c["doc_id"] == finance_doc
        and stored[c["chunk_id"]]["filename"] == c["filename"] == FINANCE_PDF
        and stored[c["chunk_id"]]["page_no"] == c["page_no"]
        and stored[c["chunk_id"]]["bboxes"] == c["bboxes"] for c in citations), citations)
    j.check("cited PDF chunk carries a page and bboxes",
            any(c["page_no"] is not None and c["bboxes"] for c in citations), citations)
    prompt = after.get("last_chat_user_message") or ""
    j.check("LLM prompt numbers the finance fragment", f"[1] 來源: {FINANCE_PDF}" in prompt, prompt[:400])
    j.check("LLM prompt carries no HR content", "特休" not in prompt and HR_MD not in prompt)


def feature_patch(j: Journey) -> None:
    seeded = j.seed()
    finance_doc = seeded["finance"]["doc_id"]
    status, hits = j.retrieve("pick a finance chunk", FINANCE_QUERY, ["finance"])
    if not j.check("baseline retrieval has a hit", status == 200 and hits["total_hits"] > 0, hits):
        return
    target = hits["chunks"][0]
    chunk_id = target["metadata"]["chunk_id"]
    original = target["metadata"]

    def ids(response: Any) -> list[str]:
        return [c["metadata"]["chunk_id"] for c in response.get("chunks", [])]

    def stored() -> dict[str, Any]:
        return next(c for c in j.list_chunks("read back target", FINANCE_KB, finance_doc)
                    if c["metadata"]["chunk_id"] == chunk_id)

    before = j.stats("before disable")
    status, disabled = j.call("PATCH enabled=false", "PATCH", f"/api/v1/chunks/{chunk_id}", {"enabled": False})
    after = j.stats("after disable")
    j.check("disable returns reembedded=false", status == 200 and disabled["reembedded"] is False
            and disabled["chunk"]["metadata"]["enabled"] is False, disabled)
    j.check("payload-only patch made no embedding call", after["embedding_calls"] == before["embedding_calls"])
    j.check("Qdrant readback shows enabled=false", stored()["metadata"]["enabled"] is False)
    status, gone = j.retrieve("retrieve after disable", FINANCE_QUERY, ["finance"])
    j.check("disabled chunk no longer retrieved", status == 200 and chunk_id not in ids(gone), ids(gone))

    status, enabled = j.call("PATCH enabled=true", "PATCH", f"/api/v1/chunks/{chunk_id}", {"enabled": True})
    j.check("re-enable returns reembedded=false", status == 200 and enabled["reembedded"] is False, enabled)
    status, back = j.retrieve("retrieve after re-enable", FINANCE_QUERY, ["finance"])
    j.check("re-enabled chunk retrieved again", status == 200 and chunk_id in ids(back), ids(back))

    new_content = f"稽核新增條款 {PATCH_KEYWORD}：退貨需主管簽核。"
    before = j.stats("before content patch")
    status, edited = j.call("PATCH content", "PATCH", f"/api/v1/chunks/{chunk_id}", {"content": new_content})
    after = j.stats("after content patch")
    j.check("content patch returns reembedded=true", status == 200 and edited["reembedded"] is True, edited)
    j.check("content patch embedded exactly once", after["embedding_calls"] == before["embedding_calls"] + 1)
    readback = stored()
    j.check("Qdrant readback has new content and original provenance",
            readback["content"] == new_content and all(readback["metadata"][k] == original[k] for k in (
                "kb_id", "doc_id", "filename", "page_no", "headings", "bboxes", "chunk_index")),
            readback)
    status, found = j.retrieve("retrieve new keyword", PATCH_KEYWORD, ["finance"])
    j.check("new keyword retrieves the patched chunk immediately", status == 200 and ids(found)[:1] == [chunk_id],
            ids(found))

    status, same = j.call("PATCH same content", "PATCH", f"/api/v1/chunks/{chunk_id}", {"content": new_content})
    j.check("unchanged content returns reembedded=false", status == 200 and same["reembedded"] is False, same)

    status, regrouped = j.call("PATCH acl_groups=[audit]", "PATCH", f"/api/v1/chunks/{chunk_id}",
                               {"acl_groups": ["audit"]})
    j.check("ACL patch returns reembedded=false", status == 200 and regrouped["reembedded"] is False, regrouped)
    status, as_finance = j.retrieve("finance user after ACL patch", PATCH_KEYWORD, ["finance"])
    j.check("finance group lost access", status == 200 and chunk_id not in ids(as_finance), ids(as_finance))
    status, as_audit = j.retrieve("audit user after ACL patch", PATCH_KEYWORD, ["audit"])
    j.check("audit group gained access", status == 200 and ids(as_audit) == [chunk_id], ids(as_audit))

    status, missing = j.call("PATCH unknown chunk", "PATCH", f"/api/v1/chunks/{uuid.uuid4()}", {"enabled": False})
    j.check("unknown chunk_id is 404", status == 404 and missing["error"]["code"] == "NOT_FOUND", missing)
    for label, body in (("empty body", {}), ("empty acl_groups", {"acl_groups": []}), ("blank content", {"content": "  "})):
        status, rejected = j.call(f"PATCH {label}", "PATCH", f"/api/v1/chunks/{chunk_id}", body)
        j.check(f"PATCH {label} is 400", status == 400 and rejected["error"]["code"] == "BAD_REQUEST", rejected)

    count = len(j.list_chunks("count before delete", FINANCE_KB, finance_doc))
    status, deleted = j.call("DELETE finance document", "DELETE", f"/api/v1/documents/{finance_doc}")
    j.check("delete removes every chunk of the document", status == 200 and deleted["deleted_chunks"] == count > 0,
            {"deleted": deleted, "count": count})
    j.check("Qdrant readback is empty for the deleted doc", j.list_chunks("read back after delete", FINANCE_KB,
                                                                          finance_doc) == [])
    status, repeat = j.call("DELETE finance document again", "DELETE", f"/api/v1/documents/{finance_doc}")
    j.check("repeat delete is idempotent", status == 200 and repeat["deleted_chunks"] == 0, repeat)
    status, after_delete = j.retrieve("retrieve after delete", PATCH_KEYWORD, ["audit"])
    j.check("deleted chunks are not retrieved", status == 200 and after_delete["total_hits"] == 0, after_delete)


DRIVERS: dict[str, Callable[[Journey], None]] = {
    "health": feature_health, "ingest-idempotent": feature_ingest,
    "acl-and-kb": feature_acl, "chunk-patch-and-delete": feature_patch,
}


def run_feature(feature: str, state: dict[str, Any]) -> dict[str, Any]:
    log(f"drive {feature}")
    journey = Journey(feature, state)
    error = None
    started = now()
    try:
        DRIVERS[feature](journey)
    except Exception as exc:  # noqa: BLE001 - recorded as a failed journey
        error = f"{type(exc).__name__}: {exc}"
        log(f"  ERROR {error}")
    passed = sum(a["ok"] for a in journey.assertions)
    result = {
        "feature": feature, "run_id": state["run_id"], "started_at": started, "finished_at": now(),
        "ok": error is None and bool(journey.assertions) and passed == len(journey.assertions),
        "passed": passed, "failed": len(journey.assertions) - passed, "error": error,
        "assertions": journey.assertions, "steps": journey.steps,
    }
    write_json(Path(state["evidence_dir"]) / f"{feature}.json", result)
    return result


def cmd_drive(args: argparse.Namespace) -> int:
    state = load_state(args)
    report = doctor_report(state)
    if not report["healthy"]:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        sys.exit("doctor is not healthy; refusing to drive")
    features = FEATURES if args.feature == "all" else [args.feature]
    results = [run_feature(feature, state) for feature in features]
    summary = {"run_id": state["run_id"], "at": now(), "ok": all(r["ok"] for r in results),
               "features": [{k: r[k] for k in ("feature", "ok", "passed", "failed", "error")} for r in results]}
    if args.feature == "all":
        write_json(Path(state["evidence_dir"]) / "all.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["ok"] else 1


# -------------------------------------------------------------------- cleanup


def remove_tree(path: Path, container: dict[str, Any] | None) -> str:
    if not path.exists():
        return "absent"
    try:
        shutil.rmtree(path)
        return "removed"
    except PermissionError:
        # Files written as root inside the container; delete them from a throwaway container.
        result = run(["docker", "run", "--rm", "-v", f"{path}:/target", QDRANT_IMAGE, "sh", "-c",
                      "rm -rf /target/* /target/.[!.]*"])
        shutil.rmtree(path, ignore_errors=True)
        return "removed via docker" if not path.exists() else f"left behind: {result.stderr.strip()}"


def cleanup(state: dict[str, Any]) -> dict[str, Any]:
    evidence = Path(state["evidence_dir"])
    sdir = Path(state["state_dir"])
    outcome: dict[str, Any] = {"run_id": state["run_id"], "at": now(), "processes": {}, "container": None}
    for role in ("app", "stub"):
        record = state["processes"].get(role)
        if record:
            outcome["processes"][role] = {**record, "result": kill_pid(record)}
    container = state.get("container")
    if container:
        inspect = run(["docker", "inspect", "--format", "{{.Name}}", container["id"]])
        if inspect.returncode == 0 and inspect.stdout.strip() == f"/{container['name']}":
            logs = run(["docker", "logs", container["id"]])
            (evidence / "qdrant.log").write_text(logs.stdout + logs.stderr, encoding="utf-8")
            removed = run(["docker", "rm", "-f", container["id"]])
            outcome["container"] = {**container, "result": "removed" if removed.returncode == 0 else removed.stderr}
        else:
            outcome["container"] = {**container, "result": "not present"}
    outcome["qdrant_data_dir"] = {"path": state["qdrant_data_dir"],
                                  "result": remove_tree(Path(state["qdrant_data_dir"]), container)}
    outcome["state_dir"] = {"path": str(sdir), "result": remove_tree(sdir, None)}
    outcome["leftovers"] = {
        role: pid_is_ours(record) for role, record in state["processes"].items()}
    if container:
        outcome["leftovers"]["container"] = run(["docker", "inspect", container["id"]]).returncode == 0
    outcome["ok"] = not any(outcome["leftovers"].values()) and not sdir.exists()
    outcome["evidence_dir"] = str(evidence)
    outcome["evidence_files"] = sorted(p.name for p in evidence.iterdir()) if evidence.exists() else []
    write_json(evidence / "cleanup.json", outcome)
    return outcome


def cmd_cleanup(args: argparse.Namespace) -> int:
    state = load_state(args)
    outcome = cleanup(state)
    print(json.dumps(outcome, ensure_ascii=False, indent=2))
    return 0 if outcome["ok"] else 1


# ----------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def with_run(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
        p.add_argument("--run-id", required=True, type=lambda v: re.fullmatch(r"[A-Za-z0-9_.-]+", v) and v
                       or parser.error("--run-id allows letters, digits, '.', '_' and '-'"))
        p.add_argument("--state-root", help="parent of the per-run state dir (default: <system temp>/yuuzu-rag-verify)")
        return p

    launch = with_run(sub.add_parser("launch", help="start Qdrant, the stub provider and yuuzu-rag"))
    launch.add_argument("--evidence-dir", required=True)
    launch.add_argument("--qdrant-http-port", type=int, default=16333)
    launch.add_argument("--qdrant-grpc-port", type=int, default=16334)
    launch.add_argument("--app-port", type=int, default=18080)
    launch.add_argument("--stub-port", type=int, default=18099)
    with_run(sub.add_parser("doctor", help="read-only health check of a launched run"))
    drive = with_run(sub.add_parser("drive", help="drive features over HTTP and write evidence"))
    drive.add_argument("--feature", required=True, choices=["all", *FEATURES])
    with_run(sub.add_parser("cleanup", help="stop what launch started; keep evidence"))
    stub = sub.add_parser("stub", help="internal: OpenAI-compatible provider stub")
    stub.add_argument("--port", type=int, required=True)

    args = parser.parse_args()
    handlers = {"launch": cmd_launch, "doctor": cmd_doctor, "drive": cmd_drive, "cleanup": cmd_cleanup,
                "stub": cmd_stub}
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
