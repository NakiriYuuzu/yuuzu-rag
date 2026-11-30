---
name: verify
description: Launch, health-check, drive and tear down a real yuuzu-rag binary (Rust RAG backend, HTTP API under /api/v1) against a disposable Qdrant container and a local OpenAI-compatible provider stub, capturing JSON evidence. Use after changing yuuzu-rag code, config, parser, ACL, retrieval, chat, chunk CRUD or deployment files, or whenever you need proof that health, ingest, ACL/KB isolation, citations, chunk PATCH or document DELETE work end to end.
---

# Verify yuuzu-rag

yuuzu-rag is a single HTTP service. A user (an upstream gateway) touches it only through seven JSON endpoints under `/api/v1`. This skill drives those endpoints over real TCP against the real `target/debug/yuuzu-rag` binary, a fresh `qdrant/qdrant:latest` container, and a stub provider that stands in for the external LLM, embedding and rerank APIs.

All commands run from the repo root. The helper is `.agents/skills/verify/scripts/verify.py` (Python 3.11+, stdlib only).

## Isolation

- Run state lives in `<system temp>/yuuzu-rag-verify/<run_id>/` (override with `--state-root`). It holds `state.json` and the Qdrant bind mount `qdrant-storage/`, which launch creates empty.
- Qdrant runs as container `yuuzu-rag-verify-qdrant-<run_id>` with label `yuuzu-rag-verify.run-id=<run_id>`, published on `127.0.0.1:16333` (REST) and `127.0.0.1:16334` (gRPC, used by yuuzu-rag).
- yuuzu-rag listens on `127.0.0.1:18080`; the stub provider on `127.0.0.1:18099`. Override with `--qdrant-http-port`, `--qdrant-grpc-port`, `--app-port`, `--stub-port` to run two runs side by side.
- yuuzu-rag gets a scrubbed environment: every variable `src/config.rs` reads is removed from the caller's environment and set explicitly. Its working directory is the state dir, and launch refuses if a `.env` exists there or in any parent, because `dotenvy` would load it.
- `state.json` records the exact PIDs (with executable names), the container id and name, ports and URLs. Doctor, drive and cleanup act only on those records.
- Launch refuses to start when a port is taken, the container name exists, or `state.json` already exists. It never attaches to an instance it did not start.

## Launch

```
uv run python .agents/skills/verify/scripts/verify.py launch --run-id <id> --evidence-dir .audit/verify-evidence/<id>
```

Steps, in order: `cargo build --bin yuuzu-rag` (log in `<evidence>/cargo-build.log`), `docker run` the Qdrant container on the empty data dir, wait for `/readyz` and confirm zero collections, start the stub provider, start yuuzu-rag with the verification config (`EMBEDDING_DIM=64`, `QDRANT_COLLECTION=yuuzu_rag_verify`, `RERANKER_PROVIDER=custom_api` with threshold `0.35`, `QUERY_EMBED_CACHE_CAPACITY=0`, `HTTP_MAX_RETRIES=0`).

Ready means `GET /api/v1/health` returns HTTP 200 with `status == "ok"` and `qdrant.dim_ok == true`; yuuzu-rag creates the collection and its six payload indexes during startup, so readiness implies the schema exists. Launch prints `ready: resolved_device=cpu collection=yuuzu_rag_verify dim=64` and exits 0. If any step fails, launch rolls back what it started, keeps the evidence, and exits 1.

## Doctor

```
uv run python .agents/skills/verify/scripts/verify.py doctor --run-id <id>
```

Read-only. Checks that both recorded PIDs are alive with the recorded executable names, that the PID listening on the app port is the recorded yuuzu-rag PID, that the recorded container is running under its name, Qdrant `/readyz`, stub `/__stats`, and `/api/v1/health` (`service == "yuuzu-rag"`, `status == "ok"`, non-empty `resolved_device`, `qdrant.connected` and `qdrant.dim_ok`), and that `target/debug/yuuzu-rag` has not been rebuilt since launch. Prints a JSON report, writes `<evidence>/doctor.json`, exits 0 only when every check passes. Run it first whenever anything looks off. A stale binary means relaunch: cleanup, then launch.

## Drive

```
uv run python .agents/skills/verify/scripts/verify.py drive --run-id <id> --feature all
uv run python .agents/skills/verify/scripts/verify.py drive --run-id <id> --feature acl-and-kb
```

Features: `health`, `ingest-idempotent`, `acl-and-kb`, `chunk-patch-and-delete`, or `all` (runs the four in that order). Drive runs doctor first and refuses an unhealthy run. Each feature seeds what it needs through the public upload endpoint, so any feature can run alone. The recipes, fixtures and assertions are in [features/README.md](features/README.md).

Fixtures are built in the script: `財務退換貨規範_2026.pdf` (two-page digital PDF with Helvetica headings, a Type0/Identity-H CJK line decoded through ToUnicode, and a ruled table) into `kb-finance` with `acl_groups=["finance"]`, and `人資請假辦法_2026.md` (headings and a Markdown table, plus a shorter v2) into `kb-hr` with `acl_groups=["hr"]`.

The stub provider (`verify.py stub`) is the only mock, and it sits where production already talks to an external HTTP API:

- `POST /v1/embeddings`: 64-dim hashed bag of tokens (CJK bigrams, alphanumeric codes), deterministic.
- `POST /rerank`: `relevance_score` = share of query tokens found in the document, in 0..1.
- `POST /v1/chat/completions`: fixed answer citing `[1]` and an out-of-range `[99]`.
- `GET /__stats`: call counters (`embedding_calls`, `chat_calls`, `rerank_calls`), the last rerank scores and the last chat prompt. Drive uses these to prove the LLM was not called and that short-circuits made no embedding call.

Drive exits non-zero if any assertion fails or any step raises.

## Evidence

Everything goes to the `--evidence-dir` given at launch (recorded in `state.json`). `.audit/` is git-ignored.

| File | Content |
| --- | --- |
| `launch.json` | run state, Qdrant version, first healthy `/api/v1/health` body |
| `cargo-build.log`, `yuuzu-rag.log`, `stub-provider.log` | build output, server tracing log, stub request log |
| `doctor.json` | last doctor report |
| `<feature>.json` | every request and response (method, URL, status, latency, bodies) plus each named assertion with its detail |
| `all.json` | per-feature pass and fail counts for `--feature all` |
| `qdrant.log`, `cleanup.json` | container log captured before removal; what cleanup removed and what was left |

Proof standards: drive only the public `/api/v1` routes; pair each mutation with a read-back through `GET /api/v1/kbs/{kb_id}/chunks` (backed by Qdrant) or a direct Qdrant REST read; check side effects on the stub counters, not only response flags; never skip or loosen an assertion to get green. A failing assertion is a finding to report with its evidence file.

## Cleanup

```
uv run python .agents/skills/verify/scripts/verify.py cleanup --run-id <id>
```

Kills the recorded yuuzu-rag and stub PIDs only after confirming each PID still runs the recorded executable (`taskkill /T /F` on Windows, SIGINT then SIGKILL elsewhere), saves `docker logs` to `qdrant.log`, removes the recorded container by id after confirming its name, deletes the Qdrant data dir and the state dir, then reports leftovers in `cleanup.json`. It never kills by process name and never touches the evidence dir. Exit 0 means no recorded process or container survived. Run cleanup after every failed iteration too.

## Helpers

- `scripts/verify.py` is the only helper. `uv run python .agents/skills/verify/scripts/verify.py --help` lists subcommands; `<subcommand> --help` lists flags.
- `verify.py stub --port <port>` starts the provider stub by itself, which is useful for running `cargo run` by hand against it with the same `LLM_*`, `EMBEDDING_*` and `RERANKER_*` values launch uses (API key `verify-stub-key`).
- Stand-in note: the stub replaces the external LLM, embedding and rerank services. Real provider behavior (rate limits, true semantic scores, network failures) is outside this skill.
