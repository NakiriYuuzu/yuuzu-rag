# yuuzu-rag verification map

This directory is the maintained source for verifying the user-facing behavior of yuuzu-rag. Its users are callers of the HTTP API under `/api/v1` (an upstream gateway or an operator with curl). Read this index first, then use the matching feature file as the recipe.

## Baseline preconditions

- Launch with `uv run python .agents/skills/verify/scripts/verify.py launch --run-id <id> --evidence-dir .audit/verify-evidence/<id>`.
- The run uses an empty Qdrant data dir, container `yuuzu-rag-verify-qdrant-<id>`, collection `yuuzu_rag_verify` with dimension 64, and the provider stub on `127.0.0.1:18099`.
- yuuzu-rag answers on `http://127.0.0.1:18080` with `RERANKER_PROVIDER=custom_api` and default threshold `0.35`.
- `uv run python .agents/skills/verify/scripts/verify.py doctor --run-id <id>` exits 0 before any drive.
- Never drive an instance this run did not launch.

## Driving conventions

- Every journey runs through `uv run python .agents/skills/verify/scripts/verify.py drive --run-id <id> --feature <feature>`; `--feature all` runs all four in map order.
- Each feature seeds its own documents through `POST /api/v1/kbs/{kb_id}/documents` with `replace_existing=true`, so seeding converges instead of piling up.
- Fixtures: `財務退換貨規範_2026.pdf` in `kb-finance` with `acl_groups=["finance"]`; `人資請假辦法_2026.md` in `kb-hr` with `acl_groups=["hr"]`.
- Queries: `RMA-2026 退換貨` targets finance, `特休假 天數` targets HR, `ZEBRA-7788` exists only after a content PATCH.
- `chunk-patch-and-delete` deletes the finance document at its end. A later feature re-seeds it.

## Proof and skip reporting

- Each feature writes `<evidence>/<feature>.json` with every request, response, HTTP status and named assertion.
- Mutation proof pairs the API response with a read-back through `GET /api/v1/kbs/{kb_id}/chunks` or Qdrant REST on `127.0.0.1:16333`.
- "The LLM was not called" is proven by `chat_calls` on the stub's `GET /__stats`, not by the `llm_called` flag alone.
- A failed assertion is reported with its feature file and assertion name. Do not report a feature as verified through a different feature's run.

## Feature entry contract

Each feature file starts with an H1 title and one paragraph describing the user-visible behavior. It then uses exactly four H2 sections in this order.

1. `Sub-features` lists short IDs with one line for each behavior.
2. `How to get to it (user POV)` lists every user entry point.
3. `Driving it with verify.py` starts with `Preconditions:` and uses labeled bullets that pair each user action with an exact request and observable result.
4. `Gotchas` lists traps that can waste or invalidate a verification run.

## Features

- [Health and startup](./health-and-startup.md) covers the health report, device resolution, Qdrant schema creation and the error envelope.
- [Ingest and idempotency](./ingest-and-idempotency.md) covers PDF and Markdown upload, provenance metadata, identical re-upload and shorter-version replacement.
- [ACL, KB scope and citations](./acl-kb-and-citations.md) covers pre-retrieval ACL, empty-access short-circuits, KB locking, threshold-driven `suggest_expand_kb`, and chat citations.
- [Chunk PATCH and document DELETE](./chunk-patch-and-delete.md) covers enable and disable, content re-embedding, ACL edits, validation errors and idempotent deletion.
