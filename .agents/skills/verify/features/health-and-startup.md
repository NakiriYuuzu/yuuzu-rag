# Health and startup

A caller asks `GET /api/v1/health` whether the service can take traffic. The report names the requested and resolved compute device, whether Qdrant is reachable, whether the collection's dense dimension matches `EMBEDDING_DIM`, and each provider's kind and circuit state. On a fresh Qdrant the service creates the collection and its payload indexes before it starts listening.

## Sub-features

- `health-ok` returns HTTP 200 with `status: "ok"`, `service: "yuuzu-rag"` and `resolved_device: "cpu"`.
- `health-qdrant` reports `connected`, `dim_ok`, `expected_dim` and `actual_dim` for the configured collection.
- `health-providers` lists parser, llm, embedding, sparse and reranker with their kinds and circuit states.
- `startup-schema` creates `text-dense` (Cosine, dimension 64), `text-sparse` and six payload indexes with `kb_id` as tenant.
- `error-envelope` answers unknown routes with 404 and `{"error": {"code", "message"}}`.

## How to get to it (user POV)

- `curl http://127.0.0.1:18080/api/v1/health` from a gateway or an operator shell.
- A container orchestrator probing the same route (the Dockerfile `HEALTHCHECK` does this).
- Any request to an unknown path such as `/api/v1/does-not-exist`.

## Driving it with verify.py

Preconditions:

- Launch finished and doctor exits 0.

- **Health report.** Run `uv run python .agents/skills/verify/scripts/verify.py drive --run-id <id> --feature health`. It sends `GET /api/v1/health`. HTTP 200, `status == "ok"`, `requested_device == resolved_device == "cpu"`, `local_models_compiled == false`.
- **Dimension check.** Same request. `qdrant.connected == true`, `qdrant.dim_ok == true`, `expected_dim == actual_dim == 64`, `collection == "yuuzu_rag_verify"`.
- **Providers.** Same request. `providers` equals parser `native` (no circuit), llm `openai_compatible` `closed`, embedding `openai_compatible` `closed`, sparse `cjk_ngram` (no circuit), reranker `custom_api` `closed`.
- **Schema side effect.** Drive reads Qdrant REST `GET http://127.0.0.1:16333/collections/yuuzu_rag_verify`. `text-dense` is size 64 Cosine, `text-sparse` exists, payload schema is exactly `kb_id`, `acl_groups`, `doc_id`, `filename` (keyword), `enabled` (bool), `chunk_index` (integer), and `kb_id` has `is_tenant: true`.
- **Unknown route.** Drive sends `GET /api/v1/does-not-exist`. HTTP 404 with `error.code == "NOT_FOUND"`.
- **Proof.** `<evidence>/health.json` and the first healthy body in `<evidence>/launch.json`.

## Gotchas

- `status` turns `degraded` (still HTTP 200) when any provider circuit is open; launch and doctor require `ok`, so a run that already tripped a breaker must be relaunched.
- Health answers before Qdrant work only if startup passed; a dimension mismatch on an existing collection aborts the process instead of reporting `dim_ok: false`. Check `yuuzu-rag.log` when launch times out.
- The health route is outside the rate limiter. Do not use it to prove rate limiting.
