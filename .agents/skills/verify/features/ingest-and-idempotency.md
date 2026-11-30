# Ingest and idempotency

A caller uploads a file into a knowledge base with `POST /api/v1/kbs/{kb_id}/documents` and gets back the document id, content hash and chunk count. Uploading the same filename again with `replace_existing=true` converges the knowledge base to exactly the new version's chunks, including when the new version is shorter.

## Sub-features

- `ingest-pdf` parses a digital PDF with headings, a Type0 CJK line and a table into chunks with `page_no` and `BOTTOMLEFT` bboxes.
- `ingest-markdown` parses Markdown headings and tables.
- `ingest-metadata` keeps the UTF-8 Chinese filename, SHA-256 `source_hash`, `acl_groups`, `template_type`, `effective_date` and `enabled: true`.
- `ingest-identical` re-uploading identical bytes keeps `doc_id` and reports `replaced_chunk_count: 0`.
- `ingest-shorter` a shorter version under the same filename removes every stale chunk.
- `ingest-validation` an upload without `acl_groups` is rejected with 400.

## How to get to it (user POV)

- `curl -F file=@財務退換貨規範_2026.pdf -F 'acl_groups=["finance"]' http://127.0.0.1:18080/api/v1/kbs/kb-finance/documents`.
- The same form with `replace_existing=false` keeps older versions side by side (not driven here).
- `GET /api/v1/kbs/{kb_id}/chunks?doc_id=<doc_id>` to read stored chunks back.

## Driving it with verify.py

Preconditions:

- Launch finished and doctor exits 0.

- **Upload PDF.** Run `uv run python .agents/skills/verify/scripts/verify.py drive --run-id <id> --feature ingest-idempotent`. It posts `財務退換貨規範_2026.pdf` to `kb-finance` with `acl_groups=["finance"]`, `template_type=policy`, `effective_date=2026-01-01`. HTTP 200, `filename` is the Chinese name, `source_hash` equals the locally computed SHA-256, `parser == "native"`.
- **Read back PDF chunks.** `GET /api/v1/kbs/kb-finance/chunks?limit=200`. Item count equals `chunk_count`; content contains `退換貨須於三十日內申請並附發票` and the `SKU-A` table row; chunks with bboxes cover pages 1 and 2 with `coord_origin == "BOTTOMLEFT"`; headings are present.
- **Identical re-upload.** Post the same bytes again. Same `doc_id`, same `chunk_count`, `replaced_chunk_count == 0`, stored count unchanged.
- **Shorter version.** Post `人資請假辦法_2026.md` v1 to `kb-hr`, then v2 (one section). v2 `chunk_count` is smaller, `replaced_chunk_count` equals v1's count, and `GET /api/v1/kbs/kb-hr/chunks` returns exactly v2's chunks under v2's `doc_id` with no `婚假` text left.
- **Restore.** Post v1 again. `replaced_chunk_count` equals v2's count and `doc_id` is v1's again.
- **Validation.** Post a form without `acl_groups`. HTTP 400 with `error.code == "BAD_REQUEST"`.
- **Proof.** `<evidence>/ingest-idempotent.json`.

## Gotchas

- `doc_id` is derived from `kb_id`, filename and content hash, so a changed file under the same name gets a new `doc_id`; replacement is keyed on `(kb_id, filename)`, not on `doc_id`.
- The native parser reads only a PDF text layer. A scanned PDF is rejected with 400 and needs `PARSER_PROVIDER=docling_serve`.
- The chunk list endpoint caps `limit` at 200; the driver pages with `offset` until `has_more` is false.
