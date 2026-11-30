# Chunk PATCH and document DELETE

An operator edits a single chunk with `PATCH /api/v1/chunks/{chunk_id}` to disable it, change its groups or rewrite its text, and removes a whole document with `DELETE /api/v1/documents/{doc_id}`. Every change is visible to the very next retrieval. Payload-only edits do not re-embed; a real content change does.

## Sub-features

- `patch-disable` `enabled: false` hides the chunk from the next retrieval with `reembedded: false` and no embedding call.
- `patch-enable` `enabled: true` brings it back.
- `patch-content` new content re-embeds once, keeps provenance, and the new keyword retrieves the chunk immediately.
- `patch-same-content` sending the current content returns `reembedded: false`.
- `patch-acl` new `acl_groups` moves access from finance to audit without re-embedding.
- `patch-errors` unknown id is 404; empty body, empty `acl_groups` and blank content are 400.
- `delete-doc` removes every chunk of the document; repeating it returns `deleted_chunks: 0`.

## How to get to it (user POV)

- `PATCH /api/v1/chunks/{chunk_id}` with any of `{"content", "enabled", "acl_groups"}`.
- `DELETE /api/v1/documents/{doc_id}`.
- `GET /api/v1/kbs/{kb_id}/chunks?doc_id=<doc_id>` to find chunk ids and read changes back.

## Driving it with verify.py

Preconditions:

- Launch finished and doctor exits 0. The feature seeds both fixtures and picks the top finance hit for `RMA-2026 退換貨` as the target chunk.

- **Disable.** Run `uv run python .agents/skills/verify/scripts/verify.py drive --run-id <id> --feature chunk-patch-and-delete`. `PATCH {"enabled": false}`. HTTP 200, `reembedded == false`, stub `embedding_calls` unchanged, read-back shows `enabled == false`, the next retrieval no longer returns the chunk.
- **Enable.** `PATCH {"enabled": true}`. `reembedded == false` and the chunk is retrieved again.
- **Content.** `PATCH {"content": "稽核新增條款 ZEBRA-7788：退貨需主管簽核。"}`. `reembedded == true`, `embedding_calls` grew by 1, read-back has the new text with unchanged `kb_id`, `doc_id`, `filename`, `page_no`, `headings`, `bboxes`, `chunk_index`, and retrieval for `ZEBRA-7788` returns the chunk first.
- **Same content.** Repeat the same content PATCH. `reembedded == false`.
- **ACL.** `PATCH {"acl_groups": ["audit"]}`. `reembedded == false`; `ZEBRA-7788` with `["finance"]` no longer returns it, with `["audit"]` returns only it.
- **Errors.** PATCH a random UUID: 404 `NOT_FOUND`. PATCH `{}`, `{"acl_groups": []}`, `{"content": "  "}`: each 400 `BAD_REQUEST`.
- **Delete.** `DELETE /api/v1/documents/<finance doc_id>`. `deleted_chunks` equals the stored count, read-back is empty, a second DELETE returns 200 with `deleted_chunks == 0`, and `ZEBRA-7788` with `["audit"]` returns 0 hits.
- **Proof.** `<evidence>/chunk-patch-and-delete.json`.

## Gotchas

- The feature deletes the finance document. Run another feature or re-seed before driving finance queries by hand.
- A PATCH carrying both unchanged content and `enabled` still counts as payload-only; only a content change triggers re-embedding.
- Disabled chunks still appear in `GET /api/v1/kbs/{kb_id}/chunks`; that endpoint is an admin view and does not apply ACL or `enabled` filters.
