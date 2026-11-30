# ACL, KB scope and citations

A caller passes the user's groups and optionally a list of knowledge bases to `POST /api/v1/retrieval/test` or `POST /api/v1/chat`. Only enabled chunks whose `acl_groups` intersect the user's groups, inside the requested knowledge bases, can come back. When nothing passes the score threshold the chat endpoint answers with a fixed no-evidence message without calling the LLM, and `suggest_expand_kb` tells the caller that widening an explicit KB list might help. When chunks pass, the answer's `[n]` markers become structured citations.

## Sub-features

- `acl-allow` a finance user retrieves finance chunks.
- `acl-deny` a user with no matching group gets 0 hits, and chat returns `llm_called: false` with no LLM call.
- `acl-cross` an hr user never sees finance chunks.
- `acl-empty-groups` blank `user_groups` short-circuits to 0 without an embedding call.
- `kb-empty-list` `kb_ids: []` short-circuits to 0 with `suggest_expand_kb: false`.
- `kb-lock` `kb_ids: ["kb-hr"]` returns only kb-hr chunks.
- `kb-suggest-expand` an explicit KB list with no chunk above threshold returns `suggest_expand_kb: true` and skips the LLM.
- `chat-citations` chat citations map to stored chunks with the same `chunk_id`, `kb_id`, `doc_id`, `filename`, `page_no` and `bboxes`; the out-of-range `[99]` is dropped.

## How to get to it (user POV)

- `POST /api/v1/retrieval/test` with `{"query", "user_groups", "kb_ids"?, "top_k"?, "score_threshold"?, "candidate_k"?}`.
- `POST /api/v1/chat` with `{"query", "user_groups", "kb_ids"?, "top_k"?, "score_threshold"?}`.

## Driving it with verify.py

Preconditions:

- Launch finished and doctor exits 0. The feature seeds both fixtures itself.

- **Allowed.** Run `uv run python .agents/skills/verify/scripts/verify.py drive --run-id <id> --feature acl-and-kb`. Retrieval `RMA-2026 退換貨` with `user_groups=["finance"]`. `total_hits > 0`, every chunk is `kb-finance` with `finance` in `acl_groups`.
- **Denied.** Same query with `["guest"]` on retrieval and chat. 0 hits, `llm_called == false`, `citations == []`, answer is the fixed no-evidence text, stub `chat_calls` unchanged.
- **Cross group.** Same query with `["hr"]`. No `kb-finance` chunk in the result.
- **Empty access.** `user_groups=["  "]`, then `kb_ids=[]` with `["finance","hr"]`. Both 0 hits, the second with `suggest_expand_kb == false`, stub `embedding_calls` unchanged across both.
- **KB lock.** `特休假 天數` with `["finance","hr"]` and `kb_ids=["kb-hr"]`. Hits exist and all are `kb-hr`.
- **Below threshold.** `RMA-2026 退換貨` with `kb_ids=["kb-hr"]` on retrieval and chat. 0 hits, `suggest_expand_kb == true`, `llm_called == false`; stub `rerank_calls` grew and its last scores are all below 0.35, `chat_calls` unchanged.
- **Citations.** Chat `RMA-2026 退換貨` with `["finance"]`. `llm_called == true`, stub `chat_calls` grew by 1, exactly one citation with `index == 1` (the stub's `[99]` and repeated `[1]` are dropped), and its fields equal the stored chunk from `GET /api/v1/kbs/kb-finance/chunks`, including a page and bboxes. The stub's captured prompt contains `[1] 來源: 財務退換貨規範_2026.pdf` and no HR text.
- **Proof.** `<evidence>/acl-and-kb.json`.

## Gotchas

- Rerank scores come from the stub's token overlap, so the threshold cases depend on the fixture text; changing fixture wording can move scores across 0.35.
- `QUERY_EMBED_CACHE_CAPACITY=0` in the verification config keeps `embedding_calls` exact; with the cache on, a repeated query makes no embedding call and the short-circuit proof loses its meaning.
- `suggest_expand_kb` is true only for a non-empty explicit `kb_ids`; omitting `kb_ids` never sets it.
