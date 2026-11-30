---
name: formal-invariants
description: "Formally verify yuuzu-rag concurrency, circuit-breaker, pre-retrieval ACL non-interference, document ID injectivity, and resilience invariants with TLA+/TLC and Z3. Use after editing src/resilience.rs, src/engine.rs, src/store.rs, src/domain.rs, src/filters.rs, src/config.rs, or src/parser/mod.rs."
---

# Formal Invariants for yuuzu-rag

This skill runs the project's formal verification checks:

1. **TLA+ / TLC (v1.7.4, pinned SHA-256)** over concurrent state machines (`CircuitBreaker` and `DocumentLifecycle`), where race interleavings are hard for unit tests to reach.
2. **Z3 SMT solver (`z3-solver`)** over unbounded domains (all strings, IEEE-754 `f32`, integers, reals, and arbitrary document corpora) for ACL soundness, zero-leak non-interference, `doc_id_for` injectivity, device resolution, retry backoff, rate limiter, and LRU cache invariants.

Read every TLA+ check result with the pstack `/statechart` skill when you need a Mermaid statechart or shortest human-readable bug path.

## Coverage Record & Sync State

This workspace was verified before a Git repository was initialized, so staleness is tracked by SHA-256 prefixes of the covered Rust files (update to a Git commit hash once the repo has commits, and move the sync state forward ONLY after re-confirming the models match the code).

| Rust file | Functions / areas modeled | Model / proof | Sync SHA-256 (16 hex) |
| --- | --- | --- | --- |
| `src/resilience.rs` | `CircuitBreaker::{call, acquire, record_success, record_failure, release_half_open_probe}`, `ProbeGuard`, `RetryPolicy::backoff`, `RateLimiter::try_acquire`, `QueryEmbedCache::{get, insert}` | `specs/CircuitBreaker.tla`, `scripts/prove_invariants.py` | `c6cc1989fcbe1ee3` |
| `src/engine.rs` | `KeyedLocks` (`doc_locks` -> `filename_locks`), `ingest_document_with_permit`, `patch_chunk`, `lock_and_reload_chunk`, `delete_document`, `retrieve`, `chat` | `specs/DocumentLifecycle.tla`, `scripts/prove_invariants.py` | `c173918137501174` |
| `src/store.rs` | `access_filter`, `upsert_chunks`, `document_exists`, `set_document_enabled`, `delete_stale_filename_chunks`, `list_document_filenames`, `delete_document` | `specs/DocumentLifecycle.tla`, `scripts/prove_invariants.py` | `c6f78b2bb9e60553` |
| `src/domain.rs` | `KbScope`, `RetrievalFilterSpec::{new, is_empty_access}` | `scripts/prove_invariants.py` | `919d623a388017ec` |
| `src/filters.rs` | `filter_by_threshold` (IEEE-754 `f32` NaN rejection) | `scripts/prove_invariants.py` | `0605cb482fd23ad8` |
| `src/config.rs` | `DeviceProbe`, `resolve_device` | `scripts/prove_invariants.py` | `1daa1259f30210bb` |
| `src/parser/mod.rs` | `doc_id_for` (length-prefixed `DocIdMode::Replace` / `Versioned`) | `scripts/prove_invariants.py` | `b545ebf2f3f4163b` |

## When to Run

Before changing or after editing any file in the Coverage Record above:

1. Check whether any covered file's SHA-256 changed since the sync column.
2. Run the full formal suite:

```powershell
uv run --with z3-solver python .agents/skills/formal-invariants/scripts/check_formal.py --model all
```

To run only one subset, pass `--model z3`, `--model breaker`, or `--model lifecycle`. Pass `--fail-on-finding` to exit with code `1` whenever any invariant yields a counterexample.

`check_formal.py` downloads `tla2tools.jar` `v1.7.4` (verified against SHA-256 `936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88`) into `~/.cache/yuuzu-formal/` and runs TLC using local `java` if available, or Docker `eclipse-temurin:21-jre-alpine` otherwise.

## Verified Properties (All Proved — Zero Open Counterexamples)

### Proved (hold across all modeled states / unbounded inputs)

- `AclSoundnessAndNanRejection` (Z3 unbounded): Every returned chunk is enabled, overlaps `user_groups`, obeys `kb_scope`, and has non-NaN `score >= threshold`.
- `ZeroLeakNonInterference` (Z3 unbounded): Two corpora agreeing on all authorized chunks yield identical hits, `suggest_expand_kb`, and `llm_called`, regardless of unauthorized or disabled chunks.
- `NoLlmWithoutEvidenceAndEmptyKbScope` (Z3 unbounded): Empty `kb_ids=[]` never sets `suggest_expand_kb=true`, and zero hits never invokes the LLM.
- `EmptyUserGroupsNeverSuggestsExpandKb` (Z3 unbounded, fixed CE-6): Empty or whitespace `user_groups` never yields `suggest_expand_kb=true`, even when `kb_ids` is restricted and non-empty.
- `DeviceResolutionSoundness` (Z3 exhaustive, 128 states): `resolve_device` selects `Cuda`/`Mps` only when compiled and detected, and `Auto` never errors.
- `RetryBackoffWithinBounds` (Z3 unbounded): Backoff stays within `[half(exp), max_delay]` with no overflow.
- `RateLimiterTokenAndRetryAfterBounds` (Z3 unbounded): Tokens remain in `[0, burst]` and rejections always yield `wait > 0` (`Retry-After >= 1s`).
- `DocIdCrossKbInjectivity` (Z3 unbounded QF_ALIA byte-array proof, fixed CE-5): Length-prefixed `doc_id_for` is injective across all `(kb_id, filename, source_hash)` byte slices, including inputs containing `:` or NUL.
- `QueryEmbedCacheArenaLruConservation` (Z3 inductive, `src/resilience.rs`): `insert` preserves `1 <= active <= capacity` and `active + free == nodes.len()` (pointer integrity also verified against a `VecDeque` oracle in `tests/property_regressions.rs::prop_bug16_query_embed_cache_matches_reference_lru`).
- `CircuitBreaker` (`TypeOK`, `ThresholdBound`, `AtMostOneHalfOpenProbe`, `OpenRespectsCooldown`, `NoForeignProbeReset`, `ProbeFlagConsistent`, `NoDeadlock` — TLC exhaustive: 545 generated, 85 distinct states, fixed CE-1 & CE-2 via monotonic `generation` + `permit.is_probe`).
- `DocumentLifecycle` (`NoLostMetaUpdate`, `NoZombieChunkForDeletedV1`, `NoTornDocumentAfterFailedIngest`, `NoUnlockedDeleteMidIngest`, `NoDeadlock` — TLC exhaustive: 1,215/598 states for `d2`, 1,926/840 states for `d1`, fixed CE-3 & CE-4 via level-1 `doc_locks` -> level-2 `filename_locks` hierarchy and multi-batch `enabled=false` staging + rollback).

### Resolved Historical Counterexamples (Guarded by `tests/formal_repros.rs`)

All six previously discovered counterexamples (`CE-1` through `CE-6`) are fixed, proved with `--fail-on-finding` exit `0`, mutation-verified (reverting any guard causes TLC/Z3 to fail immediately), and guarded by non-ignored regression tests in `tests/formal_repros.rs` plus `prop_ce5_doc_id_for_injective_with_colons_and_unicode` in `tests/property_regressions.rs`.

## Interpreting Failures: Real Bug vs Modeling Drift

When a previously PROVED invariant fails after a code edit:

1. Read the counterexample trace (use `/statechart` on the TLA+ spec and matching `.view.mjs` file to render the shortest path).
2. Replay the exact trace against the real Rust code as a test.
   - If the bug reproduces in Rust: **real bug**. Fix the Rust code, never weaken the invariant.
   - If Rust rejects or prevents one step in the trace: **modeling drift**. Update the TLA+ action or Z3 formula to match the exact Rust indivisible step, verify the invariant still fails on a deliberately broken variant, and update the sync checksum.

## Scope & Bounds

- `CircuitBreaker.tla` checks `Callers = 3, FailureThreshold = 2` with abstract monotonic cooldown (no wall-clock drift or `Instant` skew).
- `DocumentLifecycle.tla` checks one `(kb, filename)` with two chunk batches (`c1`, `c2`) and one instance each of `IngestReplace`, `PatchContent`, `PatchMeta`, and `DeleteDoc`. It does not model Qdrant network retries, vector search scoring, or multi-node Qdrant replication lag.
- `prove_invariants.py` proves properties over faithful mathematical abstractions of the Rust expressions; it does not prove Rust compiler codegen, Qdrant's internal C++/Rust query engine, or cryptographic collision resistance of SHA-1 UUIDv5.
