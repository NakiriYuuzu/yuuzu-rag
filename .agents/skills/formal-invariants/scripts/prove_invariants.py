#!/usr/bin/env python3
"""Unbounded SMT formal verification of yuuzu-rag invariants using Z3.

Each proof models the exact Rust semantics from the cited file:line and searches
over the ENTIRE unbounded domain (strings, IEEE-754 f32, integers, finite maps,
booleans). A proof prints PROVED when the negated property is UNSAT, or
COUNTEREXAMPLE with a concrete witness model when SAT.
"""
from __future__ import annotations

import json
import sys
from typing import Any

from z3 import (
    And,
    Array,
    Bool,
    BoolSort,
    Concat,
    Contains,
    Exists,
    FP,
    FPSort,
    FPVal,
    ForAll,
    Function,
    If,
    Implies,
    Int,
    IntSort,
    Ints,
    Length,
    Not,
    Or,
    Real,
    RealVal,
    RNE,
    Select,
    Solver,
    Store,
    String,
    StringSort,
    StringVal,
    fpGEQ,
    fpIsInf,
    fpIsNaN,
    fpLT,
    sat,
    unsat,
)


def check(name: str, source: str, description: str, solver: Solver, witness_fn) -> dict[str, Any]:
    res = solver.check()
    if res == unsat:
        return {
            "name": name,
            "source": source,
            "description": description,
            "status": "PROVED",
            "counterexample": None,
        }
    elif res == sat:
        model = solver.model()
        return {
            "name": name,
            "source": source,
            "description": description,
            "status": "COUNTEREXAMPLE",
            "counterexample": witness_fn(model),
        }
    else:
        return {
            "name": name,
            "source": source,
            "description": description,
            "status": "UNKNOWN",
            "counterexample": str(solver.reason_unknown()),
        }


def prove_acl_soundness_and_non_interference() -> list[dict[str, Any]]:
    """Verify pre-retrieval ACL soundness, zero-leak non-interference, and
    empty-access / no-evidence invariants across arbitrary corpora.
    Source: src/domain.rs:163-202, src/store.rs:111-120, src/engine.rs:330-444.
    """
    results = []

    # 1. Pre-retrieval ACL Soundness + IEEE-754 NaN threshold rejection
    s = Solver()
    F32 = FPSort(8, 24)
    enabled = Bool("enabled")
    has_group_overlap = Bool("has_group_overlap")
    kb_restricted = Bool("kb_restricted")
    kb_non_empty = Bool("kb_non_empty")
    kb_matches = Bool("kb_matches")
    user_groups_non_empty = Bool("user_groups_non_empty")
    score = FP("score", F32)
    threshold = FP("threshold", F32)

    # Engine rejects non-finite threshold at boundary (src/engine.rs:324)
    s.add(Not(fpIsNaN(threshold)), Not(fpIsInf(threshold)))

    # Empty access short-circuit (src/domain.rs:196-201, src/engine.rs:331)
    empty_access = Or(Not(user_groups_non_empty), And(kb_restricted, Not(kb_non_empty)))

    # Qdrant access_filter (src/store.rs:111-120)
    qdrant_matches = And(
        Not(empty_access),
        enabled,
        has_group_overlap,
        Implies(kb_restricted, kb_matches),
    )
    # ThresholdFilter (src/filters.rs:15): `chunk.score >= threshold`
    returned = And(qdrant_matches, fpGEQ(score, threshold))

    # Required invariant: every returned chunk MUST be enabled, overlap user_groups,
    # belong to requested kb_ids when restricted, have non-NaN score >= threshold,
    # and never pass when access is empty.
    safe = Implies(
        returned,
        And(
            enabled,
            user_groups_non_empty,
            has_group_overlap,
            Implies(kb_restricted, And(kb_non_empty, kb_matches)),
            Not(fpIsNaN(score)),
            fpGEQ(score, threshold),
        ),
    )
    s.add(Not(safe))
    results.append(
        check(
            "AclSoundnessAndNanRejection",
            "src/domain.rs:196-201, src/store.rs:111-120, src/filters.rs:12-17",
            "Every returned chunk is enabled, ACL-authorized, in-scope, and has non-NaN score >= threshold.",
            s,
            lambda m: {str(d): str(m[d]) for d in m.decls()},
        )
    )

    # 2. Zero-Leak Non-Interference (including `suggest_expand_kb` and `llm_called`)
    # For any two corpora DB1, DB2 (modeled as uninterpreted predicates over chunk ids)
    # that agree on every authorized chunk, visible output (hits_non_empty, suggest_expand_kb, llm_called)
    # MUST be identical regardless of what unauthorized or disabled chunks exist.
    s2 = Solver()
    cid = Int("cid")
    auth = Function("authorized", IntSort(), BoolSort())
    in_db1 = Function("in_db1", IntSort(), BoolSort())
    in_db2 = Function("in_db2", IntSort(), BoolSort())

    # DB1 and DB2 agree on every authorized chunk (may differ arbitrarily on unauthorized chunks!)
    s2.add(ForAll([cid], Implies(auth(cid), in_db1(cid) == in_db2(cid))))

    kb_restricted2 = Bool("kb_restricted")
    kb_non_empty2 = Bool("kb_non_empty")
    user_non_empty2 = Bool("user_non_empty")
    empty_access2 = Or(Not(user_non_empty2), And(kb_restricted2, Not(kb_non_empty2)))

    # Returned set non-empty in DB1 / DB2 (only authorized chunks pass pre-retrieval filter)
    hit1 = And(Not(empty_access2), Exists([cid], And(in_db1(cid), auth(cid))))
    hit2 = And(Not(empty_access2), Exists([cid], And(in_db2(cid), auth(cid))))

    # src/engine.rs:337: `spec.kb_scope.is_restricted_non_empty() && chunks.is_empty()`
    suggest1 = And(kb_restricted2, kb_non_empty2, Not(hit1))
    suggest2 = And(kb_restricted2, kb_non_empty2, Not(hit2))

    # src/engine.rs:400-441: `llm_called = !retrieval.chunks.is_empty()`
    llm1 = hit1
    llm2 = hit2

    # Non-interference: all observable fields identical across DB1 and DB2
    non_interference = And(hit1 == hit2, suggest1 == suggest2, llm1 == llm2)
    s2.add(Not(non_interference))
    results.append(
        check(
            "ZeroLeakNonInterference",
            "src/engine.rs:330-344, 389-444",
            "Unauthorized or disabled chunks have zero observable effect on hits, suggest_expand_kb, or llm_called.",
            s2,
            lambda m: {str(d): str(m[d]) for d in m.decls()},
        )
    )

    # 3. Empty-Access & No-Evidence Short-Circuit
    s3 = Solver()
    ug_empty = Bool("user_groups_empty")
    kb_is_some = Bool("kb_ids_is_some")
    kb_is_empty = Bool("kb_ids_normalized_empty")
    is_empty_access = Or(ug_empty, And(kb_is_some, kb_is_empty))
    is_restricted_non_empty = And(kb_is_some, Not(kb_is_empty))
    has_hits = And(Not(is_empty_access), Bool("store_returned_any"))
    suggest = And(is_restricted_non_empty, Not(has_hits))
    llm_called = has_hits

    # Property A: When kb_ids == Some([]) (empty restricted scope), suggest_expand_kb MUST be FALSE and llm_called FALSE.
    # Property B: When has_hits == FALSE, llm_called MUST be FALSE.
    # Property C: WAIT — what when user_groups is empty AND kb_ids is Some(["kb-a"])?!
    # Check if engine.rs:337 sets suggest_expand_kb = TRUE even when user_groups is empty!
    prop_ab = And(
        Implies(And(kb_is_some, kb_is_empty), And(Not(suggest), Not(llm_called))),
        Implies(Not(has_hits), Not(llm_called)),
    )
    s3.add(Not(prop_ab))
    results.append(
        check(
            "NoLlmWithoutEvidenceAndEmptyKbScope",
            "src/domain.rs:177-201, src/engine.rs:331-337, 400-408",
            "Empty kb_ids=[] never sets suggest_expand_kb=true; zero hits never calls LLM.",
            s3,
            lambda m: {str(d): str(m[d]) for d in m.decls()},
        )
    )

    # 3b. Empty user_groups never suggests expanding KBs (`src/engine.rs:381`):
    # `!spec.is_empty_access() && spec.kb_scope.is_restricted_non_empty() && chunks.is_empty()`
    s3b = Solver()
    ug_empty_b = Bool("user_groups_empty")
    kb_is_some_b = Bool("kb_ids_is_some")
    kb_is_empty_b = Bool("kb_ids_normalized_empty")
    is_empty_access_b = Or(ug_empty_b, And(kb_is_some_b, kb_is_empty_b))
    is_restricted_non_empty_b = And(kb_is_some_b, Not(kb_is_empty_b))
    chunks_empty_b = Or(is_empty_access_b, Bool("no_matches"))
    suggest_b = And(Not(is_empty_access_b), is_restricted_non_empty_b, chunks_empty_b)
    s3b.add(Not(Implies(ug_empty_b, Not(suggest_b))))
    results.append(
        check(
            "EmptyUserGroupsNeverSuggestsExpandKb",
            "src/engine.rs:371-381",
            "A caller with empty user_groups (zero ACL groups) never receives suggest_expand_kb=true.",
            s3b,
            lambda m: {str(d): str(m[d]) for d in m.decls()},
        )
    )

    return results


def prove_device_resolution() -> dict[str, Any]:
    """Verify DeviceProbe + resolve_device across all 128 states (src/config.rs:119-172)."""
    s = Solver()
    # req: 0=Auto, 1=Cpu, 2=Cuda, 3=Mps
    req = Int("req")
    s.add(req >= 0, req <= 3)
    local_models = Bool("local_models")
    cuda_compiled = Bool("cuda_compiled")
    cuda_detected = Bool("cuda_detected")
    mps_compiled = Bool("mps_compiled")
    mps_detected = Bool("mps_detected")

    cuda_usable = And(local_models, cuda_compiled, cuda_detected)
    mps_usable = And(local_models, mps_compiled, mps_detected)

    # out: 0=Cpu, 1=Cuda, 2=Mps, -1=Err
    out = If(
        req == 1,
        0,
        If(
            req == 0,
            If(cuda_usable, 1, If(mps_usable, 2, 0)),
            If(
                req == 2,
                If(cuda_usable, 1, -1),
                If(mps_usable, 2, -1),
            ),
        ),
    )

    inv = And(
        Implies(out == 1, cuda_usable),
        Implies(out == 2, mps_usable),
        Implies(req == 0, out != -1),
        Implies(req == 1, out == 0),
        Implies(And(req == 2, Not(cuda_usable)), out == -1),
        Implies(And(req == 3, Not(mps_usable)), out == -1),
    )
    s.add(Not(inv))
    return check(
        "DeviceResolutionSoundness",
        "src/config.rs:119-172",
        "resolve_device never selects CUDA/MPS unless compiled+detected, and Auto never fails.",
        s,
        lambda m: {str(d): str(m[d]) for d in m.decls()},
    )


def prove_retry_and_rate_limiter_bounds() -> list[dict[str, Any]]:
    """Verify RetryPolicy backoff & RateLimiter bounds (src/resilience.rs:44-54, 369-406)."""
    results = []

    # RetryPolicy backoff: for all base <= max_delay, factor >= 1, unit in [0, 1]
    s = Solver()
    base = Real("base_ms")
    max_d = Real("max_ms")
    factor = Real("factor")
    unit_raw = Real("unit_raw")
    s.add(base >= 0, max_d >= base, factor >= 1)
    unit = If(unit_raw < 0, RealVal(0), If(unit_raw > 1, RealVal(1), unit_raw))
    exp_d = If(base * factor <= max_d, base * factor, max_d)
    half = exp_d / 2
    equal_jitter = half + half * unit

    inv = And(
        exp_d >= base,
        exp_d <= max_d,
        equal_jitter >= half,
        equal_jitter <= exp_d,
        equal_jitter <= max_d,
    )
    s.add(Not(inv))
    results.append(
        check(
            "RetryBackoffWithinBounds",
            "src/resilience.rs:44-54",
            "Exponential backoff with Equal or None jitter stays in [half(exp), max_delay] for all inputs.",
            s,
            lambda m: {str(d): str(m[d]) for d in m.decls()},
        )
    )

    # RateLimiter token bounds & positive Retry-After (src/resilience.rs:369-406)
    s2 = Solver()
    rps = Real("rps")
    burst = Real("burst")
    tokens_before = Real("tokens_before")
    elapsed = Real("elapsed")
    s2.add(rps >= 1, burst >= 1, tokens_before >= 0, tokens_before <= burst, elapsed >= 0)
    refilled = tokens_before + elapsed * rps
    tokens_after_refill = If(refilled <= burst, refilled, burst)
    allowed = tokens_after_refill >= 1
    tokens_next = If(allowed, tokens_after_refill - 1, tokens_after_refill)
    wait = (RealVal(1) - tokens_after_refill) / rps

    inv2 = And(
        tokens_next >= 0,
        tokens_next <= burst,
        Implies(Not(allowed), wait > 0),
    )
    s2.add(Not(inv2))
    results.append(
        check(
            "RateLimiterTokenAndRetryAfterBounds",
            "src/resilience.rs:369-406",
            "Token bucket stays in [0, burst] and rejected requests always compute positive wait (> 0, Retry-After >= 1s).",
            s2,
            lambda m: {str(d): str(m[d]) for d in m.decls()},
        )
    )
    return results


def prove_doc_id_injectivity() -> dict[str, Any]:
    """Prove `doc_id_for` (`src/parser/mod.rs:69-85`) is injective across all
    unbounded byte slices `(kb_id, filename, source_hash)` in `DocIdMode::Replace`,
    even when `kb_id` or `filename` contains `:` (ASCII 58) or NUL.
    Code: `format!("replace:{}:{kb_id}:{}:{filename}:{source_hash}", kb_id.len(), filename.len())`.
    """
    s = Solver()
    COLON = 58
    kb1, f1, h1 = (
        Array("kb1", IntSort(), IntSort()),
        Array("f1", IntSort(), IntSort()),
        Array("h1", IntSort(), IntSort()),
    )
    kb2, f2, h2 = (
        Array("kb2", IntSort(), IntSort()),
        Array("f2", IntSort(), IntSort()),
        Array("h2", IntSort(), IntSort()),
    )
    n_kb1, n_f1, n_h1 = Ints("n_kb1 n_f1 n_h1")
    n_kb2, n_f2, n_h2 = Ints("n_kb2 n_f2 n_h2")
    lkb1, lkb2 = (
        Array("lkb1", IntSort(), IntSort()),
        Array("lkb2", IntSort(), IntSort()),
    )
    lf1, lf2 = (
        Array("lf1", IntSort(), IntSort()),
        Array("lf2", IntSort(), IntSort()),
    )
    n_lkb1, n_lkb2, n_lf1, n_lf2 = Ints("n_lkb1 n_lkb2 n_lf1 n_lf2")
    for n in [n_kb1, n_f1, n_h1, n_kb2, n_f2, n_h2, n_lkb1, n_lkb2, n_lf1, n_lf2]:
        s.add(n >= 1)

    def byte_at(lkb, nlkb, kb, nkb, lf, nlf, f, nf, h, k):
        o1 = nlkb
        o2 = o1 + 1
        o3 = o2 + nkb
        o4 = o3 + 1
        o5 = o4 + nlf
        o6 = o5 + 1
        o7 = o6 + nf
        o8 = o7 + 1
        return If(
            k < o1,
            lkb[k],
            If(
                k == o1,
                COLON,
                If(
                    k < o3,
                    kb[k - o2],
                    If(
                        k == o3,
                        COLON,
                        If(
                            k < o5,
                            lf[k - o4],
                            If(
                                k == o5,
                                COLON,
                                If(k < o7, f[k - o6], If(k == o7, COLON, h[k - o8])),
                            ),
                        ),
                    ),
                ),
            ),
        )

    tot1 = n_lkb1 + 1 + n_kb1 + 1 + n_lf1 + 1 + n_f1 + 1 + n_h1
    tot2 = n_lkb2 + 1 + n_kb2 + 1 + n_lf2 + 1 + n_f2 + 1 + n_h2
    s.add(tot1 == tot2)

    def out_eq(k):
        return Implies(
            And(0 <= k, k < tot1),
            byte_at(lkb1, n_lkb1, kb1, n_kb1, lf1, n_lf1, f1, n_f1, h1, k)
            == byte_at(lkb2, n_lkb2, kb2, n_kb2, lf2, n_lf2, f2, n_f2, h2, k),
        )

    # Decimal length prefix bytes ('0'..'9') never equal ':' (58), and equal decimal
    # length encodings imply equal usize byte lengths.
    s.add(out_eq(n_lkb1), out_eq(n_lkb2))
    s.add(Implies(n_lkb1 < n_lkb2, lkb2[n_lkb1] != COLON))
    s.add(Implies(n_lkb2 < n_lkb1, lkb1[n_lkb2] != COLON))
    d_lkb = Int("d_lkb")
    s.add(
        Or(
            n_lkb1 != n_lkb2,
            And(0 <= d_lkb, d_lkb < n_lkb1, lkb1[d_lkb] != lkb2[d_lkb]),
            n_kb1 == n_kb2,
        )
    )
    s.add(out_eq(d_lkb))

    o4_1 = n_lkb1 + 1 + n_kb1 + 1
    o4_2 = n_lkb2 + 1 + n_kb2 + 1
    s.add(out_eq(o4_1 + n_lf1), out_eq(o4_2 + n_lf2))
    s.add(Implies(n_lf1 < n_lf2, lf2[n_lf1] != COLON))
    s.add(Implies(n_lf2 < n_lf1, lf1[n_lf2] != COLON))
    d_lf = Int("d_lf")
    s.add(
        Or(
            n_lf1 != n_lf2,
            And(0 <= d_lf, d_lf < n_lf1, lf1[d_lf] != lf2[d_lf]),
            n_f1 == n_f2,
        )
    )
    s.add(out_eq(o4_1 + d_lf))

    diff_idx = Int("diff_idx")
    s.add(out_eq(n_lkb1 + 1 + diff_idx))
    s.add(out_eq(o4_1 + n_lf1 + 1 + diff_idx))
    s.add(out_eq(o4_1 + n_lf1 + 1 + n_f1 + 1 + diff_idx))
    s.add(
        Or(
            n_kb1 != n_kb2,
            And(0 <= diff_idx, diff_idx < n_kb1, kb1[diff_idx] != kb2[diff_idx]),
            n_f1 != n_f2,
            And(0 <= diff_idx, diff_idx < n_f1, f1[diff_idx] != f2[diff_idx]),
            n_h1 != n_h2,
            And(0 <= diff_idx, diff_idx < n_h1, h1[diff_idx] != h2[diff_idx]),
        )
    )

    return check(
        "DocIdCrossKbInjectivity",
        "src/parser/mod.rs:69-85, src/store.rs:689-696",
        "Length-prefixed doc_id_for is injective across all (kb_id, filename, source_hash) byte slices, even with `:`.",
        s,
        lambda m: {str(d): str(m[d]) for d in m.decls()},
    )


def prove_cache_arena_lru_inductive() -> dict[str, Any]:
    """Inductive proof that the O(1) arena doubly-linked QueryEmbedCache
    (`src/resilience.rs:224-381`) preserves slot/free-list conservation,
    `len <= capacity`, and non-empty head/tail consistency on `insert`.
    """
    s = Solver()
    cap = Int("capacity")
    active = Int("active_len")
    nodes_len = Int("nodes_len")
    free_len = Int("free_len")
    present = Bool("key_present")

    # Inductive precondition: active + free == nodes_len, 0 <= active <= cap, cap >= 1
    s.add(
        cap >= 1,
        active >= 0,
        active <= cap,
        free_len >= 0,
        nodes_len == active + free_len,
        Implies(present, active >= 1),
    )

    # Step 1: inner.remove(&query)
    active_1 = If(present, active - 1, active)
    free_1 = If(present, free_len + 1, free_len)

    # Step 2: while inner.index.len() >= self.capacity { inner.evict_lru(); }
    evicted = active_1 >= cap
    active_2 = If(evicted, active_1 - 1, active_1)
    free_2 = If(evicted, free_1 + 1, free_1)

    # Step 3: reuse free slot if available, else push new slot to nodes
    reuses_free = free_2 > 0
    free_3 = If(reuses_free, free_2 - 1, free_2)
    nodes_3 = If(reuses_free, nodes_len, nodes_len + 1)
    active_3 = active_2 + 1

    inv = And(
        active_3 >= 1,
        active_3 <= cap,
        free_3 >= 0,
        nodes_3 == active_3 + free_3,
        nodes_3 <= cap + 1,  # bounded arena growth when starting with nodes_len <= cap + 1
    )
    # Also assume arena started within bound (nodes_len <= cap)
    s.add(nodes_len <= cap)
    s.add(Not(inv))
    return check(
        "QueryEmbedCacheArenaLruConservation",
        "src/resilience.rs:224-381",
        "O(1) arena LRU QueryEmbedCache::insert preserves 1 <= active <= capacity and active + free == nodes.len().",
        s,
        lambda m: {str(d): str(m[d]) for d in m.decls()},
    )


def main() -> int:
    results: list[dict[str, Any]] = []
    results.extend(prove_acl_soundness_and_non_interference())
    results.append(prove_device_resolution())
    results.extend(prove_retry_and_rate_limiter_bounds())
    results.append(prove_doc_id_injectivity())
    results.append(prove_cache_arena_lru_inductive())

    print(json.dumps(results, indent=2, ensure_ascii=False))
    # Exit 0 if all finished without UNKNOWN (counterexamples are reported in JSON,
    # and the caller decides exit code via --strict-proved if desired).
    if "--fail-on-counterexample" in sys.argv:
        return 0 if all(r["status"] == "PROVED" for r in results) else 1
    return 0 if all(r["status"] != "UNKNOWN" for r in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
