---- MODULE DocumentLifecycle ----
EXTENDS Naturals

\* Faithful model of concurrent document mutation in `src/engine.rs` and `src/store.rs`:
\*   - Two-level lock hierarchy:
\*       Level 1: `doc_locks` (keyed by `doc_id`: "d1" | "d2")
\*       Level 2: `filename_locks` (keyed by `(kb, file)`)
\*   - `ingest_document_with_permit`: acquires `doc_lock(d2)` -> `filename_lock(kb, file)`,
\*     stages multi-batch new documents with `enabled = FALSE`, writes batches in concurrent
\*     waves, atomically flips `enabled = TRUE` via `set_document_enabled`, reconciles stale
\*     `d1` points, and rolls back `d2` (best-effort `delete_document(d2)`) on failure.
\*   - `patch_chunk`: acquires `filename_lock(kb, file)` only, reloads chunk, updates.
\*   - `delete_document(TargetDeleteDoc)`: acquires `doc_lock(TargetDeleteDoc)` FIRST,
\*     lists filenames for `TargetDeleteDoc`, acquires `filename_locks`, then deletes.
\*
\* Distinct document versions `d1` and `d2` have disjoint `chunk_id`s (`uuid5(kb, doc_id, idx)`),
\* so `d1` points (`d1_c1`, `d1_c2`) and `d2` points (`d2_c1`, `d2_c2`) occupy separate slots.

CONSTANTS TargetDeleteDoc  \* "d1" or "d2"

VARIABLES
    \* Separate point slots for v1 (`d1`) and v2 (`d2`), each [present, content, enabled]
    d1_c1, d1_c2,
    d2_c1, d2_c2,
    \* Level 1 lock per doc_id: [{"d1", "d2"} -> {"None", "Ingest", "Delete"}]
    doc_lock,
    \* Level 2 lock for (kb, file): "None" | "Ingest" | "PatchC" | "PatchM" | "Delete"
    file_lock,
    \* Actor program counters
    pc_ingest,      \* "Idle" | "DocLocked" | "Locked" | "WroteB1" | "WroteB2Only" | "WroteBoth" | "Published" | "RollingBack" | "Done" | "Failed"
    pc_patchc,      \* "Idle" | "PreRead" | "Locked" | "Done" | "NotFound"
    pc_patchm,      \* "Idle" | "PreRead" | "Locked" | "Done" | "NotFound"
    pc_delete,      \* "Idle" | "DocLocked" | "Listed" | "Locked" | "Done"
    \* Local state captured by actors
    patchc_snap,    \* enabled captured on d1_c1 at reload
    delete_saw_key, \* whether `list_document_filenames(TargetDeleteDoc)` found `(kb, file)`
    delete_held_file_lock,
    \* Ghost history flags
    patchm_committed_d1,
    delete_committed_doc,
    rollback_succeeded

vars == <<
    d1_c1, d1_c2, d2_c1, d2_c2,
    doc_lock, file_lock,
    pc_ingest, pc_patchc, pc_patchm, pc_delete,
    patchc_snap, delete_saw_key, delete_held_file_lock,
    patchm_committed_d1, delete_committed_doc, rollback_succeeded
>>

Absent == [present |-> FALSE, content |-> "v1", enabled |-> FALSE]

Init ==
    /\ d1_c1 = [present |-> TRUE, content |-> "v1", enabled |-> TRUE]
    /\ d1_c2 = [present |-> TRUE, content |-> "v1", enabled |-> TRUE]
    /\ d2_c1 = Absent
    /\ d2_c2 = Absent
    /\ doc_lock = [d \in {"d1", "d2"} |-> "None"]
    /\ file_lock = "None"
    /\ pc_ingest = "Idle"
    /\ pc_patchc = "Idle"
    /\ pc_patchm = "Idle"
    /\ pc_delete = "Idle"
    /\ patchc_snap = FALSE
    /\ delete_saw_key = FALSE
    /\ delete_held_file_lock = FALSE
    /\ patchm_committed_d1 = FALSE
    /\ delete_committed_doc = "none"
    /\ rollback_succeeded = FALSE

\* --- Actor 1: IngestReplace (v2 = doc "d2", multi-batch staged with enabled = FALSE) ---

\* Level 1: acquire `doc_lock("d2")`
IngestAcquireDocLock ==
    /\ pc_ingest = "Idle"
    /\ doc_lock["d2"] = "None"
    /\ doc_lock' = [doc_lock EXCEPT !["d2"] = "Ingest"]
    /\ pc_ingest' = "DocLocked"
    /\ UNCHANGED <<d1_c1, d1_c2, d2_c1, d2_c2, file_lock, pc_patchc, pc_patchm, pc_delete,
                   patchc_snap, delete_saw_key, delete_held_file_lock,
                   patchm_committed_d1, delete_committed_doc, rollback_succeeded>>

\* Level 2: acquire `filename_lock(kb, file)`
IngestAcquireFileLock ==
    /\ pc_ingest = "DocLocked"
    /\ file_lock = "None"
    /\ file_lock' = "Ingest"
    /\ pc_ingest' = "Locked"
    /\ UNCHANGED <<d1_c1, d1_c2, d2_c1, d2_c2, doc_lock, pc_patchc, pc_patchm, pc_delete,
                   patchc_snap, delete_saw_key, delete_held_file_lock,
                   patchm_committed_d1, delete_committed_doc, rollback_succeeded>>

\* Concurrent wave upserts write staged chunks (`enabled = FALSE`) in either order
IngestBatch1 ==
    /\ pc_ingest \in {"Locked", "WroteB2Only"}
    /\ d2_c1' = [present |-> TRUE, content |-> "v2", enabled |-> FALSE]
    /\ pc_ingest' = IF pc_ingest = "Locked" THEN "WroteB1" ELSE "WroteBoth"
    /\ UNCHANGED <<d1_c1, d1_c2, d2_c2, doc_lock, file_lock, pc_patchc, pc_patchm, pc_delete,
                   patchc_snap, delete_saw_key, delete_held_file_lock,
                   patchm_committed_d1, delete_committed_doc, rollback_succeeded>>

IngestBatch2 ==
    /\ pc_ingest \in {"Locked", "WroteB1"}
    /\ d2_c2' = [present |-> TRUE, content |-> "v2", enabled |-> FALSE]
    /\ pc_ingest' = IF pc_ingest = "Locked" THEN "WroteB2Only" ELSE "WroteBoth"
    /\ UNCHANGED <<d1_c1, d1_c2, d2_c1, doc_lock, file_lock, pc_patchc, pc_patchm, pc_delete,
                   patchc_snap, delete_saw_key, delete_held_file_lock,
                   patchm_committed_d1, delete_committed_doc, rollback_succeeded>>

\* Mid-wave failure enters compensating rollback while STILL holding both locks
IngestWaveFail ==
    /\ pc_ingest \in {"WroteB1", "WroteB2Only"}
    /\ pc_ingest' = "RollingBack"
    /\ UNCHANGED <<d1_c1, d1_c2, d2_c1, d2_c2, doc_lock, file_lock, pc_patchc, pc_patchm, pc_delete,
                   patchc_snap, delete_saw_key, delete_held_file_lock,
                   patchm_committed_d1, delete_committed_doc, rollback_succeeded>>

\* Rollback succeeds: deletes partial d2 points and releases both locks
IngestRollbackOk ==
    /\ pc_ingest = "RollingBack"
    /\ d2_c1' = Absent
    /\ d2_c2' = Absent
    /\ rollback_succeeded' = TRUE
    /\ pc_ingest' = "Failed"
    /\ file_lock' = "None"
    /\ doc_lock' = [doc_lock EXCEPT !["d2"] = "None"]
    /\ UNCHANGED <<d1_c1, d1_c2, pc_patchc, pc_patchm, pc_delete,
                   patchc_snap, delete_saw_key, delete_held_file_lock,
                   patchm_committed_d1, delete_committed_doc>>

\* Rollback RPC itself fails (Qdrant unreachable): partial d2 points stay disabled (`enabled = FALSE`)
IngestRollbackFail ==
    /\ pc_ingest = "RollingBack"
    /\ rollback_succeeded' = FALSE
    /\ pc_ingest' = "Failed"
    /\ file_lock' = "None"
    /\ doc_lock' = [doc_lock EXCEPT !["d2"] = "None"]
    /\ UNCHANGED <<d1_c1, d1_c2, d2_c1, d2_c2, pc_patchc, pc_patchm, pc_delete,
                   patchc_snap, delete_saw_key, delete_held_file_lock,
                   patchm_committed_d1, delete_committed_doc>>

\* Atomic publish: `set_document_enabled("d2", true)` flips both staged batches live together
IngestPublish ==
    /\ pc_ingest = "WroteBoth"
    /\ d2_c1' = IF d2_c1.present THEN [d2_c1 EXCEPT !.enabled = TRUE] ELSE d2_c1
    /\ d2_c2' = IF d2_c2.present THEN [d2_c2 EXCEPT !.enabled = TRUE] ELSE d2_c2
    /\ pc_ingest' = "Published"
    /\ UNCHANGED <<d1_c1, d1_c2, doc_lock, file_lock, pc_patchc, pc_patchm, pc_delete,
                   patchc_snap, delete_saw_key, delete_held_file_lock,
                   patchm_committed_d1, delete_committed_doc, rollback_succeeded>>

\* Reconcile: `delete_stale_filename_chunks` removes old `d1` points, then release both locks
IngestReconcileDone ==
    /\ pc_ingest = "Published"
    /\ d1_c1' = Absent
    /\ d1_c2' = Absent
    /\ pc_ingest' = "Done"
    /\ file_lock' = "None"
    /\ doc_lock' = [doc_lock EXCEPT !["d2"] = "None"]
    /\ UNCHANGED <<d2_c1, d2_c2, pc_patchc, pc_patchm, pc_delete,
                   patchc_snap, delete_saw_key, delete_held_file_lock,
                   patchm_committed_d1, delete_committed_doc, rollback_succeeded>>

\* --- Actor 2: PatchContent on v1 chunk 1 (`d1_c1`, Level 2 lock only) ---

PatchCPreRead ==
    /\ pc_patchc = "Idle"
    /\ IF d1_c1.present THEN pc_patchc' = "PreRead" ELSE pc_patchc' = "NotFound"
    /\ UNCHANGED <<d1_c1, d1_c2, d2_c1, d2_c2, doc_lock, file_lock, pc_ingest, pc_patchm, pc_delete,
                   patchc_snap, delete_saw_key, delete_held_file_lock,
                   patchm_committed_d1, delete_committed_doc, rollback_succeeded>>

PatchCLockReload ==
    /\ pc_patchc = "PreRead"
    /\ file_lock = "None"
    /\ IF d1_c1.present THEN
           /\ file_lock' = "PatchC"
           /\ pc_patchc' = "Locked"
           /\ patchc_snap' = d1_c1.enabled
       ELSE
           /\ file_lock' = "None"
           /\ pc_patchc' = "NotFound"
           /\ UNCHANGED patchc_snap
    /\ UNCHANGED <<d1_c1, d1_c2, d2_c1, d2_c2, doc_lock, pc_ingest, pc_patchm, pc_delete,
                   delete_saw_key, delete_held_file_lock,
                   patchm_committed_d1, delete_committed_doc, rollback_succeeded>>

PatchCUpsert ==
    /\ pc_patchc = "Locked"
    /\ d1_c1' = [present |-> TRUE, content |-> "edited", enabled |-> patchc_snap]
    /\ pc_patchc' = "Done"
    /\ file_lock' = "None"
    /\ UNCHANGED <<d1_c2, d2_c1, d2_c2, doc_lock, pc_ingest, pc_patchm, pc_delete,
                   patchc_snap, delete_saw_key, delete_held_file_lock,
                   patchm_committed_d1, delete_committed_doc, rollback_succeeded>>

\* --- Actor 3: PatchMeta (disable `d1_c1`, Level 2 lock only) ---

PatchMPreRead ==
    /\ pc_patchm = "Idle"
    /\ IF d1_c1.present THEN pc_patchm' = "PreRead" ELSE pc_patchm' = "NotFound"
    /\ UNCHANGED <<d1_c1, d1_c2, d2_c1, d2_c2, doc_lock, file_lock, pc_ingest, pc_patchc, pc_delete,
                   patchc_snap, delete_saw_key, delete_held_file_lock,
                   patchm_committed_d1, delete_committed_doc, rollback_succeeded>>

PatchMLockReload ==
    /\ pc_patchm = "PreRead"
    /\ file_lock = "None"
    /\ IF d1_c1.present THEN
           /\ file_lock' = "PatchM"
           /\ pc_patchm' = "Locked"
       ELSE
           /\ file_lock' = "None"
           /\ pc_patchm' = "NotFound"
    /\ UNCHANGED <<d1_c1, d1_c2, d2_c1, d2_c2, doc_lock, pc_ingest, pc_patchc, pc_delete,
                   patchc_snap, delete_saw_key, delete_held_file_lock,
                   patchm_committed_d1, delete_committed_doc, rollback_succeeded>>

PatchMSetPayload ==
    /\ pc_patchm = "Locked"
    /\ d1_c1' = [d1_c1 EXCEPT !.enabled = FALSE]
    /\ patchm_committed_d1' = TRUE
    /\ pc_patchm' = "Done"
    /\ file_lock' = "None"
    /\ UNCHANGED <<d1_c2, d2_c1, d2_c2, doc_lock, pc_ingest, pc_patchc, pc_delete,
                   patchc_snap, delete_saw_key, delete_held_file_lock,
                   delete_committed_doc, rollback_succeeded>>

\* --- Actor 4: DeleteDocument(TargetDeleteDoc) (Level 1 doc_lock -> list -> Level 2 file_lock -> delete) ---

DeleteAcquireDocLock ==
    /\ pc_delete = "Idle"
    /\ doc_lock[TargetDeleteDoc] = "None"
    /\ doc_lock' = [doc_lock EXCEPT ![TargetDeleteDoc] = "Delete"]
    /\ pc_delete' = "DocLocked"
    /\ UNCHANGED <<d1_c1, d1_c2, d2_c1, d2_c2, file_lock, pc_ingest, pc_patchc, pc_patchm,
                   patchc_snap, delete_saw_key, delete_held_file_lock,
                   patchm_committed_d1, delete_committed_doc, rollback_succeeded>>

DeleteListFilenames ==
    /\ pc_delete = "DocLocked"
    /\ delete_saw_key' =
           IF TargetDeleteDoc = "d1" THEN (d1_c1.present \/ d1_c2.present)
           ELSE (d2_c1.present \/ d2_c2.present)
    /\ pc_delete' = "Listed"
    /\ UNCHANGED <<d1_c1, d1_c2, d2_c1, d2_c2, doc_lock, file_lock, pc_ingest, pc_patchc, pc_patchm,
                   patchc_snap, delete_held_file_lock,
                   patchm_committed_d1, delete_committed_doc, rollback_succeeded>>

DeleteAcquireFileLocks ==
    /\ pc_delete = "Listed"
    /\ IF delete_saw_key THEN
           /\ file_lock = "None"
           /\ file_lock' = "Delete"
           /\ delete_held_file_lock' = TRUE
           /\ pc_delete' = "Locked"
       ELSE
           /\ UNCHANGED file_lock
           /\ delete_held_file_lock' = FALSE
           /\ pc_delete' = "Locked"
    /\ UNCHANGED <<d1_c1, d1_c2, d2_c1, d2_c2, doc_lock, pc_ingest, pc_patchc, pc_patchm,
                   patchc_snap, delete_saw_key,
                   patchm_committed_d1, delete_committed_doc, rollback_succeeded>>

DeleteExecute ==
    /\ pc_delete = "Locked"
    /\ IF TargetDeleteDoc = "d1" THEN
           /\ d1_c1' = Absent
           /\ d1_c2' = Absent
           /\ UNCHANGED <<d2_c1, d2_c2>>
       ELSE
           /\ d2_c1' = Absent
           /\ d2_c2' = Absent
           /\ UNCHANGED <<d1_c1, d1_c2>>
    /\ delete_committed_doc' = TargetDeleteDoc
    /\ file_lock' = IF delete_held_file_lock THEN "None" ELSE file_lock
    /\ doc_lock' = [doc_lock EXCEPT ![TargetDeleteDoc] = "None"]
    /\ pc_delete' = "Done"
    /\ UNCHANGED <<pc_ingest, pc_patchc, pc_patchm, patchc_snap, delete_saw_key,
                   delete_held_file_lock, patchm_committed_d1, rollback_succeeded>>

AllDone ==
    /\ pc_ingest \in {"Done", "Failed"}
    /\ pc_patchc \in {"Done", "NotFound"}
    /\ pc_patchm \in {"Done", "NotFound"}
    /\ pc_delete = "Done"
    /\ UNCHANGED vars

Next ==
    \/ IngestAcquireDocLock \/ IngestAcquireFileLock
    \/ IngestBatch1 \/ IngestBatch2 \/ IngestWaveFail
    \/ IngestRollbackOk \/ IngestRollbackFail
    \/ IngestPublish \/ IngestReconcileDone
    \/ PatchCPreRead \/ PatchCLockReload \/ PatchCUpsert
    \/ PatchMPreRead \/ PatchMLockReload \/ PatchMSetPayload
    \/ DeleteAcquireDocLock \/ DeleteListFilenames \/ DeleteAcquireFileLocks \/ DeleteExecute
    \/ AllDone

Spec == Init /\ [][Next]_vars

\* --- Implicit Invariants ---

\* Invariant 1: Once PatchMeta disables v1 chunk 1, concurrent PatchContent never reverts enabled to TRUE.
NoLostMetaUpdate ==
    (patchm_committed_d1 /\ d1_c1.present) => (d1_c1.enabled = FALSE)

\* Invariant 2: Once Delete(d1) completes, v1 chunks are never resurrected by concurrent PatchContent.
NoZombieChunkForDeletedV1 ==
    (delete_committed_doc = "d1") => (~d1_c1.present /\ ~d1_c2.present)

\* Invariant 3: After a failed multi-batch ingest (503), ZERO enabled v2 chunks are ever visible
\* (even if rollback RPC failed), and when rollback succeeded ZERO v2 chunks remain at all.
NoTornDocumentAfterFailedIngest ==
    (pc_ingest = "Failed") =>
        /\ ~(d2_c1.present /\ d2_c1.enabled)
        /\ ~(d2_c2.present /\ d2_c2.enabled)
        /\ (rollback_succeeded => (~d2_c1.present /\ ~d2_c2.present))

\* Invariant 4: Concurrent Delete(d2) and Ingest(d2) are strictly serialized: once both finish,
\* d2 is either completely present (both chunks) or completely deleted (neither chunk).
NoUnlockedDeleteMidIngest ==
    (pc_ingest = "Done" /\ pc_delete = "Done" /\ TargetDeleteDoc = "d2")
        => (d2_c1.present <=> d2_c2.present)

====
