export const title = "DocumentLifecycle concurrent writes (src/engine.rs & src/store.rs)";

export const state = (v) => {
  const c1 = v.c1.present ? `${v.c1.doc}:${v.c1.enabled ? "on" : "off"}` : "gone";
  const c2 = v.c2.present ? `${v.c2.doc}:${v.c2.enabled ? "on" : "off"}` : "gone";
  if (v.pc_ingest === "Failed" && v.c1.present && v.c2.present && v.c1.doc !== v.c2.doc) {
    return `Torn store after failed ingest (c1=${c1}, c2=${c2})`;
  }
  if (
    v.pc_ingest === "Done" &&
    v.pc_delete === "Done" &&
    !v.delete_held_lock &&
    v.c1.present !== v.c2.present
  ) {
    return `Half-deleted doc after unlocked delete (c1=${c1}, c2=${c2})`;
  }
  return `lock=${v.lock_owner} | c1=${c1} | c2=${c2}`;
};

export const step = (action) => {
  switch (action) {
    case "IngestAcquire":
      return "ingest locks (kb, filename)";
    case "IngestBatch1":
      return "ingest writes batch 1 (chunk 1)";
    case "IngestBatch2":
      return "ingest writes batch 2 (chunk 2)";
    case "IngestBatch2Fail":
      return "batch 2 fails (503) and releases lock";
    case "IngestReconcileDone":
      return "reconcile deletes stale chunks and unlocks";
    case "PatchCPreRead":
      return "content PATCH reads chunk 1";
    case "PatchCLockReload":
      return "content PATCH locks and reloads chunk 1";
    case "PatchCUpsert":
      return "content PATCH upserts and unlocks";
    case "PatchMPreRead":
      return "meta PATCH reads chunk 1";
    case "PatchMLockReload":
      return "meta PATCH locks and reloads chunk 1";
    case "PatchMSetPayload":
      return "meta PATCH disables chunk 1 and unlocks";
    case "DeleteListFilenames":
      return "DELETE scans doc filenames (unlocked)";
    case "DeleteAcquireLocks":
      return "DELETE acquires discovered locks";
    case "DeleteExecute":
      return "DELETE wipes matching doc_id points";
    case "AllDone":
      return "all operations settled";
    default:
      return action;
  }
};

export const group = (v) => {
  if (v.pc_ingest === "Failed") return "failed";
  if (v.lock_owner === "None") return "unlocked";
  return "locked";
};

export const colors = {
  unlocked: "teal",
  locked: "blue",
  failed: "orange",
};
