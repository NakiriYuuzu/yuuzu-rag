export const title = "CircuitBreaker concurrency statechart (src/resilience.rs)";

export const state = (v) => {
  const inFlight = Object.values(v.pc).filter((s) => s === "InFlight").length;
  const probes = Object.keys(v.pc).filter(
    (c) => v.pc[c] === "InFlight" && v.admitted_as_probe[c],
  ).length;
  if (v.closed_during_open) return "Closed (bypassed Open cooldown)";
  if (probes > 1) return `HalfOpen (${probes} concurrent probes!)`;
  if (v.foreign_probe_cleared) return "HalfOpen (probe cleared by stale caller)";
  if (v.phase === "Closed") {
    return `Closed (fails=${v.consecutive_failures}, active=${inFlight > 0 ? "yes" : "no"})`;
  }
  if (v.phase === "Open") {
    return v.cooldown_elapsed ? "Open (cooldown elapsed)" : "Open (cooling down)";
  }
  return v.probe_in_flight ? "HalfOpen (probe in flight)" : "HalfOpen (probe idle)";
};

export const step = (action) => {
  switch (action) {
    case "AcquireClosed":
      return "request admitted while Closed";
    case "AcquireHalfOpenFromOpen":
      return "first probe starts after cooldown";
    case "AcquireHalfOpenIdle":
      return "probe admitted while HalfOpen idle";
    case "CooldownElapses":
      return "cooldown expires";
    case "FinishOk":
      return "call succeeds";
    case "FinishCircuitFailure":
      return "call fails (5xx / 429 / transport)";
    case "FinishClientErrorOrCancel":
      return "call returns 4xx or is cancelled";
    default:
      return action;
  }
};

export const group = (v) => {
  if (v.closed_during_open || v.foreign_probe_cleared) return "broken";
  if (v.phase === "Closed") return "closed";
  if (v.phase === "Open") return "open";
  return "halfopen";
};

export const colors = {
  closed: "teal",
  open: "orange",
  halfopen: "blue",
  broken: "pink",
};
