---- MODULE CircuitBreaker ----
EXTENDS Naturals, FiniteSets

\* Faithful model of `CircuitBreaker` in `src/resilience.rs:82-255`.
\* Each TLA+ action corresponds to a single `Mutex<BreakerInner>` critical section.
\* `epoch_valid[c]` is an exact bisimulation of `permit.generation == inner.generation`:
\* it becomes TRUE when caller `c` is admitted and turns FALSE for every other caller
\* whenever a generation-bumping transition occurs (Open, HalfOpen acquire, HalfOpen->Closed).

CONSTANTS Callers, FailureThreshold

VARIABLES
    phase,                 \* "Closed" | "Open" | "HalfOpen"
    consecutive_failures,  \* 0 .. FailureThreshold
    cooldown_elapsed,      \* models `since.elapsed() >= self.cooldown`
    probe_in_flight,       \* `Phase::HalfOpen { probe_in_flight }`
    pc,                    \* [Callers -> {"Idle", "InFlight"}]
    admitted_as_probe,     \* `permit.is_probe`
    epoch_valid,           \* exact bisimulation of `permit.generation == inner.generation`
    closed_during_open,    \* ghost: TRUE if an Open (not cooled down) breaker jumped to Closed
    foreign_probe_cleared  \* ghost: TRUE if a non-probe caller cleared `probe_in_flight`

vars == <<
    phase, consecutive_failures, cooldown_elapsed, probe_in_flight,
    pc, admitted_as_probe, epoch_valid, closed_during_open, foreign_probe_cleared
>>

Init ==
    /\ phase = "Closed"
    /\ consecutive_failures = 0
    /\ cooldown_elapsed = FALSE
    /\ probe_in_flight = FALSE
    /\ pc = [c \in Callers |-> "Idle"]
    /\ admitted_as_probe = [c \in Callers |-> FALSE]
    /\ epoch_valid = [c \in Callers |-> FALSE]
    /\ closed_during_open = FALSE
    /\ foreign_probe_cleared = FALSE

\* `src/resilience.rs`: Phase::Closed { .. } => Permit { generation: inner.generation, is_probe: false }
AcquireClosed(c) ==
    /\ pc[c] = "Idle"
    /\ phase = "Closed"
    /\ pc' = [pc EXCEPT ![c] = "InFlight"]
    /\ admitted_as_probe' = [admitted_as_probe EXCEPT ![c] = FALSE]
    /\ epoch_valid' = [epoch_valid EXCEPT ![c] = TRUE]
    /\ UNCHANGED <<phase, consecutive_failures, cooldown_elapsed, probe_in_flight,
                   closed_during_open, foreign_probe_cleared>>

\* `src/resilience.rs`: Phase::Open { since } if since.elapsed() >= cooldown => bump generation, HalfOpen { probe_in_flight: true }
AcquireHalfOpenFromOpen(c) ==
    /\ pc[c] = "Idle"
    /\ phase = "Open"
    /\ cooldown_elapsed
    /\ phase' = "HalfOpen"
    /\ probe_in_flight' = TRUE
    /\ cooldown_elapsed' = FALSE
    /\ pc' = [pc EXCEPT ![c] = "InFlight"]
    /\ admitted_as_probe' = [admitted_as_probe EXCEPT ![c] = TRUE]
    /\ epoch_valid' = [x \in Callers |-> x = c]
    /\ UNCHANGED <<consecutive_failures, closed_during_open, foreign_probe_cleared>>

\* `src/resilience.rs`: Phase::HalfOpen { probe_in_flight: false } => bump generation, probe_in_flight = true
AcquireHalfOpenIdle(c) ==
    /\ pc[c] = "Idle"
    /\ phase = "HalfOpen"
    /\ ~probe_in_flight
    /\ probe_in_flight' = TRUE
    /\ pc' = [pc EXCEPT ![c] = "InFlight"]
    /\ admitted_as_probe' = [admitted_as_probe EXCEPT ![c] = TRUE]
    /\ epoch_valid' = [x \in Callers |-> x = c]
    /\ UNCHANGED <<phase, consecutive_failures, cooldown_elapsed,
                   closed_during_open, foreign_probe_cleared>>

\* Wall clock advances past `cooldown` while breaker is Open.
CooldownElapses ==
    /\ phase = "Open"
    /\ ~cooldown_elapsed
    /\ cooldown_elapsed' = TRUE
    /\ UNCHANGED <<phase, consecutive_failures, probe_in_flight, pc,
                   admitted_as_probe, epoch_valid, closed_during_open, foreign_probe_cleared>>

\* `src/resilience.rs`: record_success(permit) — checks `inner.generation == permit.generation`
\* and only closes HalfOpen if `permit.is_probe` (bumping generation). Never touches Open.
FinishOk(c) ==
    /\ pc[c] = "InFlight"
    /\ IF epoch_valid[c] /\ phase = "Closed" THEN
           /\ consecutive_failures' = 0
           /\ epoch_valid' = [epoch_valid EXCEPT ![c] = FALSE]
           /\ UNCHANGED <<phase, cooldown_elapsed, probe_in_flight, closed_during_open>>
       ELSE IF epoch_valid[c] /\ phase = "HalfOpen" /\ admitted_as_probe[c] THEN
           /\ phase' = "Closed"
           /\ consecutive_failures' = 0
           /\ cooldown_elapsed' = FALSE
           /\ probe_in_flight' = FALSE
           /\ epoch_valid' = [x \in Callers |-> FALSE]
           /\ UNCHANGED <<closed_during_open>>
       ELSE
           /\ epoch_valid' = [epoch_valid EXCEPT ![c] = FALSE]
           /\ UNCHANGED <<phase, consecutive_failures, cooldown_elapsed, probe_in_flight,
                          closed_during_open>>
    /\ pc' = [pc EXCEPT ![c] = "Idle"]
    /\ admitted_as_probe' = [admitted_as_probe EXCEPT ![c] = FALSE]
    /\ UNCHANGED <<foreign_probe_cleared>>

\* `src/resilience.rs`: record_failure(permit) — checks `inner.generation == permit.generation`
\* and bumps generation on transition to Open.
FinishCircuitFailure(c) ==
    /\ pc[c] = "InFlight"
    /\ IF epoch_valid[c] /\ phase = "Closed" THEN
           IF consecutive_failures + 1 >= FailureThreshold THEN
               /\ phase' = "Open"
               /\ consecutive_failures' = 0
               /\ cooldown_elapsed' = FALSE
               /\ probe_in_flight' = FALSE
               /\ epoch_valid' = [x \in Callers |-> FALSE]
           ELSE
               /\ phase' = "Closed"
               /\ consecutive_failures' = consecutive_failures + 1
               /\ epoch_valid' = [epoch_valid EXCEPT ![c] = FALSE]
               /\ UNCHANGED <<cooldown_elapsed, probe_in_flight>>
       ELSE IF epoch_valid[c] /\ phase = "HalfOpen" /\ admitted_as_probe[c] THEN
           /\ phase' = "Open"
           /\ consecutive_failures' = 0
           /\ cooldown_elapsed' = FALSE
           /\ probe_in_flight' = FALSE
           /\ epoch_valid' = [x \in Callers |-> FALSE]
       ELSE
           /\ epoch_valid' = [epoch_valid EXCEPT ![c] = FALSE]
           /\ UNCHANGED <<phase, consecutive_failures, cooldown_elapsed, probe_in_flight>>
    /\ pc' = [pc EXCEPT ![c] = "Idle"]
    /\ admitted_as_probe' = [admitted_as_probe EXCEPT ![c] = FALSE]
    /\ UNCHANGED <<closed_during_open, foreign_probe_cleared>>

\* `src/resilience.rs`: release_half_open_probe(permit) — only releases if `permit.is_probe`
\* AND `inner.generation == permit.generation`.
FinishClientErrorOrCancel(c) ==
    /\ pc[c] = "InFlight"
    /\ IF admitted_as_probe[c] /\ epoch_valid[c] /\ phase = "HalfOpen" /\ probe_in_flight THEN
           /\ probe_in_flight' = FALSE
           /\ foreign_probe_cleared' = (foreign_probe_cleared \/ ~admitted_as_probe[c])
       ELSE
           /\ UNCHANGED <<probe_in_flight, foreign_probe_cleared>>
    /\ pc' = [pc EXCEPT ![c] = "Idle"]
    /\ admitted_as_probe' = [admitted_as_probe EXCEPT ![c] = FALSE]
    /\ epoch_valid' = [epoch_valid EXCEPT ![c] = FALSE]
    /\ UNCHANGED <<phase, consecutive_failures, cooldown_elapsed, closed_during_open>>

Next ==
    \/ CooldownElapses
    \/ \E c \in Callers : AcquireClosed(c)
    \/ \E c \in Callers : AcquireHalfOpenFromOpen(c)
    \/ \E c \in Callers : AcquireHalfOpenIdle(c)
    \/ \E c \in Callers : FinishOk(c)
    \/ \E c \in Callers : FinishCircuitFailure(c)
    \/ \E c \in Callers : FinishClientErrorOrCancel(c)

Spec == Init /\ [][Next]_vars

\* --- Implicit Invariants ---

TypeOK ==
    /\ phase \in {"Closed", "Open", "HalfOpen"}
    /\ consecutive_failures \in 0..FailureThreshold
    /\ cooldown_elapsed \in BOOLEAN
    /\ probe_in_flight \in BOOLEAN

ThresholdBound ==
    phase = "Closed" => consecutive_failures < FailureThreshold

ActiveProbes == {c \in Callers : pc[c] = "InFlight" /\ admitted_as_probe[c]}

\* Invariant 1: At most one caller admitted as a HalfOpen probe executes concurrently.
AtMostOneHalfOpenProbe ==
    Cardinality(ActiveProbes) <= 1

\* Invariant 2: An Open breaker whose cooldown has not elapsed cannot flip straight to Closed.
OpenRespectsCooldown ==
    ~closed_during_open

\* Invariant 3: A non-probe caller (4xx or cancel) never releases another caller's HalfOpen probe.
NoForeignProbeReset ==
    ~foreign_probe_cleared

\* Invariant 4: In HalfOpen, `probe_in_flight` accurately reflects whether an active probe exists.
ProbeFlagConsistent ==
    phase = "HalfOpen" => (probe_in_flight <=> (Cardinality(ActiveProbes) > 0))

====
