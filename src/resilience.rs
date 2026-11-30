use std::collections::HashMap;
use std::future::Future;
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, TryAcquireError};

use crate::error::AppError;

const INGEST_RETRY_AFTER_SECS: u64 = 1;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Jitter {
    None,
    Equal,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetryPolicy {
    pub max_retries: u32,
    pub base_delay: Duration,
    pub max_delay: Duration,
    pub jitter: Jitter,
}

impl RetryPolicy {
    pub fn new(max_retries: u32, base_delay: Duration, max_delay: Duration) -> Self {
        Self {
            max_retries,
            base_delay,
            max_delay,
            jitter: Jitter::Equal,
        }
    }

    pub fn backoff(&self, retry: u32, unit: f64) -> Duration {
        let factor = 2u32.saturating_pow(retry);
        let exponential = self.base_delay.saturating_mul(factor).min(self.max_delay);
        match self.jitter {
            Jitter::None => exponential,
            Jitter::Equal => {
                let half = exponential / 2;
                half + half.mul_f64(unit.clamp(0.0, 1.0))
            }
        }
    }

    pub async fn run<T, F, Fut>(&self, mut operation: F) -> Result<T, AppError>
    where
        F: FnMut() -> Fut,
        Fut: Future<Output = Result<T, AppError>>,
    {
        let mut retry = 0;
        loop {
            match operation().await {
                Err(error) if error.is_transient() && retry < self.max_retries => {
                    tokio::time::sleep(self.backoff(retry, fastrand::f64())).await;
                    retry += 1;
                }
                outcome => return outcome,
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BreakerState {
    Closed,
    Open,
    HalfOpen,
}

#[derive(Debug, Clone, Copy)]
enum Phase {
    Closed { consecutive_failures: u32 },
    Open { since: Instant },
    HalfOpen { probe_in_flight: bool },
}

#[derive(Debug, Clone, Copy)]
struct BreakerInner {
    generation: u64,
    phase: Phase,
}

#[derive(Debug, Clone, Copy)]
struct Permit {
    generation: u64,
    is_probe: bool,
}

#[derive(Debug)]
pub struct CircuitBreaker {
    provider: &'static str,
    failure_threshold: u32,
    cooldown: Duration,
    inner: Mutex<BreakerInner>,
}

impl CircuitBreaker {
    pub fn new(provider: &'static str, failure_threshold: NonZeroU32, cooldown: Duration) -> Self {
        Self {
            provider,
            failure_threshold: failure_threshold.get(),
            cooldown,
            inner: Mutex::new(BreakerInner {
                generation: 0,
                phase: Phase::Closed {
                    consecutive_failures: 0,
                },
            }),
        }
    }

    pub fn state(&self) -> BreakerState {
        match lock(&self.inner).phase {
            Phase::Closed { .. } => BreakerState::Closed,
            Phase::Open { since } if since.elapsed() >= self.cooldown => BreakerState::HalfOpen,
            Phase::Open { .. } => BreakerState::Open,
            Phase::HalfOpen { .. } => BreakerState::HalfOpen,
        }
    }

    pub async fn call<T, Fut>(&self, operation: Fut) -> Result<T, AppError>
    where
        Fut: Future<Output = Result<T, AppError>>,
    {
        let mut guard = self.acquire()?;
        let permit = guard.permit;
        let outcome = operation.await;
        guard.settled = true;
        match &outcome {
            Ok(_) => self.record_success(permit),
            Err(error) if error.is_circuit_failure() => self.record_failure(permit),
            Err(_) => self.release_half_open_probe(permit),
        }
        outcome
    }

    fn acquire(&self) -> Result<ProbeGuard<'_>, AppError> {
        let mut inner = lock(&self.inner);
        let permit = match inner.phase {
            Phase::Closed { .. } => Some(Permit {
                generation: inner.generation,
                is_probe: false,
            }),
            Phase::Open { since } if since.elapsed() >= self.cooldown => {
                inner.generation = inner.generation.wrapping_add(1);
                inner.phase = Phase::HalfOpen {
                    probe_in_flight: true,
                };
                Some(Permit {
                    generation: inner.generation,
                    is_probe: true,
                })
            }
            Phase::Open { .. } => None,
            Phase::HalfOpen {
                probe_in_flight: true,
            } => None,
            Phase::HalfOpen {
                probe_in_flight: false,
            } => {
                inner.generation = inner.generation.wrapping_add(1);
                inner.phase = Phase::HalfOpen {
                    probe_in_flight: true,
                };
                Some(Permit {
                    generation: inner.generation,
                    is_probe: true,
                })
            }
        };
        match permit {
            Some(permit) => Ok(ProbeGuard {
                breaker: self,
                permit,
                settled: false,
            }),
            None => Err(AppError::CircuitOpen {
                provider: self.provider,
            }),
        }
    }

    fn record_success(&self, permit: Permit) {
        let mut inner = lock(&self.inner);
        if inner.generation != permit.generation {
            return;
        }
        match inner.phase {
            Phase::Closed { .. } => {
                inner.phase = Phase::Closed {
                    consecutive_failures: 0,
                };
            }
            Phase::HalfOpen { .. } if permit.is_probe => {
                inner.generation = inner.generation.wrapping_add(1);
                inner.phase = Phase::Closed {
                    consecutive_failures: 0,
                };
            }
            Phase::Open { .. } | Phase::HalfOpen { .. } => {}
        }
    }

    fn record_failure(&self, permit: Permit) {
        let mut inner = lock(&self.inner);
        if inner.generation != permit.generation {
            return;
        }
        match inner.phase {
            Phase::Closed {
                consecutive_failures,
            } => {
                let failures = consecutive_failures + 1;
                if failures >= self.failure_threshold {
                    inner.generation = inner.generation.wrapping_add(1);
                    inner.phase = Phase::Open {
                        since: Instant::now(),
                    };
                } else {
                    inner.phase = Phase::Closed {
                        consecutive_failures: failures,
                    };
                }
            }
            Phase::HalfOpen { .. } if permit.is_probe => {
                inner.generation = inner.generation.wrapping_add(1);
                inner.phase = Phase::Open {
                    since: Instant::now(),
                };
            }
            Phase::Open { .. } | Phase::HalfOpen { .. } => {}
        }
    }

    fn release_half_open_probe(&self, permit: Permit) {
        if !permit.is_probe {
            return;
        }
        let mut inner = lock(&self.inner);
        if inner.generation != permit.generation {
            return;
        }
        if let Phase::HalfOpen {
            probe_in_flight: true,
        } = inner.phase
        {
            inner.phase = Phase::HalfOpen {
                probe_in_flight: false,
            };
        }
    }
}

struct ProbeGuard<'a> {
    breaker: &'a CircuitBreaker,
    permit: Permit,
    settled: bool,
}

impl Drop for ProbeGuard<'_> {
    fn drop(&mut self) {
        if !self.settled {
            self.breaker.release_half_open_probe(self.permit);
        }
    }
}

#[derive(Debug)]
struct CacheNode {
    key: Arc<str>,
    vector: Vec<f32>,
    inserted_at: Instant,
    prev: Option<usize>,
    next: Option<usize>,
}

#[derive(Debug, Default)]
struct CacheInner {
    index: HashMap<Arc<str>, usize>,
    nodes: Vec<Option<CacheNode>>,
    free: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
}

impl CacheInner {
    fn unlink(&mut self, slot: usize) {
        let (prev, next) = {
            let node = self.nodes[slot].as_ref().expect("active cache slot");
            (node.prev, node.next)
        };
        match prev {
            Some(p) => self.nodes[p].as_mut().expect("prev slot").next = next,
            None => self.head = next,
        }
        match next {
            Some(n) => self.nodes[n].as_mut().expect("next slot").prev = prev,
            None => self.tail = prev,
        }
        let node = self.nodes[slot].as_mut().expect("active cache slot");
        node.prev = None;
        node.next = None;
    }

    fn push_front(&mut self, slot: usize) {
        let old_head = self.head;
        {
            let node = self.nodes[slot].as_mut().expect("active cache slot");
            node.prev = None;
            node.next = old_head;
        }
        match old_head {
            Some(h) => self.nodes[h].as_mut().expect("head slot").prev = Some(slot),
            None => self.tail = Some(slot),
        }
        self.head = Some(slot);
    }

    fn remove_slot(&mut self, slot: usize) {
        self.unlink(slot);
        if let Some(node) = self.nodes[slot].take() {
            self.index.remove(&node.key);
            self.free.push(slot);
        }
    }

    fn remove(&mut self, key: &str) {
        if let Some(&slot) = self.index.get(key) {
            self.remove_slot(slot);
        }
    }

    fn evict_lru(&mut self) {
        if let Some(oldest) = self.tail {
            self.remove_slot(oldest);
        }
    }
}

#[derive(Debug)]
pub struct QueryEmbedCache {
    capacity: usize,
    ttl: Duration,
    inner: Mutex<CacheInner>,
}

impl QueryEmbedCache {
    pub fn new(capacity: usize, ttl: Duration) -> Self {
        Self {
            capacity,
            ttl,
            inner: Mutex::new(CacheInner::default()),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.capacity > 0
    }

    pub fn len(&self) -> usize {
        lock(&self.inner).index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get(&self, query: &str) -> Option<Vec<f32>> {
        if !self.is_enabled() {
            return None;
        }
        let mut inner = lock(&self.inner);
        let slot = *inner.index.get(query)?;
        let expired = inner.nodes[slot]
            .as_ref()
            .expect("indexed cache slot")
            .inserted_at
            .elapsed()
            >= self.ttl;
        if expired {
            inner.remove_slot(slot);
            return None;
        }
        if inner.head != Some(slot) {
            inner.unlink(slot);
            inner.push_front(slot);
        }
        Some(
            inner.nodes[slot]
                .as_ref()
                .expect("active cache slot")
                .vector
                .clone(),
        )
    }

    pub fn insert(&self, query: String, vector: Vec<f32>) {
        if !self.is_enabled() {
            return;
        }
        let mut inner = lock(&self.inner);
        inner.remove(&query);
        while inner.index.len() >= self.capacity {
            inner.evict_lru();
        }
        let key: Arc<str> = Arc::from(query);
        let node = CacheNode {
            key: Arc::clone(&key),
            vector,
            inserted_at: Instant::now(),
            prev: None,
            next: None,
        };
        let slot = if let Some(reused) = inner.free.pop() {
            inner.nodes[reused] = Some(node);
            reused
        } else {
            let idx = inner.nodes.len();
            inner.nodes.push(Some(node));
            idx
        };
        inner.index.insert(key, slot);
        inner.push_front(slot);
    }
}

#[derive(Debug, Clone)]
pub struct IngestGate {
    semaphore: Arc<Semaphore>,
}

impl IngestGate {
    pub fn new(max_concurrent: NonZeroUsize) -> Self {
        Self {
            semaphore: Arc::new(Semaphore::new(max_concurrent.get())),
        }
    }

    pub fn available(&self) -> usize {
        self.semaphore.available_permits()
    }

    pub fn try_acquire(&self) -> Result<OwnedSemaphorePermit, AppError> {
        Arc::clone(&self.semaphore)
            .try_acquire_owned()
            .map_err(|error| match error {
                TryAcquireError::NoPermits => AppError::TooManyRequests {
                    retry_after_secs: INGEST_RETRY_AFTER_SECS,
                },
                TryAcquireError::Closed => {
                    AppError::Unavailable("ingest gate is shut down".to_owned())
                }
            })
    }
}

#[derive(Debug)]
struct Bucket {
    tokens: f64,
    refilled_at: Instant,
}

#[derive(Debug)]
pub struct RateLimiter {
    rate_per_sec: f64,
    burst: f64,
    bucket: Option<Mutex<Bucket>>,
}

impl RateLimiter {
    pub fn new(rps: u32, burst: u32) -> Self {
        let burst = f64::from(burst.max(1));
        let bucket = (rps > 0).then(|| {
            Mutex::new(Bucket {
                tokens: burst,
                refilled_at: Instant::now(),
            })
        });
        Self {
            rate_per_sec: f64::from(rps),
            burst,
            bucket,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.bucket.is_some()
    }

    pub fn try_acquire(&self) -> Result<(), AppError> {
        let Some(bucket) = &self.bucket else {
            return Ok(());
        };
        let mut bucket = lock(bucket);
        let now = Instant::now();
        let refill = now.duration_since(bucket.refilled_at).as_secs_f64() * self.rate_per_sec;
        bucket.tokens = (bucket.tokens + refill).min(self.burst);
        bucket.refilled_at = now;
        if bucket.tokens >= 1.0 {
            bucket.tokens -= 1.0;
            Ok(())
        } else {
            let wait = (1.0 - bucket.tokens) / self.rate_per_sec;
            Err(AppError::TooManyRequests {
                retry_after_secs: wait.ceil().max(1.0) as u64,
            })
        }
    }
}
