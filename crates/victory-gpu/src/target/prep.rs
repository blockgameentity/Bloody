//! Committed textures made ahead of their first stamp, and the readiness rules
//! every maker of a committed texture's image follows.
//!
//! b10: the `heap-scan-N` threads spent ~22 s of a 38 s load making Vulkan
//! images of committed textures inline while stamping the resource heap
//! (`t.texture.heap-scan-*`, `t.detile` 20-28 ms per 3.2 MB texture), with the
//! publishing title thread waiting for them. A stand-in texture while the image
//! is made is not allowed there: compute passes read textures as data, and the
//! deferred stand-ins of `VICTORY_HEAP_DEFER=1` froze the GPU. So the image is
//! started earlier instead, never shown unfinished:
//!
//! * **When.** A descriptor written into the shader-visible heap
//!   (`heap_roots::wrote`: `CreateShaderResourceView` into it, or a copy) will
//!   be stamped at the next publish. Its slot is queued (newest first, bounded)
//!   for `tex-prep-N` workers, which decode it and, for a read-only committed
//!   texture without an image yet, make the image the way the stamp would
//!   (`sampled::make`, the same code: same image, same bytes).
//! * **Claims.** Whoever makes a committed texture's image (worker or stamp)
//!   holds a claim on the resource from before the image is in `TARGETS` until
//!   its upload is issued. `sampled_view` waits for another thread's claim
//!   (bounded by `VICTORY_TEX_PREP_WAIT_MS`, default 100; past it, it goes on
//!   as before this module and counts `tex_prep.wait_expired`) and looks again,
//!   so no caller gets an image still being made. A released resource marks its
//!   key dying first and waits for a worker's claim, so a worker never reads a
//!   freed resource (a worker claims, then checks that the slot still names it).
//! * **Fresh.** A worker hashes the texture's memory (xxh3 over the span the
//!   image is made from) before making it. The first stamp that finds the image
//!   hashes the memory again under the claim; equal = the image is what an
//!   inline make would give now (`tex_prep.hit`), different = the title wrote
//!   it since: the image is retired (and its physical-backing cache entry
//!   dropped) and made again inline (`tex_prep.stale`).
//!
//! `VICTORY_TEX_PREP=0`: no workers (claims stay); `VICTORY_TEX_PREP_WORKERS=<n>`
//! (default 2, E-cores). `VICTORY_TEX_CLAIM=0`: no claims either (the old races).
//! Counters: `tex_prep.*` (`made`, `hit`, `stale`, `waits`/`wait_us`, `wait_expired`,
//! `skipped_*`, `check_us`, `queue_now`).

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{LazyLock, OnceLock};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use crate::object::This;
use crate::resource::ResourceDesc;

fn env_on(name: &str) -> bool {
    std::env::var_os(name).is_none_or(|v| v != "0")
}

/// Whether committed textures are made ahead on `tex-prep-N` workers.
pub(crate) fn enabled() -> bool {
    // Unit tests write descriptors into buffers they free: no worker may read them later.
    if cfg!(test) {
        return false;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| claims_on() && env_on("VICTORY_TEX_PREP"))
}

fn claims_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("VICTORY_TEX_CLAIM"))
}

fn wait_bound() -> Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| {
        std::env::var("VICTORY_TEX_PREP_WAIT_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(100)
    }))
}

fn dying_bound() -> Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| {
        std::env::var("VICTORY_TEX_DYING_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(250)
    }))
}

// ---- claims -------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Hold {
    Making(ThreadId),
    Dying,
}

/// Who is making which key's image (pure, unit-tested with threads).
pub(super) struct Claims<K> {
    held: Mutex<HashMap<K, Hold>>,
    released: Condvar,
    n: AtomicUsize,
}

/// What [`Claims::claim`] did.
pub(super) enum Claimed<'a, K: Copy + Eq + Hash> {
    /// This thread now makes it; the claim ends when the guard drops.
    Mine(Guard<'a, K>),
    /// Another thread made it meanwhile (or gave up): look again.
    Waited,
    /// Nothing to hold: claims off, this thread already holds it, the key is
    /// dying, or the wait ran past its bound. Go on as before claims existed.
    Unclaimed,
}

/// A held claim; dropping it releases the key and wakes the waiters.
pub(super) struct Guard<'a, K: Copy + Eq + Hash> {
    claims: &'a Claims<K>,
    key: K,
}

impl<K: Copy + Eq + Hash> Drop for Guard<'_, K> {
    fn drop(&mut self) {
        let mut held = self.claims.held.lock();
        if held.get(&self.key) == Some(&Hold::Making(std::thread::current().id())) {
            held.remove(&self.key);
            self.claims.n.store(held.len(), Relaxed);
        }
        drop(held);
        self.claims.released.notify_all();
    }
}

impl<K: Copy + Eq + Hash> Claims<K> {
    pub(super) fn new() -> Self {
        Claims { held: Mutex::new(HashMap::new()), released: Condvar::new(), n: AtomicUsize::new(0) }
    }

    fn insert(&self, held: &mut HashMap<K, Hold>, key: K, hold: Hold) {
        held.insert(key, hold);
        self.n.store(held.len(), Relaxed);
    }

    /// Takes `key` only if nobody holds it (a worker: never waits).
    pub(super) fn try_claim(&self, key: K) -> Option<Guard<'_, K>> {
        let mut held = self.held.lock();
        if held.contains_key(&key) {
            return None;
        }
        self.insert(&mut held, key, Hold::Making(std::thread::current().id()));
        Some(Guard { claims: self, key })
    }

    /// Whether another thread is making `key`.
    pub(super) fn held_by_other(&self, key: K) -> bool {
        self.n.load(Relaxed) != 0
            && matches!(self.held.lock().get(&key), Some(Hold::Making(t)) if *t != std::thread::current().id())
    }

    /// Waits until no other thread is making `key`; `Some(waited)`, or `None`
    /// when `bound` passed first.
    pub(super) fn wait_free(&self, key: K, bound: Duration) -> Option<Duration> {
        if self.n.load(Relaxed) == 0 {
            return Some(Duration::ZERO);
        }
        let me = std::thread::current().id();
        let other = |held: &HashMap<K, Hold>| matches!(held.get(&key), Some(Hold::Making(t)) if *t != me);
        let mut held = self.held.lock();
        if !other(&held) {
            return Some(Duration::ZERO);
        }
        let start = Instant::now();
        let deadline = start + bound;
        let _crit = crate::critspan::WAIT_TEX_CLAIM.span();
        while other(&held) {
            if self.released.wait_until(&mut held, deadline).timed_out() && other(&held) {
                return None;
            }
        }
        Some(start.elapsed())
    }

    /// Takes `key` for this thread, or waits for the thread making it.
    pub(super) fn claim(&self, key: K, bound: Duration) -> Claimed<'_, K> {
        let me = std::thread::current().id();
        let mut held = self.held.lock();
        match held.get(&key) {
            None => {
                self.insert(&mut held, key, Hold::Making(me));
                Claimed::Mine(Guard { claims: self, key })
            }
            Some(Hold::Making(t)) if *t == me => Claimed::Unclaimed,
            Some(Hold::Dying) => Claimed::Unclaimed,
            Some(Hold::Making(_)) => {
                drop(held);
                if self.wait_free(key, bound).is_some() { Claimed::Waited } else { Claimed::Unclaimed }
            }
        }
    }

    /// Marks `key` dying (no new claims) once nobody else is making it, in one
    /// hold of the lock so no claim slips in between; waits up to `bound` for a
    /// maker (`false`: it was still at it, the mark replaces its claim).
    pub(super) fn dying(&self, key: K, bound: Duration) -> bool {
        let me = std::thread::current().id();
        let deadline = Instant::now() + bound;
        let mut held = self.held.lock();
        let mut finished = true;
        while matches!(held.get(&key), Some(Hold::Making(t)) if *t != me) {
            if self.released.wait_until(&mut held, deadline).timed_out() {
                finished = !matches!(held.get(&key), Some(Hold::Making(t)) if *t != me);
                break;
            }
        }
        self.insert(&mut held, key, Hold::Dying);
        finished
    }

    /// Ends [`Claims::dying`].
    pub(super) fn dead(&self, key: K) {
        let mut held = self.held.lock();
        if held.get(&key) == Some(&Hold::Dying) {
            held.remove(&key);
            self.n.store(held.len(), Relaxed);
        }
        drop(held);
        self.released.notify_all();
    }
}

// ---- prepared images ----------------------------------------------------

/// What an image was made from: the texture's memory span and its hash.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Fingerprint {
    pub(super) at: u64,
    pub(super) len: u64,
    pub(super) desc: ResourceDesc,
    pub(super) hash: u64,
}

/// The fingerprint of the bytes `make` reads for `resource`: its layout's span
/// (`made::span`), cut where the memory stops being readable.
pub(super) fn fingerprint(resource: This) -> Option<Fingerprint> {
    let (ptr, desc) = crate::resource::texture_memory(resource)?;
    let at = ptr as u64;
    if at < 0x10000 {
        return None;
    }
    let vk = desc.vulkan_image().ok()?;
    let needed = victory_vulkan::upload::byte_size_3d(vk.format, vk.width, vk.height, vk.depth)?;
    let end = crate::resource::readable_end(at)?;
    let len = super::span(&desc, needed).min(end.saturating_sub(at));
    // SAFETY: `at..at + len` lies in readable memory (`readable_end`).
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
    Some(Fingerprint { at, len, desc, hash: hash_of(bytes) })
}

pub(super) fn hash_of(bytes: &[u8]) -> u64 {
    xxhash_rust::xxh3::xxh3_64(bytes)
}

static CLAIMS: LazyLock<Claims<usize>> = LazyLock::new(Claims::new);
static PREPARED: Mutex<Option<HashMap<usize, Fingerprint>>> = Mutex::new(None);
static PREPARED_N: AtomicUsize = AtomicUsize::new(0);

fn take_prepared(key: usize) -> Option<Fingerprint> {
    if PREPARED_N.load(Relaxed) == 0 {
        return None;
    }
    let mut book = PREPARED.lock();
    let map = book.as_mut()?;
    let fp = map.remove(&key);
    PREPARED_N.store(map.len(), Relaxed);
    fp
}

fn is_prepared(key: usize) -> bool {
    PREPARED_N.load(Relaxed) != 0 && PREPARED.lock().as_ref().is_some_and(|m| m.contains_key(&key))
}

// ---- the stamp side -----------------------------------------------------

/// Before `sampled_view` looks at `TARGETS`: waits out another thread making
/// `key`'s image, then checks an image a worker made ahead against the memory.
/// `false` when the wait ran past its bound (the caller then takes what it finds).
pub(super) fn settle(key: usize) -> bool {
    if !claims_on() {
        return true;
    }
    if CLAIMS.n.load(Relaxed) != 0 {
        let started = Instant::now();
        match CLAIMS.wait_free(key, wait_bound()) {
            Some(d) if !d.is_zero() => count(&C.waits, &C.wait_us, started),
            Some(_) => {}
            None => {
                expired(key);
                return false;
            }
        }
    }
    if !is_prepared(key) {
        return true;
    }
    // Judged under a claim, so nobody samples the image meanwhile; whoever
    // takes the book entry judges it, once.
    let held = match CLAIMS.claim(key, wait_bound()) {
        Claimed::Mine(guard) => Some(guard),
        Claimed::Waited | Claimed::Unclaimed => None,
    };
    let Some(then) = take_prepared(key) else { return true };
    let started = Instant::now();
    let now = fingerprint(key as This);
    count(&C.checks, &C.check_us, started);
    if now == Some(then) {
        C.hit.fetch_add(1, Relaxed);
    } else {
        C.stale.fetch_add(1, Relaxed);
        super::invalidate_written_phys(then.at, then.at.saturating_add(then.len));
        super::retire(key);
    }
    drop(held);
    true
}

/// Whether nothing about `key` is in flight: no other maker, nothing to check.
pub(super) fn quiet(key: usize) -> bool {
    !claims_on() || (!CLAIMS.held_by_other(key) && !is_prepared(key))
}

/// What `sampled_view` does before making an image.
pub(super) enum Claim {
    Mine(#[allow(dead_code)] Guard<'static, usize>),
    Waited,
    Unclaimed,
}

pub(super) fn claim(key: usize) -> Claim {
    if !claims_on() {
        return Claim::Unclaimed;
    }
    let started = Instant::now();
    match CLAIMS.claim(key, wait_bound()) {
        Claimed::Mine(g) => Claim::Mine(g),
        Claimed::Waited => {
            count(&C.waits, &C.wait_us, started);
            Claim::Waited
        }
        Claimed::Unclaimed => {
            if started.elapsed() >= wait_bound() {
                expired(key);
            }
            Claim::Unclaimed
        }
    }
}

fn expired(key: usize) {
    let n = C.wait_expired.fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::warn!(
            resource = format_args!("{key:#x}"),
            n,
            bound_ms = wait_bound().as_millis() as u64,
            "a texture's image was still being made past the wait bound: going on without it"
        );
    }
}

/// A resource is being released: no worker may start on it, and one that has
/// finishes first. Called before the resource's image is retired.
pub(crate) fn dying(key: usize) {
    if !enabled() {
        return;
    }
    // A release runs on the title's thread: bounded (`VICTORY_TEX_DYING_MS`, default 250 ms;
    // it was 30 s = the title's whole hang watchdog). Past it the maker finishes on a resource
    // that is being released; `expired` counts and logs it.
    if !CLAIMS.dying(key, dying_bound()) {
        expired(key);
    }
    take_prepared(key);
}

/// The resource's release is done (`dying` ends).
pub(crate) fn dead(key: usize) {
    if enabled() {
        CLAIMS.dead(key);
    }
}

#[path = "prep_work.rs"]
mod work;
pub(crate) use work::wrote;
use work::{C, count};

/// A maker can finish between the sampled-view miss and our claim. Retry
/// through settle and cached_view in that case, preserving the upload's
/// physical key and layout. The retry must release our claim first.
pub(super) fn claim_after_miss(key: usize, present: impl FnOnce() -> bool) -> Claim {
    match claim(key) {
        Claim::Mine(_held) if present() => {
            C.claim_found_made.fetch_add(1, Relaxed);
            Claim::Waited
        }
        other => other,
    }
}

#[cfg(test)]
#[path = "prep_tests.rs"]
mod tests;
