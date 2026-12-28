//! Small placed textures the title's CPU rewrites in place, every frame, with no
//! call that says so.
//!
//! A placed texture's image is made once from title memory and kept by address
//! (`textures::PLACED_SLOTS`); only a remap marks it stale (`target::memory_changed`).
//! The title's CPU occlusion buffer (`depth_pyramid:CS_InitDepthPyramidWithCpuOcclusion*`
//! root 0 slot 1: R32_FLOAT 128x72, 7 mips, ~49 KiB) is rasterised by the CPU each
//! frame into the same memory, so its image stayed the frame it was first made from:
//! the depth pyramid was seeded with stale occluders and the batch culling dropped
//! the large geometry behind them (G-buffer faces missing, edges and props kept).
//!
//! Here a CPU-written placed texture of at most `VICTORY_PLACED_VOLATILE_KIB`
//! (default 256, `0` = off) is hashed at most once a frame on a cache hit; a hash
//! unlike the one its image was made from makes the hit stale, and the image is
//! made again from the memory as it is now. Textures the GPU writes are never
//! checked (their memory is not what they show).
//!
//! `VICTORY_PLACED_VOLATILE_ORDERED` (default on since 2026-12-26, runtime, no warm; `=0` = the
//! old order) closes four gaps in which a rewrite went unseen:
//!
//! * the hash is taken before the upload reads the memory ([`before`]), not after the
//!   image is made: a rewrite in between then costs one remake too many instead of
//!   leaving the image stale. A reused image keeps the hash it was uploaded with;
//! * a record carries an id, and [`forget`] removes only the record its caller saw;
//! * a frame counts as checked once the comparison is done, not when it starts. A second
//!   thread that asks meanwhile hashes too (nobody waits), and a texture whose memory
//!   could not be read is asked about again. A rewritten one stays `dirty` until its
//!   image is made again, so every thread gets the same answer;
//! * an image reused from another address over the same pages (`phys_cache`) is compared by the
//!   hash it was filled with (`target::shared_bytes`), not taken to show the memory of now. One of
//!   old bytes is given up and the image made in the same bind (`textures::view_of_memory_now`).
//!
//! `VICTORY_PLACED_VOLATILE_UNREAD=1` (off, runtime, no warm; needs the ordered rules) closes a fifth.
//! An image can be filled while the CPU cannot read the memory (a page in a VRAM tile, which the GPU
//! detile reads itself). It gets no record, and an address without one is never compared: every later
//! rewrite is lost. With the switch it keeps a record without a hash and is made again once the memory
//! can be read, as nothing says what it shows. `placed_volatile.unread` counts such images with the
//! switch on or off, `unread_remade` the ones made again.
//!
//! The ordered rules also order the hash and the record behind `target::stale` (`target/made_fill.rs`).
//! The upload is hashed once either way, before it instead of after. `placed_volatile.*` counts.
//!
//! `VICTORY_PLACED_VOLATILE_SUBMIT=1` compares the ones rewritten often again before each submission ([`submit`]).
//!
//! A rewrite that puts the old bytes back before the next check cannot be seen by a hash.

pub(crate) mod submit;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use parking_lot::RwLock;
use rustc_hash::FxHashMap;

use crate::resource::ResourceDesc;
use crate::sharded::Sharded;
use crate::target::shared_bytes;

/// Placed textures made again because the CPU rewrote them.
static REMADE: AtomicU64 = AtomicU64::new(0);

/// Textures hashed, and their bytes.
static HASHES: Sharded = Sharded::new();
static HASHED_BYTES: Sharded = Sharded::new();
/// Images reused from another address that showed older bytes than the memory.
static REUSED_OLD: AtomicU64 = AtomicU64::new(0);
/// Images filled from memory the CPU could not read then, and how many of them were made again since.
static UNREAD: AtomicU64 = AtomicU64::new(0);
static UNREAD_REMADE: AtomicU64 = AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("placed_volatile.hashes".to_owned(), HASHES.get()));
    out.push(("placed_volatile.hash_bytes".to_owned(), HASHED_BYTES.get()));
    out.push(("placed_volatile.rewritten".to_owned(), REMADE.load(Ordering::Relaxed)));
    out.push(("placed_volatile.reused_old".to_owned(), REUSED_OLD.load(Ordering::Relaxed)));
    out.push(("placed_volatile.unread".to_owned(), UNREAD.load(Ordering::Relaxed)));
    out.push(("placed_volatile.unread_remade".to_owned(), UNREAD_REMADE.load(Ordering::Relaxed)));
    submit::fields(out);
}

/// Number of entries currently tracked in `SEEN` (lets `status`/`forget` skip
/// locking completely when empty).
static SEEN_COUNT: AtomicUsize = AtomicUsize::new(0);

static SEEN: RwLock<Book> = RwLock::new(Book::new());

/// What one image was made from.
#[derive(Clone, Copy, Debug)]
struct Record {
    /// Hash of the bytes the image was made from.
    hash: u64,
    /// The frame last checked.
    checked: u64,
    /// Never used twice, so a record made again is not taken for the one before it.
    id: u64,
    /// Known not to show its memory (ordered rules only).
    dirty: bool,
    /// The memory could not be read when the image was made: `hash` says nothing (ordered rules only).
    unread: bool,
}

/// A comparison to make: the record it is for and the frame it began in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Due {
    id: u64,
    frame: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Status {
    /// Not tracked, or compared this frame and equal.
    Same,
    /// The CPU rewrote it: the image has to be made again.
    Dirty,
    /// Not compared this frame yet: [`compare`], with no lock held.
    Due(Due),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Same,
    Rewritten,
    /// Another thread found it rewritten first.
    Known,
}

/// The records by address. Pure: hashes and frames come from the caller, so the tests can
/// put any other step between two of one thread's. `ordered` picks the rules (module docs).
struct Book {
    map: Option<FxHashMap<u64, Record>>,
    next: u64,
}

impl Book {
    const fn new() -> Book {
        Book { map: None, next: 1 }
    }

    fn get(&self, addr: u64) -> Option<&Record> {
        self.map.as_ref()?.get(&addr)
    }

    fn get_mut(&mut self, addr: u64) -> Option<&mut Record> {
        self.map.as_mut()?.get_mut(&addr)
    }

    fn status(&self, addr: u64, frame: u64) -> Status {
        match self.get(addr) {
            None => Status::Same,
            Some(r) if r.dirty => Status::Dirty,
            Some(r) if r.checked == frame => Status::Same,
            Some(r) => Status::Due(Due { id: r.id, frame }),
        }
    }

    /// The old order: the frame is marked checked before the comparison. Whether this caller got it.
    fn claim(&mut self, addr: u64, frame: u64) -> bool {
        match self.get_mut(addr) {
            Some(r) if r.checked != frame => {
                r.checked = frame;
                true
            }
            _ => false,
        }
    }

    /// The comparison `due` asked for: the memory hashes to `now`.
    fn publish(&mut self, ordered: bool, addr: u64, due: Due, now: u64) -> Outcome {
        let Some(r) = self.get_mut(addr) else { return Outcome::Same };
        if !ordered {
            if r.hash == now {
                return Outcome::Same;
            }
            r.hash = now;
            return Outcome::Rewritten;
        }
        // Made again meanwhile: `now` says nothing about the new image.
        if r.id != due.id {
            return Outcome::Same;
        }
        if r.dirty {
            return Outcome::Known;
        }
        if r.hash == now && !r.unread {
            r.checked = r.checked.max(due.frame);
            return Outcome::Same;
        }
        if r.unread {
            UNREAD_REMADE.fetch_add(1, Ordering::Relaxed);
        }
        r.dirty = true;
        Outcome::Rewritten
    }

    /// The comparison `due` asked for could not read the memory. A texture that was never read is asked
    /// about once a frame: a CPU write brings its page home first, and the next frame sees that.
    fn unreadable(&mut self, addr: u64, due: Due) {
        if let Some(r) = self.get_mut(addr).filter(|r| r.unread && r.id == due.id) {
            r.checked = r.checked.max(due.frame);
        }
    }

    /// `addr`'s image was filled in `frame` from memory the CPU could not read. Whether the address is new.
    fn commit_unread(&mut self, addr: u64, frame: u64) -> bool {
        let id = self.next;
        self.next += 1;
        let record = Record { hash: 0, checked: frame, id, dirty: false, unread: true };
        self.map.get_or_insert_with(FxHashMap::default).insert(addr, record).is_none()
    }

    /// An image for `addr` is there, `hash` taken in `frame` when the record's id was `seen`.
    /// `uploaded`: this caller filled it (else it was there already, and `shown` is the hash noted
    /// for it, if any). Whether the address is new.
    #[allow(clippy::too_many_arguments)]
    fn commit(
        &mut self, ordered: bool, addr: u64, seen: Option<u64>, mut hash: u64, frame: u64, uploaded: bool, shown: Option<u64>,
    ) -> bool {
        let mut dirty = false;
        if ordered && !uploaded {
            if self.get(addr).is_some_and(|r| r.dirty || shown.is_none_or(|h| h == r.hash)) {
                return false;
            }
            // A record of the bytes the image shows, not of the memory.
            if let Some(shown) = shown {
                dirty = shown != hash;
                hash = shown;
            }
        } else if ordered && let Some(r) = self.get(addr) {
            // Another thread uploaded since `seen` was read. Which upload the image shows is
            // not known, so different bytes mean: make it again.
            if Some(r.id) != seen {
                dirty = r.dirty || r.hash != hash;
            }
        }
        let id = self.next;
        self.next += 1;
        self.map.get_or_insert_with(FxHashMap::default).insert(addr, Record { hash, checked: frame, id, dirty, unread: false }).is_none()
    }

    /// Whether a record was removed.
    fn forget(&mut self, ordered: bool, addr: u64, seen: Option<u64>) -> bool {
        let Some(r) = self.get(addr) else { return false };
        if ordered && Some(r.id) != seen {
            return false;
        }
        self.map.as_mut().is_some_and(|m| m.remove(&addr).is_some())
    }
}

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides the switch on this thread.
    pub(crate) static TEST_ORDERED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Tests: [`keep_unread`]'s answer on this thread.
    static TEST_UNREAD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Tests: runs once in [`compare`], between its hash and its verdict.
    pub(super) static TEST_HASHED: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
}

fn ordered_from(var: Option<&str>) -> bool {
    var != Some("0")
}

/// `VICTORY_PLACED_VOLATILE_ORDERED` (module docs; `target::made::fill` follows it too).
pub(crate) fn ordered() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ORDERED.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| ordered_from(std::env::var("VICTORY_PLACED_VOLATILE_ORDERED").ok().as_deref()))
}

/// `VICTORY_PLACED_VOLATILE_UNREAD` (module docs; default on since `s60-v2-main` hit 34 unread images; `=0` disables).
fn keep_unread() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_UNREAD.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("VICTORY_PLACED_VOLATILE_UNREAD").ok().as_deref().map(str::trim), Some("0" | "off" | "false")))
}

/// The largest texture checked, in bytes (`0` = off).
fn limit() -> u64 {
    static KIB: OnceLock<u64> = OnceLock::new();
    1024 * *KIB.get_or_init(|| {
        std::env::var("VICTORY_PLACED_VOLATILE_KIB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256)
    })
}

/// The bytes to hash for a placed texture at `addr`, when it is one this module checks.
fn span(addr: u64, desc: &ResourceDesc) -> Option<std::borrow::Cow<'static, [u8]>> {
    if desc.gpu_writable() {
        return None;
    }
    let len = crate::resource::texture_layout_size(desc)?;
    if len == 0 || len > limit() {
        return None;
    }
    // Only bytes that are mapped now: a texture whose memory went away is the
    // remap path's business.
    if crate::resource::readable_end(addr)? < addr.checked_add(len)? {
        return None;
    }
    // SAFETY: `readable_end` says `addr..addr + len` is mapped and readable.
    unsafe { crate::target::title_bytes(addr, len as usize) }
}

/// Whether a placed texture is one this module checks once a frame (so a cache
/// that skips its stamp must not skip that check).
pub(crate) fn checked(addr: u64, desc: &ResourceDesc) -> bool {
    addr != 0 && !desc.gpu_writable() && crate::resource::texture_layout_size(desc).is_some_and(|size| size != 0 && size <= limit())
}

fn hash(bytes: &[u8]) -> u64 {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    HASHES.add(1);
    HASHED_BYTES.add(bytes.len() as u64);
    xxhash_rust::xxh3::xxh3_64(bytes)
}

/// The id of `addr`'s record, for [`forget`]. Read it before dropping the image it is for.
pub(crate) fn seen(addr: u64) -> Option<u64> {
    if SEEN_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    SEEN.read().get(addr).map(|r| r.id)
}

/// The placed texture at `addr` as it was before an upload read it.
pub(crate) struct Before {
    pub(super) seen: Option<u64>,
    /// Hash and the frame it was begun in; `None` when it is not checked (or under the old order).
    bytes: Option<(u64, u64)>,
}

fn hashed(addr: u64, desc: &ResourceDesc) -> Option<(u64, u64)> {
    let frame = crate::frame::current();
    span(addr, desc).map(|bytes| (hash(&bytes), frame))
}

/// Call before anything reads the texture's memory, with no lock held.
pub(crate) fn before(addr: u64, desc: &ResourceDesc) -> Before {
    let seen = seen(addr);
    Before { seen, bytes: if ordered() { hashed(addr, desc) } else { None } }
}

/// Notes that the placed texture at `addr` has an image. `uploaded`: it was filled since `before`.
/// Whether the image was there already and is known to show other bytes than the memory held at `before`.
pub(crate) fn made(addr: u64, desc: &ResourceDesc, before: &Before, uploaded: bool) -> bool {
    let ordered = ordered();
    let bytes = if ordered { before.bytes } else { hashed(addr, desc) };
    let Some((hash, frame)) = bytes else {
        // The old hash is not this image's.
        if ordered && uploaded {
            let small = checked(addr, desc);
            UNREAD.fetch_add(u64::from(small), Ordering::Relaxed);
            if small && keep_unread() {
                if SEEN.write().commit_unread(addr, crate::frame::current()) {
                    SEEN_COUNT.fetch_add(1, Ordering::Release);
                }
            } else {
                forget(addr, before.seen);
            }
        }
        return false;
    };
    let key = addr as usize;
    let shown = if ordered && !uploaded { shared_bytes::of(key) } else { None };
    if ordered && uploaded {
        shared_bytes::note(key, hash);
    }
    let old = shown.is_some_and(|h| h != hash);
    if old {
        REUSED_OLD.fetch_add(1, Ordering::Relaxed);
    }
    let mut book = SEEN.write();
    if book.commit(ordered, addr, before.seen, hash, frame, uploaded, shown) {
        SEEN_COUNT.fetch_add(1, Ordering::Release);
    }
    old
}

/// Call before retiring `addr`'s image: if it is known to show old bytes, another address's image
/// cache must not hand it back to the remake. Nothing under the old order (it keeps no such record).
pub(super) fn unshare_rewritten(addr: u64) {
    if SEEN_COUNT.load(Ordering::Acquire) != 0 && SEEN.read().get(addr).is_some_and(|r| r.dirty) {
        shared_bytes::unshare(addr as usize);
    }
}

/// Whether the CPU rewrote the placed texture at `addr` since its image was made, as far as is known this frame.
pub(super) fn status(addr: u64, desc: &ResourceDesc) -> Status {
    if SEEN_COUNT.load(Ordering::Acquire) == 0 || desc.gpu_writable() {
        return Status::Same;
    }
    let frame = crate::frame::current();
    let status = SEEN.read().status(addr, frame);
    if matches!(status, Status::Due(_)) && !ordered() && !SEEN.write().claim(addr, frame) {
        return Status::Same;
    }
    status
}

/// Hashes the memory for a [`Status::Due`]. The verdict is in the next [`status`]; under the old
/// order nothing keeps it, so `true` = rewritten and the caller has to remember it.
/// Hold no lock: this reads up to `VICTORY_PLACED_VOLATILE_KIB`.
pub(super) fn compare(addr: u64, desc: &ResourceDesc, due: Due) -> bool {
    let Some(bytes) = span(addr, desc) else {
        if ordered() {
            SEEN.write().unreadable(addr, due);
        }
        return false;
    };
    let now = hash(&bytes);
    #[cfg(test)]
    if let Some(step) = TEST_HASHED.with(|t| t.borrow_mut().take()) {
        step();
    }
    let ordered = ordered();
    let outcome = SEEN.write().publish(ordered, addr, due, now);
    if outcome == Outcome::Rewritten {
        submit::rewritten(addr, desc, due.frame);
        let n = REMADE.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 4 || n.is_power_of_two() {
            tracing::info!(remade = n, addr = format_args!("{addr:#x}"), "a placed texture the CPU rewrote is made again from its memory");
        }
    }
    !ordered && outcome == Outcome::Rewritten
}

/// Forgets `addr`'s record (its image was retired for another reason) if it is still the one `seen`.
pub(crate) fn forget(addr: u64, seen: Option<u64>) {
    if SEEN_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut book = SEEN.write();
    if book.forget(ordered(), addr, seen) {
        SEEN_COUNT.fetch_sub(1, Ordering::Release);
    }
}

#[cfg(test)]
mod tests;
