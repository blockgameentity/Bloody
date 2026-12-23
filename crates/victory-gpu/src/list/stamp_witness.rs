//! A table slot the thread already stamped and checked this frame (`VICTORY_SLOT_WITNESS`, on; `=0` = every slot
//! goes through the stamp memo as before).
//!
//! w123 (`table_stamp` 67-70 ms a frame over the five Subrender job threads, ~5k tables a frame): a table is ~10.7
//! slots, ~10 of them records the title copied out of its stamped heap (`stamp_memo.unwritten` 16.6M of 23.5M hits:
//! their stamp words are in place), and what is left of each is the memo hit's checks -- a chain of dependent loads
//! over the memo set, the dirty filter, the retire counts, the entry's free count, the slot, the index epoch, each a
//! cache miss on a cold world frame (`stamp_memo_prefetch`). Nothing in that answer changes between two copies of one
//! record within a frame, but every copy pays for it.
//!
//! A witness is the thread's note that a 32-byte slot with *these exact bytes* (stamp words and seal included, one
//! 64-bit mix) was stamped and found settled in this frame under these generations: the memo's answer for its record
//! (`stamp_memo_policy::peek`: the entry is this frame's, its device address is a fixed one asked at this
//! generation, no buffer is missing) with the slot holding the stamp words it implies. The scan of a table then
//! leaves a slot alone when
//! - its bytes hash to a witness's digest (anything the title wrote over the slot, the record or the stamp, is a
//!   miss, so is a copy of a record stamped differently);
//! - the witness is of this frame (the first stamp of a frame touches the texture and takes the CPU-rewrite and
//!   remake checks, as before: `stamp_memo::refresh_frame`; a witness of an earlier frame does that touch itself, see
//!   [`addr`]);
//! - the memo's generations are those it was made at (`gens_now`: a mirror or import retired or moved, so every
//!   device address is asked again, and the coarse page marks `stamp_index` keeps for the table slots are set again
//!   by that stamp);
//! - the checks a memo hit makes per key are made per key: the retire count of each texture key, the dirty mark, a
//!   kind-0 record's entry frees (all loads of lines the title's writers touch rarely).
//!
//! A skipped slot still tells the table entry which textures it used (`table_shared::note_texture`), and the memo
//! hit's other effects (`stamp_index` note of a slot already noted by a copy of the same bytes, a `heap_owners`
//! note, which is for heap slots only) are not owed. A slot in the descriptor heap that no table fill marked
//! transient (`heap_transient::indexed`) owes those notes to *its own address*, so its witness is keyed by the bytes
//! and the address ([`addr`], `VICTORY_WITNESS_INDEXED`) and a bytes-keyed witness never answers it (nor does an
//! address-keyed one answer another address).
//!
//! Per thread, 2 ways of 64-byte entries (`VICTORY_SLOT_WITNESS_LOG2` sets): no sharing, no tearing. A second level every thread
//! reads and fills is opt-in (`VICTORY_WITNESS_SHARED=1`, [`shared`]; the stamp-defer pool's workers use it by default).
//! Counters `stamp_witness.*`: [`counts`] says what each one means and how the misses and refusals split by cause.

use std::cell::RefCell;
#[cfg(test)]
use std::cell::Cell;

#[path = "stamp_witness_addr.rs"]
mod addr;
#[path = "stamp_witness_counts.rs"]
mod counts;
#[path = "stamp_witness_probe.rs"]
mod probe;
use counts::*;
#[cfg(test)]
pub(super) use counts::{N as COUNTERS, local_all, totals, totals_all};

/// Sets of the per-thread table (`VICTORY_SLOT_WITNESS_LOG2`, default 13 = 8192 sets of two, 1 MiB a thread). w132: 12.5k
/// slots a thread a frame against 16k entries, so a frame's records meet each other's evictions.
#[cold]
fn init_sets(slot: &std::sync::atomic::AtomicUsize) -> usize {
    let n = 1usize
        << std::env::var("VICTORY_SLOT_WITNESS_LOG2")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map_or(13, |n| n.clamp(6, 20));
    slot.store(n, std::sync::atomic::Ordering::Relaxed);
    n
}

#[inline]
fn sets() -> usize {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.load(std::sync::atomic::Ordering::Relaxed);
    if n != 0 { n } else { init_sets(&N) }
}

const VOLATILE: u32 = 1;
const KIND0: u32 = 2;
/// The witness is of an indexed heap slot: keyed by the slot's address too, and made in the heap epoch of `flags >> 16`.
const ADDR: u32 = 4;

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct W {
    /// [`digest`] of the slot's 32 bytes after the stamp (`0`: empty).
    digest: u64,
    /// `gens_now` at the scan that made it.
    world: u64,
    frame: u64,
    keys: [usize; 2],
    epochs: [u32; 2],
    frees: u32,
    /// `words[1]` of the record, whose entry a kind-0 witness watches.
    entry: u32,
    flags: u32,
}

const EMPTY: W = W { digest: 0, world: 0, frame: 0, keys: [0; 2], epochs: [0; 2], frees: 0, entry: 0, flags: 0 };

thread_local! {
    static TABLE: RefCell<Option<Box<[[W; 2]]>>> = const { RefCell::new(None) };
    /// The `gens_now` of this thread's previous scan (`world_moves`).
    static LAST_WORLD: std::cell::Cell<u64> = const { std::cell::Cell::new(u64::MAX) };
}

#[cfg(test)]
thread_local! {
    /// Tests and benches: `Some(on)` overrides the switch on this thread.
    pub(super) static TEST_ON: Cell<Option<bool>> = const { Cell::new(None) };
    /// The same for the shared level (`VICTORY_WITNESS_SHARED`).
    pub(super) static TEST_SHARED: Cell<Option<bool>> = const { Cell::new(None) };
}
#[cfg(test)]
pub(super) use addr::{TEST_INDEXED, TEST_REFRESH as TEST_WITNESS_REFRESH};

#[cold]
fn init_enabled(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_SLOT_WITNESS").is_some_and(|v| v == "0");
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// Whether table scans use witnesses (`VICTORY_SLOT_WITNESS`, on; `=0` off).
#[inline]
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(Cell::get) {
        return on;
    }
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&ON),
    }
}

/// Forgets this thread's witnesses (tests).
#[cfg(test)]
pub(super) fn clear() {
    TABLE.with(|t| *t.borrow_mut() = None);
    shared::clear();
}

#[inline]
fn digest(slot: u64) -> u64 {
    // SAFETY: a 32-byte descriptor slot of a readable table (`max_slots_at`).
    let q = unsafe { (slot as *const [u64; 4]).read_unaligned() };
    // Four multiply-xorshift rounds: a few ns against ~12 for xxh3 of 32 bytes, which a scan pays twice a slot
    // (one prefetch digest and a fresh lookup). The bytes are the title's and ours, not an attacker's.
    let mut h = q[0].wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h = (h ^ (h >> 32) ^ q[1]).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    h = (h ^ (h >> 29) ^ q[2]).wrapping_mul(0x1656_67B1_9E37_79F9);
    h = (h ^ (h >> 32) ^ q[3]).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h ^ (h >> 29)) | 1
}

#[inline]
fn set_of(digest: u64) -> usize {
    (digest >> 20) as usize & (sets() - 1)
}

/// What a slot is looked up by: the digest, and whether it is an indexed heap slot (address-keyed).
#[derive(Clone, Copy)]
struct Key {
    digest: u64,
    addr: bool,
}

/// How a witness that answers is entered in this thread's table: not at all, as one refreshed into this frame, or from the
/// shared level.
#[derive(Clone, Copy)]
enum Fresh {
    No,
    Local,
    Shared,
}

/// Why a witness of a slot's digest does not answer it.
#[derive(Clone, Copy)]
enum Why {
    Absent,
    Frame,
    World,
    Holds,
}

/// What one table scan knows: whether witnesses are used at all, and the frame and generation they must be of.
pub(super) struct Scan {
    on: bool,
    /// The shared level is used too (`VICTORY_WITNESS_SHARED`).
    shared: bool,
    /// Indexed heap slots get address-keyed witnesses (`VICTORY_WITNESS_INDEXED`).
    indexed: bool,
    /// A witness of an earlier frame is answered by touching its texture (`VICTORY_WITNESS_REFRESH`).
    refresh: bool,
    frame: u64,
    world: u64,
    /// `heap_transient::epoch()`, low 16 bits.
    heap: u32,
    /// The table this scan reads was announced by the fill hook (`probe::census`; true when not asked).
    filled: bool,
}

impl Scan {
    /// Read once at the start of a scan: a generation that moves during it only makes the witnesses made in it
    /// miss (they are made at this one), and a skip is the answer the scan would have had at its start.
    pub(super) fn begin() -> Scan {
        let on = enabled()
            && super::stamp_memo::enabled()
            && !crate::desc_trace::enabled()
            && !crate::phys::vram_tiles::coherent::observing();
        if !on {
            return Scan { on: false, shared: false, indexed: false, refresh: false, frame: 0, world: 0, heap: 0, filled: true };
        }
        let world = super::stamp_memo::gens_now();
        count(C_SCANS);
        if LAST_WORLD.with(|l| l.replace(world)) != world {
            count(C_WORLD_MOVES);
        }
        Scan {
            on,
            shared: shared::enabled(),
            indexed: addr::indexed_enabled(),
            refresh: addr::refresh_enabled(),
            frame: crate::frame::current(),
            world,
            heap: super::heap_transient::epoch() & 0xffff,
            filled: true,
        }
    }

    /// `VICTORY_WITNESS_CENSUS=1`: counts whether the title's fill hook announced `table` (diagnostic, changes nothing).
    #[inline]
    pub(super) fn note_fill(&mut self, table: u64) {
        if self.on && probe::census() {
            self.filled = super::table_fill::fill_gen_at(table).is_some();
            count(if self.filled { C_FILL_TABLES } else { C_NOFILL_TABLES });
        }
    }

    /// Whether witnesses are used in this scan (the scan then prefetches their lines, not the memo's).
    #[inline]
    pub(super) fn on(&self) -> bool {
        self.on
    }

    /// The lookup key of the slot at `slot`: `None` for an indexed heap slot when those get no witness.
    #[inline]
    fn key(&self, slot: u64) -> Option<Key> {
        let d = digest(slot);
        // A witness is keyed by the slot's bytes, not its address, outside the heap proper: a copy made in a transient slot
        // or a table outside the heap matches a slot of the heap holding the same record, and a skip there would drop the
        // per-address notes (`stamp_index`, `heap_owners`) its stamp owes. An indexed slot's witness is keyed by its own
        // address as well. Two relaxed loads for a slot outside the heap, one more bit inside it.
        if super::heap_transient::indexed(slot) {
            return self.indexed.then(|| Key { digest: addr::keyed(d, slot), addr: true });
        }
        Some(Key { digest: d, addr: false })
    }

    /// Prefetch stage A for the slot at `slot`: the pair of witness lines its bytes hash to.
    #[inline]
    pub(super) fn stage_a(&self, slot: u64) -> u64 {
        let Some(k) = self.key(slot) else { return 0 };
        let pair = TABLE.with(|t| t.borrow().as_ref().map(|t| std::ptr::from_ref(&t[set_of(k.digest)]).cast::<u8>()));
        if let Some(p) = pair {
            super::stamp_memo::prefetch::line(p);
            super::stamp_memo::prefetch::line(p.wrapping_add(64));
        }
        if self.shared {
            shared::prefetch(k.digest);
        }
        k.digest
    }

    /// The digest from stage A is only a prefetch hint. The actual skip always
    /// hashes the current slot again, even if a hint hits.
    #[inline]
    pub(super) fn stage_b(&self, d: u64) -> bool {
        if d == 0 {
            return false;
        }
        let found = TABLE.with(|t| t.borrow().as_ref().and_then(|t| t[set_of(d)].iter().find(|w| w.digest == d).copied()));
        let Some(w) = found else { return self.shared && shared::known(d) };
        if w.flags & KIND0 != 0 {
            crate::descriptor::prefetch_frees(w.entry);
        }
        for k in w.keys {
            if k != 0 {
                crate::target::prefetch_dirty(k);
                super::table_shared::prefetch_epoch(k);
            }
        }
        true
    }

    /// Whether the slot at `slot` is left alone: a witness of its bytes holds. Notes the textures it used.
    #[inline]
    pub(super) fn skip(&self, slot: u64) -> bool {
        if !self.on {
            return false;
        }
        let Some(k) = self.key(slot) else {
            count(C_INDEXED);
            if !self.filled {
                count(C_NOFILL_INDEXED);
            }
            return false;
        };
        let found = TABLE.with(|t| {
            let t = t.borrow();
            let pair = t.as_ref()?.get(set_of(k.digest))?;
            pair.iter().find(|w| w.digest == k.digest).copied()
        });
        let mut why = Why::Absent;
        let mut hit = None;
        if let Some(w) = found {
            match self.usable(&w, k) {
                Ok(w2) => hit = Some((w2, if w2.frame != w.frame { Fresh::Local } else { Fresh::No })),
                Err(y) => why = y,
            }
        }
        if hit.is_none() && self.shared {
            // The thread's own table has none that holds: another thread may have made one this frame.
            if let Some(w) = shared::get(k.digest) {
                match self.usable(&w, k) {
                    Ok(w2) => {
                        count(C_SHARED_HIT);
                        hit = Some((w2, Fresh::Shared));
                    }
                    Err(y) => why = if matches!(why, Why::Absent) { y } else { why },
                }
            }
        }
        let Some((w, fresh)) = hit else {
            self.missed(k, why);
            return false;
        };
        match fresh {
            Fresh::No => {}
            Fresh::Shared => self.promote(w),
            Fresh::Local => {
                self.promote(w);
                // A witness refreshed into this frame is of use to the other threads' tables too.
                if self.shared && shared::put(&w, self.frame) {
                    count(C_SHARED_PUT);
                }
            }
        }
        if super::table_shared::recording() {
            for key in w.keys {
                super::table_shared::note_texture(key, w.flags & VOLATILE != 0);
            }
        }
        count(C_SKIP);
        if k.addr {
            count(C_ADDR_SKIP);
        }
        true
    }

    /// Counts a miss and its cause.
    #[cold]
    fn missed(&self, k: Key, why: Why) {
        count(C_MISS);
        count(match why {
            Why::Absent => {
                if self.set_is_live(k.digest) {
                    count(C_MISS_ABSENT_FULL);
                }
                C_MISS_ABSENT
            }
            Why::Frame => C_MISS_FRAME,
            Why::World => C_MISS_WORLD,
            Why::Holds => C_MISS_HOLDS,
        });
    }

    /// Whether both ways of the set of `digest` hold witnesses that still answer this frame (a new one evicts one).
    fn set_is_live(&self, digest: u64) -> bool {
        TABLE.with(|t| {
            t.borrow().as_ref().is_some_and(|t| {
                t[set_of(digest)].iter().all(|w| w.digest != 0 && w.world == self.world && (w.frame == self.frame || w.frame == u64::MAX))
            })
        })
    }

    /// `w`, a witness of the digest of a slot, as it answers for it in this scan: itself, or itself of this frame after the
    /// texture's touch; or why not.
    #[inline]
    fn usable(&self, w: &W, k: Key) -> Result<W, Why> {
        if (w.flags & ADDR != 0) != k.addr || (k.addr && (w.flags >> 16) != self.heap) {
            // (Another heap, or a digest of the other kind: no witness of this slot.)
            return Err(if k.addr && w.flags & ADDR != 0 { Why::World } else { Why::Absent });
        }
        if w.world != self.world {
            return Err(Why::World);
        }
        if !still_holds(w) {
            return Err(Why::Holds);
        }
        if w.frame == self.frame || w.frame == u64::MAX {
            return Ok(*w);
        }
        // Of an earlier frame: the memo's first stamp of a frame touches the texture, and so does this.
        if self.refresh && w.flags & VOLATILE == 0 && super::stamp_memo::refresh_keys(false, w.keys) {
            count(C_REFRESHED);
            return Ok(W { frame: self.frame, ..*w });
        }
        if self.refresh {
            count(C_REFRESH_FAILED);
        }
        Err(Why::Frame)
    }

    /// Enters `w` in this thread's table (the newer way first).
    fn promote(&self, w: W) {
        TABLE.with(|t| {
            let mut t = t.borrow_mut();
            let t = t.get_or_insert_with(|| vec![[EMPTY; 2]; sets()].into_boxed_slice());
            let pair = &mut t[set_of(w.digest)];
            if pair[0].digest != w.digest {
                pair[1] = pair[0];
            }
            pair[0] = w;
        });
    }

    /// The scan's stamp of a slot did not settle (`Stamp::Retry`): no witness can be made.
    #[inline]
    pub(super) fn retried(&self) {
        if self.on {
            count(C_RETRY);
        }
    }

    /// The scan stamped the record `words` into `slot` and it came out settled: remember the slot's bytes.
    pub(super) fn record(&self, slot: u64, words: [u32; 3]) {
        if !self.on {
            return;
        }
        if !self.indexed && super::heap_transient::indexed(slot) {
            count(C_INDEXED);
            return;
        }
        let p = match super::stamp_memo::peek(words, self.frame, self.world) {
            Ok(p) => p,
            Err(why) => {
                count(C_REFUSED);
                if matches!(why, super::stamp_memo::NoPeek::NoMemo) && words[2] >> 30 != 0 && probe::run_probe() {
                    count(if probe::seen_again(digest(slot), self.frame) { C_RUN_REPEAT } else { C_RUN_SEEN });
                }
                count(match (why, words[2] >> 30) {
                    (super::stamp_memo::NoPeek::Stale(cause), _) => {
                        count(match cause {
                            super::stamp_memo::Stale::Frame => C_STALE_FRAME,
                            super::stamp_memo::Stale::Unfixed => C_STALE_UNFIXED,
                            super::stamp_memo::Stale::World => C_STALE_WORLD,
                            super::stamp_memo::Stale::Other => C_STALE_OTHER,
                        });
                        C_REFUSED_STALE
                    }
                    (_, 1) => C_NOMEMO_CONST,
                    (_, 2) => C_NOMEMO_PLACED,
                    // (Kind 0, or a kind the memo never holds.)
                    _ => C_NOMEMO_ENTRY,
                });
                return;
            }
        };
        if !super::stamp_cas::holds(slot, p.dev, p.size, p.word6) {
            count(C_REFUSED);
            count(C_REFUSED_CAS);
            return;
        }
        // SAFETY: a 32-byte descriptor slot of a readable table.
        let now = unsafe { (slot as *const [u32; 3]).read_unaligned() };
        if now != words {
            return;
        }
        let Some(k) = self.key(slot) else { return };
        // The bytes just hashed must be the stamped ones: a writer that blanked the stamp (`stamp_defer` stamps while the
        // title may still fill the table) between the first check and the hash would make a witness for an unstamped slot.
        if !super::stamp_cas::holds(slot, p.dev, p.size, p.word6) {
            count(C_REFUSED);
            count(C_REFUSED_CAS);
            return;
        }
        let w = W {
            digest: k.digest,
            world: self.world,
            // No texture key, no frame rule (as the memo hit).
            frame: if p.keys[0] != 0 { self.frame } else { u64::MAX },
            keys: p.keys,
            epochs: p.epochs,
            frees: p.frees,
            entry: words[1],
            flags: u32::from(p.volatile) * VOLATILE
                | u32::from(words[2] >> 30 == 0) * KIND0
                | if k.addr { ADDR | self.heap << 16 } else { 0 },
        };
        if self.shared && shared::put(&w, self.frame) {
            count(C_SHARED_PUT);
        }
        self.promote(w);
        count(C_RECORD);
        if k.addr {
            count(C_ADDR_RECORD);
        }
    }
}

/// The checks a memo hit makes per key and per entry, which no generation tells.
#[inline]
fn still_holds(w: &W) -> bool {
    for (&k, &e) in w.keys.iter().zip(&w.epochs) {
        if k != 0 && (super::table_shared::key_epoch(k) != e || crate::target::is_dirty(k)) {
            return false;
        }
    }
    w.flags & KIND0 == 0 || crate::descriptor::entry_frees(w.entry) == w.frees
}

#[path = "stamp_witness_shared.rs"]
mod shared;

#[cfg(test)]
pub(super) use shared::WORKER_SHARED;

/// Marks the calling thread a stamp-pool worker (its scans use the shared witness level).
pub(super) fn mark_pool_worker() {
    shared::mark_pool_worker();
}

#[cfg(test)]
#[path = "stamp_witness_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "stamp_witness_addr_tests.rs"]
mod addr_tests;
