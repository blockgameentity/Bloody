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
//!   remake checks, as before: `stamp_memo::refresh_frame`);
//! - the memo's generations are those it was made at (`gens_now`: a mirror or import retired or moved, so every
//!   device address is asked again, and the coarse page marks `stamp_index` keeps for the table slots are set again
//!   by that stamp);
//! - the checks a memo hit makes per key are made per key: the retire count of each texture key, the dirty mark, a
//!   kind-0 record's entry frees (all loads of lines the title's writers touch rarely).
//!
//! A skipped slot still tells the table entry which textures it used (`table_shared::note_texture`), and the memo
//! hit's other effects (`stamp_index` note of a slot already noted by a copy of the same bytes, a `heap_owners`
//! note, which is for heap slots only) are not owed: a slot in the descriptor heap is never given a witness, and is
//! never left alone by one (`skip` refuses `heap_transient::indexed` slots; `indexed` counts both refusals).
//!
//! Per thread, 2 ways of 64-byte entries (`VICTORY_SLOT_WITNESS_LOG2` sets): no sharing, no tearing. A second level every thread
//! reads and fills is opt-in (`VICTORY_WITNESS_SHARED=1`, [`shared`]). Counters
//! `stamp_witness.{skip,miss,record,refused,shared_hit,shared_put,retry,indexed}`.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Sets of the per-thread table (`VICTORY_SLOT_WITNESS_LOG2`, default 13 = 8192 sets of two, 1 MiB a thread). w132: 12.5k
/// slots a thread a frame against 16k entries, so a frame's records meet each other's evictions.
fn sets() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        1usize << std::env::var("VICTORY_SLOT_WITNESS_LOG2").ok().and_then(|v| v.trim().parse::<u32>().ok()).map_or(13, |n| n.clamp(6, 20))
    })
}

const VOLATILE: u32 = 1;
const KIND0: u32 = 2;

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
}

#[cfg(test)]
thread_local! {
    /// Tests and benches: `Some(on)` overrides the switch on this thread.
    pub(super) static TEST_ON: Cell<Option<bool>> = const { Cell::new(None) };
    /// The same for the shared level (`VICTORY_WITNESS_SHARED`).
    pub(super) static TEST_SHARED: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Whether table scans use witnesses (`VICTORY_SLOT_WITNESS`, on; `=0` off).
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_SLOT_WITNESS").is_some_and(|v| v == "0"))
}

static SKIP: AtomicU64 = AtomicU64::new(0);
static MISS: AtomicU64 = AtomicU64::new(0);
static RECORD: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static SHARED_HIT: AtomicU64 = AtomicU64::new(0);
static SHARED_PUT: AtomicU64 = AtomicU64::new(0);
static RETRY: AtomicU64 = AtomicU64::new(0);
static INDEXED: AtomicU64 = AtomicU64::new(0);

const COUNTERS: [(&str, &AtomicU64); 8] = [
    ("skip", &SKIP),
    ("miss", &MISS),
    ("record", &RECORD),
    ("refused", &REFUSED),
    ("shared_hit", &SHARED_HIT),
    ("shared_put", &SHARED_PUT),
    ("retry", &RETRY),
    ("indexed", &INDEXED),
];
const C_SKIP: usize = 0;
const C_MISS: usize = 1;
const C_RECORD: usize = 2;
const C_REFUSED: usize = 3;
const C_SHARED_HIT: usize = 4;
const C_SHARED_PUT: usize = 5;
const C_RETRY: usize = 6;
const C_INDEXED: usize = 7;

thread_local! {
    static HERE: [Cell<u32>; 8] = const { [const { Cell::new(0) }; 8] };
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (n, v) in COUNTERS {
        out.push((format!("stamp_witness.{n}"), v.load(Relaxed)));
    }
}

/// Counted per thread and added in batches (a shared line per slot would cost what the witness saves).
#[inline]
fn count(i: usize) {
    HERE.with(|h| {
        let n = h[i].get() + 1;
        if n < 256 {
            h[i].set(n);
        } else {
            h[i].set(0);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::counters::register_provider(fields));
            COUNTERS[i].1.fetch_add(u64::from(n), Relaxed);
        }
    });
}

/// The counters so far, this thread's unflushed counts included (tests, bench): skip, miss, record, refused.
#[cfg(test)]
pub(super) fn totals() -> [u64; 8] {
    let mut out = [0; 8];
    HERE.with(|h| {
        for (i, (_, v)) in COUNTERS.into_iter().enumerate() {
            out[i] = v.load(Relaxed) + u64::from(h[i].get());
        }
    });
    out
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

/// What one table scan knows: whether witnesses are used at all, and the frame and generation they must be of.
pub(super) struct Scan {
    on: bool,
    /// The shared level is used too (`VICTORY_WITNESS_SHARED`).
    shared: bool,
    frame: u64,
    world: u64,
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
            return Scan { on: false, shared: false, frame: 0, world: 0 };
        }
        Scan { on, shared: shared::enabled(), frame: crate::frame::current(), world: super::stamp_memo::gens_now() }
    }

    /// Whether witnesses are used in this scan (the scan then prefetches their lines, not the memo's).
    #[inline]
    pub(super) fn on(&self) -> bool {
        self.on
    }

    /// Prefetch stage A for the slot at `slot`: the pair of witness lines its bytes hash to.
    #[inline]
    pub(super) fn stage_a(&self, slot: u64) -> u64 {
        let d = digest(slot);
        let pair = TABLE.with(|t| t.borrow().as_ref().map(|t| std::ptr::from_ref(&t[set_of(d)]).cast::<u8>()));
        if let Some(p) = pair {
            super::stamp_memo::prefetch::line(p);
            super::stamp_memo::prefetch::line(p.wrapping_add(64));
        }
        if self.shared {
            shared::prefetch(d);
        }
        d
    }

    /// The digest from stage A is only a prefetch hint. The actual skip always
    /// hashes the current slot again, even if a hint hits.
    #[inline]
    pub(super) fn stage_b(&self, d: u64) -> bool {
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
        // A witness is keyed by the slot's bytes, not its address: a copy made in a transient slot or a table outside
        // the heap matches a slot of the heap proper holding the same record, and a skip there would drop the
        // per-address notes (`stamp_index`, `heap_owners`) its stamp owes. `record` never makes a witness at such a
        // slot, but this lookup is by bytes. Two relaxed loads for a slot outside the heap, one more bit inside it.
        if super::heap_transient::indexed(slot) {
            count(C_INDEXED);
            return false;
        }
        let d = digest(slot);
        let found = TABLE.with(|t| {
            let t = t.borrow();
            let pair = t.as_ref()?.get(set_of(d))?;
            pair.iter().find(|w| w.digest == d).copied()
        });
        let w = match found {
            Some(w) if self.usable(&w) => w,
            _ => {
                // The thread's own table has none that holds: another thread may have made one this frame.
                let Some(w) = self.shared.then(|| shared::get(d)).flatten().filter(|w| self.usable(w)) else {
                    count(C_MISS);
                    return false;
                };
                self.promote(w);
                count(C_SHARED_HIT);
                w
            }
        };
        if super::table_shared::recording() {
            for k in w.keys {
                super::table_shared::note_texture(k, w.flags & VOLATILE != 0);
            }
        }
        count(C_SKIP);
        true
    }

    /// Whether `w`, a witness of the bytes of a slot, still answers for it in this scan.
    #[inline]
    fn usable(&self, w: &W) -> bool {
        (w.frame == self.frame || w.frame == u64::MAX) && w.world == self.world && still_holds(w)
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
        if super::heap_transient::indexed(slot) {
            count(C_INDEXED);
            return;
        }
        let Some(p) = super::stamp_memo::peek(words, self.frame, self.world) else {
            count(C_REFUSED);
            return;
        };
        if !super::stamp_cas::holds(slot, p.dev, p.size, p.word6) {
            count(C_REFUSED);
            return;
        }
        // SAFETY: a 32-byte descriptor slot of a readable table.
        let now = unsafe { (slot as *const [u32; 3]).read_unaligned() };
        if now != words {
            return;
        }
        let d = digest(slot);
        // The bytes just hashed must be the stamped ones: a writer that blanked the stamp (`stamp_defer` stamps while the
        // title may still fill the table) between the first check and the hash would make a witness for an unstamped slot.
        if !super::stamp_cas::holds(slot, p.dev, p.size, p.word6) {
            count(C_REFUSED);
            return;
        }
        let w = W {
            digest: d,
            world: self.world,
            // No texture key, no frame rule (as the memo hit).
            frame: if p.keys[0] != 0 { self.frame } else { u64::MAX },
            keys: p.keys,
            epochs: p.epochs,
            frees: p.frees,
            entry: words[1],
            flags: u32::from(p.volatile) * VOLATILE | u32::from(words[2] >> 30 == 0) * KIND0,
        };
        if self.shared && shared::put(&w, self.frame) {
            count(C_SHARED_PUT);
        }
        self.promote(w);
        count(C_RECORD);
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

