//! `VICTORY_SHADOW_COPY` (off since w427; `=1` = 6 helper threads, `=<n>` from 2 that many; off: range after range, a piece at a time; runtime, no warm): the bytes of
//! all members of a move go into one staging buffer side by side and to VRAM in one submission.
//!
//! **Why.** Title submissions are held and the GPU has nothing to do while a move copies. In w421 that ran at 417 MB/s (600 MB in 1.44 s). For each piece of each range the old way
//! allocates, maps, fills and frees a new staging buffer (after a read into another buffer), makes a command pool and a fence, submits on the queue that all texture
//! uploads share, and waits. A map or an unmap waits for `mmap_lock`, behind the title's own (`mmap_census` of w407 and w421: `vram-shadow` in `munmap` for 1-64 ms at a time).
//!
//! **Now.** The staging buffer is made before a gate is taken and kept for [`KEEP`] (so nothing is mapped while a submission is held). Threads on the E cores read the backing
//! straight into it, [`STEP`] at a time, members in order. One submission on the tile copy queue takes all of it (`victory_vulkan::scatter`), one wait. More than
//! [`ROOM`] goes in rounds.
//!
//! **What stays** as `making.rs` says: every gate is held from before the first read until the state is set. Before each piece the member's abort, the seal, `most` (only before a
//! member's first piece: `Why::Later`) and the fill limit are looked at, and the abort and the seal again before the submission. Nothing is published here.
//!
//! **Not the GPU from the import.** The imports of title memory are not shared with the transfer family, and a chunk is freed once the *title's* submissions are done
//! (`remap::retire`): a copy on another queue would have to be counted there too, or a remap during it frees what it reads.
//!
//! Counters `vram_shadow.batch.{copy_read_us,copy_staging_us,copy_wait_us}` (reading the backing; staging buffers made, and with `=0` filled and freed; submit and wait), either way;
//! `copy_sends` (submissions of this way) and `copy_alone` (ranges copied the old way).

use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use victory_vulkan::scatter::Scatter;

use super::C_BYTES_UP;
use super::device::{Seg, device};
use super::life::{Shadow, Why, each_part};
use super::making::fill_limit;

/// The staging buffer at most: a batch's bytes, and the longest range.
const ROOM: u64 = 64 << 20;
const ROOM_LEAST: u64 = 4 << 20;
/// One read.
const STEP: usize = 1 << 20;
/// Where a range's bytes begin in the staging buffer.
const ALIGN: u64 = 64;
/// An unused staging buffer is freed after this.
const KEEP: Duration = Duration::from_secs(10);
const HELPERS: usize = 6;

static READ_US: AtomicU64 = AtomicU64::new(0);
static STAGING_US: AtomicU64 = AtomicU64::new(0);
static WAIT_US: AtomicU64 = AtomicU64::new(0);
static SENDS: AtomicU64 = AtomicU64::new(0);
static ALONE: AtomicU64 = AtomicU64::new(0);

pub(super) fn counts() -> [(&'static str, u64); 5] {
    [("copy_read_us", &READ_US), ("copy_staging_us", &STAGING_US), ("copy_wait_us", &WAIT_US), ("copy_sends", &SENDS), ("copy_alone", &ALONE)].map(|(n, v)| (n, v.load(Relaxed)))
}

/// A range was copied the old way in `us`, of which `staging` and `wait`.
pub(super) fn note_alone(us: u64, staging: u64, wait: u64) {
    READ_US.fetch_add(us.saturating_sub(staging + wait), Relaxed);
    STAGING_US.fetch_add(staging, Relaxed);
    WAIT_US.fetch_add(wait, Relaxed);
    ALONE.fetch_add(1, Relaxed);
}

fn timed<R>(sum: &AtomicU64, f: impl FnOnce() -> R) -> R {
    let began = Instant::now();
    let r = f();
    sum.fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    r
}

fn helpers(var: Option<&str>, cpus: usize) -> usize {
    match var.and_then(|v| v.trim().parse().ok()) {
        None | Some(0) => 0,
        Some(n @ 2..) => usize::min(n, 16),
        _ => HELPERS.min(cpus / 2).max(1),
    }
}

/// The threads that read; `None`: the old way.
fn crew() -> Option<&'static rayon::ThreadPool> {
    static CREW: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    CREW.get_or_init(|| {
        let n = helpers(std::env::var("VICTORY_SHADOW_COPY").ok().as_deref(), std::thread::available_parallelism().map_or(2, |n| n.get()));
        (n > 0).then(|| make_crew(n)).flatten()
    })
    .as_ref()
}

fn make_crew(n: usize) -> Option<rayon::ThreadPool> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .thread_name(|i| format!("shadow-copy-{i}"))
        .start_handler(|_| victory_core::topology::pin_background_worker())
        .build()
        .inspect_err(|e| tracing::warn!(%e, "VICTORY_SHADOW_COPY: no threads; ranges are copied one after another"))
        .ok()
}

/// A range to read.
pub(super) trait Load: Sync {
    fn bytes(&self) -> u64;
    fn segs(&self) -> &[Seg];
    fn aborted(&self) -> bool;
}

impl Load for Arc<Shadow> {
    fn bytes(&self) -> u64 {
        self.plan.len()
    }

    fn segs(&self) -> &[Seg] {
        &self.segs
    }

    fn aborted(&self) -> bool {
        self.life.is_aborted()
    }
}

/// `len` staged bytes at `from`, to `off` of member `member`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Part {
    member: usize,
    off: u64,
    from: u64,
    len: u64,
}

/// The staging buffer and the way from there into VRAM.
trait Ship {
    fn room(&mut self) -> Option<&mut [u8]>;
    /// One submission; it has ended when this returns.
    fn send(&mut self, parts: &[Part]) -> Result<(), String>;
}

struct Device<'a> {
    scatter: &'a mut Scatter,
    members: &'a [Arc<Shadow>],
}

impl Ship for Device<'_> {
    fn room(&mut self) -> Option<&mut [u8]> {
        self.scatter.bytes_mut()
    }

    fn send(&mut self, parts: &[Part]) -> Result<(), String> {
        let puts: Vec<_> = parts.iter().map(|p| self.members[p.member].buf.put(p.off, p.from, p.len)).collect();
        self.scatter.send(device()?, &puts)
    }
}

/// The staging buffer and when it was last used.
static KEPT: Mutex<Option<(Scatter, Instant)>> = Mutex::new(None);

/// A staging buffer for a move of `bytes`; no gate is held.
pub(super) fn ready(bytes: u64) {
    if crew().is_none() {
        return;
    }
    let mut kept = KEPT.lock();
    let want = bytes.saturating_add(ALIGN * 64).clamp(ROOM_LEAST, ROOM);
    if let Some((_, used)) = kept.as_mut().filter(|(s, _)| s.size() >= want && !s.stuck()) {
        *used = Instant::now();
        return;
    }
    // The old one goes first: never two.
    *kept = None;
    let made = timed(&STAGING_US, || Scatter::new(device()?, want.next_power_of_two()));
    match made {
        Ok(s) => *kept = Some((s, Instant::now())),
        Err(e) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(%e, "VICTORY_SHADOW_COPY: no staging buffer; ranges are copied one after another"));
        }
    }
}

/// Once a tick: an unused staging buffer goes.
pub(super) fn rest() {
    let mut kept = KEPT.lock();
    if kept.as_ref().is_some_and(|(_, used)| used.elapsed() > KEEP) {
        *kept = None;
    }
}

/// `Member::fill_all` of the shadows.
pub(super) fn fill_all(members: &[Arc<Shadow>], most: Duration, stop: &(dyn Fn() -> bool + Sync)) -> Option<Vec<Result<(), Why>>> {
    let crew = crew()?;
    let mut kept = KEPT.lock();
    let (scatter, used) = kept.as_mut().filter(|(s, _)| !s.stuck())?;
    let out = copy(members, &mut Device { scatter, members }, crew, most, fill_limit(), stop);
    *used = Instant::now();
    let slow = members.iter().zip(&out).find(|(_, r)| matches!(r, Err(Why::Slow)));
    if let Some((sh, _)) = slow {
        tracing::warn!(start = format_args!("{:#x}", sh.plan.start), len = sh.plan.len(), "VICTORY_VRAM_SHADOW: the copy into VRAM is too slow; no shadow for this range");
    }
    Some(out)
}

/// What goes in each submission: members in order, each at an [`ALIGN`]ed place, `room` bytes at most.
fn rounds(lens: impl Iterator<Item = u64>, room: u64) -> Vec<Vec<Part>> {
    let (mut all, mut round, mut at) = (Vec::new(), Vec::new(), 0u64);
    for (member, len) in lens.enumerate() {
        let mut off = 0;
        while off < len {
            let mut from = at.next_multiple_of(ALIGN);
            if from >= room {
                all.push(std::mem::take(&mut round));
                from = 0;
            }
            let n = (len - off).min(room - from);
            round.push(Part { member, off, from, len: n });
            (off, at) = (off + n, from + n);
        }
    }
    if !round.is_empty() {
        all.push(round);
    }
    all
}

/// One read of the backing.
struct Piece<'a> {
    member: usize,
    /// The member's first.
    first: bool,
    seg: &'a Seg,
    /// Offset in the backing.
    at: u64,
    out: &'a mut [u8],
}

/// The reads of a round. `None`: the segments of a member do not cover it.
fn pieces<'a, L: Load>(members: &'a [L], round: &[Part], mut room: &'a mut [u8]) -> Option<Vec<Piece<'a>>> {
    let (mut all, mut at) = (Vec::new(), 0u64);
    for p in round {
        let (_, rest) = std::mem::take(&mut room).split_at_mut_checked((p.from - at) as usize)?;
        let (mut out, rest) = rest.split_at_mut_checked(p.len as usize)?;
        (room, at) = (rest, p.from + p.len);
        let mut covered = 0;
        each_part(members[p.member].segs(), p.off, p.len, |seg, so, n, pos| {
            if pos != covered {
                return None;
            }
            covered += n;
            let (mine, rest) = std::mem::take(&mut out).split_at_mut_checked(n as usize)?;
            out = rest;
            for (i, out) in mine.chunks_mut(STEP).enumerate() {
                let done = (i * STEP) as u64;
                all.push(Piece { member: p.member, first: p.off + pos + done == 0, seg, at: seg.at + so + done, out });
            }
            Some(())
        })?;
        if covered != p.len {
            return None;
        }
    }
    Some(all)
}

const FINE: u8 = 0;
const ABORTED: u8 = 1;
const LATER: u8 = 2;
const SLOW: u8 = 3;
const UNREAD: u8 = 4;
const UNSENT: u8 = 5;

/// How each member fares; the first thing that goes wrong stays.
struct Fates(Vec<AtomicU8>);

impl Fates {
    fn fine(&self, i: usize) -> bool {
        self.0[i].load(Relaxed) == FINE
    }

    fn fail(&self, i: usize, how: u8) {
        let _ = self.0[i].compare_exchange(FINE, how, Relaxed, Relaxed);
    }
}

/// Reads all members through `ship`, beside the threads of `crew`.
fn copy<L: Load>(members: &[L], ship: &mut dyn Ship, crew: &rayon::ThreadPool, most: Duration, limit: Duration, stop: &(dyn Fn() -> bool + Sync)) -> Vec<Result<(), Why>> {
    let began = Instant::now();
    let fates = Fates(members.iter().map(|_| AtomicU8::new(FINE)).collect());
    let mut unsent = String::new();
    // Whether a member was let through: at least one is, however long it took to get here.
    let mut any = false;
    let room = ship.room().map_or(0, |b| b.len() as u64);
    let plan = if room == 0 { Vec::new() } else { rounds(members.iter().map(Load::bytes), room) };
    if room == 0 {
        (0..members.len()).for_each(|i| fates.fail(i, UNREAD));
    }
    for round in plan {
        if round.iter().all(|p| !fates.fine(p.member)) {
            continue;
        }
        let Some(todo) = ship.room().and_then(|room| pieces(members, &round, room)) else {
            round.iter().for_each(|p| fates.fail(p.member, UNREAD));
            continue;
        };
        let hands = todo.len();
        let queue = Mutex::new((todo.into_iter(), any));
        // Under the lock, so that members are let through in order.
        let next = || {
            let mut q = queue.lock();
            loop {
                let p = q.0.next()?;
                if !fates.fine(p.member) {
                    continue;
                }
                let spent = began.elapsed();
                if stop() || members[p.member].aborted() {
                    fates.fail(p.member, ABORTED);
                } else if p.first && q.1 && spent > most {
                    fates.fail(p.member, LATER);
                } else if spent > limit {
                    fates.fail(p.member, SLOW);
                } else {
                    q.1 = true;
                    return Some(p);
                }
            }
        };
        let work = || {
            while let Some(p) = next() {
                if !crate::phys::backing_io::read_into(p.seg.held.fd(), p.at, p.out) {
                    fates.fail(p.member, UNREAD);
                }
            }
        };
        timed(&READ_US, || {
            crew.in_place_scope(|s| {
                // This thread reads too.
                (1..hands.min(crew.current_num_threads() + 1)).for_each(|_| s.spawn(|_| work()));
                work();
            });
        });
        any = queue.into_inner().1;
        let broke = stop();
        let whole: Vec<Part> = round
            .iter()
            .filter(|p| {
                if broke || members[p.member].aborted() {
                    fates.fail(p.member, ABORTED);
                }
                fates.fine(p.member)
            })
            .copied()
            .collect();
        if whole.is_empty() {
            continue;
        }
        SENDS.fetch_add(1, Relaxed);
        if let Err(e) = timed(&WAIT_US, || ship.send(&whole)) {
            whole.iter().for_each(|p| fates.fail(p.member, UNSENT));
            unsent = e;
        } else {
            C_BYTES_UP.fetch_add(whole.iter().map(|p| p.len).sum(), Relaxed);
        }
    }
    let why = |fate| match fate {
        ABORTED => Why::Aborted,
        LATER => Why::Later,
        SLOW => Why::Slow,
        UNREAD => Why::Device("backing bytes".into()),
        _ => Why::Device(unsent.clone()),
    };
    fates.0.into_iter().map(AtomicU8::into_inner).map(|f| if f == FINE { Ok(()) } else { Err(why(f)) }).collect()
}

#[cfg(all(test, target_os = "linux"))]
#[path = "tests_together.rs"]
mod tests;
