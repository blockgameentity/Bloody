//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

pub(crate) mod heap_owners;
pub(crate) mod heap_index;
pub(crate) mod heap_roots;
#[cfg(not(windows))]
pub(crate) mod indirect_stats;
pub(crate) mod roots;
pub(crate) mod root_kinds;
mod stamp;
mod stamp_cas;
pub(crate) mod stamp_census;
mod texbuf;
pub(crate) use stamp::{seal_of, SLOT_MARK};
pub(crate) mod table_cache;
pub(crate) mod tex_lazy;
pub(crate) mod views;

#[cfg(windows)]
pub(crate) mod thin;

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: parking_lot::Mutex<Vec<Upload>>,
    /// The Vulkan recording of the same calls ([`crate::record`]).
    ///
    /// Not gated, and not a fallback: a `/` list records its draw and
    /// dispatch calls here on every target, so the console's command stream
    /// exists as a value whether or not the host D3D12 path is compiled in.
    /// That is the port's direction of travel — the host half is what is
    /// being deleted — and it is what makes the recording testable and
    /// countable with no GPU at all.
    vulkan: parking_lot::Mutex<crate::record::List>,
    #[cfg(windows)]
    host: Option<crate::host::HostList>,
    #[cfg(windows)]
    state: parking_lot::Mutex<crate::draw::State>,
    /// The parts of the recording before `host`, in order, each closed: the
    /// list is cut at its waits for memory values ([`cut`]).
    #[cfg(windows)]
    earlier: Vec<Part>,
    /// The waits recorded before the first work of `host`: the queue stands
    /// at them before it runs `host`.
    #[cfg(windows)]
    gate: Vec<ValueWait>,
    /// With `VICTORY_THIN=1`, of a list the title has: what it wrote down
    /// ([`thin`]; then there is no `host`).
    #[cfg(windows)]
    thin: thin::Front,
}

impl Drop for List {
    fn drop(&mut self) {
        roots::drop_list(std::ptr::from_ref::<List>(self) as This);
    }
}

/// One part of a title list cut at its waits: the waits the queue stands
/// at, then the host list that runs once they are met.
#[cfg(windows)]
struct Part {
    waits: Vec<ValueWait>,
    host: crate::host::HostList,
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU.
#[cfg(windows)]
fn with_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    with_state_on(host_list(this), this, f);
}

/// As [`with_state`], for a call that only changes what the next draw or
/// dispatch binds, which records nothing until then: not counted as a title
/// call ([`crate::host::HostList::title_call`]); an indirect execution held
/// back may still be joined if the binding stays as it was
/// ([`crate::indirect::merge`]).
#[cfg(windows)]
fn with_binding(this: This, f: impl FnOnce(&mut crate::draw::State)) {
    with_state_on(host_list_held(this), this, |_, s| f(s));
}



/// As [`with_state`], for a call that sets state straight onto the host
/// list and records no work (viewports, scissors, targets, the topology): a
/// mesh pipeline bound stays bound (`crate::mesh_rest`), so the state set
/// between mesh dispatches binds nothing again.
#[cfg(windows)]
fn with_set_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    let list = host_list_held(this);
    if let Some(list) = list {
        list.title_call_keeping_mesh();
    }
    with_state_on(list, this, f);
}

/// As [`with_state`], with `list`, the host list of `this` as it was taken.
#[cfg(windows)]
fn with_state_on(
    list: Option<&crate::host::HostList>,
    this: This,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State),
) {
    let Some(list) = list else { return };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    f(list, &mut state.lock());
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
}

/// Work of ours at a place in a title list (DLSS in place of the title's
/// FidelityFX upscaling, `crate::streamline`): it is given the host list
/// there and says whether it recorded into it; if it did, what the title set
/// is set again before the title's next draw or dispatch.
#[cfg(windows)]
pub(crate) type External = Box<dyn FnOnce(&crate::host::HostList) -> bool + Send>;

/// Runs `work` at this place of title list `this`: now, or, with
/// `VICTORY_THIN=1`, when the list's calls are translated (in their order).
/// False if the list records nowhere.
#[cfg(windows)]
pub(crate) fn external(this: This, work: External) -> bool {
    if this.is_null() {
        return false;
    }
    let work = match thin::put_external(this, work) {
        Ok(()) => return true,
        Err(work) => work,
    };
    if host_list(this).is_none() {
        return false;
    }
    run_external(this, work);
    true
}

/// [`external`]'s work on the list that records `this`'s calls.
#[cfg(windows)]
fn run_external(this: This, work: External) {
    with_state(this, |host, state| {
        if work(host) {
            state.replay(host);
        }
    });
}

/// The submission of `lists` has run: each gives its descriptor tables'
/// slots back ([`crate::draw::State::tables_done`]). A list cut at waits
/// keeps them: its state goes with its last part.
#[cfg(windows)]
pub(crate) fn tables_done(lists: &[This]) {
    for &this in lists {
        if this.is_null() {
            continue;
        }
        // SAFETY: the title passes our lists.
        let list = unsafe { &*this.cast::<List>() };
        if list.earlier.is_empty() {
            list.state.lock().tables_done();
        }
    }
}

/// The host list behind a title list, if there is a host GPU, for a call
/// that records into it: counted as a title call, which records an
/// indirect execution held back first ([`crate::host::HostList::title_call`]).
#[cfg(windows)]
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    let list = host_list_held(this)?;
    list.title_call();
    Some(list)
}

/// As [`host_list`], not counted as a title call and recording nothing:
/// for an indirect execution, which may join the one held back
/// ([`crate::indirect::merge`]), and for calls that only change the binding
/// ([`with_binding`]).
#[cfg(windows)]
fn host_list_held<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    unsafe { (*this.cast::<List>()).host.as_ref() }
}

/// The host side of a submitted list, taken from it: a queue that waits
/// for a fence runs it later, and the title may reset the list meanwhile.
/// With it go the upload memory and the dynamic descriptor slots its
/// commands name, kept until it has run.
#[cfg(windows)]
pub(crate) struct Detached {
    host: crate::host::HostList,
    _uploads: Vec<Upload>,
    _state: crate::draw::State,
}

#[cfg(windows)]
impl Detached {
    pub(crate) fn host(&self) -> &crate::host::HostList {
        &self.host
    }

    /// Releases this list's dynamic descriptor slots once its GPU submission
    /// has completed, without waiting for the full `bury_lag` allocator delay.
    pub(crate) fn release_tables(&mut self) {
        self._state.tables_done();
    }
}

/// A host list that has run and waits to be used again, the bytes of
/// upload memory it keeps, and when it was put there ([`idle_trim`]).
#[cfg(windows)]
struct Idle(crate::host::HostList, u64, u64);

// SAFETY: D3D12 objects are free-threaded, and an idle list is touched by
// nobody until it is taken out again.
#[cfg(windows)]
unsafe impl Send for Idle {}

/// Host lists that have run, reset and ready to record: the host side of
/// a list a queue held, or of a part of a list cut at a wait, is taken
/// from the title's list at its submission, and the title's list needs
/// another. Each was made new and thrown away after its run: a hundred a
/// frame in gameplay, each two command allocators and two lists, and for
/// four in ten a budget and an argument buffer (run 61: "104 host lists
/// made 21.2 ms" a frame, and the graphics kernel's time to free them).
#[cfg(windows)]
static IDLE: parking_lot::Mutex<(Vec<Idle>, u64)> = parking_lot::Mutex::new((Vec::new(), 0));

/// The most host lists kept idle (128 were too few: flights land several at
/// a time, so lists were thrown away and others made in the same frame, with
/// their preludes and buffers, 12 % of the submitting thread in the opening,
/// profile cpu-1), and the most upload memory they may keep
/// between them (a list keeps scratch chunks over a reset only while lists
/// do not share them, `VICTORY_SCRATCH_POOL=0`).
#[cfg(windows)]
const IDLE_MOST: (usize, u64) = (512, 256 << 20);

// Idle-list trim: memory stack by skornuta (skornuta/victory-memory-stack 57fb136, GPL-3.0),
// patch 13 (and the idle trim of its base).

/// Idle lists destroyed by [`idle_trim`] since the start.
#[cfg(windows)]
pub(crate) static TRIMMED_LISTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// After how many seconds an idle list nobody took is destroyed, with its
/// command allocators: `VICTORY_LIST_POOL_IDLE_S=<seconds>`, or with
/// `VICTORY_ALLOCATOR_TRIM=1` its time (`crate::host::allocator_trim`);
/// neither: never, as before. The pool is last in, first out, so the
/// oldest entries are the surplus of a spike.
#[cfg(windows)]
fn idle_trim() -> Option<u64> {
    static S: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("VICTORY_LIST_POOL_IDLE_S")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&s| s > 0)
            .or_else(crate::host::allocator_trim)
    })
}

/// How many of the first of `pushed_at` (oldest first) are older than
/// `max_age` at `now`.
#[cfg(windows)]
fn stale(pushed_at: impl Iterator<Item = u64>, now: u64, max_age: u64) -> usize {
    pushed_at.take_while(|&t| now.saturating_sub(t) > max_age).count()
}

/// Whether host lists that have run are used again (on by default;
/// `VICTORY_LIST_POOL=0`: each is made new and thrown away, as before).
#[cfg(windows)]
fn pools() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_POOL").is_none_or(|v| v != "0"))
}

/// A host list open for recording: one that has run, as a title's list is
/// after its reset, or a new one.
#[cfg(windows)]
fn fresh_list() -> Option<crate::host::HostList> {
    let idle = {
        let mut idle = IDLE.lock();
        let taken = idle.0.pop();
        if let Some(Idle(_, bytes, _)) = &taken {
            idle.1 -= bytes;
        }
        taken
    };
    match idle {
        Some(Idle(list, _, _)) => Some(list),
        None => crate::host::host().and_then(|h| h.new_list().ok()),
    }
}

/// The host sides of lists whose submission has run (submissions are
/// waited for; `ran` names the ones it ran, by their place in `lists`):
/// what they held is let go, as before, and the host lists are reset and
/// kept for [`fresh_list`].
#[cfg(windows)]
pub(crate) fn recycle(lists: Vec<Detached>, ran: &[usize]) {
    if !pools() {
        return;
    }
    for (i, Detached { host, _uploads, _state }) in lists.into_iter().enumerate() {
        // The descriptor slots and the upload memory its commands named.
        drop(_state);
        drop(_uploads);
        if !ran.contains(&i) {
            continue;
        }
        if IDLE.lock().0.len() >= IDLE_MOST.0 {
            // Its submission has run: its prelude serves another list.
            host.give_prelude();
            continue;
        }
        // As the title's reset does: what the list kept for its commands
        // goes, its allocators stay.
        host.reset();
        let bytes = host.scratch_kept();
        let mut idle = IDLE.lock();
        if idle.0.len() < IDLE_MOST.0 && idle.1 + bytes <= IDLE_MOST.1 {
            let now = crate::host::now_ms();
            idle.0.push(Idle(host, bytes, now));
            idle.1 += bytes;
            // With `VICTORY_ALLOCATOR_TRIM=1` (memory stack by skornuta,
            // skornuta/victory-memory-stack 57fb136, GPL-3.0): lists the
            // frames did not need for that long are destroyed, with their
            // allocators. Their submissions have run, as every idle list's.
            if let Some(secs) = idle_trim() {
                let n = stale(idle.0.iter().map(|i| i.2), now, secs * 1000);
                let gone: Vec<Idle> = idle.0.drain(..n).collect();
                idle.1 -= gone.iter().map(|i| i.1).sum::<u64>();
                TRIMMED_LISTS.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
                drop(idle);
                drop(gone);
            }
        }
    }
}

/// A wait for a memory value recorded into list `this`, with waits cut
/// into lists (`crate::queue::cuts`). On the console the queue runs the
/// list up to the wait, stands there until the value is in memory, and
/// runs on; the list's bottom-of-pipe writes before the wait are done by
/// then, and other queues may be waiting for exactly those. So the
/// recording is cut here: the host list so far is closed and kept as a
/// part of its own ([`Part`]), the title's calls record into a new host
/// list from here on, and the wait stands before that one. A submission
/// then gives the queue the parts in order ([`detach_parts`]).
///
/// A wait before any work (the first call after a reset, or a wait right
/// after another) cuts nothing: it joins the waits before the current
/// host list.
/// shortcut: a bottom-of-pipe write is done when its part has run, not at
/// its place in the part: a queue waiting for it starts later than on the
/// console, never earlier, and nothing can wait for itself that way (a
/// part has no wait after its first work).
#[cfg(windows)]
fn cut(this: This, wait: ValueWait) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_ref() else {
        return;
    };
    if current.untouched() {
        list.gate.push(wait);
        return;
    }
    let Some(fresh) = fresh_list() else {
        // shortcut: without a new host list the wait stands before the part
        // it was recorded in.
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("no host list for the part after a wait: the wait moves to the part's start"));
        list.gate.push(wait);
        return;
    };
    current.close();
    static CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::info!(parts = list.earlier.len() + 2, "a list is cut at a wait for a memory value");
    }
    if let Some(done) = list.host.replace(fresh) {
        let waits = std::mem::replace(&mut list.gate, vec![wait]);
        list.earlier.push(Part { waits, host: done });
    }
    // What the title set so far, on the new host list.
    if let Some(host) = list.host.as_ref() {
        list.state
            .lock()
            
            .replay(host);
    }
}

/// Whether list `this` recorded a wait for a memory value (with waits cut
/// into lists).
#[cfg(windows)]
pub(crate) fn cut_list(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: one of our lists, closed and submitted: nothing records
    // into it.
    let list = unsafe { &*this.cast::<List>() };
    !list.earlier.is_empty() || !list.gate.is_empty()
}

/// What a queue is given for submitted lists that were cut at their waits:
/// the waits it stands at, the host lists it runs once they are met, and
/// the order those run in.
#[cfg(windows)]
pub(crate) type Parts = Vec<(Vec<ValueWait>, Vec<Detached>, Vec<usize>)>;

/// Takes the host sides of the submitted `lists`, part by part ([`cut`]),
/// and leaves each list a new, closed host list for its next reset, as
/// [`detach`] does. What comes back is in the order the queue runs it: a
/// new entry starts at every part that has waits; host lists without
/// waits join the entry before them. The list's upload memory and draw
/// state (its dynamic descriptor slots) go with its last part, which runs
/// last.
/// shortcut: a list the submission names a second time runs again only if
/// it has one part and that part is in the entry being filled; otherwise
/// the second naming is dropped (logged once).
#[cfg(windows)]
pub(crate) fn detach_parts(lists: &[This]) -> Parts {
    let mut parts: Parts = vec![(Vec::new(), Vec::new(), Vec::new())];
    // The lists taken: where its one host list is (entry, place), or none
    // for a list of several parts.
    let mut seen: Vec<(This, Option<(usize, usize)>)> = Vec::new();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(&(_, at)) = seen.iter().find(|(t, _)| *t == this) {
            match at {
                Some((entry, place)) if entry + 1 == parts.len() => parts[entry].2.push(place),
                _ => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!("a list named twice by a submission that waits for memory values runs once")
                    });
                }
            }
            continue;
        }
        let Some(fresh) = fresh_list() else {
            continue;
        };
        // A new host list is open; the title's next call on its list is a
        // reset, which finds it so (or wants it closed).
        fresh.leave_open();
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(host) = list.host.replace(fresh) else {
            continue;
        };
        // (Submitted again without a reset: it runs closed, empty.)
        host.close_if_left_open();
        let earlier = std::mem::take(&mut list.earlier);
        let gate = std::mem::take(&mut list.gate);
        let uploads = std::mem::take(&mut *list.uploads.lock());
        let state = std::mem::take(&mut *list.state.lock());
        let single = earlier.is_empty() && gate.is_empty();
        let mut pieces: Vec<(Vec<ValueWait>, Detached)> = earlier
            .into_iter()
            .map(|part| {
                (
                    part.waits,
                    Detached {
                        host: part.host,
                        _uploads: Vec::new(),
                        _state: Default::default(),
                    },
                )
            })
            .collect();
        pieces.push((
            gate,
            Detached {
                host,
                _uploads: uploads,
                _state: state,
            },
        ));
        let mut last = None;
        for (waits, detached) in pieces {
            if !waits.is_empty() {
                parts.push((waits, Vec::new(), Vec::new()));
            }
            let entry = parts.len() - 1;
            let (_, taken, order) = &mut parts[entry];
            let place = taken.len();
            order.push(place);
            taken.push(detached);
            last = Some((entry, place));
        }
        seen.push((this, if single { last } else { None }));
    }
    // (The first entry is empty if the first list begins with a wait.)
    parts.retain(|(_, taken, _)| !taken.is_empty());
    parts
}

/// Takes the host sides of submitted lists (each once, however often the
/// submission names it) and leaves each list a new, closed host list for
/// its next reset: what was taken, and which of them run in what order.
#[cfg(windows)]
pub(crate) fn detach(lists: &[This]) -> (Vec<Detached>, Vec<usize>) {
    let mut taken: Vec<(This, Detached)> = Vec::new();
    let mut order = Vec::new();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(i) = taken.iter().position(|(t, _)| *t == this) {
            order.push(i);
            continue;
        }
        let Some(fresh) = fresh_list() else {
            continue;
        };
        // A new host list is open; the title's next call on its list is a
        // reset, which finds it so (or wants it closed).
        fresh.leave_open();
        let list = this.cast_mut().cast::<List>();
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let (host, uploads, state) = unsafe {
            let Some(host) = (*list).host.replace(fresh) else {
                continue;
            };
            // (Submitted again without a reset: it runs closed, empty.)
            host.close_if_left_open();
            let uploads =
                std::mem::take(&mut *(*list).uploads.lock());
            let state =
                std::mem::take(&mut *(*list).state.lock());
            (host, uploads, state)
        };
        order.push(taken.len());
        taken.push((
            this,
            Detached {
                host,
                _uploads: uploads,
                _state: state,
            },
        ));
    }
    (taken.into_iter().map(|(_, d)| d).collect(), order)
}

pub(crate) extern "win64" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "win64" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "win64" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command list");
    #[cfg(windows)]
    if thin::on() {
        let mut list = boxed(kind, pipeline, true);
        list.thin.begin(kind, pipeline);
        return object::hand_out(LIST, list, iid, &LIST_IIDS, out);
    }
    object::hand_out(LIST, boxed(kind, pipeline, false), iid, &LIST_IIDS, out)
}

/// A list; with `thin` one whose calls are written down (it has no host list).
fn boxed(kind: u32, pipeline: This, thin: bool) -> Box<List> {
    #[cfg(not(windows))]
    let _ = thin;
    let list = Box::new(List {
        object: match (crate::device::newer(), thin) {
            (true, false) => Object::new(&NEWER_LIST_FUNCTIONS),
            (false, false) => Object::new(&LIST_FUNCTIONS),
            #[cfg(windows)]
            (true, true) => Object::new(&NEWER_THIN_FUNCTIONS),
            #[cfg(windows)]
            (false, true) => Object::new(&THIN_FUNCTIONS),
            #[cfg(not(windows))]
            _ => Object::new(&LIST_FUNCTIONS),
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        vulkan: parking_lot::Mutex::new(crate::record::List::new()),
        #[cfg(windows)]
        host: crate::host::host().filter(|_| !thin).and_then(|h| match h.new_list() {
            Ok(list) => Some(list),
            Err(e) => {
                tracing::warn!(error = %e, "no host command list");
                None
            }
        }),
        #[cfg(windows)]
        state: {
            let mut state = crate::draw::State::default();
            state.set_pipeline(pipeline);
            parking_lot::Mutex::new(state)
        },
        #[cfg(windows)]
        earlier: Vec::new(),
        #[cfg(windows)]
        gate: Vec::new(),
        #[cfg(windows)]
        thin: Default::default(),
    });
    #[cfg(not(windows))]
    let _ = pipeline;
    list
}

extern "win64" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "win64" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "win64" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "win64" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "win64" fn list_release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}
extern "win64" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
extern "win64" fn close(this: This) -> HRESULT {
    let _called = crate::timeline::span("the title's Close");
    #[cfg(windows)]
    if let Some(host) = host_list(this) {
        host.close();
    }
    S_OK
}
extern "win64" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's list Reset");
    crate::fence_serial::forget(this);
    // A wait recorded and never submitted goes with the recording.
    VALUE_WAITS
        .lock()
        .retain(|&(list, _)| list != this as usize);
    // Every submission of the list has run (submissions are waited for).
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    {
        let mut guard = uploads.lock();
        guard.clear();
        if guard.capacity() > 64 {
            guard.shrink_to(64);
        }
    }
    // The Vulkan recording of the calls so far goes with the reset, which is
    // what a console allocator's reuse means: the same list, a fresh
    // recording.
    // SAFETY: as above; the title neither records into the list nor submits
    // it during its reset.
    unsafe { (*this.cast::<List>()).vulkan.lock().reset() };
    // And with it what the list had set: D3D12 state does not outlive a reset.
    roots::clear_list(this);
    #[cfg(not(windows))]
    crate::pipeline::draw_state::reset(this);
    // The parts of a recording that was cut and never submitted go with it
    // (a submission takes the parts it runs).
    #[cfg(windows)]
    {
        // SAFETY: the title passes one of our lists, and neither records
        // into it nor submits it during its reset.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        list.earlier.clear();
        list.gate.clear();
    }
    #[cfg(windows)]
    with_state(this, |host, state| {
        host.reset();
        state.reset(pipeline);
    });
    crate::pipeline::bound(pipeline);
    #[cfg(not(windows))]
    let _ = this;
    S_OK
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

/// The barrier on host resources, or `None` if it names a resource the host
/// GPU does not have (buffers so far).
#[cfg(windows)]
fn host_barrier(list: &crate::host::HostList, b: &Barrier) -> Option<Barrier> {
    use windows::core::Interface;
    let host = |r: This| crate::resource::host_resource(r).map(|h| h.as_raw().cast_const().cast());
    match b.kind {
        0 => {
            // A split barrier's first half: its second half transitions.
            const BEGIN_ONLY: u32 = 1;
            if b.flags & BEGIN_ONLY != 0 {
                return None;
            }
            // shortcut: whole resources, from the state the list tracked
            // (`HostList::transition`); subresources are not told apart.
            let wanted = crate::host::texture_state(b.last as u32);
            let (texture, before) = list.transition(b.first, wanted)?;
            Some(Barrier {
                kind: 0,
                flags: 0,
                first: texture.as_raw().cast_const().cast(),
                second: 0xffff_ffff | (u64::from(before) << 32),
                last: u64::from(crate::host::legal_state(texture, wanted)),
            })
        }
        1 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                host(b.first)?
            },
            second: if b.second == 0 {
                0
            } else {
                host(b.second as This)? as u64
            },
            ..*b
        }),
        2 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                // A depth texture's unordered access is its colour twin's
                // (the host gives the depth texture none): the barrier is
                // on the texture shaders write.
                match crate::resource::twin_resource(b.first) {
                    Some(twin) => twin.as_raw().cast_const().cast(),
                    None => host(b.first)?,
                }
            },
            ..*b
        }),
        _ => None,
    }
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// Whether `VICTORY_BARRIER_TEST=skip` disabled title barriers.
fn skip_barriers() -> bool {
    static SKIP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SKIP.get_or_init(|| std::env::var_os("VICTORY_BARRIER_TEST").is_some_and(|v| v == "skip"))
}

/// Records a full memory barrier into the list's Vulkan stream.
///
/// Covers read-after-write (including `INDIRECT_COMMAND_READ` and shader reads)
/// and write-after-write (e.g. clear -> atomic add -> overwrite) across all
/// commands, matching the host `UAV_BARRIER`.
fn record_memory_barrier(this: This) {
    roots::invalidate_tables_for(this);
    if skip_barriers() {
        return;
    }
    record(
        this,
        victory_vulkan::stream::Command::Barrier(vec![
            victory_vulkan::command::Barrier::Memory {
                src_access: victory_vulkan::command::ALL_WRITES,
                dst_access: victory_vulkan::command::ALL_READS
                    | victory_vulkan::command::ALL_WRITES,
            },
        ]),
    );
}

/// Returns the console's barrier "actions" (none).
extern "win64" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    // `VICTORY_BARRIER_TEST=skip` records the dependency without recording
    // the barrier: the experiment that says whether a submission's barriers are
    // what the GPU faults on, when nothing in the validation layers names the
    // command.
    if count > 0 && !barriers.is_null() && !skip_barriers() {
        // SAFETY: the title passes `count` barriers.
        let title = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        record_barriers(this, title);
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && !barriers.is_null()
    {
        if count > 0 {
            with_state(this, |_, state| state.synced());
        }
        // SAFETY: the title passes `count` barriers.
        let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        let mut host: Vec<Barrier> = barriers
            .iter()
            .filter_map(|b| host_barrier(list, b))
            .collect();
        // Buffers have host copies, not resources the barrier can name:
        // a barrier on one waits for every shader write before it.
        if barriers.iter().any(|b| {
            b.kind != 1 && !b.first.is_null() && crate::resource::buffer_bytes(b.first).is_some()
        }) {
            host.push(UAV_BARRIER);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
        }
        if !host.is_empty() {
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());
            // SAFETY: the same layout; borrowed resource pointers, never
            // released through this slice.
            let host = unsafe {
                std::slice::from_raw_parts(
                    host.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                    host.len(),
                )
            };
            // SAFETY: an open list and live resources.
            unsafe { list.list.ResourceBarrier(host) };
        }
    }
    0
}

/// Moves a title texture's host copy to `state` in the list, if needed.
#[cfg(windows)]
pub(crate) fn ensure_state(list: &crate::host::HostList, resource: This, state: u32) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
    if let Some((texture, before)) = list.transition(resource, state) {
        let state = crate::host::legal_state(texture, state);
        let barrier = crate::host::transition(texture, State(before as i32), State(state as i32));
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
    }
}

#[cfg(windows)]
pub(crate) const COPY_DEST: u32 = 0x400;
#[cfg(windows)]
pub(crate) const COPY_SOURCE: u32 = 0x800;

/// `len` bytes at `offset` of a title buffer, if they are inside it.
#[cfg(windows)]
pub(crate) fn buffer_range(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (data, size) = crate::resource::buffer_bytes(buffer)?;
    let end = offset.checked_add(len)?;
    if end > size {
        tracing::warn!(offset, len, size, "copy outside its buffer");
        return None;
    }
    // SAFETY: inside the buffer, checked above.
    Some(unsafe { data.add(offset as usize) })
}

/// A copy of title memory that `list` records: on the card at its place in
/// the list ([`crate::host::HostList::place_copy`]), or at submission.
#[cfg(windows)]
fn buffer_copy(this: This, list: &crate::host::HostList, to: *mut u8, from: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    let placed = list.place_copy(to as usize, from as usize, len);
    let late = !placed && crate::host::place::late_size_copy(to as usize, from as usize, len);
    if placed {
        with_state(this, |_, state| state.copied());
    } else if late {
        list.defer_write(to, Written::From(from as u64), len);
    } else {
        list.defer_copy(to, from, len);
    }
}

/// Buffer to buffer: both are host memory, copied at submission.
extern "win64" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    roots::invalidate_tables_for(this);
    // Recorded on every target: the two host addresses are the buffers the
    // stream names, which is the console's own model.
    if let (Some(to), Some(from)) = (
        crate::resource::buffer_address(dst),
        crate::resource::buffer_address(src),
    ) {
        record_call::copy_buffer(this, to, dst_offset, from, src_offset, len);
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let Some(to) = buffer_range(dst, dst_offset, len)
        && let Some(from) = buffer_range(src, src_offset, len)
    {
        buffer_copy(this, list, to, from, len as usize);
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_offset, src, src_offset, len);
}

/// Records a title's resource barriers into the list's Vulkan stream.
///
/// The console's barrier is a pair of states on a resource; the stream wants
/// a stage and an access mask on each side. Every state a title names is
/// mapped to the conservative pair `ALL_COMMANDS` — what the host's own
/// fallback records as `UAV_BARRIER` — because the states are per-resource
/// and the stream's are per-memory-dependency: a barrier here means "these
/// writes are visible to those reads", which is exactly a full memory
/// barrier and never less than the title asked for.
///
/// A barrier on a *buffer* keeps the console's stronger reading: buffers have
/// no host resource to name, so a barrier on one waits for every shader write
/// before it, and the recorded access masks say so.
fn record_barriers(this: This, barriers: &[Barrier]) {
    if barriers.is_empty() {
        return;
    }
    record_memory_barrier(this);
    if !crate::target::has_any_depth_uav_twin() {
        return;
    }
    const BEGIN_ONLY: u32 = 1;
    const UNORDERED_ACCESS: u32 = 0x8;
    let mut syncs: smallvec::SmallVec<[This; 4]> = smallvec::SmallVec::new();
    for b in barriers {
        if b.kind != 0 || b.first.is_null() || (b.flags & BEGIN_ONLY) != 0 {
            continue;
        }
        let before = (b.second >> 32) as u32;
        let after = b.last as u32;
        if crate::target::has_depth_uav_twin(b.first) {
            let ended = (before & UNORDERED_ACCESS) != 0 && (after & UNORDERED_ACCESS) == 0;
            let words = [b.kind, b.flags, before, after, 0, 0];
            crate::target::note_twin_barrier(b.first, "legacy", words, ended);
        }
        if (before & UNORDERED_ACCESS) != 0
            && (after & UNORDERED_ACCESS) == 0
            && crate::target::has_depth_uav_twin(b.first)
            && !syncs.contains(&b.first)
        {
            syncs.push(b.first);
        }
    }
    if !syncs.is_empty() {
        sync_depth_uav_twins(this, &syncs, "barrier");
    }
}

/// Whether one of two resources is a target in a stand-in format and the
/// other is not ([`crate::resource::target_format`]): their texels differ
/// in size, so the host cannot copy between them (logged once).
#[cfg(windows)]
pub(crate) fn unlike(dst: This, src: This) -> bool {
    let unlike = crate::resource::stands_in(dst) != crate::resource::stands_in(src);
    if unlike {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(?dst, ?src, "copy between a stand-in target and title-format texels skipped")
        });
    }
    unlike
}

/// Copies left out because both sides were one host texture
/// ([`copy_resource`], [`copy_texture_region`]), since the start.
#[cfg(windows)]
pub(crate) static SELF_COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

extern "win64" fn copy_resource(this: This, dst: This, src: This) {
    roots::invalidate_tables_for(this);
    #[cfg(windows)]
    {
        let Some(list) = host_list(this) else {
            return;
        };
        if let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        ) {
            if unlike(dst, src) {
                return;
            }
            // Two title textures over the same memory have one host
            // texture between them: the copy would be of that texture onto
            // itself, which the host does not allow, and it would change
            // nothing. It was recorded all the same, with the texture left
            // in the source state as the copy's destination (run 205's
            // debug layer: "CopyResource with its destination in the
            // COPY_SOURCE state", 37 times, a 2560x1440 depth texture).
            // Only the two state changes and the copy are left out: what
            // is noted of the textures stays as it was. After
            // triippywhale 6e502b3b.
            let same = windows::core::Interface::as_raw(to) == windows::core::Interface::as_raw(from);
            // A source the title fills itself is uploaded first (upstream
            // PR #671): a copy read whatever the host texture held.
            if crate::texture::title_written(from) {
                crate::texture::upload(list, src, from);
            }
            // Depth textures shaders also write: what they wrote, first.
            list.twin_use(dst, false, true);
            list.twin_use(src, false, false);
            // A destination made level by level gets its levels' memory
            // ahead of this list (`crate::tiles`).
            crate::texture::card_writes(list, dst, to, None);
            crate::texture::host_written(dst);
            if same {
                SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::info!(
                        ?dst,
                        ?src,
                        "a copy between two title textures that share one host texture is left out: the first one"
                    );
                });
                return;
            }
            ensure_state(list, dst, COPY_DEST);
            ensure_state(list, src, COPY_SOURCE);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
            // SAFETY: an open list and live textures.
            unsafe { list.list.CopyResource(to, from) };
        } else if let (Some((to, a)), Some((from, b))) = (
            crate::resource::buffer_bytes(dst),
            crate::resource::buffer_bytes(src),
        ) {
            buffer_copy(this, list, to, from, a.min(b) as usize);
        }
    }
    #[cfg(not(windows))]
    copy_images::copy_resource(this, dst, src);
}

extern "win64" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

mod copies;
#[cfg(not(windows))]
mod copy_images;
#[cfg(not(windows))]
mod copy_memory;
#[cfg(not(windows))]
pub(crate) mod copy_plan;
#[cfg(not(windows))]
mod copy_readback;
#[cfg(not(windows))]
mod copy_vulkan;
pub(crate) use copies::{CopyLocation, copy_texture_region, copy_texture_region_x, resolve};
pub(crate) use views::{IndexView, VertexView, index_buffer, vertex_buffers};

#[repr(C)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

extern "win64" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    {
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::rtv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        // SAFETY: the title passes four floats (null is tolerated).
        let Some(color) = (unsafe { color.as_ref() }) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const RENDER_TARGET: u32 = 0x4;
        let rtv = host.rtv(Some(texture), record.desc().as_ref());
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            if let Some((_, before)) = list.transition(record.resource, RENDER_TARGET) {
                use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
                list.list.ResourceBarrier(&[crate::host::transition(
                    texture,
                    State(before as i32),
                    State(RENDER_TARGET as i32),
                )]);
            }
            list.list.ClearRenderTargetView(rtv, color, rects);
        }
    }
    #[cfg(not(windows))]
    {
        // Recorded where the title asked for it: passes load their targets,
        // so this is what clears one. Rectangles are not kept: the whole
        // view is cleared (said, bounded, when a title asks for less).
        // SAFETY: the title passes four floats (null is tolerated).
        let Some(colour) = (unsafe { color.as_ref() }).copied() else {
            return;
        };
        if count > 0 && !rects.is_null() {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SAID: AtomicU64 = AtomicU64::new(0);
            let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(clears = n, ?colour, rects = count, "a title colour clear of rectangles clears the whole view");
            }
        }
        state::clear_target(this, handle, victory_vulkan::stream::ClearValue::Color(colour));
    }
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
extern "win64" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAGS;
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::dsv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const DEPTH_WRITE: u32 = 0x10;
        // A depth texture shaders also write: what they wrote, first (the
        // clear may be of one slice or of some rectangles).
        list.twin_use(record.resource, false, true);
        ensure_state(list, record.resource, DEPTH_WRITE);
        if crate::resource::depth_and_unordered(record.resource) {
            crate::resource::DEPTH_UNORDERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let dsv = host.dsv(texture, record.depth_desc().as_ref());
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            list.list
                .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAGS(flags as i32 & 3), depth, stencil, rects)
        };
    }
    #[cfg(not(windows))]
    {
        // Flags: 1 depth, 2 stencil. Recorded as the colour clear is.
        let _ = (count, rects);
        state::clear_target(
            this,
            handle,
            victory_vulkan::stream::ClearValue::DepthStencil {
                depth: (flags & 1 != 0).then_some(depth),
                stencil: (flags & 2 != 0).then_some(stencil),
            },
        );
    }
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (if mapped).
extern "win64" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    roots::invalidate_tables_for(this);
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && dst != 0
        && src != 0
    {
        let len = len as usize;
        if list.place_copy(dst as usize, src as usize, len) {
            with_state(this, |_, state| state.copied());
            return;
        }
        list.defer(move || {
            if crate::texture::committed(src as *const u8, len)
                && crate::texture::committed(dst as *const u8, len)
            {
                // SAFETY: both ranges are committed title memory.
                unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len) };
            }
        });
    }
    #[cfg(not(windows))]
    if dst != 0 && src != 0 && len > 0 && dst != src {
        record_call::copy_buffer(this, dst, 0, src, 0, len);
        use std::sync::atomic::{AtomicU64, Ordering};
        static MEM_COPY_N: AtomicU64 = AtomicU64::new(0);
        let n = MEM_COPY_N.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            tracing::info!(n, dst = format_args!("{dst:#x}"), src = format_args!("{src:#x}"), len, "CopyMemoryToMemoryX recorded");
        }
    }
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "win64" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX(x, y, z, flags)`: a dispatch with console flags, of which the
/// host follows one: the counts are threads, not groups (`draw.rs`
/// `THREAD_DIMENSIONS`; the ray-tracing structure builder dispatches this way).
extern "win64" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    count_dispatch();
    #[cfg(windows)]
    with_state(this, |list, s| s.dispatch(list, x, y, z, flags));
    #[cfg(not(windows))]
    {
        const THREAD_DIMENSIONS: u32 = 0x20;
        use std::sync::atomic::{AtomicU64, Ordering};
        static DX_N: AtomicU64 = AtomicU64::new(0);
        let n = DX_N.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            tracing::info!(n, x, y, z, flags = format_args!("{flags:#x}"), "DispatchX called on Vulkan");
        }
        if flags & THREAD_DIMENSIONS == 0 {
            record_call::dispatch(this, x, y, z);
        } else {
            static TD_N: AtomicU64 = AtomicU64::new(0);
            let td = TD_N.fetch_add(1, Ordering::Relaxed) + 1;
            let cs = crate::indirect_audit::current_compute_shader(this as usize);
            let hash = cs.as_ref().map(|(h, _, _)| h.as_str()).unwrap_or("none");
            let first_for_hash = {
                static SEEN: std::sync::OnceLock<parking_lot::Mutex<rustc_hash::FxHashSet<String>>> =
                    std::sync::OnceLock::new();
                let mut g = SEEN.get_or_init(Default::default).lock();
                g.len() < 32 && g.insert(hash.to_owned())
            };
            if td <= 4 || first_for_hash || td.is_power_of_two() {
                let label = cs.as_ref().map(|(_, l, _)| l.as_str()).unwrap_or("none");
                let compiled = cs.as_ref().map(|(_, _, c)| *c).unwrap_or(false);
                tracing::warn!(td, x, y, z, flags = format_args!("{flags:#x}"), shader = %label, compiled, "DispatchX with THREAD_DIMENSIONS skipped on Vulkan");
            }
        }
    }
}

/// `BeginQuery`/`EndQuery(heap, type, index)`: queries are answered when
/// resolved.
extern "win64" fn query_mark(_: This, _heap: This, _kind: u32, _index: u32) {}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Timestamps
/// (type 2) are the GPU clock then; occlusion counts (0) say a million
/// samples passed and binary occlusion (1) visible, so nothing is culled
/// by a query.
/// shortcut: no query runs on the host GPU; results are plausible values,
/// not measured ones (time spans come out as the submission's length).
extern "win64" fn resolve_queries(
    this: This,
    _heap: This,
    kind: u32,
    _first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    const OCCLUSION: u32 = 0;
    const BINARY: u32 = 1;
    const TIMESTAMP: u32 = 2;
    const PIPELINE_STATISTICS: u32 = 3;
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    let (what, bytes) = match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    };
    let Some(end) = offset.checked_add(u64::from(count) * bytes) else {
        return;
    };
    if end > size {
        return;
    }
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            defer_write(this, at as u64, what, 8);
        }
    }
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};

extern "win64" fn set_pipeline(this: This, pipeline: This) {
    crate::probe!("set_pipeline");
    crate::pipeline::bound(pipeline);
    #[cfg(windows)]
    with_binding(this, |state| state.set_pipeline(pipeline));
    // Counted before it is dropped: with no host there is no `vk::Pipeline`
    // to bind, but whether the *title* asked is what a report has to be able
    // to tell apart from a title that never binds anything.
    #[cfg(not(windows))]
    {
        // The bind the counter only counted. A title pipeline becomes a
        // Vulkan pipeline on its first use, and the list records the bind --
        // so a draw that reaches `can_draw` has one, and the frame line's
        // "pipelines bound" is a number that moves. The pipeline is made
        // before the list is locked: making one takes the queue's lock.
        let shaders = crate::pipeline::shaders_of(pipeline);
        let shaders = crate::pipeline::pc_graphics::effective_shaders(&shaders);
        // A compute pipeline binds at the compute point, with its own root
        // arguments' sets, and leaves the graphics bind in force alone.
        // `VICTORY_SKIP_PIPELINES`: a skipped pipeline binds as one that could
        // not be made, so its draws and dispatches are dropped. The host
        // path checks it in `draw.rs`; without this the switch did nothing
        // on a Vulkan target, and a bisect with it measured nothing.
        let skipped = crate::pipeline::is_skipped(pipeline);
        crate::screen::note_bind(shaders.iter().map(|s| (s.stage, s.hash())));
        if !crate::pipeline::compute::is_compute(&shaders) {
            crate::taint::set_graphics(this as usize, shaders.iter().map(|s| (s.stage, s.hash().to_string())));
            if victory_vulkan::mesh_probe::enabled()
                && let Some(ms) = shaders.iter().find(|s| s.stage == "mesh")
            {
                let hash = ms.hash().to_string();
                victory_vulkan::mesh_probe::note(&hash, &victory_shaders::names::label(&hash));
            }
        }
        if crate::pipeline::compute::is_compute(&shaders) {
            let command = crate::pipeline::compute::bind_command(&shaders).filter(|_| !skipped);
            if let Some(cs) = shaders.iter().find(|s| s.stage == "compute") {
                let bound = if command.is_some() {
                    crate::taint::Bound::Ready
                } else if let Some(why) = skipped.then(|| crate::pipeline::skip_reason(pipeline)).flatten() {
                    crate::taint::Bound::Policy(why)
                } else {
                    crate::taint::Bound::Pending
                };
                crate::target::note_compute_bound(&cs.hash().to_string());
                crate::taint::set_pipeline(this as usize, &cs.hash().to_string(), bound);
                crate::indirect_audit::note_compute_pipeline(
                    this as usize,
                    cs.hash(),
                    command.is_some(),
                );
            }
            let sets = command
                .as_ref()
                .and_then(|_| crate::pipeline::compute::sets_command(roots::ensure_published(this, true)));
            if let Some(mut list) = vulkan(this) {
                match command {
                    Some(command) => {
                        crate::mesh_fallback::note_compute_bind(this, Some(command.clone()));
                        list.stream_mut().push(command);
                        if let Some(sets) = sets {
                            list.stream_mut().push(sets);
                        }
                    }
                    // As for graphics: no dispatch through the one before.
                    None => {
                        crate::mesh_fallback::note_compute_bind(this, None);
                        list.stream_mut().push(victory_vulkan::stream::Command::unbind(
                            victory_vulkan::stream::handles::compute(),
                        ));
                    }
                }
            }
            state::saw_pipeline();
            return;
        }
        crate::pipeline::draw_state::edit(this, |d| {
            d.elements = crate::pipeline::input_elements_of(pipeline);
            d.blend = crate::pipeline::blend_of(pipeline);
            d.blend_rest = crate::pipeline::blend_rest_of(pipeline);
            d.writes = crate::pipeline::writes_of(pipeline).into();
            d.depth_stencil = crate::pipeline::depth_of(pipeline);
            d.int_inputs = crate::pipeline::vertex_layout::integer_inputs(&d.elements);
        });
        let draw = crate::pipeline::draw_state::snapshot(this);
        let command = crate::pipeline::vulkan::bind_command(&draw, &shaders).filter(|_| !skipped);
        if let Some(command) = command {
            // Our snapshot is let go before the list's state changes: a state
            // still shared is copied whole by the change.
            drop(draw);
            // Kept as the list's state as well: its submission re-emits it
            // into each pass.
            crate::pipeline::vulkan::remember_bind(this, &shaders, command.clone());
            // What the pipeline no longer bakes, for this list's stream.
            let state = crate::pipeline::dynamic::delta(this);
            let offset = roots::ensure_published(this, false);
            let sets = crate::pipeline::vulkan::sets_command_at(offset);
            if let Some(mut list) = vulkan(this) {
                list.stream_mut().push(command);
                // The sets its shaders read, right after the bind: a draw with
                // a pipeline and no descriptor set is `-08600`.
                if let Some(sets) = sets {
                    list.stream_mut().push(sets);
                }
                list.stream_mut().extend(state);
            }
            state::pushed_pipeline();
        } else {
            // A pipeline this target could not make: none is bound from here,
            // so the draws after it are refused rather than run through the
            // pipeline before it. Measured: with the previous pipeline left
            // bound, every draw of a refused pipeline (the title binds
            // thousands it describes without a container) painted the target
            // with the last blit's shaders.
            let none = victory_vulkan::stream::Command::unbind(
                victory_vulkan::stream::handles::graphics(),
            );
            // A pipeline bound before this list's first `OMSetRenderTargets`
            // is not refused, it is waiting for a pass to be built for
            // (`vulkan::bind_command`): the list has no pass open, so no draw
            // can run through an earlier pipeline, and submission puts the
            // real bind in at the top of each pass (`inject::passes`). A null
            // bind pushed here only made the recorder warn on every bind
            // (thousands a run, one pipeline). A pipeline that is refused
            // for another reason still unbinds, and is named.
            let waiting = !skipped && !shaders.is_empty() && draw.formats.is_none();
            if !waiting {
                crate::pipeline::unbound::note("set_pipeline", &draw, &shaders, skipped);
            }
            drop(draw);
            crate::pipeline::vulkan::remember_bind(this, &shaders, none.clone());
            if !waiting && let Some(mut list) = vulkan(this) {
                list.stream_mut().push(none);
                crate::pipeline::draw_state::note_null_bind(this);
            }
        }
        state::saw_pipeline();
    }
}

/// Pipeline syncs: waits for earlier work and cache flushes, at the top or
/// bottom of the pipe `(flags, control, address, size)`. The host orders
/// nothing between dispatches by itself: what shaders wrote is waited for
/// here as at the title's barriers (the ray-tracing structure builder has
/// no other wait between its stages).
/// (Arguments may be what earlier shaders wrote from here on:
/// `State::synced`.)
extern "win64" fn sync(this: This, flags: u32, control: u32, address: u64, size: u64) {
    record_memory_barrier(this);
    #[cfg(windows)]
    {
        with_state(this, |_, state| state.synced());
        if let Some(list) = host_list(this) {
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            #[cfg(feature = "diagnostics")]
            {
                // The shapes of the title's calls, each once.
                static SEEN: parking_lot::Mutex<Vec<(u32, u32, bool)>> = parking_lot::Mutex::new(Vec::new());
                let mut seen = SEEN.lock();
                let shape = (flags, control, address == 0);
                if seen.len() < 64 && !seen.contains(&shape) {
                    seen.push(shape);
                    tracing::info!(
                        flags = format_args!("{flags:#x}"),
                        control = format_args!("{control:#x}"),
                        address = format_args!("{address:#x}"),
                        size = format_args!("{size:#x}"),
                        "a pipeline sync"
                    );
                }
                crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
            }
            // SAFETY: the same layout; no resource named.
            let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
            // SAFETY: an open list.
            unsafe { list.list.ResourceBarrier(&[barrier]) };
        }
    }
    let _ = (this, flags, control, address, size);
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "win64" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}

#[cfg(windows)]
use crate::upload::Upload;

/// The memory of [`allocate_upload`] where no host GPU reads it by address.
#[cfg(not(windows))]
struct Upload(Vec<u8>);

#[cfg(not(windows))]
impl Upload {
    fn new(len: usize) -> Option<Upload> {
        Some(Upload(vec![0; len]))
    }
    fn start(&mut self) -> *mut u8 {
        self.0.as_mut_ptr()
    }
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions there (and wrote through our old
/// `E_NOTIMPL` as a pointer).
extern "win64" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().push(block);
    at
}

/// `OMSetSampleMaskX(mask)`: which samples of a 2x2 quad's pixels draws
/// may write, 16 bits per pixel.
/// Draws with a pixel shader under a mask that leaves pixels out take a
/// pipeline whose pixel shader discards them (`State::pixel_mask`), by each
/// pixel's sample 0 bit: host targets have one sample. The first mask that
/// leaves samples out is logged.
extern "win64" fn sample_mask_x(this: This, mask: u64) {
    #[cfg(windows)]
    with_binding(this, |s| s.set_sample_mask(mask));
    #[cfg(not(windows))]
    let _ = this;
    use std::sync::atomic::{AtomicBool, Ordering};
    static SEEN: AtomicBool = AtomicBool::new(false);
    if mask != u64::MAX && !SEEN.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            mask = format_args!("{mask:#018x}"),
            "a sample mask that leaves samples out: masked draws discard those pixels"
        );
    }
}

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth order and shading rate hints): any arguments,
/// nothing returned.
extern "win64" fn ignored_state(_: This) {}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
#[cfg(windows)]
mod state {
    use super::{This, with_binding, with_set_state, with_state};
    use crate::draw::{IndexView, VertexView};
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(super) extern "win64" fn topology(this: This, topology: u32) {
        with_set_state(this, |list, s| s.set_topology(list, topology));
    }
    pub(super) extern "win64" fn viewports(
        this: This,
        count: u32,
        viewports: *const D3D12_VIEWPORT,
    ) {
        // (Through the draw state, which keeps them for the host list
        // that continues this one after a cut: `State::replay`.)
        with_set_state(this, |list, s| s.set_viewports(list, items(viewports, count)));
    }
    pub(super) extern "win64" fn scissors(this: This, count: u32, rects: *const RECT) {
        with_set_state(this, |list, s| s.set_scissors(list, items(rects, count)));
    }
    pub(super) extern "win64" fn blend_factor(this: This, factor: *const [f32; 4]) {
        with_set_state(this, |list, s| {
            // SAFETY: the title passes four floats or null.
            s.set_blend_factor(list, unsafe { factor.as_ref() })
        });
    }
    pub(super) extern "win64" fn stencil_ref(this: This, reference: u32) {
        with_set_state(this, |list, s| s.set_stencil_ref(list, reference));
    }
    pub(super) extern "win64" fn depth_bounds(this: This, min: f32, max: f32) {
        with_set_state(this, |list, s| s.set_depth_bounds(list, min, max));
    }
    pub(super) extern "win64" fn heaps(this: This, count: u32, heaps: *const This) {
        with_binding(this, |s| s.set_heaps(items(heaps, count)));
    }
    pub(super) extern "win64" fn compute_table(this: This, slot: u32, handle: u64) {
        with_binding(this, |s| s.set_table(true, slot, handle));
    }
    pub(super) extern "win64" fn graphics_table(this: This, slot: u32, handle: u64) {
        with_binding(this, |s| s.set_table(false, slot, handle));
    }
    pub(super) extern "win64" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        with_binding(this, |s| s.set_constants(true, slot, &[value], offset));
    }
    pub(super) extern "win64" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
        with_binding(this, |s| s.set_constants(false, slot, &[value], offset));
    }
    pub(super) extern "win64" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        with_binding(this, |s| s.set_constants(true, slot, items(values, count), offset));
    }
    pub(super) extern "win64" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        with_binding(this, |s| s.set_constants(false, slot, items(values, count), offset));
    }
    /// Root constant buffer, shader resource and unordered access views.
    pub(super) extern "win64" fn compute_view(this: This, slot: u32, address: u64) {
        with_binding(this, |s| s.set_view(true, slot, address));
    }
    pub(super) extern "win64" fn graphics_view(this: This, slot: u32, address: u64) {
        with_binding(this, |s| s.set_view(false, slot, address));
    }
    pub(super) extern "win64" fn index_buffer(this: This, view: *const IndexView) {
        // SAFETY: the title passes a view or null.
        with_binding(this, |s| s.set_index_buffer(unsafe { view.as_ref() }));
    }
    pub(super) extern "win64" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {
        with_binding(this, |s| {
            if views.is_null() {
                s.clear_vertex_buffers(start, count);
            } else {
                s.set_vertex_buffers(start, items(views, count));
            }
        });
    }
    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size (128 bytes).
    pub(super) extern "win64" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
        let handles: Vec<u64> = if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            (0..u64::from(count)).map(|i| first + 128 * i).collect()
        } else {
            items(handles, count).to_vec()
        };
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        with_set_state(this, |list, s| s.set_targets(list, &handles, depth));
    }
    pub(super) extern "win64" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        super::count_draw();
        super::record_call::draw(this, vertices, instances, first, first_instance);
        with_state(this, |list, s| {
            s.draw(list, vertices, instances, first, first_instance)
        });
    }
    pub(super) extern "win64" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        super::count_dispatch();
        super::record_call::dispatch(this, x, y, z);
        with_state(this, |list, s| s.dispatch(list, x, y, z, 0));
    }
    /// `DispatchMesh(x, y, z)` (the PC method of List6); the title's mesh
    /// programs take `x` groups only.
    pub(super) extern "win64" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
        super::count_draw();
        if y * z != 1 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(x, y, z, "a mesh dispatch with y or z groups"));
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`.
    /// shortcut: dispatches whose group count is in GPU memory (indirect)
    /// are dropped; make them ExecuteIndirect when the title uses them.
    pub(super) extern "win64" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
        super::count_draw();
        if indirect != 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("indirect mesh dispatches dropped"));
            return;
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    pub(super) extern "win64" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        super::count_draw();
        super::record_call::draw_indexed(this, indices, instances, first, base, first_instance);
        with_state(this, |list, s| {
            s.draw_indexed(list, indices, instances, first, base, first_instance)
        });
    }
}

/// Without a host GPU every draw state call is ignored.
#[cfg(not(windows))]
/// Without a host GPU every draw state call is ignored.
#[cfg(not(windows))]
mod state;

fn count_draw() {
    DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    DRAWS_EVER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// `(rendering passes opened, pipelines bound)` since the previous call.
///
/// Both counts exist because a frame can be refused a draw by either gate --
/// `CommandBuffer::can_draw` wants a pass open *and* a pipeline bound -- and a
/// report that named only one would send the next reader after the wrong half.
/// Nothing on this target pushes either command yet, so both read zero; the
/// pair is what turns `drawn=0` into a named cause.
#[cfg(not(windows))]
pub(crate) fn asked() -> (u64, u64, u64) {
    state::asked()
}

#[cfg(not(windows))]
pub(crate) fn take_state_counts() -> (u64, u64) {
    use std::sync::atomic::AtomicU64;
    static PASSES: AtomicU64 = AtomicU64::new(0);
    static PIPELINES: AtomicU64 = AtomicU64::new(0);
    let since = |last: &AtomicU64, now: u64| now - last.swap(now, std::sync::atomic::Ordering::Relaxed);
    let (passes, pipelines) = state::pushed();
    (since(&PASSES, passes), since(&PIPELINES, pipelines))
}

/// Every draw recorded since the start (the warm-up start watches it).
static DRAWS_EVER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws recorded since the start, any kind ([`take_counts`] empties its own count).
pub(crate) fn draws_ever() -> u64 {
    DRAWS_EVER.load(std::sync::atomic::Ordering::Relaxed)
}

/// Draws of the kinds the host does not run yet (indirect, mesh), and
/// dispatches, counted per frame for the log.
/// shortcut: their *host* execution is dropped until their shaders
/// translate (decision 0007). What the console asked for is still recorded
/// into the Vulkan stream ([`record_call`]), which is what a run on this
/// target reads.
#[cfg(not(windows))]
extern "win64" fn draw_ignored(_: This) {
    count_draw();
}

/// Records `command` into a title list's Vulkan recording, on every target.
///
/// This is where a console call becomes part of the command stream
/// ([`crate::record`]) rather than a host call: what is recorded here is what
/// the title asked for, argument for argument, so the stream says what the
/// frame *is* even while the translation of resources, root signatures and
/// pipelines is still landing. Called from both the host path and the
/// no-host stubs, so a Windows run and a Linux run produce the same stream.
fn record(this: This, command: victory_vulkan::stream::Command) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists, and it does not reset the
    // list while recording into it.
    unsafe { (*this.cast::<List>()).vulkan.lock().push(command) };
}

/// The draw state a submission needs, as the stream records it: the calls
/// that are complete at the console's level and belong to the stream rather
/// than to the host.
mod record_call {
    use super::{This, record};
    use victory_vulkan::stream::Command;

    /// `Draw(vertices, instances, first, first_instance)`.
    pub(super) fn draw(this: This, vertices: u32, instances: u32, first: u32, first_instance: u32) {
        crate::screen::note_draw();
        // The area a draw lands in, once: a draw into a zero-area pass covers
        // nothing and looks exactly like a draw whose shader writes nothing.
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
                tracing::warn!(
                    vertices,
                    instances,
                    first,
                    area = ?crate::target::last_pass_area(),
                    "a draw is recorded"
                );
            }
        }
        if crate::taint::skip_draw(this as usize) {
            return;
        }
        #[cfg(not(windows))]
        super::state::flush_roots(this, false);
        #[cfg(not(windows))]
        crate::devmem::on_draw();
        record(
            this,
            Command::Draw {
                vertex_count: vertices,
                instance_count: instances,
                first_vertex: first,
                first_instance,
            },
        );
    }

    /// `DrawIndexed(indices, instances, first, base, first_instance)`.
    pub(super) fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        crate::screen::note_draw();
        if crate::taint::skip_draw(this as usize) {
            return;
        }
        #[cfg(not(windows))]
        super::state::flush_roots(this, false);
        #[cfg(not(windows))]
        crate::devmem::on_draw();
        record(
            this,
            Command::DrawIndexed {
                index_count: indices,
                instance_count: instances,
                first_index: first,
                vertex_offset: base,
                first_instance,
            },
        );
    }

    /// `Dispatch(x, y, z)`.
    pub(super) fn dispatch(this: This, x: u32, y: u32, z: u32) {
        #[cfg(not(windows))]
        super::state::flush_roots(this, true);
        crate::indirect_audit::note_compute_dispatch(this as usize);
        crate::devmem::on_dispatch(true);
        crate::taint::on_dispatch(this as usize);
        record(this, Command::Dispatch { x, y, z });
    }

    /// `DispatchMesh(x, y, z)` / `DispatchMeshX(x, 1, 1)`.
    pub(super) fn draw_mesh_tasks(this: This, x: u32, y: u32, z: u32) {
        if crate::taint::skip_draw(this as usize) {
            return;
        }
        #[cfg(not(windows))]
        super::state::flush_roots(this, false);
        if crate::mesh_fallback::enabled() && crate::mesh_fallback::record(this, crate::mesh_fallback::Work::Direct { x, y, z }) {
            return;
        }
        record(this, Command::DrawMeshTasks { x, y, z });
    }

    /// `ExecuteIndirect` on Vulkan for single-argument `Draw` (0), `DrawIndexed`
    /// (1), `Dispatch` (2 / 105), and `DispatchMesh` (10) signatures.
    #[cfg(not(windows))]
    pub(super) fn execute_indirect(
        this: This,
        kind: u32,
        stride: u32,
        max: u32,
        address: u64,
        counter: Option<u64>,
    ) -> bool {
        use victory_vulkan::stream::handles::buffer;
        if max == 0 {
            return true;
        }
        let Some(args) = crate::resource::device_span(address) else {
            return false;
        };
        let min_bytes = match kind {
            0 => 16u64,
            1 => 20u64,
            2 | 10 | 105 => 12u64,
            _ => return false,
        };
        let needed = if max == 1 {
            min_bytes
        } else {
            u64::from(max - 1)
                .saturating_mul(u64::from(stride))
                .saturating_add(min_bytes)
        };
        if args.1 % 4 != 0 || args.2 < needed {
            return false;
        }
        let count_span = match counter {
            Some(addr) => {
                let Some(span) = crate::resource::device_span(addr) else {
                    return false;
                };
                if span.1 % 4 != 0 || span.2 < 4 {
                    return false;
                }
                Some(span)
            }
            None => None,
        };
        match kind {
            0 if max == 1 || stride == 16 => {
                super::state::flush_roots(this, false);
                let cmd = match count_span {
                    Some(c) => Command::DrawIndirectCount {
                        buffer: buffer(args.0),
                        offset: args.1,
                        count_buffer: buffer(c.0),
                        count_offset: c.1,
                        max_count: max,
                    },
                    None => Command::DrawIndirect {
                        buffer: buffer(args.0),
                        offset: args.1,
                        count: max,
                    },
                };
                record(this, cmd);
                true
            }
            1 if max == 1 || stride == 20 => {
                super::state::flush_roots(this, false);
                let cmd = match count_span {
                    Some(c) => Command::DrawIndexedIndirectCount {
                        buffer: buffer(args.0),
                        offset: args.1,
                        count_buffer: buffer(c.0),
                        count_offset: c.1,
                        max_count: max,
                    },
                    None => Command::DrawIndexedIndirect {
                        buffer: buffer(args.0),
                        offset: args.1,
                        count: max,
                    },
                };
                record(this, cmd);
                true
            }
            2 | 105 if count_span.is_none() && (max == 1 || stride >= 12 && stride % 4 == 0) => {
                super::state::flush_roots(this, true);
                for i in 0..max {
                    record(
                        this,
                        Command::DispatchIndirect {
                            buffer: buffer(args.0),
                            offset: args.1 + u64::from(i) * u64::from(stride),
                        },
                    );
                }
                true
            }
            10 if max == 1 || stride == 12 => {
                super::state::flush_roots(this, false);
                if crate::mesh_fallback::enabled() {
                    // One scratch region per draw: each command of the run is its own dispatch and draw.
                    // A GPU-side count is only taken for one command: past the count the arguments are
                    // whatever the producer left.
                    if (count_span.is_some() && max > 1) || max > 64 {
                        tracing::warn!(max, counted = count_span.is_some(), "an indirect mesh draw run is too long for the compute fallback: dropped");
                        return true;
                    }
                    for i in 0..max {
                        let offset = args.1 + u64::from(i) * u64::from(stride);
                        crate::mesh_fallback::record(this, crate::mesh_fallback::Work::Indirect { buffer: args.0, offset });
                    }
                    return true;
                }
                let cmd = match count_span {
                    Some(c) => Command::DrawMeshTasksIndirectCount {
                        buffer: buffer(args.0),
                        offset: args.1,
                        count_buffer: buffer(c.0),
                        count_offset: c.1,
                        max_count: max,
                    },
                    None => Command::DrawMeshTasksIndirect {
                        buffer: buffer(args.0),
                        offset: args.1,
                        count: max,
                    },
                };
                record(this, cmd);
                true
            }
            _ => false,
        }
    }

    /// `CopyBufferRegion`: complete at the console's level once both sides
    /// are host memory, which is exactly what the console's unified memory
    /// makes them — so the stream names the two host addresses as the
    /// buffers they are.
    pub(super) fn copy_buffer(
        this: This,
        dst: u64,
        dst_offset: u64,
        src: u64,
        src_offset: u64,
        size: u64,
    ) {
        use victory_vulkan::stream::handles::buffer;
        // The stream names Vulkan buffers, and `src`/`dst` are the title's
        // host addresses: handed over as handles, the driver read them as
        // buffer objects and the copy engine faulted on a made-up device
        // address (Xid 31, CE0, FAULT_PDE) with no device loss reported, so
        // the queue's timeline never moved again. Each side is resolved to the
        // buffer it lies in, the way a vertex bind is, and a copy that one
        // side cannot hold is left out rather than sent.
        if size == 0 {
            return;
        }
        let (Some(from), Some(to)) = (
            src.checked_add(src_offset).and_then(crate::resource::device_span),
            dst.checked_add(dst_offset).and_then(crate::resource::device_span),
        ) else {
            refused_copy("a side is in no mirrored heap or importable range", src, dst, size);
            return;
        };
        if from.2 < size || to.2 < size {
            refused_copy("a side's buffer ends before the copy does", src, dst, size);
            return;
        }
        if from.0 == to.0
            && from.1 < to.1.saturating_add(size)
            && to.1 < from.1.saturating_add(size)
        {
            refused_copy("overlapping copy within one buffer", src, dst, size);
            return;
        }
        record(
            this,
            Command::CopyBuffer {
                src: buffer(from.0),
                src_offset: from.1,
                dst: buffer(to.0),
                dst_offset: to.1,
                size,
            },
        );
    }

    /// Says (the first 8, then at powers of two) that a `CopyBufferRegion`
    /// was not sent to the GPU, and why.
    fn refused_copy(why: &'static str, src: u64, dst: u64, size: u64) {
        use std::sync::atomic::{AtomicU64, Ordering};
        static REFUSED: AtomicU64 = AtomicU64::new(0);
        let n = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            tracing::warn!(
                refused = n,
                src = format_args!("{src:#x}"),
                dst = format_args!("{dst:#x}"),
                size,
                why,
                "a buffer copy left out of the stream"
            );
        }
    }
}

/// The Vulkan recording of a title list, for a queue that is about to run it
/// ([`crate::record::Recorder`]) and for a diagnostics run that counts what a
/// frame recorded.
pub(crate) fn vulkan(this: This) -> Option<parking_lot::MutexGuard<'static, crate::record::List>> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists, which outlives the guard's
    // use of it (the caller holds the list while the queue runs it).
    let list = unsafe { &*this.cast::<List>() };
    Some(list.vulkan.lock())
}

/// A copy of a title list's recorded stream.
///
/// Copied rather than borrowed because `ExecuteCommandLists` does not consume
/// a list: the title keeps recording into it, and a submission that took the
/// recording away would leave the title's next frame with an empty list it
/// never emptied. A stream is a `Vec` of small commands, so the copy is one
/// allocation per list per frame.
pub(crate) fn vulkan_stream(this: This) -> Option<victory_vulkan::stream::Stream> {
    vulkan(this).map(|list| list.stream().clone())
}

/// The streams of `lists`, in the order the queue must run them, which is
/// what [`crate::record::Recorder::execute_streams`] submits.
pub(crate) fn vulkan_streams(lists: &[This]) -> Option<Vec<victory_vulkan::stream::Stream>> {
    let mut streams = Vec::with_capacity(lists.len());
    for &list in lists {
        streams.push(vulkan_stream(list)?);
    }
    Some(streams)
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. The title's signatures (title+0x2479466, 2026-11-24)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
extern "win64" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    count_draw();
    let Some((stride, args)) = crate::signature::layout(signature) else {
        return;
    };
    let address = crate::resource::buffer_bytes(arguments).map(|(p, _)| p as u64 + offset);
    let counter = crate::resource::buffer_bytes(count).map(|(p, _)| p as u64 + count_offset);
    let mut ran = false;
    #[cfg(windows)]
    if let ([[kind, ..]], Some(address)) = (args, address)
        && (count.is_null() || counter.is_some())
    {
        const DISPATCH: u32 = 2;
        const DISPATCH_SINGLE: u32 = 105;
        let kind = if *kind == DISPATCH_SINGLE { DISPATCH } else { *kind };
        with_state_on(host_list_held(this), this, |list, s| {
            ran = s.execute_indirect(list, (kind, stride, max), address, counter);
        });
    } else {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::pipeline::note_why(format!(
            "indirect signature {args:?}: arguments in a buffer {}, count in a buffer {}",
            address.is_some(),
            count.is_null() || counter.is_some()
        ));
    }
    #[cfg(not(windows))]
    if let ([[kind, ..]], Some(address)) = (args, address)
        && (count.is_null() || counter.is_some())
    {
        if crate::frame_dump::active() && crate::frame::current() >= 6_000 {
            static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if LOGGED.load(std::sync::atomic::Ordering::Relaxed) < 24
                && (*kind == 10 || *kind == 1 || *kind == 0)
            {
                let n = LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < 24 {
                    let mut w = [0u32; 5];
                    if crate::resource::readable_end(address).is_some_and(|e| address + 20 <= e) {
                        // SAFETY: verified readable for 20 bytes.
                        w = unsafe { (address as *const [u32; 5]).read_unaligned() };
                    }
                    let cw = counter.and_then(|c| {
                        crate::resource::readable_end(c)
                            .filter(|&e| c + 4 <= e)
                            .map(|_| unsafe { (c as *const u32).read_unaligned() })
                    });
                    tracing::info!(
                        frame = crate::frame::current(),
                        kind = *kind,
                        stride,
                        max,
                        addr = format_args!("{address:#x}"),
                        words = ?w,
                        count_word = ?cw,
                        "execute_indirect args sample"
                    );
                }
            }
        }
        indirect_stats::note(*kind, address, counter);
        if *kind == 2 || *kind == 105 {
            crate::indirect_audit::note_compute_dispatch(this as usize);
            crate::taint::on_dispatch(this as usize);
        }
        if crate::taint::skip_indirect(this as usize, *kind, address, stride, max, counter) {
            return;
        }
        if matches!(*kind, 0 | 1 | 10) && crate::taint::skip_draw(this as usize) {
            return;
        }
        ran = crate::signature::recordable_kind(args, stride, max, counter.is_some()).is_some()
            && record_call::execute_indirect(this, *kind, stride, max, address, counter);
    }
    if ran {
        return;
    }
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: parking_lot::Mutex<Vec<usize>> = parking_lot::Mutex::new(Vec::new());
    let mut seen = SEEN.lock();
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::info!(
            stride,
            ?args,
            max,
            address = ?address.map(|a| format!("{a:#x}")),
            counted = !count.is_null(),
            "indirect execution dropped (first time for this signature)"
        );
    }
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    INDIRECT.swap(0, std::sync::atomic::Ordering::Relaxed)
}
static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn count_dispatch() {
    DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
#[cfg(not(windows))]
extern "win64" fn dispatch(_: This) {
    count_dispatch();
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

/// A GPU wait for a memory value: the list's commands after it run when
/// the 32 or 64 bits at `address` compare as asked with `reference`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    address: u64,
    comparison: u32,
    reference: u64,
    wide: bool,
}

impl ValueWait {
    /// Whether the memory holds what is waited for now.
    /// shortcut: the comparison codes are taken to be the comparison
    /// functions' (1 never .. 8 always, value against reference); one not
    /// known counts as met, and so does memory that is not mapped.
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as the copies of title memory are
    /// read, `crate::host::copy_mapped`). Asking Windows first whether the
    /// memory is committed (`VirtualQuery`) walks the page tables to the
    /// end of the region: the title keeps these values in a 1.1 GB
    /// allocation (0xd00000000), where one question took about 8 ms, and a
    /// queue asks at every submission and every signal, for each queue that
    /// stands at a wait (the title has five queues). That was
    /// 1.0-2.2 s of every cutscene frame on the thread that submits (runs
    /// 36-49: "between its submissions ... kernel"; 47 of 110 looks at
    /// that thread in run 49 found it in this question).
    /// `VICTORY_WAIT_ASK=1` asks first, as before.
    pub(crate) fn met(&self) -> bool {
        #[cfg(all(windows, feature = "diagnostics"))]
        let started = std::time::Instant::now();
        let met = self.holds();
        #[cfg(all(windows, feature = "diagnostics"))]
        {
            use crate::copystat::{C, add};
            add(C::WaitChecks, 1);
            add(C::WaitCheckNs, started.elapsed().as_nanos() as u64);
        }
        met
    }

    fn holds(&self) -> bool {
        let bytes = if self.wide { 8 } else { 4 };
        if self.address == 0 {
            return true;
        }
        static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // (A host copy's committed pages: a Windows-only question, since a
        // target with no host copy has nothing to ask.)
        #[cfg(windows)]
        if *ASK.get_or_init(|| std::env::var_os("VICTORY_WAIT_ASK").is_some_and(|v| v == "1"))
            && !crate::texture::committed(self.address as *const u8, bytes)
        {
            return true;
        }
        // The low `bytes` bytes; the rest stays zero.
        let mut raw = [0u8; 8];
        if !crate::host::read_into(self.address as *const u8, &mut raw[..bytes]) {
            return true;
        }
        self.holds_for(u64::from_le_bytes(raw))
    }

    /// Where the value waited for is: address and bytes.
    #[cfg(windows)]
    pub(crate) fn place(&self) -> (usize, usize) {
        (self.address as usize, if self.wide { 8 } else { 4 })
    }

    /// Whether the wait is met with `value` at its address (its low half
    /// for a 32-bit wait).
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        let (value, reference) = if self.wide {
            (value, self.reference)
        } else {
            (value & 0xFFFF_FFFF, self.reference & 0xFFFF_FFFF)
        };
        match self.comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            _ => true,
        }
    }
}

/// The waits lists recorded since their last reset, by list.
static VALUE_WAITS: parking_lot::Mutex<Vec<(usize, ValueWait)>> = parking_lot::Mutex::new(Vec::new());

/// The waits of the submitted `lists` that are not met yet (taken from
/// them): what the console's GPU would stop at. The title orders work
/// between its queues this way (the title: the compute queue's
/// lighting passes wait for a value the graphics queue's depth pass writes
/// at the bottom of the pipe; run at once, they read a cleared depth
/// buffer and nothing was lit).
/// shortcut: a wait holds its whole list (and submission) back, not only
/// the commands after it.
pub(crate) fn unmet_waits(lists: &[This]) -> Vec<ValueWait> {
    let mut waits = VALUE_WAITS.lock();
    let mut unmet = Vec::new();
    waits.retain(|&(list, wait)| {
        if !lists.iter().any(|&l| l as usize == list) {
            return true;
        }
        if !wait.met() {
            unmet.push(wait);
        }
        false
    });
    unmet
}

/// Drains any console `WaitOnValue` records attached to `lists` and returns
/// `true` if at least one wait was recorded (used on Linux to insert a GPU
/// cross-queue timeline wait between graphics and async compute).
pub(crate) fn take_value_waits_any(lists: &[This]) -> bool {
    let mut waits = VALUE_WAITS.lock();
    if waits.is_empty() {
        return false;
    }
    let mut found = false;
    waits.retain(|&(list, _)| {
        if lists.iter().any(|&l| l as usize == list) {
            found = true;
            false
        } else {
            true
        }
    });
    found
}

/// The waits each of the submitted `lists` recorded (taken from them),
/// met or not, at the list's first place in the submission.
#[cfg(windows)]
pub(crate) fn waits_by_list(lists: &[This]) -> Vec<Vec<ValueWait>> {
    let mut waits = VALUE_WAITS.lock();
    let mut by = vec![Vec::new(); lists.len()];
    waits.retain(|&(list, wait)| {
        match lists.iter().position(|&l| l as usize == list) {
            Some(i) => {
                by[i].push(wait);
                false
            }
            None => true,
        }
    });
    by
}

fn wait_for(this: This, address: u64, comparison: u32, reference: u64, wide: bool) {
    let wait = ValueWait {
        address,
        comparison,
        reference,
        wide,
    };
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        tracing::info!(
            address = format_args!("{address:#x}"),
            comparison,
            reference,
            wide,
            met = wait.met(),
            "a list waits for a memory value"
        );
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!(
                "WAIT VALUE at {address:#x} comparison {comparison} reference {reference:#x} wide {wide} met {}",
                wait.met()
            )
        });
    }
    // The list is cut here, and the wait stands before what follows.
    #[cfg(windows)]
    if crate::queue::cuts() {
        cut(this, wait);
        return;
    }
    VALUE_WAITS.lock().push((this as usize, wait));
}
extern "win64" fn wait_value(this: This, address: u64, comparison: u32, reference: u64) {
    wait_for(this, address, comparison, reference, false);
}
extern "win64" fn wait_value64(this: This, address: u64, comparison: u32, reference: u64) {
    wait_for(this, address, comparison, reference, true);
}

/// One of the title's barrier groups, laid out as the PC's
/// `D3D12_BARRIER_GROUP`: the kind of its barriers (0 global, 1 texture,
/// 2 buffer), how many, and where they are.
#[repr(C)]
struct Group {
    kind: u32,
    count: u32,
    barriers: *const u8,
}

/// What the barriers of a call say of unordered access (what shaders write).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum GroupWrites {
    /// A barrier ends an unordered access: what shaders wrote is used next.
    /// Also what is not understood (a kind unknown, no groups given).
    Ended,
    /// Unordered access only begins.
    Begun,
    /// Other accesses and layouts alone.
    Other,
}

/// Each barrier of the groups as `(kind, [sync before, sync after, access
/// before, access after])`: barriers of all kinds begin with those four
/// (16, 64 and 40 bytes a global, texture and buffer barrier). `false` if
/// a group is not one of those kinds, and nothing more is read.
///
/// # Safety
/// `groups` holds `count` groups of the title, live for the call.
unsafe fn group_barriers(groups: *const u8, count: u32, mut each: impl FnMut(u32, [u32; 4])) -> bool {
    const SIZES: [usize; 3] = [16, 64, 40];
    if groups.is_null() {
        return false;
    }
    // SAFETY: the caller's.
    let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
    for g in groups {
        let Some(&size) = SIZES.get(g.kind as usize) else { return false };
        if g.count > 0 && g.barriers.is_null() {
            return false;
        }
        for i in 0..g.count as usize {
            // SAFETY: `count` barriers of that size, each beginning with four 32-bit values.
            each(g.kind, unsafe { g.barriers.add(i * size).cast::<[u32; 4]>().read_unaligned() });
        }
    }
    true
}

/// What the groups say of unordered access ([`GroupWrites`]).
///
/// # Safety
/// As [`group_barriers`].
unsafe fn group_writes(groups: *const u8, count: u32) -> GroupWrites {
    const UNORDERED: u32 = 0x10;
    let mut found = GroupWrites::Other;
    // SAFETY: the caller's.
    let known = unsafe {
        group_barriers(groups, count, |_, [_, _, before, after]| {
            if before & UNORDERED != 0 {
                found = GroupWrites::Ended;
            } else if after & UNORDERED != 0 && found == GroupWrites::Other {
                found = GroupWrites::Begun;
            }
        })
    };
    if known { found } else { GroupWrites::Ended }
}

/// Which of the title's barrier groups record a wait for every earlier
/// shader write (`VICTORY_GROUP_WAITS`): `all` of them (unset: as it was),
/// `named` (the groups that name unordered access, before or after), or
/// `ended` (only the groups that end one). With `VICTORY_AB` naming the
/// switch (diagnostics builds): `all` in its phases on, `ended` in the others.
#[cfg(windows)]
fn group_waits(writes: GroupWrites) -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static BIT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        if let Some(bit) = *BIT.get_or_init(|| crate::ab::bit("VICTORY_GROUP_WAITS")) {
            return crate::ab::on(bit) || writes == GroupWrites::Ended;
        }
    }
    match group_waits_set() {
        0 => true,
        1 => writes != GroupWrites::Other,
        _ => writes == GroupWrites::Ended,
    }
}

/// `VICTORY_GROUP_WAITS`: 0 unset (`all`), 1 `named`, 2 `ended`.
#[cfg(windows)]
fn group_waits_set() -> u8 {
    static SET: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *SET.get_or_init(|| match std::env::var("VICTORY_GROUP_WAITS").as_deref() {
        Ok("named") => 1,
        Ok("ended") => 2,
        _ => 0,
    })
}

/// Records scoped Vulkan memory barriers from D3D12 Enhanced Barrier groups,
/// falling back safely to `ALL_COMMANDS` when `groups` is null or unknown.
fn record_enhanced_barrier(this: This, count: u32, groups: *const u8) {
    if skip_barriers() || count == 0 {
        return;
    }
    let mut raw: Vec<[u32; 4]> = Vec::new();
    // SAFETY: `groups` points to `count` title barrier groups (or null).
    let parsed = unsafe { group_barriers(groups, count, |_, words| raw.push(words)) };
    if !parsed {
        record_memory_barrier(this);
        return;
    }
    if let Some(b) = victory_vulkan::command::enhanced_memory_barrier(&raw) {
        record(this, victory_vulkan::stream::Command::Barrier(vec![b]));
    }
}

/// Scans enhanced `D3D12_BARRIER_GROUP` texture barriers (`kind == 1`, 64 B)
/// for depth resources with a Vulkan UAV twin transitioning out of
/// `UNORDERED_ACCESS`, appending their `This` handles to `out`.
///
/// # Safety
/// `groups` must point to `count` valid title `Group` headers whose texture
/// barrier arrays are readable for this call.
pub(super) unsafe fn collect_depth_twin_uav_ends(
    groups: *const u8,
    count: u32,
    out: &mut Vec<This>,
) {
    const TEXTURE_KIND: u32 = 1;
    const TEXTURE_SIZE: usize = 64;
    const ACC_UAV: u32 = 0x10;
    // D3D12_BARRIER_LAYOUT: UNORDERED_ACCESS = 3,
    // DIRECT_QUEUE_UNORDERED_ACCESS = 20, COMPUTE_QUEUE_UNORDERED_ACCESS = 26 (22 and 23
    // are DIRECT_QUEUE_COPY_SOURCE/COPY_DEST; the title logs 19 = DIRECT_QUEUE_GENERIC_READ
    // with access DEPTH_STENCIL_READ|SHADER_RESOURCE, which fits this numbering).
    let is_uav_layout = |layout: u32| matches!(layout, 3 | 20 | 26);
    if groups.is_null() || count == 0 {
        return;
    }
    // SAFETY: caller guarantees `groups` holds `count` `Group` entries.
    let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
    for g in groups {
        if g.kind != TEXTURE_KIND || g.count == 0 || g.barriers.is_null() {
            continue;
        }
        for i in 0..g.count as usize {
            // SAFETY: each `D3D12_TEXTURE_BARRIER` is 64 bytes:
            // [SyncBefore, SyncAfter, AccessBefore, AccessAfter, LayoutBefore, LayoutAfter, pResource(u64), ...]
            let base = unsafe { g.barriers.add(i * TEXTURE_SIZE) };
            let header = unsafe { base.cast::<[u32; 6]>().read_unaligned() };
            let access_before = header[2];
            let access_after = header[3];
            let layout_before = header[4];
            let layout_after = header[5];
            let ended_uav = ((access_before & ACC_UAV) != 0 || is_uav_layout(layout_before))
                && (access_after & ACC_UAV) == 0
                && !is_uav_layout(layout_after);
            let resource = unsafe { base.add(24).cast::<This>().read_unaligned() };
            if !crate::target::has_depth_uav_twin(resource) {
                continue;
            }
            crate::target::note_twin_barrier(resource, "enhanced", header, ended_uav);
            if ended_uav && !out.contains(&resource) {
                out.push(resource);
            }
        }
    }
}

/// Emits `Command::CopyDepthFromImage` for each depth-UAV-twin resource whose
/// UAV writes just ended at a barrier.
pub(super) fn sync_depth_uav_twins(this: This, resources: &[This], via: &'static str) {
    for &resource in resources {
        let Some(copy) = crate::target::depth_uav_twin_copy(resource) else {
            continue;
        };
        {
            static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n <= 16 || n.is_power_of_two() {
                tracing::info!(
                    n,
                    via,
                    resource = format_args!("{:#x}", resource as usize),
                    mode = ?copy.mode,
                    dst_format = ?copy.dst_format,
                    extent = ?copy.extent,
                    "syncing depth-plane UAV twin into depth plane on UAV barrier exit"
                );
            }
        }
        record(this, victory_vulkan::stream::Command::CopyDepthFromImage(copy));
    }
}

/// The enhanced barriers `(group count, groups)`: buffer, texture and
/// global barriers with layouts instead of states. Every host use of a
/// title texture (clears, copies) moves its host copy to the state it needs
/// first, so only their ordering matters: scoped stage/access barriers from
/// the title's `SyncBefore`/`SyncAfter`/`AccessBefore`/`AccessAfter`.
extern "win64" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    if count > 0 {
        record_enhanced_barrier(this, count, groups);
        if !groups.is_null() && crate::target::has_any_depth_uav_twin() {
            let mut syncs = Vec::new();
            // SAFETY: title passed `count` barrier groups for this call.
            unsafe { collect_depth_twin_uav_ends(groups, count, &mut syncs) };
            if !syncs.is_empty() {
                sync_depth_uav_twins(this, &syncs, "barrier_groups");
            }
        }
    }
    // The groups are read only where what they say is used: in diagnostics
    // builds, or with `VICTORY_GROUP_WAITS` set. Else every call waits, as
    // before, and nothing of them is looked at.
    #[cfg(windows)]
    let writes = if cfg!(feature = "diagnostics") || group_waits_set() != 0 {
        // SAFETY: the title's groups, for this call.
        unsafe { group_writes(groups, count) }
    } else {
        GroupWrites::Ended
    };
    // Diagnostics: counted by what they say, and left out under
    // `VICTORY_BARRIER_TEST=groups`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if count > 0 {
        use crate::copystat::C;
        crate::copystat::add(C::WaitsForGroups, 1);
        crate::copystat::add(
            match writes {
                GroupWrites::Ended => C::GroupsEndWrites,
                GroupWrites::Begun => C::GroupsBeginWrites,
                GroupWrites::Other => C::GroupsOther,
            },
            1,
        );
        // SAFETY: as above.
        unsafe { group_barriers(groups, count, crate::copystat::group_barrier) };
        if crate::copystat::barrier_test() & 1 != 0 {
            return;
        }
    }
    #[cfg(windows)]
    if count > 0
        && let Some(list) = host_list(this)
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
        with_state(this, |_, state| state.synced());
        if !group_waits(writes) {
            return;
        }
        // SAFETY: the same layout; no resource named.
        let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
        // SAFETY: an open list.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
    }
    #[cfg(not(windows))]
    let _ = (this, count, groups);
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: done when the list has run, as the GPU would. Flag 1 writes the
/// GPU timestamp instead (64-bit form), flag 2 the system timestamp.
extern "win64" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    defer_write(this, address, Written::Value(u64::from(value)), 4);
    value_written(this, address, u64::from(value));
}
extern "win64" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let what = match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    defer_write(this, address, what, 8);
    if let Written::Value(value) = what {
        value_written(this, address, value);
    }
}

/// The title wrote a value at the bottom of the pipe (not a timestamp, not
/// a query result): listed (diagnostics), and with `VICTORY_CUT_WRITES=1`
/// the host list is cut right behind it, so that the value is stored when
/// the card has run the list up to there, as on the console, and not when
/// the whole list has run. Lists of other queues wait for these values
/// (the title: the compute list that builds the depth pyramid
/// waits for one, and the meshlet culling of the same frame reads that
/// pyramid). Off by default: every such write then ends a host list, and
/// each part is a submission of its own.
fn value_written(this: This, address: u64, value: u64) {
    #[cfg(windows)]
    {
        if address == 0 || this.is_null() {
            return;
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = value;
        #[cfg(feature = "diagnostics")]
        if let Some(host) = host_list(this) {
            crate::capture::op(std::ptr::from_ref(host) as usize, || {
                format!("WRITE VALUE at {address:#x} value {value:#x}")
            });
        }
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CUT_WRITES").is_some_and(|v| v == "1"))
            || !crate::queue::cuts()
        {
            return;
        }
        // SAFETY: the title passes one of our lists; a list is recorded by
        // one thread at a time and is not submitted while it records.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(current) = list.host.as_ref() else {
            return;
        };
        let Some(fresh) = fresh_list() else {
            return;
        };
        current.close();
        if let Some(done) = list.host.replace(fresh) {
            // The part so far keeps its waits; nothing stands before the
            // next one but this part itself.
            let waits = std::mem::take(&mut list.gate);
            list.earlier.push(Part { waits, host: done });
        }
        if let Some(host) = list.host.as_ref() {
            list.state
                .lock()
                
                .replay(host);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, address, value);
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        list.defer_write(address as *mut u8, what, bytes);
        return;
    }
    if crate::fence_serial::on() {
        crate::fence_serial::hold(this, address, what, bytes);
        return;
    }
    let _ = this;
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 52] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, state::compute_root_signature as *const ()),  // 0x108 compute root signature
    (34, state::graphics_root_signature as *const ()), // 0x110 graphics root signature
    (35, state::root_table_c as *const ()),       // 0x118 compute table
    (36, state::root_table as *const ()),         // 0x120 graphics table
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::root_cbv_c as *const ()),         // 0x148 CBV (compute)
    (42, state::root_cbv as *const ()),           // 0x150 CBV
    (43, state::root_srv_c as *const ()),         // 0x158 SRV (compute)
    (44, state::root_srv as *const ()),           // 0x160 SRV
    (45, state::root_uav_c as *const ()),         // 0x168 UAV (compute)
    (46, state::root_uav as *const ()),           // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, state::depth_bounds as *const ()),       // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait_value as *const ()),                // 0x238, 32 bits
    (72, wait_value64 as *const ()),              // 0x240, 64 bits
    (73, ignored_state as *const ()),             // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, ignored_state as *const ()),            // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 9] = [
    (28, query_mark as *const ()),             // 0xe0 BeginQuery
    (29, query_mark as *const ()),             // 0xe8 EndQuery
    (30, resolve_queries as *const ()),        // 0xf0
    (78, dispatch_x as *const ()),             // 0x270
    (98, state::dispatch_mesh_x as *const ()), // 0x310
    (99, driver_hint as *const ()),            // 0x318
    // Pipeline syncs at the top and bottom of the pipe, 0x408 and 0x410.
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). Inferred from
/// The title's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `Barrier(group count, groups)`, with 16-byte groups `(type, count,
/// barriers)` and 40-byte buffer barriers (title+0x95e0 builds them).
/// 0x470: `OMSetSampleMaskX(quad sample mask)`, from the title's state
/// flush. 0x4a0: `AllocateFromCommandAllocatorX`.
const NEWER_METHODS: [(usize, *const ()); 3] = [
    (142, sample_mask_x as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));
/// Of lists whose calls are written down.
#[cfg(windows)]
static THIN_FUNCTIONS: Table<160> = Table(thin::table(false));
#[cfg(windows)]
static NEWER_THIN_FUNCTIONS: Table<160> = Table(thin::table(true));

#[cfg(test)]
mod tests;
