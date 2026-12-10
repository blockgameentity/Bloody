//! Command queues. Submitted lists run on the host GPU and are waited for,
//! so fence signals complete at once.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

#[cfg(windows)]
mod behind;

const QUEUE_IIDS: [Iid; 4] = [
    guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    nodes: u32,
}

/// The title reads the list type right after the header.
#[repr(C)]
struct Queue {
    object: Object,
    kind: u32,
    desc: QueueDesc,
    /// What the queue was given after a wait for a fence that had not been
    /// reached, in order; it runs when the fence gets there.
    #[cfg(windows)]
    held: parking_lot::Mutex<Vec<Held>>,
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);

/// One thing a waiting queue holds back.
#[cfg(windows)]
enum Held {
    /// The queue waits for the fence (its address) to reach the value.
    Wait(usize, u64),
    /// A list of the next submission waits for a memory value.
    Value(crate::list::ValueWait),
    /// A submission: the lists' host sides, taken from the title's lists
    /// (which it may reset meanwhile), and the order they run in.
    Run(Vec<crate::list::Detached>, Vec<usize>),
    /// A signal of the queue's, due after what it holds before it.
    Signal(usize, u64),
}

/// The queues that hold something (their addresses).
#[cfg(windows)]
static WAITING: parking_lot::Mutex<Vec<usize>> = parking_lot::Mutex::new(Vec::new());

#[cfg(windows)]
fn lock<T>(mutex: &parking_lot::Mutex<T>) -> parking_lot::MutexGuard<'_, T> {
    mutex.lock()
}

/// Whether queues wait for fences. `VICTORY_QUEUE_WAIT=0`: they do not,
/// and every submission runs when it is made (as before).
#[cfg(windows)]
fn waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_WAIT").is_none_or(|v| v != "0"))
}

/// Whether a submission is held list by list: the lists before the first
/// one whose wait for a memory value is not met run at once, and each list
/// that waits is held with the lists after it, behind its own waits.
/// Holding a submission whole made the title's queues wait for each other:
/// a graphics submission was held for a value a compute list writes, and
/// that compute list for a value an earlier list of the same graphics
/// submission writes. Nothing moved until the present forced it, and the
/// title reached its present only after waiting about 2.5 s, every frame
/// (runs 27-30: 2.4-2.9 s from the last submission to the present call,
/// 13-32 ms before waits were honoured; the frame's main graphics
/// submissions, 88 lists, ran forced, the compute lists before them).
/// On by default; `VICTORY_SPLIT_WAITS=0` holds whole submissions, as
/// before.
#[cfg(windows)]
fn split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPLIT_WAITS").is_none_or(|v| v != "0"))
}

/// Whether a list is cut into host lists at its waits for memory values
/// (`crate::list::cut`), and a queue runs a submission part by part: it
/// stands at each wait until the value is in memory, with everything
/// recorded before the wait run and its bottom-of-pipe writes done, as on
/// the console. Held list by list ([`split`]) a wait still held its whole
/// list: the title's lists are chains of jobs, each behind a wait for a
/// value another queue's list writes in the middle of its own chain
/// (frame 858 of run 33: a compute list of 433 commands with 13 waits;
/// graphics lists of the form "341 dispatches, wait, draws"), so two lists
/// each waited for a write behind the other's wait and only the present
/// moved them, in the wrong order.
/// On by default where waits are honoured list by list;
/// `VICTORY_CUT_WAITS=0` holds whole lists, as before.
#[cfg(windows)]
pub(crate) fn cuts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    waits() && split() && *ON.get_or_init(|| std::env::var_os("VICTORY_CUT_WAITS").is_none_or(|v| v != "0"))
}

/// Whether a present runs what queues still hold (on by default: a wait
/// is not kept across frames). `VICTORY_WAIT_FORCE=0` keeps it held: for
/// finding out whether the title's waits reach across its presents; a
/// wait nothing ever meets then stops the title for good.
#[cfg(windows)]
fn forces() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_FORCE").is_none_or(|v| v != "0"))
}

/// A submission to a queue whose lists are cut at their waits ([`cuts`]).
/// The lists before the first one that waits run at once if the queue
/// holds nothing; the rest goes behind what the queue holds, part by part
/// (`crate::list::detach_parts`): the waits of a part, then its host
/// lists. [`release_held`] runs the queue's line as far as the values are
/// there, now and whenever a submission has run.
#[cfg(windows)]
fn submit_cut(this: This, lists: &[This]) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let first = if lock(&queue(this).held).is_empty() {
        lists
            .iter()
            .position(|&l| crate::list::cut_list(l))
            .unwrap_or(lists.len())
    } else {
        0
    };
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {:?} held {} lists {named:?} (the first {first} run at once, the rest part by part)",
            Some(queue(this).kind),
            first < lists.len()
        )
    });
    if first > 0 && crate::host::late() {
        // Sent to the card and not waited for: their host sides are taken
        // from the title's lists (which it may reset before they have run)
        // and come back, with their tables' slots, when they are settled.
        let (taken, order) = crate::list::detach(&lists[..first]);
        crate::host::two_queues::for_title(Some(queue(this).kind), 0, || host.execute_late(taken, order));
    } else if first > 0 {
        let now: Vec<_> = lists[..first]
            .iter()
            .filter_map(|&l| crate::list::host_list(l))
            .collect();
        host.execute(&now);
        // They have run: their descriptor tables' slots are free again, as
        // on the path without cuts ([`execute`]). This path replaced that
        // one without the call, so the lists that run at once kept their
        // slots until the title's reset and the ring ran out as before
        // (run 45: 3,143 of 15,942 tables refused in one frame).
        crate::list::tables_done(&lists[..first]);
    }
    if first < lists.len() {
        let parts = crate::list::detach_parts(&lists[first..]);
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(
                kind = queue(this).kind,
                lists = lists.len(),
                run_at_once = first,
                parts = parts.len(),
                waits = parts.iter().map(|p| p.0.len()).sum::<usize>(),
                "a submission is given to its queue part by part (its lists wait for memory values)"
            );
        }
        {
            let mut held = lock(&queue(this).held);
            for (waits, taken, order) in parts {
                held.extend(waits.into_iter().map(Held::Value));
                held.push(Held::Run(taken, order));
            }
        }
        let mut waiting = lock(&WAITING);
        if !waiting.contains(&(this as usize)) {
            waiting.push(this as usize);
        }
    }
    // What ran may be what another queue waits for, and what was just
    // given to the queue may be free to run already.
    release_held(false);
}

/// A submission to a queue that honours waits, list by list ([`split`]).
/// shortcut: a wait still holds its whole list, not only the commands
/// after it; and lists named twice among those held stay in one piece.
#[cfg(windows)]
fn submit_split(this: This, lists: &[This]) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let by = crate::list::waits_by_list(lists);
    // Behind what the queue already holds, nothing runs now.
    let cut = if lock(&queue(this).held).is_empty() {
        (0..lists.len())
            .find(|&i| by[i].iter().any(|w| !w.met()))
            .unwrap_or(lists.len())
    } else {
        0
    };
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {:?} held {} lists {named:?} (the first {cut} run at once)",
            Some(queue(this).kind),
            cut < lists.len()
        )
    });
    if cut > 0 {
        let now: Vec<_> = lists[..cut]
            .iter()
            .filter_map(|&l| crate::list::host_list(l))
            .collect();
        host.execute(&now);
        // They have run: their descriptor tables' slots are free again, as
        // in `submit_cut` (which does this after the same call, for the
        // same reason: the lists are not detached here, so nothing else
        // gives their fresh tables' dynamic slots back before the title
        // resets them).
        crate::list::tables_done(&lists[..cut]);
    }
    if cut < lists.len() {
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(
                kind = queue(this).kind,
                lists = lists.len(),
                run_at_once = cut,
                waits = ?by[cut],
                "lists of a submission are held for a memory value"
            );
        }
        let rest = &lists[cut..];
        // A list's host side can be taken once.
        let twice = rest.iter().enumerate().any(|(i, l)| rest[..i].contains(l));
        let mut pieces: Vec<Held> = Vec::new();
        let mut from = cut;
        while from < lists.len() {
            // Up to the next list that waits for anything (met or not: it
            // is looked at again when its turn comes).
            let to = if twice {
                lists.len()
            } else {
                (from + 1..lists.len())
                    .find(|&i| !by[i].is_empty())
                    .unwrap_or(lists.len())
            };
            let waits: Vec<crate::list::ValueWait> = by[from..to].concat();
            pieces.extend(waits.into_iter().map(Held::Value));
            let (taken, order) = crate::list::detach(&lists[from..to]);
            pieces.push(Held::Run(taken, order));
            from = to;
        }
        lock(&queue(this).held).extend(pieces);
        let mut waiting = lock(&WAITING);
        if !waiting.contains(&(this as usize)) {
            waiting.push(this as usize);
        }
    }
    // What ran may be what another queue waits for, and what was just held
    // may be free to run already.
    release_held(false);
}

/// Adds `what()` to what the queue holds, if it holds anything (it waits
/// for a fence): whether it was added.
#[cfg(windows)]
fn hold(this: This, what: impl FnOnce() -> Held) -> bool {
    if this.is_null() {
        return false;
    }
    let mut held = lock(&queue(this).held);
    if held.is_empty() {
        return false;
    }
    held.push(what());
    true
}

/// Runs what waiting queues hold as far as their fences have been reached
/// (`all`: all of it), each queue's in the order it was given. Called
/// where a fence may have moved: after a signal and after a submission (a
/// list's bottom-of-pipe write may be into a fence), never from inside
/// one.
#[cfg(windows)]
pub(crate) fn release_held(all: bool) {
    if behind::on() {
        // What queues stand at is looked at by the thread that runs them.
        behind::wake();
        return;
    }
    // One caller at a time, so a queue's submissions keep their order.
    static RELEASING: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    if lock(&WAITING).is_empty() {
        return;
    }
    let _looking = crate::timeline::span("looking at what queues hold");
    let _one = lock(&RELEASING);
    loop {
        let queues = lock(&WAITING).clone();
        let mut moved = false;
        for q in queues {
            // SAFETY: a live queue: one released is taken off the list.
            let held = unsafe { &(*(q as *const Queue)).held };
            let mut held = lock(held);
            loop {
                match held.first() {
                    None => break,
                    Some(&Held::Wait(fence, value))
                        if !all && crate::fence::completed(fence as This) < value =>
                    {
                        break;
                    }
                    Some(Held::Value(wait)) if !all && !value_met(wait) => break,
                    Some(_) => {}
                }
                match held.remove(0) {
                    Held::Wait(..) => {}
                    Held::Value(wait) => {
                        // Passed at a present without being met: what the
                        // queue stood at.
                        if all && !value_met(&wait) {
                            static SEEN: AtomicU64 = AtomicU64::new(0);
                            if SEEN.fetch_add(1, Ordering::Relaxed) < 16 {
                                tracing::warn!(
                                    queue = format_args!("{q:#x}"),
                                    ?wait,
                                    "a wait for a memory value was not met at a present: the queue runs on"
                                );
                            }
                        }
                    }
                    Held::Run(lists, order) => {
                        #[cfg(feature = "diagnostics")]
                        crate::capture::op(q, || {
                            format!(
                                "RUN held submission of {} lists (forced {all})",
                                order.len()
                            )
                        });
                        // Diagnostics: the part behind this one stands at
                        // waits that are met already, so the two could have
                        // been one host submission (one wait for the card,
                        // each range shaders write compared once).
                        #[cfg(feature = "diagnostics")]
                        {
                            let waits = held.iter().take_while(|h| matches!(h, Held::Value(_))).count();
                            if waits > 0
                                && matches!(held.get(waits), Some(Held::Run(..)))
                                && held[..waits].iter().all(|h| matches!(h, Held::Value(w) if w.met()))
                            {
                                crate::copystat::add(crate::copystat::C::PartsTogether, 1);
                            }
                        }
                        if crate::host::late()
                            && let Some(host) = crate::host::host()
                        {
                            // Not waited for: the host keeps the lists
                            // until they are settled.
                            crate::host::two_queues::for_title(kind_of(q), 0, || host.execute_late(lists, order));
                        } else {
                            let ran = {
                                let runs: Vec<&crate::host::HostList> =
                                    order.iter().map(|&i| lists[i].host()).collect();
                                match crate::host::host() {
                                    Some(host) => {
                                        host.execute(&runs);
                                        true
                                    }
                                    None => false,
                                }
                            };
                            // They have run: their host lists are used again.
                            if ran {
                                crate::list::recycle(lists, &order);
                            }
                        }
                        if all {
                            #[cfg(feature = "diagnostics")]
                            crate::copystat::add(crate::copystat::C::Forced, 1);
                            static ONCE: AtomicBool = AtomicBool::new(false);
                            if !ONCE.swap(true, Ordering::Relaxed) {
                                tracing::warn!(
                                    "a queue still held a submission at a present: its fence was not reached"
                                );
                            }
                        }
                    }
                    // Behind what was sent to the card and not waited
                    // for, if anything was.
                    Held::Signal(fence, value) => {
                        if !crate::host::late_signal(fence, value) {
                            crate::fence::set(fence as This, value);
                        }
                    }
                }
                moved = true;
            }
            if held.is_empty() {
                lock(&WAITING).retain(|&w| w != q);
            }
        }
        if !moved {
            break;
        }
    }
}

/// What a present does with what queues still hold ([`forces`]), for a
/// thread of the title's that blocks on a fence and so cannot present.
#[cfg(windows)]
pub(crate) fn release_forced() {
    if !behind::on() {
        release_held(forces());
    }
}

/// Before a submission of ours that is waited for, or a wait for flights by
/// a thread of the title's: what the title gave its queues before goes to the
/// card first ([`behind`]).
#[cfg(windows)]
pub(crate) fn before_sync() {
    if behind::on() {
        behind::drain();
    }
}

/// Whether submissions go into the line of a thread of ours ([`behind`]).
#[cfg(windows)]
pub(crate) fn line_on() -> bool {
    behind::on()
}

/// Lists in the line may have been translated ([`crate::list::thin`]).
#[cfg(windows)]
pub(crate) fn line_moved() {
    behind::wake();
}

/// This thread does work the line waits for: it does not wait for the line.
#[cfg(windows)]
pub(crate) fn no_drain_here() {
    behind::no_drain_here();
}

/// Submissions the title made that the host has not begun ([`behind`]).
#[cfg(windows)]
pub(crate) fn queued() -> u64 {
    behind::queued()
}

/// For the frame-rate line.
#[cfg(windows)]
pub(crate) fn behind_line(frames: f64) {
    if behind::on() {
        crate::list::thin::line(frames);
        behind::line(frames);
    }
}

/// Whether a queue may pass `wait`: memory holds the value, or, with
/// submissions sent to the card without a wait (`crate::host::late`), it
/// will once those in the air have run.
#[cfg(windows)]
fn value_met(wait: &crate::list::ValueWait) -> bool {
    wait.met() || (crate::host::late() && crate::host::late_met(wait))
}

fn queue<'a>(this: This) -> &'a Queue {
    // SAFETY: called from queue methods only.
    unsafe { &*this.cast::<Queue>() }
}

pub(crate) extern "win64" fn create(
    _: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "command queue");
    #[cfg(windows)]
    let kind = desc.kind;
    let queue = Box::new(Queue {
        object: if crate::device::newer() {
            Object::new(&NEWER_FUNCTIONS)
        } else {
            Object::new(&FUNCTIONS)
        },
        kind: desc.kind,
        desc,
        #[cfg(windows)]
        held: Default::default(),
    });
    let made = object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out);
    #[cfg(windows)]
    if made == S_OK
        // SAFETY: the out pointer was written.
        && let Some(&queue_at) = unsafe { out.as_ref() }
    {
        let mut kinds = lock(&KINDS);
        kinds.retain(|k| k.0 != queue_at as usize);
        kinds.push((queue_at as usize, kind));
    }
    made
}

/// The title's queues (their addresses) and their list types, for what is
/// done with a queue's submission later, on another thread, when the
/// queue may have been let go ([`kind_of`]).
#[cfg(windows)]
static KINDS: parking_lot::Mutex<Vec<(usize, u32)>> = parking_lot::Mutex::new(Vec::new());

/// The list type of the title's queue at `queue`, if it is one.
#[cfg(windows)]
pub(crate) fn kind_of(queue: usize) -> Option<u32> {
    lock(&KINDS).iter().find(|k| k.0 == queue).map(|k| k.1)
}

/// The console's queue description: an engine or pipe and a queue on it
/// in place of PC's priority and node mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// Device method `CreateCommandQueueX`. The host picks engines itself, so
/// the queue is created as on PC.
pub(crate) extern "win64" fn create_x(
    this: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(desc = ?x, "console command queue");
    let desc = QueueDesc {
        kind: x.kind,
        priority: 0,
        flags: x.flags,
        nodes: 1,
    };
    create(this, &desc, iid, out)
}

extern "win64" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUEUE,
        iid,
        object::is(iid, &QUEUE_IIDS).then_some(this),
        out,
    )
}
extern "win64" fn release(this: This) -> u32 {
    let left = object::release_boxed::<Queue>(this);
    if left == 0 {
        if let Some(shared) = crate::record::shared_if_open() {
            shared.bridge().forget_queue(this as usize);
        }
        #[cfg(windows)]
        {
            lock(&WAITING).retain(|&q| q != this as usize);
            lock(&KINDS).retain(|k| k.0 != this as usize);
        }
    }
    left
}

/// Runs the lists' host lists and waits for them (decision 0007). A queue
/// that waits for a fence keeps them until the fence is reached.
extern "win64" fn execute(this: This, count: u32, lists: *const This) {
    if lists.is_null() {
        return;
    }
    let _called = crate::timeline::span("the title's ExecuteCommandLists");
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::title_thread();
    #[cfg(windows)]
    if let Some(host) = crate::host::host() {
        // SAFETY: the title passes `count` lists.
        let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        if behind::on() && !this.is_null() {
            behind::submit(this, lists);
            return;
        }
        if cuts() && !this.is_null() {
            submit_cut(this, lists);
            return;
        }
        if waits() && split() && !this.is_null() {
            submit_split(this, lists);
            return;
        }
        // A list that waits for a memory value not there yet: the queue
        // holds the submission, as it does behind a fence.
        if waits() && !this.is_null() {
            let unmet = crate::list::unmet_waits(lists);
            if !unmet.is_empty() {
                static SEEN: AtomicU64 = AtomicU64::new(0);
                if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::info!(kind = queue(this).kind, ?unmet, "a submission is held for a memory value");
                }
                lock(&queue(this).held).extend(unmet.into_iter().map(Held::Value));
                let mut waiting = lock(&WAITING);
                if !waiting.contains(&(this as usize)) {
                    waiting.push(this as usize);
                }
            }
        }
        let kept = hold(this, || {
            let (taken, order) = crate::list::detach(lists);
            Held::Run(taken, order)
        });
        // Diagnostics: the order submissions are made in, next to the
        // commands of the frame's `ops` file (which are in recording order).
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || {
            let kind = (!this.is_null()).then(|| queue(this).kind);
            // The lists as the frame's other lines name them (their host sides).
            let named: Vec<String> = lists
                .iter()
                .map(|&l| match crate::list::host_list(l) {
                    Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                    None => format!("title {l:?}"),
                })
                .collect();
            format!("SUBMIT queue kind {kind:?} held {kept} lists {named:?}")
        });
        if kept {
            return;
        }
        let host_lists: Vec<&crate::host::HostList> = lists
            .iter()
            .filter_map(|l| crate::list::host_list(*l))
            .collect();
        host.execute(&host_lists);
        crate::list::tables_done(lists);
        // The same frame, on Vulkan: what the title recorded as a stream.
        let queue_kind = if this.is_null() { 0 } else { queue(this).kind };
        submit_to_vulkan(this as usize, queue_kind, lists);
        // What the lists wrote at the bottom of the pipe may be a fence
        // another queue waits for.
        release_held(false);
        return;
    }
    let queue_kind = if this.is_null() { 0 } else { queue(this).kind };
    // No host D3D12 on this target: the Vulkan recording of the lists *is*
    // the submission. The records were made as the title called (see
    // `crate::list::record`), so a run here plays the frame that the title
    // recorded.
    // SAFETY: the title passes `count` lists.
    submit_to_vulkan(
        this as usize,
        queue_kind,
        unsafe { std::slice::from_raw_parts(lists, count as usize) },
    );
    if crate::fence_serial::on() {
        // SAFETY: as above.
        crate::fence_serial::submitted(unsafe { std::slice::from_raw_parts(lists, count as usize) });
    }
}

/// The start of a present plane: frame token, then the plane's resources.
#[repr(C)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
}
/// Retail PresentX adds source-rectangle and destination pointers, a color
/// space and seven option words after the common prefix. Older callers pass
/// only the prefix for single-plane presents.
#[repr(C)]
struct RetailPlane {
    prefix: Plane,
    source_rects: *const (),
    destination: *const (),
    color_space: u32,
    options: [u32; 7],
}
const _: () = assert!(size_of::<RetailPlane>() == 72);

/// Colour space reported on a retail `PresentX` plane (`D3D12XBOX_COLOR_SPACE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneColorSpace {
    Sdr709,
    ScRgbLinear,
    Hdr10Pq2020,
    Other(u32),
}

impl PlaneColorSpace {
    /// Decodes a raw `D3D12XBOX_COLOR_SPACE` / `DXGI_COLOR_SPACE_TYPE` value.
    pub fn from_raw(raw: u32) -> Self {
        match raw {
            0 => Self::Sdr709,
            10 => Self::ScRgbLinear,
            12 | 13 => Self::Hdr10Pq2020,
            other => Self::Other(other),
        }
    }

    pub fn to_raw(self) -> u32 {
        match self {
            Self::Sdr709 => 0,
            Self::ScRgbLinear => 10,
            Self::Hdr10Pq2020 => 12,
            Self::Other(v) => v,
        }
    }

    /// Whether the plane carries HDR content (HDR10 ST.2084 PQ or linear scRGB).
    pub fn is_hdr(self) -> bool {
        matches!(self, Self::ScRgbLinear | Self::Hdr10Pq2020)
    }
}

static LAST_PLANE_COLOR_SPACE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Returns the most recently observed primary `PresentX` plane colour space.
pub fn last_plane_color_space() -> PlaneColorSpace {
    PlaneColorSpace::from_raw(LAST_PLANE_COLOR_SPACE.load(Ordering::Relaxed))
}

/// Returns real display HDR10 luminance `(min, max, max_fall)` when `VICTORY_HDR`
/// requests HDR (`auto`/`on`) and both H0 surface caps and H1 EDID agree.
pub fn hdr_mode_luminance() -> Option<(f32, f32, f32)> {
    victory_vulkan::hdr::active_hdr_luminance().map(victory_vulkan::hdr::HdrLuminance::as_tuple)
}

/// Returns the honest H3 disabled reason for `VICTORY_HDR` (`"display has no HDR"` when unavailable).
pub fn hdr_disabled_reason() -> Option<String> {
    victory_vulkan::hdr::probe_host_capability().disabled_reason
}

/// Returns an SDR fallback notice when `VICTORY_HDR` is `auto`/`on` on an SDR display.
pub fn hdr_startup_notice() -> Option<String> {
    let cap = victory_vulkan::hdr::probe_host_capability();
    victory_vulkan::hdr::startup_fallback_notice(victory_vulkan::hdr::hdr_setting(), &cap)
}

fn read_plane_bytes(src: *const u8, dst: &mut [u8]) -> bool {
    if src.is_null() || dst.is_empty() {
        return false;
    }
    #[cfg(windows)]
    {
        crate::host::read_into(src, dst)
    }
    #[cfg(not(windows))]
    {
        let addr = src as usize as u64;
        if addr < 0x10000
            || !crate::maps::readable_end(addr)
                .is_some_and(|end| end >= addr.saturating_add(dst.len() as u64))
        {
            return false;
        }
        // SAFETY: `maps::readable_end` verified `[addr, addr + dst.len())` is mapped readable.
        unsafe { std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len()) };
        true
    }
}

/// Extracts the primary retail plane's colour space if the 72-byte `RetailPlane`
/// struct is readable at `parameters`.
fn read_primary_color_space(parameters: *const Plane, planes: u32) -> Option<PlaneColorSpace> {
    if planes == 0 || parameters.is_null() {
        return None;
    }
    let mut raw = [0u8; size_of::<RetailPlane>()];
    if !read_plane_bytes(parameters.cast::<u8>(), &mut raw) {
        return None;
    }
    // SAFETY: `RetailPlane` is `#[repr(C)]` and `raw` holds its exact 72 bytes.
    let retail = unsafe { raw.as_ptr().cast::<RetailPlane>().read_unaligned() };
    Some(PlaneColorSpace::from_raw(retail.color_space))
}

fn note_plane_color_space(parameters: *const Plane, planes: u32) {
    if let Some(cs) = read_primary_color_space(parameters, planes) {
        let raw = cs.to_raw();
        let prev = LAST_PLANE_COLOR_SPACE.swap(raw, Ordering::Relaxed);
        if prev != raw {
            tracing::info!(?cs, raw, "PresentX plane colour space changed");
        }
    }
}

#[cfg(windows)]
fn overlay_resource(parameters: *const Plane) -> Option<This> {
    // Read only the second prefix at the 72-byte retail PresentX stride. A
    // caller using a different layout can still present its base plane safely.
    let second = parameters.cast::<RetailPlane>().wrapping_add(1).cast::<u8>();
    let mut prefix = [0; size_of::<Plane>()];
    if !crate::host::read_into(second, &mut prefix) {
        return None;
    }
    // SAFETY: the prefix has the C layout above and its bytes were copied.
    let plane = unsafe { prefix.as_ptr().cast::<Plane>().read_unaligned() };
    let mut pointer = [0; size_of::<This>()];
    if plane.count == 0
        || plane.resources.is_null()
        || !crate::host::read_into(plane.resources.cast(), &mut pointer)
    {
        return None;
    }
    let resource = usize::from_ne_bytes(pointer) as This;
    crate::resource::is_resource(resource).then_some(resource)
}
/// Submits `count` title lists to Vulkan: the frame, on the backend the port
/// is for.
///
/// Every list's recorded stream is copied out (a title keeps recording into
/// its list), then handed to the process's queue in order. A failure is
/// logged rather than propagated: a submission is not a call the title can
/// answer a failure to, and a missing Vulkan is already a clean skip.
/// What the lists about to be submitted say about the parameter slice.
///
/// `VICTORY_VERTEX_TEST=slice` measured a block that is bound and holds the
/// host's slot-0 address, but whose publish serial disagrees with the host's
/// between runs -- so the next question is not on the GPU: does a submitted
/// list carry the offset the host just published, an older one, or none at
/// all? Counted here, where every list can be seen at once, and **before** the
/// submission's own bind is injected, so the count is the title's recording
/// and not this function's repair.
///
/// Measured on this tree: `current=0` on every submission and the recorded
/// binds 1 to 5 slices behind -- which is the design, since each
/// `SetGraphicsRoot*` publishes a slice of its own. A lag of one frame would
/// show as hundreds behind, and it never does. So the recorded offset is not
/// the stale thing the GPU probe's serial suggested, and the next question is
/// what the shader's load actually addresses.
fn measure_offsets(streams: &[victory_vulkan::stream::Stream], now: u32) {
    use victory_vulkan::stream::{Command, handles};
    use std::sync::atomic::{AtomicU64, Ordering};
    if std::env::var_os("VICTORY_SLICE_TRACE").is_none() {
        return;
    }
    static SAID: AtomicU64 = AtomicU64::new(0);
    let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
    if n > 8 && !n.is_multiple_of(256) {
        return;
    }
    let graphics = handles::graphics();
    let (mut draws, mut current, mut older, mut none) = (0usize, 0usize, 0usize, 0usize);
    let mut ages: Vec<u32> = Vec::new();
    // A draw in a list with no pass opening is a draw this submission does not
    // inject a bind in front of, so it replays whatever offset the title
    // recorded -- the one place a stale slice could still come from.
    let mut draws_without_pass = 0usize;
    let mut lists_without_pass = 0usize;
    for stream in streams {
        let opens = stream.commands().iter().any(|c| {
            c.name() == "begin_target" || c.name() == "begin_rendering"
        });
        if !opens {
            lists_without_pass += 1;
            draws_without_pass += stream
                .commands()
                .iter()
                .filter(|c| matches!(c, Command::Draw { .. } | Command::DrawIndexed { .. }))
                .count();
        }
        for command in stream.commands() {
            match command {
                Command::Draw { .. } | Command::DrawIndexed { .. } => draws += 1,
                Command::BindDescriptorSets { point, dynamic_offsets, .. } if *point == graphics => {
                    match dynamic_offsets.first() {
                        Some(at) if *at == now => current += 1,
                        Some(at) => {
                            older += 1;
                            ages.push(now.wrapping_sub(*at) / 512);
                        }
                        None => none += 1,
                    }
                }
                Command::PushDescriptorBuffer { point, offset, .. } if *point == graphics => {
                    let at = *offset as u32;
                    if at == now {
                        current += 1;
                    } else {
                        older += 1;
                        ages.push(now.wrapping_sub(at) / 512);
                    }
                }
                _ => {}
            }
        }
    }
    ages.sort_unstable();
    ages.dedup();
    tracing::warn!(
        submission = n,
        now,
        draws,
        current,
        older,
        none,
        oldest_slices_behind = ages.last().copied().unwrap_or(0),
        nearest_slices_behind = ages.first().copied().unwrap_or(0),
        distinct = ages.len(),
        lists_without_pass,
        draws_without_pass,
        "the parameter slice a submission's lists name"
    );
}

fn submit_to_vulkan(queue_id: usize, queue_kind: u32, lists: &[This]) {
    let _budget = crate::counters::time(crate::counters::Stage::Submit);
    if lists.is_empty() {
        return;
    }
    let Some(streams) = crate::list::vulkan_streams(lists) else {
        return;
    };
    // Every submitted list gets the pipeline state the title has set.
    //
    // A console title's bind is title-wide; Vulkan's is per command buffer,
    // and each list here becomes its own buffer. The stream dump showed the
    // consequence: the lists that draw read `end_rendering,begin_target,draw`
    // with no bind at all, because the bind went to whichever list
    // `SetPipelineState` was called on -- a different buffer.
    //
    // So each stream is given the bind in force, before its first pass. This
    // is the last place that can still change the buffer, and it is the only
    // one that sees every list at once.
    // The block a shader reads its root arguments from, written here rather
    // than where the title set them: a console bind is title-wide and a list
    // here becomes its own command buffer, so the submission is the last place
    // that can still put the arguments in force into the block a frame reads.
    let published = crate::list::roots::publish();
    measure_offsets(&streams, published);
    // Whether the submission's own bind is injected at all: the `None` arm
    // below replays the recorded offsets untouched, and that one number
    // decides whether the shader can be reading an old slice because nothing
    // replaced the offset or in spite of its replacement.
    if std::env::var_os("VICTORY_SLICE_TRACE").is_some() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SAID: AtomicU64 = AtomicU64::new(0);
        let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_multiple_of(64) {
            tracing::warn!(
                submission = n,
                injected = lists.iter().any(|&l| crate::pipeline::draw_state::snapshot(l).bind.is_some()),
                "whether this submission replaces a list's recorded bind"
            );
        }
    }
    // Every submitted list gets *its own* pipeline state, the one it set
    // between its `Reset` and now. A list that set none has none (D3D12: a
    // fresh list has no pipeline): its draws are refused at recording and
    // counted (`inject::edges`), never run under another list's pipeline.
    let nulls: Vec<Vec<std::sync::Arc<crate::pipeline::draw_state::State>>> = lists
        .iter()
        .map(|&list| crate::pipeline::draw_state::take_null_binds(list))
        .collect();
    let streams: Vec<victory_vulkan::stream::Stream> = streams
        .into_iter()
        .zip(lists.iter().copied())
        .zip(nulls)
        .map(|((stream, list), nulls)| {
            let own = crate::pipeline::draw_state::snapshot(list);
            if own.bind.is_none() {
                crate::pipeline::inject::edges::list_without_pipeline(&stream);
                if nulls.is_empty() {
                    return stream;
                }
            }
            crate::pipeline::inject::passes(stream, &own, &nulls)
        })
        .collect();
    let Some(shared) = crate::record::shared() else {
        return;
    };
    let streams = crate::args_snap::inject(shared.device(), streams);
    crate::list::views::capture_draw_bind();
    crate::record::contention_line();
    let lane = crate::record::submit2::select_lane(
        queue_kind,
        shared.has_async_compute(),
        &streams,
    );
    let dump_seq = crate::frame_dump::record_submission(
        &streams,
        if lane == crate::record::QueueLane::Compute { "compute" } else { "direct" },
    );
    let has_value_wait = crate::list::take_value_waits_any(lists);
    let is_compute = lane == crate::record::QueueLane::Compute;
    crate::framecap::on_submission(queue_kind, is_compute, &streams);
    let table_watch = if is_compute { None } else { crate::table_watch::gather(&streams) };
    // Per-lane submit lock: `COMPUTE` recording (`record_zipped`) and
    // submission never block on `DIRECT`'s `SUBMITTING` mutex (and vice versa).
    let locking = crate::counters::time(crate::counters::Stage::SubmitLock);
    let _submitting = if is_compute {
        crate::record::COMPUTE_SUBMITTING.lock()
    } else {
        crate::record::SUBMITTING.lock()
    };
    locking.done();
    let pending = if is_compute {
        shared
            .lock_compute()
            .and_then(|comp| comp.slot_wait(streams.len()))
    } else {
        shared.lock().slot_wait(streams.len())
    };
    let slot_wait = crate::counters::time(crate::counters::Stage::SlotWait);
    let slot_result = pending.map(|p| p.wait());
    slot_wait.done();
    if let Some(Err(e)) = slot_result
    {
        tracing::warn!(%e, ?lane, "a slot wait outside the queue lock failed; the submission waits under it");
    }
    let cross_wait = shared
        .bridge()
        .take_wait_for_submit(queue_id, lane, has_value_wait);
    let mut waits = smallvec::SmallVec::<[victory_vulkan::command::Sem; 1]>::new();
    if let Some((other_lane, other_val)) = cross_wait
        && let Some(sem) = shared.wait_sem(other_lane, other_val)
    {
        waits.push(sem);
    }
    let locking = crate::counters::time(crate::counters::Stage::SubmitLock);
    let mut recorder_guard = if is_compute {
        match shared.lock_compute() {
            Some(g) => g,
            None => shared.lock(),
        }
    } else {
        shared.lock()
    };
    locking.done();
    victory_vulkan::sanitize::flush_if_dirty();
    // The queue value the card has completed, for what waits on it after the
    // locks are let go (`crate::texcopy`).
    let mut completed = None;
    let executing = crate::counters::time(crate::counters::Stage::Execute);
    let executed = recorder_guard.execute_streams_with_waits(&streams, &waits);
    executing.done();
    match executed {
        Ok(value) => {
            shared.bridge().on_submit(queue_id, lane, value);
            if let Some(w) = table_watch {
                crate::table_watch::issued(w, value);
            }
            if let Some((_, other_val)) = cross_wait {
                shared.bridge().note_waited(lane, other_val);
            }
            // What a remap retired is freed once both queues are past it
            // (`crate::remap`).
            if is_compute {
                crate::remap::note_compute_issued(value);
            } else {
                crate::remap::note_issued(value);
            }
            #[cfg(not(windows))]
            crate::texcopy::issued_on(is_compute, value, &streams);
            crate::frame_dump::dispatches::note_value(dump_seq, value);
            crate::args_snap::issued_on(is_compute, value, &streams);
            if let Ok(done) = recorder_guard.completed() {
                let (gfx_done, comp_done) = if is_compute {
                    (
                        shared
                            .completed_for(crate::record::QueueLane::Graphics)
                            .unwrap_or(0),
                        done,
                    )
                } else {
                    (
                        done,
                        shared
                            .completed_for(crate::record::QueueLane::Compute)
                            .unwrap_or(u64::MAX),
                    )
                };
                crate::remap::release_with_compute(gfx_done, comp_done);
                completed = Some(done);
            }
            static SEEN: AtomicU64 = AtomicU64::new(0);
            let n = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 4 || n.is_multiple_of(4096) {
                let commands: usize = streams.iter().map(|s| s.len()).sum();
                // What the frame is *made of*, not only how long it is: a
                // submission of 630 draws with no pipeline bound and no render
                // pass open records 630 draws and shows nothing, and the count
                // alone cannot tell that apart from a frame that works.
                let mut kinds: std::collections::BTreeMap<&'static str, usize> =
                    std::collections::BTreeMap::new();
                for stream in &streams {
                    for (kind, n) in stream.counts() {
                        *kinds.entry(kind).or_insert(0) += n;
                    }
                }
                let kinds: Vec<String> = kinds
                    .into_iter()
                    .map(|(kind, n)| format!("{kind}={n}"))
                    .collect();
                tracing::info!(
                    lists = lists.len(),
                    commands,
                    value,
                    ?lane,
                    composition = %kinds.join(","),
                    "frame submitted on Vulkan"
                );
            }
        }
        Err(e) => {
            // What the card was asked to run when it went away is the only
            // thing that says which command did it: the error names the call,
            // not the work, and the counts are what a reader needs to find the
            // kernel that faulted (`draw`/`dispatch` and their sizes).
            let commands: usize = streams.iter().map(|s| s.len()).sum();
            // What the card was asked to run, in order, for the lists of this
            // submission: the stream's own words, so the compile-time trace the
            // console's imports get has a Vulkan counterpart. The error names
            // the call that failed, never the command that made the GPU fault,
            // and a lost device then hides every later submission -- so this
            // tail is the only record of which work was in flight.
            {
                use std::sync::atomic::{AtomicU64, Ordering};
                // An empty submission is a poll, not work: the first failures
                // after a lost device are the frame's own empty lists, and
                // logging those says nothing about which commands were in
                // flight. Only a submission with commands is worth a tail.
                static SAID: AtomicU64 = AtomicU64::new(0);
                if commands > 0 && SAID.fetch_add(1, Ordering::Relaxed) < 4 {
                    let mut tail: Vec<String> = Vec::new();
                    for (list, stream) in streams.iter().enumerate() {
                        let mut words: Vec<String> = stream
                            .commands()
                            .iter()
                            .map(|c| match c {
                                victory_vulkan::stream::Command::Draw {
                                    vertex_count,
                                    instance_count,
                                    ..
                                } => format!("draw({vertex_count}x{instance_count})"),
                                victory_vulkan::stream::Command::DrawIndexed {
                                    index_count,
                                    instance_count,
                                    ..
                                } => format!("draw_indexed({index_count}x{instance_count})"),
                                victory_vulkan::stream::Command::Dispatch { x, y, z } => {
                                    format!("dispatch({x}x{y}x{z})")
                                }
                                // The handles a draw reads through, so the tail
                                // says *which* memory was in flight and not
                                // only which call: a fault is an address, and
                                // the address is one of these.
                                victory_vulkan::stream::Command::BindVertexBuffers {
                                    first,
                                    buffers,
                                } => {
                                    let each: Vec<String> = buffers
                                        .iter()
                                        .map(|(buffer, offset)| {
                                            format!("{buffer:?}@{offset:#x}")
                                        })
                                        .collect();
                                    format!("bind_vertex_buffers({first}: {})", each.join(","))
                                }
                                victory_vulkan::stream::Command::BindIndexBuffer {
                                    buffer,
                                    offset,
                                    ..
                                } => format!("bind_index_buffer({buffer:?}@{offset:#x})"),
                                victory_vulkan::stream::Command::BindPipeline {
                                    pipeline,
                                    layout,
                                    ..
                                } => format!("bind_pipeline({pipeline:?} layout {layout:?})"),
                                victory_vulkan::stream::Command::BeginTarget {
                                    color, depth, ..
                                } => {
                                    let each: Vec<String> = color
                                        .iter()
                                        .map(|(image, view, format)| {
                                            format!("{image:?}/{view:?}/{format:?}")
                                        })
                                        .collect();
                                    let deep = depth.map_or_else(String::new, |(i, v, f)| {
                                        format!(" depth {i:?}/{v:?}/{f:?}")
                                    });
                                    format!("begin_target({}{deep})", each.join(","))
                                }
                                // What a draw is asked to do, so a
                                // submission that paints nothing says so:
                                // a count of `draw(3x1)` says a draw happened,
                                // not that it covered a pixel.
                                victory_vulkan::stream::Command::Draw {
                                    vertex_count,
                                    instance_count,
                                    first_vertex,
                                    ..
                                } => format!(
                                    "draw({vertex_count}x{instance_count} first {first_vertex})"
                                ),
                                other => other.name().to_owned(),
                            })
                            .collect();
                        // The end of the list is where a fault is: the last 24
                        // commands of each list, in order.
                        if words.len() > 24 {
                            words.drain(..words.len() - 24);
                        }
                        tail.push(format!("list {list}: {}", words.join(" ")));
                    }
                    tracing::warn!(commands, tail = ?tail, "the commands in flight when the card went away");
                }
            }
            tracing::warn!(
                %e,
                lists = lists.len(),
                commands,
                "the frame's Vulkan submission failed"
            );
        }
    }
    // Levels the card finished writing are read into their images with the
    // queue and the submission lock let go: a walk of a texture's memory.
    drop(recorder_guard);
    drop(_submitting);
    #[cfg(not(windows))]
    if let Some(done) = completed {
        crate::texcopy::completed_on(is_compute, done);
        crate::args_snap::completed_on(is_compute, done);
    }
    #[cfg(windows)]
    let _ = completed;
}

/// Submission tagged with the frame it belongs to `(count, lists, frame
/// token, flags)`; frames are paced elsewhere, so it runs as a plain one.
extern "win64" fn execute_x(this: This, count: u32, lists: *const This, _token: u64, _flags: u32) {
    execute(this, count, lists);
}
/// Signal with sync settings for the top and bottom of the pipe; our
/// submissions are complete when they return, so it signals at once.
extern "win64" fn signal2_x(
    this: This,
    fence: This,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> HRESULT {
    signal(this, fence, value)
}
/// Markers and events only matter to profilers.
extern "win64" fn marker(_: This) {}
extern "win64" fn signal(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's queue Signal");
    #[cfg(windows)]
    if behind::on() && !this.is_null() {
        behind::signal(this, fence, value);
        return S_OK;
    }
    // A queue that waits signals after what it holds.
    #[cfg(windows)]
    if hold(this, || Held::Signal(fence as usize, value)) {
        return S_OK;
    }
    // Behind the submissions sent to the card and not waited for: the
    // fence is set when they are settled.
    #[cfg(windows)]
    if crate::host::late_signal(fence as usize, value) {
        return S_OK;
    }
    if !this.is_null()
        && let Some(shared) = crate::record::shared_if_open()
    {
        shared.bridge().on_signal(this as usize, fence as usize, value);
    }
    if crate::fence_serial::on() {
        crate::fence_serial::drain();
    }
    crate::fence::signal(fence, value)
}
/// From here on the queue runs nothing it is given until `fence` reaches
/// `value`: how the console orders work between queues (the title's
/// compute queue waits for the depth the graphics queue draws). Our
/// submissions run when they are made, so a wait for a value already
/// reached is nothing; otherwise what the queue is given next is held
/// ([`Held`]) until a signal or a list's bottom-of-pipe write gets the
/// fence there.
extern "win64" fn wait(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's queue Wait");
    #[cfg(windows)]
    if !this.is_null() {
        let now = crate::fence::completed(fence);
        // Whether the title uses this at all (the first calls).
        {
            static CALLS: AtomicU64 = AtomicU64::new(0);
            if CALLS.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(kind = queue(this).kind, now, value, "a queue is told to wait for a fence");
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || format!("WAIT queue kind {} for fence {fence:?} value {value} (now {now})", queue(this).kind));
        if behind::on() && waits() {
            behind::wait(this, fence, value);
            return S_OK;
        }
        let behind = {
            let mut held = lock(&queue(this).held);
            let behind = !held.is_empty() || now < value;
            if behind && waits() {
                held.push(Held::Wait(fence as usize, value));
            }
            behind
        };
        if behind {
            static SEEN: AtomicU64 = AtomicU64::new(0);
            if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(
                    kind = queue(this).kind,
                    now,
                    value,
                    held = waits(),
                    "a queue waits for a fence not reached yet"
                );
            }
        }
        if behind && waits() {
            {
                let mut waiting = lock(&WAITING);
                if !waiting.contains(&(this as usize)) {
                    waiting.push(this as usize);
                }
            }
            // The fence may have got there meanwhile.
            release_held(false);
        }
    }
    #[cfg(not(windows))]
    if !this.is_null()
        && let Some(shared) = crate::record::shared_if_open()
    {
        shared
            .bridge()
            .on_wait(this as usize, queue(this).kind, fence as usize, value);
    }
    let _ = (this, value);
    S_OK
}
/// Ticks per second of GPU timestamps (see [`Written::GpuTimestamp`]).
extern "win64" fn timestamp_frequency(_: This, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(TIMESTAMP_FREQUENCY) };
    S_OK
}
const TIMESTAMP_FREQUENCY: u64 = 100_000_000;

/// What a list's bottom-of-pipe write stores when the list has run.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Written {
    Value(u64),
    /// The GPU clock: [`TIMESTAMP_FREQUENCY`] ticks per second since the
    /// process started (our GPU work is done on the CPU's timeline).
    GpuTimestamp,
    /// The CPU's performance counter.
    SystemTimestamp,
    /// The bytes title memory holds at this address then (a buffer copy put
    /// behind the list, `crate::host::place::late_size_copy`).
    From(u64),
}

impl Written {
    /// Stores the low `bytes` (4 or 8) of the value at `at` (for
    /// [`Written::From`], `bytes` bytes from there).
    pub(crate) fn write(self, at: *mut u8, bytes: usize) {
        let value = match self {
            Written::From(src) => {
                // As a copy at submission is done (`Step::Copy`): pages that
                // are not there are skipped, written pages are told.
                #[cfg(windows)]
                crate::host::copy_mapped(at, src as *const u8, bytes, true);
                // SAFETY: without a host GPU nothing else maps title memory;
                // both ranges were checked against their buffers when recorded.
                #[cfg(not(windows))]
                unsafe {
                    std::ptr::copy(src as *const u8, at, bytes)
                };
                return;
            }
            Written::Value(v) => v,
            Written::GpuTimestamp => {
                static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
                let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
                let now = (elapsed.as_nanos() / (1_000_000_000 / u128::from(TIMESTAMP_FREQUENCY))) as u64;
                #[cfg(all(windows, feature = "diagnostics"))]
                crate::host::spans::stamped(at as usize, now);
                as_loaded(now, at as usize, gpu_load())
            }
            Written::SystemTimestamp => system_timestamp(),
        };
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::timeline::told("written when its list had run", at as usize, value);
        // SAFETY: the title names writable GPU memory (unified with ours).
        unsafe {
            if bytes == 4 {
                at.cast::<u32>().write_unaligned(value as u32);
            } else {
                at.cast::<u64>().write_unaligned(value);
            }
            #[cfg(windows)]
            windows_sys::Win32::System::Threading::WakeByAddressAll(at.cast());
        }
        // A fence's value: the events waiting for it are set.
        crate::fence::written(at as usize, bytes);
    }
}

/// What the title's GPU time is made to look like, in ticks
/// (`VICTORY_GPU_LOAD_MS`; unset: as it is).
///
/// The title asks for four GPU timestamps a frame, in pairs of 16 bytes, the
/// start in the second eight and the end in the first. All of them are written
/// when the frame's last submissions land, within microseconds, so every pair
/// says the card did nothing.
fn gpu_load() -> u64 {
    static LOAD: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LOAD.get_or_init(|| {
        let ms = std::env::var("VICTORY_GPU_LOAD_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0);
        ms * (TIMESTAMP_FREQUENCY / 1000)
    })
}

/// The timestamp written at `at` when the clock says `now`, if a pair's start
/// is to lie `load` ticks before its end.
fn as_loaded(now: u64, at: usize, load: u64) -> u64 {
    if at & 8 != 0 {
        now.saturating_sub(load).max(1)
    } else {
        now
    }
}

fn system_timestamp() -> u64 {
    #[cfg(windows)]
    {
        let mut count = 0;
        // SAFETY: a valid out pointer.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut count) };
        count as u64
    }
    #[cfg(not(windows))]
    0
}

/// Frames presented so far.
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// The `vkCmdDraw`/`vkCmdDispatch` calls issued since the frame line before
/// this one -- not the draws the title *asked* for.
///
/// The two differ by a gate (`CommandBuffer::can_draw`): a stream always
/// records its draws, and none reaches the card until a rendering pass is
/// open and a graphics pipeline is bound. Reporting the stream's count here
/// would say a frame drew when nothing had been drawn.
fn replayed_counts() -> (u64, u64) {
    /// One counter's rise since the previous call to this function.
    fn since(last: &AtomicU64, now: u64) -> u64 {
        now - last.swap(now, Ordering::Relaxed)
    }
    static DRAWN: AtomicU64 = AtomicU64::new(0);
    static DISPATCHED: AtomicU64 = AtomicU64::new(0);
    let (_, issued_draws) = victory_vulkan::command::issued::draws();
    let (_, issued_dispatches) = victory_vulkan::command::issued::dispatches();
    (
        since(&DRAWN, issued_draws),
        since(&DISPATCHED, issued_dispatches),
    )
}

/// Whether this frame is one the title's line is printed for.
///
/// One a second, whatever the frame rate: logging only power-of-two frames is
/// a log every 8.5 s at 30 fps and every 17 s at 60, so a title that is
/// presenting perfectly well goes silent for longer than a soak's `--stall`
/// and is killed as a stall. `victory-soak` measures liveness by output, and
/// this line is the only thing a running title says.
///
/// The milliseconds since the first frame are the clock, and `compare_exchange`
/// is what makes the decision: whoever moves the deadline on prints, and a
/// present a microsecond later does not print a second line.

/// Whether a frame is the first one to have carried a draw to the card.
///
/// The line a second is printed when the frame is *presented*, and the list
/// that draws is submitted in the frame after it: a title that starts drawing
/// between two ticks showed `drawn=0` for up to a second, which on a soak with
/// a long stall is most of the run. So the first frame that drew prints
/// whatever the clock says, and `replayed_counts`' own reading is the one the
/// line reports.
fn first_draw_due() -> bool {
    static PRINTED: AtomicU64 = AtomicU64::new(0);
    if victory_vulkan::command::issued::draws().1 == 0 {
        return false;
    }
    PRINTED
        .compare_exchange(0, 1, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
}

fn presented_due() -> bool {
    static FIRST_FRAME: OnceLock<Instant> = OnceLock::new();
    static DEADLINE: AtomicU64 = AtomicU64::new(0);
    let now = FIRST_FRAME.get_or_init(Instant::now).elapsed().as_millis() as u64;
    let deadline = DEADLINE.load(Ordering::Relaxed);
    now >= deadline
        && DEADLINE
            .compare_exchange(deadline, now + 1000, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
}

#[cfg(feature = "diagnostics")]
pub(crate) fn presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// The frame a list recorded now will be presented with. Used to lease movie
/// frame generation off in presents, not wall-clock milliseconds.
pub(crate) fn frame_count() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// Shows the first plane's first resource in our window.
///
/// shortcut: one plane, no scaling or placement, the source expected in
/// the common state.
extern "win64" fn present(
    this: This,
    planes: u32,
    plane_parameters: *const Plane,
    _parameters: *const u8,
) -> HRESULT {
    #[cfg(not(windows))]
    let _ = this;
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::copystat::present_begins();
    let called = crate::timeline::span("the title's Present");
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::title_thread();
    // Submissions sent to the card and not waited for are settled first,
    // and what that frees runs in its own order, before anything is forced.
    #[cfg(windows)]
    if behind::on() {
        // The present goes into the line of what the queues were given.
    } else if crate::host::late() && !crate::host::late_free_present() {
        crate::host::settle_for_present();
        release_held(false);
        crate::host::settle_for_present();
    } else if crate::host::late() {
        // The present is sent ahead too: what waits for a value a flight
        // will write runs behind that flight, and nothing is settled here.
        release_held(false);
    }
    // shortcut: what a queue still holds at a present runs now, whatever
    // its fence: a wait is not kept across frames.
    #[cfg(windows)]
    if !behind::on() {
        release_held(forces());
    }
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    crate::present_timeline::presented();
    crate::screen::presented();
    victory_core::frame_clock::note_present();
    // The picture this present shows, when the run asked for one.
    //
    // `VICTORY_SCREENSHOT` is the harness's `--screenshot` and
    // `VICTORY_SCREENSHOT_DIR` its `--screenshot-dir`; without a folder the
    // file is `current.png` in the working directory, because the picture a
    // status is read from is the current one. Every frame asked for replaces
    // the same file: a run that wants frame 900 has it, and a run that wants
    // `all` has the last frame of the run.
    // Which resource this present shows: the plane's own, so a screenshot
    // reads the frame the title handed over rather than guessing at the last
    // pass that opened. On Windows the host device shows it and this is
    // unused; here it is the only statement of what the frame is.
    let shown_resource: Option<usize> = {
        let named = if planes > 0 && !plane_parameters.is_null() {
            // SAFETY: the title passes `planes` plane descriptions.
            unsafe { plane_parameters.as_ref() }
        } else {
            None
        };
        named
            .filter(|plane| plane.count > 0 && !plane.resources.is_null())
            // SAFETY: the plane lists `count` resources.
            .map(|plane| unsafe { *plane.resources } as usize)
    };
    #[cfg(not(windows))]
    if !this.is_null()
        && let Some(shared) = crate::record::shared_if_open()
    {
        shared.sync_present_compute(this as usize);
    }
    crate::isolator::on_present();
    crate::frame_dump::on_present(frame, shown_resource);
    crate::settled::on_present(frame, shown_resource);
    crate::framecap::on_present(frame, shown_resource);
    crate::screenshot::capture_frame(frame, shown_resource);
    // The window, when this run has one: the frame is blitted into its
    // swapchain here, on the title's thread, so a vsynced present paces it.
    crate::window::on_present(frame, shown_resource);

    // One line a second, whatever the frame rate.
    //
    // Logging only power-of-two frames is a log every 8.5 s at 30 fps and
    // every 17 s at 60, so a title that is presenting perfectly well is silent
    // for longer than a soak's `--stall` and is killed as a stall:
    // `victory-soak` measures liveness by output, and this line is the only
    // thing a running title says. A line a second says the same thing at any
    // rate and cannot be mistaken for a hang.
    if presented_due() || first_draw_due() {
        let (draws, dispatches) = crate::list::take_counts();
        #[cfg(windows)]
        let (drawn, dispatched) = {
            static DRAWN: AtomicU64 = AtomicU64::new(0);
            static DISPATCHED: AtomicU64 = AtomicU64::new(0);
            let since = |last: &AtomicU64, now: u64| now - last.swap(now, Ordering::Relaxed);
            (
                since(&DRAWN, crate::draw::drawn()),
                since(&DISPATCHED, crate::draw::dispatched()),
            )
        };
        // The other target drew nothing because it had no host to draw on.
        // This one replays the stream onto Vulkan, so the number that belongs
        // here is the work that replay actually recorded: every draw and
        // dispatch one of those commands put in a command buffer.
        #[cfg(not(windows))]
        let (drawn, dispatched) = replayed_counts();
        // Why nothing was drawn, when nothing was: a draw is refused unless a
        // rendering pass is open and a graphics pipeline is bound, and the
        // stream has a command for each. Neither is ever pushed on this
        // target, so this says which half is missing instead of leaving the
        // zero to be guessed at.
        #[cfg(windows)]
        let blocked: Option<String> = None;
        #[cfg(not(windows))]
        let blocked: Option<String> = if drawn == 0 {
            let (rendering, pipelines) = crate::list::take_state_counts();
            // What the title asked for, which is the other half: these two
            // counts stayed at zero and nobody could say whether that was a
            // title that never binds a pipeline or a call we threw away.
            let (target_calls, targets, binds) = crate::list::asked();
            Some(format!(
                "{rendering} rendering passes opened, {pipelines} pipelines bound \
                 (a draw needs one of each); the title asked for {target_calls} \
                 target sets naming {targets} targets and {binds} pipeline binds; \
                 images {} made, {} targets named no view, {} descriptions Vulkan cannot express",
                 crate::target::counts().0,
                 crate::target::missed_count(),
                 crate::target::counts().1
            ))
        } else {
            None
        };
        // Which one the gate refused *first*, when it refused any: the counts
        // say a frame drew fewer than the title asked, not whether it was the
        // first draw of the first pass or the last of the last. A bring-up that
        // gets one of those wrong reads identically in the counts.
        let first_refused = match victory_vulkan::command::issued::first_refused() {
            Some((dispatch, at_draws, at_dispatches)) => Some(format!(
                "the first refusal was a {} after {at_draws} draw(s) and {at_dispatches} dispatch(es) reached the card",
                if dispatch { "dispatch" } else { "draw" }
            )),
            None => None,
        };
        tracing::info!(
            frame,
            draws,
            drawn,
            dispatches,
            dispatched,
            blocked = blocked.as_deref().unwrap_or("nothing"),
            first_refused = first_refused.as_deref().unwrap_or("nothing"),
            "frame presented (since the last line: draws and dispatches, and those run on the host)"
        );
        #[cfg(windows)]
        if frame >= 256 {
            let (hits, misses) = crate::shader_cache::counts();
            tracing::info!(hits, misses, "shaders from the cache and translated so far");
            // `VICTORY_EARLY_DEPTH`: what became of the console's early depth
            // test in the pixel programs translated so far.
            let [given, off, exports] = victory_shader::emit::early_depth_counts();
            if given + off + exports > 0 {
                tracing::info!(
                    given,
                    off,
                    exports,
                    "pixel programs translated so far whose console code tests depth before them: given the host's early test (VICTORY_EARLY_DEPTH=1), left with the late test (switch off), left with it as they write depth or stencil"
                );
            }
        }
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        crate::capture::frame_drew(frame, crate::draw::drawn());
        if crate::capture::listed(frame) {
            before_sync();
            crate::capture::dump_targets(frame);
        }
    }
    #[cfg(windows)]
    if behind::on() && !this.is_null() {
        const COPY_SOURCE: u32 = 0x800;
        let base_res = if planes > 0
            // SAFETY: the title passes `planes` plane descriptions.
            && let Some(plane) = unsafe { plane_parameters.as_ref() }
            && plane.count > 0
            && !plane.resources.is_null()
        {
            // SAFETY: the plane lists `count` resources.
            Some(unsafe { *plane.resources })
        } else {
            None
        };
        let take_copy = |resource: This| {
            crate::resource::host_copy(resource).map(|copy| {
                let state = crate::resource::host_transition(resource, COPY_SOURCE).map_or(COPY_SOURCE, |(_, before)| before);
                crate::resource::host_transition(resource, state);
                // (Lists not translated yet leave it in no state yet: the
                // one it is in when its turn in the line comes.)
                let state = if crate::list::thin::wanted() { u32::MAX } else { state };
                (resource as usize, copy, state)
            })
        };
        let texture = base_res.and_then(take_copy);
        let overlay = (planes > 1 && !plane_parameters.is_null())
            .then(|| overlay_resource(plane_parameters))
            .flatten()
            .filter(|&over_res| base_res != Some(over_res))
            .and_then(take_copy);
        let resource = texture.as_ref().map_or(0, |t| t.0);
        // The movie class belongs to this title frame. Decide it here, before
        // the async line can separate the present from the plane upload that
        // caused it, and carry the answer with the present.
        let video = crate::streamline::take_movie_plane(frame);
        behind::present(
            this,
            texture.map(|(_, copy, state)| (copy, state)),
            overlay.map(|(_, copy, state)| (copy, state)),
            Shown { frame, resource, video },
        );
        called.end();
        #[cfg(feature = "diagnostics")]
        frame_ends();
        return S_OK;
    }
    #[cfg(windows)]
    if planes > 0
        // SAFETY: the title passes `planes` plane descriptions.
        && let Some(plane) = unsafe { plane_parameters.as_ref() }
        && plane.count > 0
        && !plane.resources.is_null()
        // SAFETY: the plane lists `count` resources.
        && let resource = unsafe { *plane.resources }
        && let Some(texture) = crate::resource::host_resource(resource)
        && let Some(host) = crate::host::host()
    {
        const COPY_SOURCE: u32 = 0x800;
        let state = crate::resource::host_transition(resource, COPY_SOURCE)
            .map_or(COPY_SOURCE, |(_, before)| before);
        let overlay = (planes > 1)
            .then(|| overlay_resource(plane_parameters))
            .flatten()
            .filter(|&over_res| over_res != resource)
            .and_then(|over_res| {
                crate::resource::host_resource(over_res).map(|over_tex| {
                    let over_state = crate::resource::host_transition(over_res, COPY_SOURCE)
                        .map_or(COPY_SOURCE, |(_, before)| before);
                    (over_res, over_tex, over_state)
                })
            });
        let video = crate::streamline::take_movie_plane(frame);
        show_planes(
            texture,
            state,
            overlay.as_ref().map(|(_, tex, st)| (*tex, *st)),
            Shown { frame, resource: resource as usize, video },
        );
        crate::resource::host_transition(resource, state);
        if let Some((over_res, _, over_state)) = overlay {
            crate::resource::host_transition(over_res, over_state);
        }
        let _ = host;
    }
    #[cfg(not(windows))]
    note_plane_color_space(plane_parameters, planes);
    called.end();
    #[cfg(all(windows, feature = "diagnostics"))]
    frame_ends();
    S_OK
}

/// Diagnostics: the title's present is over.
#[cfg(all(windows, feature = "diagnostics"))]
fn frame_ends() {
    crate::timeline::presented();
    crate::faultbook::frame();
    crate::ab::presented(|switch, was, will| {
        if switch == "VICTORY_ASYNC_SUBMIT" && was && !will {
            behind::leave();
        }
    });
}

/// The frame a present shows, the title's resource it shows, and whether
/// that frame was classed as a movie at the title's Present.
#[cfg(windows)]
#[derive(Clone, Copy)]
struct Shown {
    frame: u64,
    resource: usize,
    video: bool,
}

/// Shows `texture` (with optional `overlay` plane blended over it) in our window.
#[cfg(windows)]
fn show_planes(
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    state: u32,
    overlay: Option<(&windows::Win32::Graphics::Direct3D12::ID3D12Resource, u32)>,
    what: Shown,
) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let shown = host.present_planes(texture, state, overlay, what.frame, what.video);
    #[cfg(feature = "diagnostics")]
    blinks(what.frame, what.resource as This, state, shown);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (shown, what.resource);
}

/// Diagnostics: logs a presented frame that is black after one that was
/// not, with what was presented and how many draws ran since.
#[cfg(all(windows, feature = "diagnostics"))]
fn blinks(frame: u64, resource: This, state: u32, shown: Option<bool>) {
    static LAST: parking_lot::Mutex<(bool, u64, u64)> = parking_lot::Mutex::new((false, 0, 0));
    let mut last = LAST.lock();
    let drawn = crate::draw::drawn();
    let black = shown.unwrap_or(false);
    let draws = crate::draw::take_frame();
    if black && !last.0 {
        last.2 += 1;
        tracing::warn!(
            frame,
            resource = ?resource,
            state = format_args!("{state:#x}"),
            draws = drawn - last.1,
            copied = shown.is_some(),
            black_frames = last.2,
            levels = ?crate::capture::recent_levels(),
            "a black frame after a frame that was not"
        );
        for d in draws {
            tracing::warn!("black frame {frame}: {d}");
        }
        AFTER.store(frame + 6, Ordering::Relaxed);
    }
    // Six frames on: the levels around it (a fade or a single drop).
    static AFTER: AtomicU64 = AtomicU64::new(0);
    if AFTER.load(Ordering::Relaxed) == frame {
        tracing::warn!(frame, levels = ?crate::capture::recent_levels(), "levels after the black frame");
    }
    *last = (black, drawn, last.2);
}

/// A run of destination pages: how they are mapped (0 pool pages from
/// `start` on, 1 pool page `start` each, 2 unmapped, 3 left as they are)
/// and how many.
#[repr(C)]
pub(crate) struct PageRange {
    kind: u32,
    start: u32,
    count: u32,
}

/// The ranges mapped from a destination address on.
#[repr(C)]
pub(crate) struct PageBatch {
    destination: u64,
    count: u32,
    ranges: *const PageRange,
}

/// Bytes per mapped page.
const PAGE: u64 = 64 << 10;

/// Whether what the queues' line holds and is free to run is run from the
/// caller's thread before each of the title's page-mapping copies
/// (`VICTORY_REMAP_SYNC=1`; off). Without it, a submission the title made
/// just before such a copy may still stand in the line ([`behind`], with
/// `VICTORY_ASYNC_SUBMIT=1` or `VICTORY_THIN=1`) when the pages are mapped.
///
/// Ported from Steenax6/VIctory-NVID 9e7edae, df2c40c and b63c115, where it
/// was a stop-gap for a day for the host device lost at the open world's
/// entry, where the title maps pages by the thousand (removal reason: hung):
/// 34 of 115 entries lost without it, 1 of about 65 with it. Why it helped is
/// not known. It is not the order of the reads and the remap: with the line
/// run behind the remap none of 13 entries was lost, and with the
/// submissions that stood reading the pages mapped before by their physical
/// place 4 of 18 were. What the forms that held had in common is that the
/// caller does not go on until the line is empty. That fork turned it off
/// again for what it costs where the player moves and the title maps pages
/// nearly every frame: 41 ms a frame of the title's two streaming threads
/// stood in it, single calls up to 345 ms, more with list calls only written
/// down (`crate::list::thin`: the line waits for the translation too). Since
/// its texture slots show a new texture only once the texture's upload has
/// run on the card (here `crate::descriptor::host::show_after` and
/// `show_new_later`), 16 entries without it lost none (no proof: the rate
/// was low). If the device is lost at the world's entry, this switch is the
/// first thing to turn on.
///
/// That fork, after the line, also lands the flights in the air whose
/// shaders may write the pages before it maps them, and every count above
/// was taken with that. Here too ([`crate::host::land_before_remap`], from
/// Steenax6/VIctory-NVID 20315a5), with or without this switch, unless
/// `VICTORY_LAND_BEFORE_REMAP=0`: so what the line sends here lands before
/// the remap if its shaders may write the pages. Neither is run in the game
/// here; what the switch does here is not measured.
#[cfg(windows)]
fn remap_sync() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REMAP_SYNC").is_some_and(|v| v == "1"))
}

/// `CopyPageMappingsBatchX(count, batches, pool, pool pages, flags)`: maps
/// pages of a pool (memory the title mapped physical pages into) at the
/// batches' addresses. The title streams textures into pool pages
/// and maps them into its tiled heap this way (title+0xf2c470, ranges of
/// one constant page or of unmapped pages). Done at once, once the flights
/// sent ahead whose shaders may write the pages have landed
/// ([`crate::host::land_before_remap`]): every earlier submission has run,
/// but for those that stand in the queues' line ([`remap_sync`] runs them
/// first).
/// shortcut: a submission a queue still holds behind a wait that is not
/// met runs after the remap, where the console runs it before when it was
/// sent first (fxceless/victory-fork #1131).
extern "win64" fn copy_page_mappings(
    _: This,
    count: u32,
    batches: *const PageBatch,
    pool: u64,
    pool_pages: u32,
    _flags: u32,
) -> HRESULT {
    let Some(map) = crate::resource::page_mapper() else {
        return E_INVALIDARG;
    };
    if batches.is_null() && count > 0 {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's CopyPageMappings");
    // With the switch: what the title sent before runs first (see above).
    #[cfg(windows)]
    if remap_sync() {
        before_sync();
    }
    let batches = (count > 0).then(|| {
        // SAFETY: the title passes `count` batches.
        unsafe { std::slice::from_raw_parts(batches, count as usize) }
    });
    // And what that work's shaders write must land in the pages mapped
    // now, not in those mapped next (flights sent ahead land after their
    // submission returned). No lock of ours is held here.
    #[cfg(windows)]
    for b in batches.into_iter().flatten() {
        if b.ranges.is_null() {
            continue;
        }
        // SAFETY: each batch holds `count` ranges.
        let ranges = unsafe { std::slice::from_raw_parts(b.ranges, b.count as usize) };
        let len: u64 = ranges.iter().map(|r| u64::from(r.count) * PAGE).sum();
        crate::host::land_before_remap(b.destination, len);
    }
    let mut ok = true;
    let many = crate::resource::many_page_mapper();
    let mut gathered: Vec<(u64, u64, u64)> = Vec::new();
    let mut map = |to: u64, from: u64, len: u64| match many {
        Some(_) => {
            gathered.push((to, from, len));
            true
        }
        None => map(to, from, len),
    };
    for b in batches.into_iter().flatten() {
        if b.ranges.is_null() {
            continue;
        }
        // SAFETY: each batch holds `count` ranges.
        let ranges = unsafe { std::slice::from_raw_parts(b.ranges, b.count as usize) };
        let mut at = b.destination;
        for r in ranges {
            let len = u64::from(r.count) * PAGE;
            let inside = |pages: u32| r.start.checked_add(pages).is_some_and(|e| e <= pool_pages);
            let source = pool + u64::from(r.start) * PAGE;
            ok &= match r.kind {
                0 if inside(r.count) => map(at, source, len),
                1 if inside(1) => (0..u64::from(r.count)).all(|k| map(at + k * PAGE, source, PAGE)),
                2 => map(at, 0, len),
                3 => true,
                _ => false,
            };
            at += len;
        }
    }
    if let Some(many) = many {
        ok &= many(&gathered);
    }
    if !ok {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(pool = format_args!("{pool:#x}"), "a page mapping failed"));
    }
    S_OK
}

extern "win64" fn desc(this: This, out: *mut QueueDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(queue(this).desc) };
    }
}

/// The queue methods by their slot in older titles' queues (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, queue 26 (12 as on PC,
/// then console ones).
const METHODS: [(usize, *const ()); 15] = [
    (0, query as *const ()),
    (2, release as *const ()),
    (7, object::parent_device as *const ()), // 0x38
    (10, execute as *const ()),              // 0x50
    (11, marker as *const ()),               // 0x58 set marker
    (12, marker as *const ()),               // 0x60 begin event
    (13, marker as *const ()),               // 0x68 end event
    (14, signal as *const ()),               // 0x70
    (15, wait as *const ()),                 // 0x78
    (16, timestamp_frequency as *const ()),  // 0x80
    (26, desc as *const ()),                 // 0xd0
    (29, copy_page_mappings as *const ()),   // 0xe8 page mapping batch
    (30, present as *const ()),              // 0xf0
    (33, execute_x as *const ()),            // 0x108
    (32, signal2_x as *const ()),            // 0x100
];

/// Newer titles' queues have two more methods before Signal, which moved
/// from 0x70 to 0x80: every slot from 0x70 on is two later (taken here as
/// starting exactly at 0x70, the methods before it kept in place).
/// Inferred from the title's calls: Signal 0x80 `(fence,
/// value)`, timestamp frequency 0x90 (title+0x24841a6), suspend and resume
/// 0xb8/0xc0, PresentX 0x100, the frame-token submission 0x118 `(count,
/// lists, token, flags)` (title+0x24821dd).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 14 { slot + 2 } else { slot }
}

const fn queue_table(newer: bool) -> [*const (); 36] {
    let mut f = object::d3d12_object(object::missing_table::<QUEUE, 36>());
    let mut i = 0;
    while i < METHODS.len() {
        let (slot, method) = METHODS[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    f
}

static FUNCTIONS: Table<36> = Table(queue_table(false));
static NEWER_FUNCTIONS: Table<36> = Table(queue_table(true));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    /// Where a queue's signal is: newer layouts have it two slots later.
    /// Another test may switch layouts while this one runs, so the queue's
    /// own table decides.
    fn signal_slot(q: This) -> usize {
        // SAFETY: one of our queues; its first field is the table.
        let table = unsafe { *q.cast::<*const *const ()>() };
        if table == NEWER_FUNCTIONS.0.as_ptr() {
            0x80
        } else {
            0x70
        }
    }

    #[test]
    fn queue_signals_complete_at_once() {
        let null = std::ptr::null();
        let desc = QueueDesc {
            kind: 0,
            priority: 0,
            flags: 0,
            nodes: 0,
        };
        let mut q = null;
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        // SAFETY: the title reads the type at +0x10.
        assert_eq!(unsafe { q.cast::<u8>().add(0x10).cast::<u32>().read() }, 0);
        let mut fence = null;
        let fence_iid = &crate::fence::FENCE_IIDS[0];
        assert_eq!(
            crate::fence::create(null, 0, 0, fence_iid, &mut fence),
            S_OK
        );
        let signal = slot::<extern "win64" fn(This, This, u64) -> HRESULT>(q, signal_slot(q));
        assert_eq!(signal(q, fence, 7), S_OK);
        assert_eq!(
            slot::<extern "win64" fn(This) -> u64>(fence, 0x40)(fence),
            7
        );
        assert_eq!(slot::<extern "win64" fn(This) -> u32>(q, 0x10)(q), 0);
    }

    /// The title's compute queue: `{COMPUTE, 0, pipe 1, queue 0}`.
    #[test]
    fn console_queues_are_created_as_on_pc() {
        let null = std::ptr::null();
        let desc = QueueDescX {
            kind: 2,
            flags: 0,
            engine_or_pipe: 1,
            queue: 0,
        };
        let mut q = null;
        assert_eq!(create_x(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        assert_eq!(queue(q).desc.kind, 2);
        let none = std::ptr::null();
        assert_eq!(create_x(null, none, &QUEUE_IIDS[0], &mut q), E_INVALIDARG);
    }

    #[test]
    fn newer_queues_have_their_methods_two_slots_later() {
        let (old, new) = (queue_table(false), queue_table(true));
        assert_eq!(old[10], new[10]); // submission stays at 0x50
        assert_eq!(old[14], new[16]); // signal 0x70 → 0x80
        assert_eq!(old[30], new[32]); // present 0xf0 → 0x100
        assert_eq!(new[35], execute_x as *const ()); // 0x118
    }

    #[test]
    fn a_pair_of_timestamps_shows_the_load_it_is_given() {
        let (start, end) = (0x000d_0419_6698, 0x000d_0419_6690);
        assert_eq!(as_loaded(5_000_000, end, 4_000_000) - as_loaded(5_000_000, start, 4_000_000), 4_000_000);
        assert_eq!(as_loaded(5_000_000, start, 0), 5_000_000);
        assert_eq!(as_loaded(5, start, 100), 1);
    }

    #[test]
    fn a_copy_behind_the_list_takes_its_source() {
        let src = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let mut dst = [0u8; 8];
        Written::From(src.as_ptr() as u64).write(dst.as_mut_ptr(), 8);
        assert_eq!(dst, src);
    }

    #[test]
    fn timestamps_and_values_are_written() {
        let mut at = [0u64; 2];
        Written::Value(0x1_0000_0002).write(at.as_mut_ptr().cast(), 4);
        assert_eq!(at[0], 2);
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        let first = at[1];
        std::thread::sleep(std::time::Duration::from_millis(2));
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        assert!(at[1] > first);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn retail_plane_color_space_tracks_hdr_and_sdr_on_linux() {
        assert!(!PlaneColorSpace::Sdr709.is_hdr());
        assert!(PlaneColorSpace::Hdr10Pq2020.is_hdr());
        assert!(PlaneColorSpace::ScRgbLinear.is_hdr());

        let plane = RetailPlane {
            prefix: Plane {
                token: 1,
                count: 0,
                resources: std::ptr::null(),
            },
            source_rects: std::ptr::null(),
            destination: std::ptr::null(),
            color_space: 12,
            options: [0; 7],
        };
        note_plane_color_space(&raw const plane.prefix, 1);
        assert_eq!(last_plane_color_space(), PlaneColorSpace::Hdr10Pq2020);
        assert_eq!(read_primary_color_space(std::ptr::null(), 1), None);
    }
}
