//! `ExecuteIndirect` and the streams a submission takes from its lists.

use super::*;

/// The Vulkan recording of a title list, for a queue that is about to run it
/// ([`crate::record::Recorder`]) and for a diagnostics run that counts what a
/// frame recorded.
/// The queue of `list`'s deferred calls, made on first use.
pub(super) fn queue_of(this: This) -> &'static std::sync::Arc<defer::Queue> {
    // SAFETY: the title passes one of our lists, which outlives its use (as [`vulkan`]).
    let list = unsafe { &*this.cast::<List>() };
    list.defer.get_or_init(|| defer::Queue::new(this))
}

pub(super) fn queue_if_any(this: This) -> Option<&'static std::sync::Arc<defer::Queue>> {
    if this.is_null() {
        return None;
    }
    // SAFETY: as [`queue_of`].
    unsafe { &*this.cast::<List>() }.defer.get()
}

/// Finishes every list of a submission in parallel before reading their tickets, waits, or streams.
pub(crate) fn finish_deferred(lists: &[This]) {
    defer::finish_lists(lists);
    // `stamp_late::join` follows.
    for &list in lists.iter().filter(|l| !l.is_null()) {
        // SAFETY: the title submits lists of ours, which live through the call.
        unsafe { &*list.cast::<List>() }.submitted.store(true, std::sync::atomic::Ordering::Release);
    }
}

pub(crate) fn vulkan(this: This) -> Option<parking_lot::MutexGuard<'static, crate::record::List>> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists, which outlives the guard's
    // use of it (the caller holds the list while the queue runs it).
    let list = unsafe { &*this.cast::<List>() };
    // A reader of the recording never sees it with calls still queued.
    if let Some(queue) = list.defer.get() {
        queue.drain(defer::DrainReason::VulkanRead);
    }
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
    vulkan(this).map(|list| {
        let src = list.stream();
        if src.is_empty() {
            victory_vulkan::stream::Stream::new()
        } else {
            src.clone()
        }
    })
}

/// The streams of `lists`, in the order the queue must run them, which is
/// what [`crate::record::Recorder::execute_streams`] submits.
pub(crate) fn vulkan_streams(lists: &[This]) -> Option<Vec<victory_vulkan::stream::Stream>> {
    if lists.iter().any(|l| l.is_null()) {
        return None;
    }
    defer::finish_lists(lists);
    let mut streams = Vec::with_capacity(lists.len());
    for &this in lists {
        // SAFETY: verified non-null above; caller holds the lists for this submission.
        let list = unsafe { &*this.cast::<List>() };
        if let Some(queue) = list.defer.get()
            && queue.is_busy()
        {
            queue.drain(defer::DrainReason::Submit);
        }
        let guard = list.vulkan.lock();
        let src = guard.stream();
        streams.push(if src.is_empty() {
            victory_vulkan::stream::Stream::new()
        } else {
            src.clone()
        });
    }
    Some(streams)
}

/// `VICTORY_EI_EARLY_DEAD=1` (off): a dead compute call with no count buffer leaves before its arguments are looked at.
static EI_EARLY_DEAD: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(test)]
pub(crate) static EI_EARLY_DEAD_FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[inline]
fn ei_early_dead() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    #[cfg(test)]
    match EI_EARLY_DEAD_FORCE.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    match EI_EARLY_DEAD.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_ei_early_dead(),
    }
}

#[cold]
fn init_ei_early_dead() -> bool {
    let on = std::env::var_os("VICTORY_EI_EARLY_DEAD").is_some_and(|v| v == "1");
    EI_EARLY_DEAD.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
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
pub(super) extern "win64" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    if defer::take(this, || defer::Op::Indirect { signature, max, arguments, offset, count, count_offset }) {
        return;
    }
    let _crit = victory_core::critpath::record_hook(victory_core::critpath::event::FAM_RECORD_INDIRECT);
    let _ei = ei_phase::begin();
    let layout = crate::signature::layout(signature);
    let is_compute_sig = matches!(layout, Some((_, [[2 | 105, ..]])));
    count_indirect(is_compute_sig);
    let Some((stride, args)) = layout else {
        crate::work_books::indirect_refused();
        return;
    };
    if ei_early_dead()
        && is_compute_sig
        && count.is_null()
        && !arguments.is_null()
        && crate::compute_hooks::dead(this as usize)
    {
        return;
    }
    let address = crate::resource::buffer_bytes(arguments).map(|(p, _)| p as u64 + offset);
    let counter = if count.is_null() {
        None
    } else {
        crate::resource::buffer_bytes(count).map(|(p, _)| p as u64 + count_offset)
    };
    ei_phase::mark(ei_phase::Phase::Sig);
    let mut ran = false;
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
                    if crate::devmem::host_may_read(address, 20) && crate::resource::readable_end(address).is_some_and(|e| address + 20 <= e) {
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
        // Indirect arguments and counts are GPU-produced (culling): never tiles under GPU_WRITTEN=0.
        // RW tiles: the page a GPU-sized dispatch reads its grid from has one copy (`vram_tiles_args.rs`).
        // Both notes of the argument range and of the count word, once per range per thread (`ei_notes`, `VICTORY_EI_NOTES=0` = every call).
        ei_notes::note(address, u64::from(stride.max(4)) * u64::from(max.max(1)), counter);
        ei_phase::mark(ei_phase::Phase::Notes);
        indirect_stats::note(*kind, address, counter);
        ei_phase::mark(ei_phase::Phase::Stats);
        victory_core::critpath::record_part(victory_core::critpath::event::FAM_INDIRECT_NOTES);
        let is_compute = *kind == 2 || *kind == 105;
        if is_compute && crate::compute_hooks::dead(this as usize) {
            return;
        }
        if is_compute {
            crate::compute_hooks::run(this as usize, false);
        } else if crate::compute_hooks::tex_trace_active() {
            crate::args_snap::tex_trace::draw(this);
        }
        ei_phase::mark(ei_phase::Phase::ComputeHooks);
        if crate::taint::skip_indirect(this as usize, *kind, address, stride, max, counter) {
            return;
        }
        if matches!(*kind, 0 | 1 | 10) && crate::taint::skip_draw(this as usize) {
            return;
        }
        ei_phase::mark(ei_phase::Phase::Skip);
        victory_core::critpath::record_part(victory_core::critpath::event::FAM_INDIRECT_HOOKS);
        ran = record_call::execute_indirect(this, *kind, stride, max, address, counter);
        ei_phase::mark(ei_phase::Phase::Record);
        victory_core::critpath::record_part(victory_core::critpath::event::FAM_INDIRECT_RECORD);
        if crate::args_log::enabled() {
            crate::args_log::note(this as usize, *kind, address, max, ran);
        }
        if ran {
            if !is_compute {
                crate::skin_alloc::on_draw(this);
            }
            crate::img_dump::after_work(this, is_compute, record);
        }
    }
    if ran {
        return;
    }
    INDIRECT.add(1);
    crate::work_books::indirect_refused();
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
    INDIRECT.take()
}
static INDIRECT: crate::sharded::Sharded = crate::sharded::Sharded::new();
pub(super) fn count_dispatch() {
    DISPATCHES.add(1);
}
pub(super) extern "win64" fn dispatch(_: This) {
    count_dispatch();
}
pub(super) static DRAWS: crate::sharded::Sharded = crate::sharded::Sharded::new();
static DISPATCHES: crate::sharded::Sharded = crate::sharded::Sharded::new();

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    let (draws, dispatches) = (DRAWS.take(), DISPATCHES.take());
    TAKEN[0].fetch_add(draws, std::sync::atomic::Ordering::Relaxed);
    TAKEN[1].fetch_add(dispatches, std::sync::atomic::Ordering::Relaxed);
    (draws, dispatches)
}

/// What [`take_counts`] has handed out so far.
static TAKEN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Draws and dispatches the title asked for since the start. A read beside a [`take_counts`] may miss what is being taken.
pub(crate) fn asked_ever() -> (u64, u64) {
    let taken = |i: usize| TAKEN[i].load(std::sync::atomic::Ordering::Relaxed);
    (taken(0) + DRAWS.get(), taken(1) + DISPATCHES.get())
}
