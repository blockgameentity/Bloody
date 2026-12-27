//! Command queues. Submitted lists run on the host GPU and are waited for,
//! so fence signals complete at once.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;


mod prepare;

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
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);




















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
    let queue = Box::new(Queue {
        object: if crate::device::newer() {
            Object::new(&NEWER_FUNCTIONS)
        } else {
            Object::new(&FUNCTIONS)
        },
        kind: desc.kind,
        desc,
    });
    let made = object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out);
    made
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
            shared.xq().forget_queue(this as usize);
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
    crate::resource::flush_aliases();
    let _called = crate::timeline::span("the title's ExecuteCommandLists");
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
    } else if crate::overlap::policy().hold_writes {
        // Held writes (`list::defer_write`) follow the GPU, in order with the fences.
        // SAFETY: as above.
        crate::fence_async::submitted(this as usize, unsafe { std::slice::from_raw_parts(lists, count as usize) });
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
/// `VICTORY_SLICE_TRACE` is set (read once: it is asked twice a submission, and an environment lookup takes the
/// process's environment lock and walks every variable).
fn slice_trace() -> bool {
    use std::sync::atomic::AtomicU8;
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_SLICE_TRACE").is_some();
            ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

fn skin_alloc_on() -> bool {
    use std::sync::atomic::AtomicU8;
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var("VICTORY_SKIN_ALLOC")
                .is_ok_and(|v| matches!(v.trim(), "1" | "overlap"));
            ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

fn measure_offsets(streams: &[victory_vulkan::stream::Stream], now: u32) {
    use victory_vulkan::stream::{Command, handles};
    if !slice_trace() {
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
        let mut opens = false;
        let mut stream_draws = 0usize;
        for command in stream.commands() {
            match command {
                Command::BeginTarget { .. } | Command::BeginRendering { .. } => opens = true,
                Command::Draw { .. } | Command::DrawIndexed { .. } => {
                    draws += 1;
                    stream_draws += 1;
                }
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
        if !opens {
            lists_without_pass += 1;
            draws_without_pass += stream_draws;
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
    victory_core::ab::live::latch();
    let _budget = crate::counters::time(crate::counters::Stage::Submit);
    let enter_us = crate::queue_timeline::on().then(crate::queue_timeline::unix_us);
    let between_us = enter_us.map_or(0, crate::queue_timeline::between);
    let _exit = crate::queue_timeline::ExitMark(enter_us);
    let mut head = crate::queue_timeline::HeadClock::new(enter_us);
    if lists.is_empty() {
        return;
    }
    crate::free_hooks::note_submit(lists.len());
    // `VICTORY_FREE_HOOKS`: in its window a submission carries the waits and label writes only.
    if crate::free_hooks::free_now() {
        crate::free_hooks::submit(queue_id, queue_kind, lists, enter_us, between_us);
        return;
    }
    // Finish deferred command-list recordings in parallel so `Close`'s stamp ticket, value waits,
    // and streams are all complete before planning this submission.
    crate::list::finish_deferred(lists);
    // The tables they set are stamped (`VICTORY_STAMP_LATE`) before anything below reads an image or a stream.
    crate::list::stamp_late::join();
    // Every root table the lists noted for a deferred stamp (`VICTORY_STAMP_DEFER`) is stamped before the submission
    // is issued: the GPU reads those words. The wait is for the jobs the lists need (their close-time tickets), at the
    // issue (on the release worker with `VICTORY_SUBMIT_ASYNC`) unless the submission is cut by value waits.
    let stamp_ticket = crate::list::stamp_defer::needed(lists.iter().map(|&l| crate::list::stamp_ticket_of(l)));
    let join_late = stamp_ticket != 0 && crate::list::stamp_defer::join_at_issue() && !crate::list::value_wait_hold();
    if !join_late {
        let _span = crate::critspan::SUBMIT_STAMP_JOIN.span();
        crate::list::stamp_defer::join_upto(stamp_ticket);
    }
    let streams = {
        let _span = crate::critspan::SUBMIT_STREAMS.span();
        crate::list::vulkan_streams(lists)
    };
    let Some(streams) = streams else {
        return;
    };
    head.lap(0);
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
    let published = {
        let _span = crate::critspan::SUBMIT_PUBLISH.span();
        crate::list::roots::publish()
    };
    head.lap(1);
    let inject_span = crate::critspan::SUBMIT_INJECT.span();
    measure_offsets(&streams, published);
    // Whether the submission's own bind is injected at all: the `None` arm
    // below replays the recorded offsets untouched, and that one number
    // decides whether the shader can be reading an old slice because nothing
    // replaced the offset or in spite of its replacement.
    if slice_trace() {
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
    crate::list::bake::before_submit(lists);
    let mut streams = prepare::inject(streams, lists);
    crate::list::map_readback::append(&mut streams);
    crate::list::bake_witness::later(&mut streams);
    drop(inject_span);
    head.lap(2);
    let plan_span = crate::critspan::SUBMIT_PLAN.span();
    let Some(shared) = crate::record::shared() else {
        return;
    };
    crate::list::views::capture_draw_bind();
    crate::record::contention_line();
    let lane = crate::record::submit2::select_lane(queue_kind, shared.has_async_compute(), &streams);
    let (value_wait, holds) = crate::list::take_value_waits(queue_id, lists);
    head.lap(3);
    // The slices the lists wrote (and the one published here) are stamped with
    // whatever submission carries them, when it is issued.
    let mut slices = crate::list::roots::carry::of(lists);
    slices.push(crate::list::roots::carry::slice_at(published));
    if crate::list::value_wait_hold() {
        // Cut at the lists that wait for a value not written yet (`crate::value_hold`).
        drop(plan_span);
        let _span = crate::critspan::SUBMIT_VALUE_HOLD.span();
        let s = crate::value_hold::Submission {
            queue: queue_id,
            queue_kind,
            lane,
            value_wait,
            lists,
            streams,
            holds,
            slices,
            enter_us,
            between_us,
        };
        crate::value_hold::submit(shared, s);
        return;
    }
    let skin = if skin_alloc_on() {
        lists.iter().flat_map(|&l| crate::skin_order::take(l)).collect()
    } else {
        Vec::new()
    };
    let pending = crate::queue_issue::Pending { streams, queue_kind, lists: lists.len(), slices, tables: None, heap_writes: crate::gpu_writes::uses::of_lists(lists.iter().map(|&l| l as usize)), enter_us, between_us, planned_us: enter_us.map_or(0, |_| crate::queue_timeline::unix_us()), writes: Vec::new(), skin, tile_writes: crate::phys::vram_tiles_wait::of_lists(lists.iter().map(|&l| l as usize)), stamp_ticket: if join_late { stamp_ticket } else { 0 }, ahead: None, called: crate::ab::frames::called() };
    drop(plan_span);
    // Issued now, or held behind a `Wait` whose `Signal` has not come
    // (`crate::record::xqueue`): then the release worker issues it, in order.
    let handover = crate::critspan::SUBMIT_HANDOVER.span();
    let ticket = shared.xq().submit_pending(queue_id, lane, value_wait, pending);
    drop(handover);
    if let Some(ticket) = ticket {
        crate::queue_issue::issue(shared, ticket);
    }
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
    crate::resource::flush_aliases();
    let _called = crate::timeline::span("the title's queue Signal");
    crate::fence::note_signalled(fence, value);
    // The fence is told after the work the queue was given before it: at once
    // (one lane), once the GPU has passed that work (the compute lane,
    // `VICTORY_FENCE_ASYNC`), or, for a queue held behind a `Wait`, when its
    // backlog reaches this signal (`crate::record::xqueue`).
    let point = match crate::record::shared_if_open() {
        Some(shared) if !this.is_null() => match shared.xq().signal(this as usize, fence as usize, value) {
            crate::record::xqueue::model::Told::Held => return S_OK,
            crate::record::xqueue::model::Told::Now { point } => point,
        },
        _ => [0, 0],
    };
    if crate::fence_serial::on() {
        crate::fence_serial::drain();
    } else if crate::fence_async::wanted() && crate::fence_async::defer_point(fence as usize, value, point) {
        // Told by `fence-async` once the GPU has passed the signal's work.
        return S_OK;
    }
    crate::fence::signal(fence, value)
}
/// From here on the queue runs nothing it is given until `fence` reaches
/// `value`: how the console orders work between queues (the title's
/// compute queue waits for the depth the graphics queue draws). A wait for a
/// value a recorded `Signal` reaches becomes a GPU timeline wait on the lane
/// that runs the signalled work; a wait for a value nothing has reached yet
/// holds what the queue is given next until the `Signal` or a CPU set comes
/// (`crate::record::xqueue`), without blocking the caller.
extern "win64" fn wait(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's queue Wait");
    let now = crate::fence::completed(fence);
    let shared = if now >= value { crate::record::shared_if_open() } else { crate::record::shared() };
    if !this.is_null()
        && let Some(shared) = shared
    {
        shared.xq().wait(this as usize, fence as usize, value, now);
    }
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
        let announce = matches!(self, Written::Value(_));
        let value = match self {
            Written::From(src) => {
                // As a copy at submission is done (`Step::Copy`): pages that
                // are not there are skipped, written pages are told.
                // SAFETY: without a host GPU nothing else maps title memory;
                // both ranges were checked against their buffers when recorded.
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
                as_loaded(now, at as usize, gpu_load())
            }
            Written::SystemTimestamp => system_timestamp(),
        };
        // SAFETY: the title names writable GPU memory (unified with ours).
        unsafe {
            if bytes == 4 {
                at.cast::<u32>().write_unaligned(value as u32);
            } else {
                at.cast::<u64>().write_unaligned(value);
            }
        }
        if announce {
            // A label or a fence value the title may poll (the analyzer matches a spin of the title to this write).
            victory_core::critpath::value_write(at as u64, value, bytes as u64, 0);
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
    let _ = this;
    let called = crate::timeline::span("the title's Present");
    let _crit = crate::critspan::PRESENT_CALL.span();
    // Submissions sent to the card and not waited for are settled first,
    // and what that frees runs in its own order, before anything is forced.
    // shortcut: what a queue still holds at a present runs now, whatever
    // its fence: a wait is not kept across frames.
    // `VICTORY_FRAME_CLOCK`: a second without a present counts from this one's end.
    let _held = victory_core::world_clock::hold();
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    victory_vulkan::stats::frame_presented();
    crate::present_timeline::presented();
    crate::screen::presented();
    victory_core::frame_clock::note_present();
    {
        let _sound = victory_core::world_clock::locked().then(|| crate::critspan::PRESENT_SOUND_WAIT.span());
        victory_core::world_clock::on_present(frame, crate::list::draws_ever);
    }
    victory_core::thp::on_present(crate::list::draws_ever);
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
    crate::queue_present::present_frame(this, frame, shown_resource);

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
        // The other target drew nothing because it had no host to draw on.
        // This one replays the stream onto Vulkan, so the number that belongs
        // here is the work that replay actually recorded: every draw and
        // dispatch one of those commands put in a command buffer.
        let (drawn, dispatched) = replayed_counts();
        // Why nothing was drawn, when nothing was: a draw is refused unless a
        // rendering pass is open and a graphics pipeline is bound, and the
        // stream has a command for each. Neither is ever pushed on this
        // target, so this says which half is missing instead of leaving the
        // zero to be guessed at.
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
    }
    note_plane_color_space(plane_parameters, planes);
    called.end();
    S_OK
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
    crate::list::stamp_late::settle(crate::list::stamp_late::Why::Unmap);
    // With the switch: what the title sent before runs first (see above).
    let batches = (count > 0).then(|| {
        // SAFETY: the title passes `count` batches.
        unsafe { std::slice::from_raw_parts(batches, count as usize) }
    });
    // And what that work's shaders write must land in the pages mapped
    // now, not in those mapped next (flights sent ahead land after their
    // submission returned). No lock of ours is held here.
    let mut ok = true;
    let many = crate::resource::many_page_mapper();
    let mut gathered: smallvec::SmallVec<[(u64, u64, u64); 8]> = smallvec::SmallVec::new();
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
        let _serial = crate::test_serial::lock();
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
        let _serial = crate::test_serial::lock();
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
        let _serial = crate::test_serial::lock();
        let (old, new) = (queue_table(false), queue_table(true));
        assert_eq!(old[10], new[10]); // submission stays at 0x50
        assert_eq!(old[14], new[16]); // signal 0x70 → 0x80
        assert_eq!(old[30], new[32]); // present 0xf0 → 0x100
        assert_eq!(new[35], execute_x as *const ()); // 0x118
    }

    #[test]
    fn a_pair_of_timestamps_shows_the_load_it_is_given() {
        let _serial = crate::test_serial::lock();
        let (start, end) = (0x000d_0419_6698, 0x000d_0419_6690);
        assert_eq!(as_loaded(5_000_000, end, 4_000_000) - as_loaded(5_000_000, start, 4_000_000), 4_000_000);
        assert_eq!(as_loaded(5_000_000, start, 0), 5_000_000);
        assert_eq!(as_loaded(5, start, 100), 1);
    }

    #[test]
    fn a_copy_behind_the_list_takes_its_source() {
        let _serial = crate::test_serial::lock();
        let src = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let mut dst = [0u8; 8];
        Written::From(src.as_ptr() as u64).write(dst.as_mut_ptr(), 8);
        assert_eq!(dst, src);
    }

    #[test]
    fn timestamps_and_values_are_written() {
        let _serial = crate::test_serial::lock();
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
        let _serial = crate::test_serial::lock();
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

