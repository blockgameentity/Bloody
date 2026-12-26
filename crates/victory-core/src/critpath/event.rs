//! The recorder's one event shape: 64 bytes, one cache line, eight little-endian words on disk.
//!
//! Every event is *complete when written*: a wait or a span is written once, at its end, carrying its
//! own begin time, so the analyzer never pairs begins with ends and a ring that wrapped loses whole
//! events, never half of one.

/// Bytes of one event, in memory and on disk.
pub const EVENT_BYTES: usize = 64;

/// What an event says. Field use by kind (`t` is the event's own, end, time in ns on the recorder's clock):
///
/// | kind | `a` | `b` | `c` | `d` | `e` | `x` |
/// |---|---|---|---|---|---|---|
/// | [`Kind::Wait`] | begin | handle (a `wait_flags::FAULT` wait: its span family) | signal ns (0 none) | title call site | wait result | waker thread (`NO_THREAD` none) |
/// | [`Kind::Signal`] | handle | 0 | 0 | title call site | 0 | 0 |
/// | [`Kind::Span`] | begin | family | count | busy ns | CPU ns run inside (flag `span_flags::CPU`) | 0 |
///
/// An exact span with `span_flags::CPU` also carries, in `f`, the ns it sat runnable behind other threads.
/// | [`Kind::Poll`] | completed value | highest signalled value | 0 | title call site | 0 | 0 |
/// | [`Kind::Arm`] | value | handle | 0 | 0 | 0 | 0 |
/// | [`Kind::Present`] | frame | 0 | 0 | 0 | 0 | 0 |
/// | [`Kind::Sleep`] | begin | milliseconds asked | 0 | 0 | 0 | 0 |
/// | [`Kind::Sched`] | begin | CPU ns (cumulative) at begin | runnable ns (cumulative) at begin | CPU ns at `t` | runnable ns at `t` | 0 |
/// | [`Kind::Spin`] | begin | address polled | target value | calls | 0 | title call site (`pack_site`) |
/// | [`Kind::ValueWrite`] | address | value | bytes | 0 | 0 | 0 |
/// | [`Kind::Block`] | begin | sampled thread (recorder id) | wchan family | state letter | 0 | 0 |
///
/// A [`Kind::Spin`] is a value wait the title makes by itself: a loop that re-reads a 64-bit counter and calls
/// `Sleep(0)` (or `SwitchToThread`) between reads until it reaches a target. The loader reads the counter's address and
/// the target from the callee-saved registers the loop keeps them in (`rdi`, `rsi`) at the `Sleep` import, and the
/// recorder folds the run of calls from one site into one event (`t` = the last call, `a` = the first). A
/// [`Kind::ValueWrite`] is a write of ours to memory the title polls (a fence's value, a label): the analyzer names the
/// writer of a spin by the first write at its address that reaches its target.
///
/// A [`Kind::Sched`] event is a pair of scheduler checkpoints of the recording thread, written right after the wait or
/// sleep that read them (`a` = its begin, `t` = its end). With the cumulative readings of exact spans
/// (`span_flags::CUM`) they let the analyzer split any stretch of the thread's own code, between two events, into
/// running / runnable / blocked.
///
/// An exact span with `span_flags::CUM` carries its begin readings in `c` (CPU ns) and `d` (runnable ns), the
/// cumulative values of the thread's schedstat; `e` and `f` stay the differences to the end reading.
///
/// A span with `span_flags::HLE` is a call of one of the title's imports (an HLE function): `b` is the family of that
/// import (`hle_family`), `x` the call site in the title, packed by [`pack_site`]. An apportioned one is a burst of
/// `c` calls with `d` ns inside them, an exact one a single call (read with `CPU | CUM` when the import is one that
/// can block).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    Wait = 1,
    Signal = 2,
    Span = 3,
    Poll = 4,
    Arm = 5,
    Present = 6,
    Sleep = 7,
    Sched = 8,
    Spin = 9,
    ValueWrite = 10,
    Block = 11,
}

impl Kind {
    pub fn from_u8(v: u8) -> Option<Kind> {
        Some(match v {
            1 => Kind::Wait,
            2 => Kind::Signal,
            3 => Kind::Span,
            4 => Kind::Poll,
            5 => Kind::Arm,
            6 => Kind::Present,
            7 => Kind::Sleep,
            8 => Kind::Sched,
            9 => Kind::Spin,
            10 => Kind::ValueWrite,
            11 => Kind::Block,
            _ => return None,
        })
    }
}

/// `x` of a wait nobody was seen to wake.
pub const NO_THREAD: u32 = u32::MAX;

/// Flags of a [`Kind::Wait`].
pub mod wait_flags {
    /// The wait ran out of time.
    pub const TIMEOUT: u8 = 1;
    /// The signal that woke it was a fence publication (our GPU completion path), so the wait was for the GPU.
    pub const FENCE: u8 = 2;
    /// A `WaitForMultipleObjects`.
    pub const MULTI: u8 = 4;
    /// A thread parked in the SIGSEGV handler while a service thread answers its fault on protected title memory
    /// (`victory-gpu`'s devmem trap). `b` is the span family naming the kind of answer (`fault.vram_tile.demote`, ...)
    /// instead of a handle, `d` the faulting instruction (a packed call site), `x` the service thread that answered and
    /// `c` the time it did. The service thread's own exact spans (`fault.svc.*`) inside `[a, c]` say what the answer
    /// was made of.
    pub const FAULT: u8 = 8;
}

/// Flags of a [`Kind::Span`].
pub mod span_flags {
    /// An apportioned span: `d` ns of busy time spread over `[a, t]`, with title code between (a burst of many
    /// short calls). Without the flag the whole interval is the span (an exact span).
    pub const APPORTION: u8 = 1;
    /// An exact span read the thread's scheduler accounting at both ends: `e` is the CPU ns it ran, `f` the ns it
    /// sat runnable behind other threads; the rest of the wall time was blocked (a lock, a futex, a syscall).
    /// Inclusive of the exact spans nested inside it (the analyzer makes them exclusive).
    pub const CPU: u8 = 2;
    /// With [`CPU`]: `c` and `d` hold the cumulative CPU / runnable ns of the thread at the span's begin.
    pub const CUM: u8 = 4;
    /// A call of an HLE import: `b` is the import's family (>= `FAMILY_HLE`), `x` the title call site.
    pub const HLE: u8 = 8;
}

/// First family id of the HLE imports (`hle.<dll>!<symbol>`), named in the trace like every family.
pub const FAMILY_HLE: u16 = 1024;

/// A title call site in 32 bits: the registered image's index in the top 4 bits, the offset in it in the rest
/// (an unknown address, or an offset past 256 MiB, is 0).
pub fn pack_site(image: usize, offset: u64) -> u32 {
    if image < 16 && offset < (1 << 28) { (image as u32) << 28 | offset as u32 } else { 0 }
}

/// Image index and offset of a [`pack_site`] value.
pub fn unpack_site(x: u32) -> (usize, u32) {
    ((x >> 28) as usize, x & 0x0fff_ffff)
}

/// Flags of a [`Kind::ValueWrite`].
pub mod value_flags {
    /// Written from one of our fence publications (`critpath::fence_publication`): the GPU had reached the value.
    pub const GPU: u8 = 1;
    /// The write set a fence object's own value (`Fence::set`), not a label a list wrote.
    pub const FENCE: u8 = 2;
}

/// Flags of a [`Kind::Poll`].
pub const POLL_BEHIND: u8 = 1;
/// Flags of a [`Kind::Arm`]: the fence had reached the value already.
pub const ARM_READY: u8 = 1;
/// Flags of a [`Kind::Signal`]: sent by our fence publication.
pub const SIGNAL_FENCE: u8 = 2;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C, align(64))]
pub struct Event {
    pub t: u64,
    pub a: u64,
    pub b: u64,
    pub c: u64,
    pub d: u64,
    pub e: u64,
    pub f: u64,
    pub kind: u8,
    pub flags: u8,
    /// The recording thread's small id.
    pub tid: u16,
    pub x: u32,
}

const _: () = assert!(size_of::<Event>() == EVENT_BYTES);

impl Event {
    pub fn kind(&self) -> Option<Kind> {
        Kind::from_u8(self.kind)
    }

    pub fn new(kind: Kind, t: u64) -> Event {
        Event { kind: kind as u8, t, ..Event::default() }
    }

    pub fn words(&self) -> [u64; 8] {
        [self.t, self.a, self.b, self.c, self.d, self.e, self.f, u64::from(self.kind) | u64::from(self.flags) << 8 | u64::from(self.tid) << 16 | u64::from(self.x) << 32]
    }

    pub fn from_words(w: [u64; 8]) -> Event {
        Event { t: w[0], a: w[1], b: w[2], c: w[3], d: w[4], e: w[5], f: w[6], kind: w[7] as u8, flags: (w[7] >> 8) as u8, tid: (w[7] >> 16) as u16, x: (w[7] >> 32) as u32 }
    }

    pub fn to_bytes(&self) -> [u8; EVENT_BYTES] {
        let mut out = [0u8; EVENT_BYTES];
        for (chunk, w) in out.chunks_exact_mut(8).zip(self.words()) {
            chunk.copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Event> {
        let mut w = [0u64; 8];
        for (slot, chunk) in w.iter_mut().zip(bytes.get(..EVENT_BYTES)?.chunks_exact(8)) {
            *slot = u64::from_le_bytes(chunk.try_into().ok()?);
        }
        Some(Event::from_words(w))
    }
}

/// Family ids of the spans this crate names itself (the recorder's own list-record hooks); ids below
/// [`FAMILY_OWN`] are the embedding crate's (its stage timers), named through `register_family`.
///
/// A name has up to three dot segments: `list_record.<hook>` or `list_record.<hook>.<part>`. A part is a
/// stretch of a hook's own time cut out by `record_part`; what no part takes stays in the hook's family.
/// `list_record.other.<method>` are the small state hooks, one family each. `descriptor.*` and `table_fill` are calls
/// outside a list: descriptor creation and copies, and the note the title's own table fill sends us.
pub const FAMILY_OWN: u16 = 64;
/// Ids `FAMILY_OWN .. FAMILY_OWN + OWN_SLOTS` are the recorder's own.
pub const OWN_SLOTS: u16 = 48;

macro_rules! own_families {
    ($($id:ident = $value:literal $name:literal;)*) => {
        $(pub const $id: u16 = $value;)*
        pub const OWN_FAMILIES: &[(u16, &str)] = &[$(($id, $name)),*];
    };
}

own_families! {
    FAM_RECORD_DRAW = 64 "list_record.draw";
    FAM_RECORD_DISPATCH = 65 "list_record.dispatch";
    FAM_RECORD_INDIRECT = 66 "list_record.execute_indirect";
    FAM_RECORD_PIPELINE = 67 "list_record.set_pipeline";
    FAM_RECORD_OTHER = 68 "list_record.other";
    FAM_OTHER_RESET = 69 "list_record.other.reset";
    FAM_OTHER_VERTEX_BUFFERS = 70 "list_record.other.vertex_buffers";
    FAM_OTHER_INDEX_BUFFER = 71 "list_record.other.index_buffer";
    FAM_OTHER_ROOT_CONSTANTS = 72 "list_record.other.root_constants";
    FAM_OTHER_ROOT_ARGUMENT = 73 "list_record.other.root_argument";
    FAM_OTHER_RENDER_TARGETS = 74 "list_record.other.render_targets";
    FAM_OTHER_TOPOLOGY = 75 "list_record.other.topology";
    FAM_PIPELINE_BOOKS = 76 "list_record.set_pipeline.books";
    FAM_PIPELINE_KEY = 77 "list_record.set_pipeline.key";
    FAM_PIPELINE_STATE = 78 "list_record.set_pipeline.state";
    FAM_PIPELINE_ALLOC = 79 "list_record.set_pipeline.alloc";
    FAM_PIPELINE_DELTA = 80 "list_record.set_pipeline.delta";
    FAM_PIPELINE_ROOTS = 81 "list_record.set_pipeline.roots";
    FAM_DISPATCH_HOOKS = 82 "list_record.dispatch.hooks";
    FAM_DISPATCH_ROOTS = 83 "list_record.dispatch.roots";
    FAM_DISPATCH_HINT = 84 "list_record.dispatch.hint";
    FAM_INDIRECT_NOTES = 85 "list_record.execute_indirect.notes";
    FAM_INDIRECT_HOOKS = 86 "list_record.execute_indirect.hooks";
    FAM_INDIRECT_SPANS = 87 "list_record.execute_indirect.spans";
    FAM_INDIRECT_FLUSH = 88 "list_record.execute_indirect.flush";
    FAM_INDIRECT_RECORD = 89 "list_record.execute_indirect.record";
    FAM_ROOT_UAV = 90 "list_record.other.root_argument.uav";
    FAM_ROOT_EXCLUDE = 91 "list_record.other.root_argument.exclude";
    FAM_ROOT_LOCK = 92 "list_record.other.root_argument.lock";
    FAM_ROOT_STAMP = 93 "list_record.other.root_argument.stamp";
    // The small hooks (`record_small`): counted as title code until 2026-12-26.
    FAM_RECORD_BARRIER = 94 "list_record.barrier";
    FAM_RECORD_COPY = 95 "list_record.copy";
    FAM_OTHER_STATE = 96 "list_record.other.dynamic_state";
    FAM_OTHER_SIGNATURE = 97 "list_record.other.root_signature";
    FAM_OTHER_HEAPS = 98 "list_record.other.heaps";
    FAM_OTHER_CLOSE = 99 "list_record.other.close";
    FAM_OTHER_LABELS = 100 "list_record.other.labels";
    FAM_DESCRIPTOR_CREATE = 101 "descriptor.create";
    FAM_DESCRIPTOR_COPY = 102 "descriptor.copy";
    FAM_TABLE_FILL = 103 "table_fill";
}
