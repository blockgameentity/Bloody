//! What the clamp found: the `indirect.*` counters and the WARN lines, read from the statistics
//! slots the batches wrote (`gpu::scan` decides when).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use smallvec::SmallVec;

use super::Kind;

/// Samples kept per slot.
pub(super) const SAMPLES: u32 = 4;
/// Batches whose findings are logged in full (mesh tasks and dispatches).
const LOG_FIRST: u64 = 24;
/// Vertex-draw batches whose findings are logged in full.
const LOG_FIRST_DRAW: u64 = 8;

static ZEROED_MESH: AtomicU64 = AtomicU64::new(0);
static ZEROED_DISPATCH: AtomicU64 = AtomicU64::new(0);
static ZEROED_DRAW: AtomicU64 = AtomicU64::new(0);
static ABSURD: AtomicU64 = AtomicU64::new(0);
static ZEROED: AtomicU64 = AtomicU64::new(0);
static COUNT_CLAMPED: AtomicU64 = AtomicU64::new(0);
pub(super) static BATCHES: AtomicU64 = AtomicU64::new(0);
pub(super) static DRAW_BATCHES: AtomicU64 = AtomicU64::new(0);
pub(super) static GROUPS: AtomicU64 = AtomicU64::new(0);
/// `vkCmdDispatch` calls the batches recorded, and those of them with a range table ([`super::table`]).
pub(super) static DISPATCHES: AtomicU64 = AtomicU64::new(0);
pub(super) static TABLE_DISPATCHES: AtomicU64 = AtomicU64::new(0);
pub(super) static BIG_TABLE_DISPATCHES: AtomicU64 = AtomicU64::new(0);
pub(super) static DEDUP_GROUPS: AtomicU64 = AtomicU64::new(0);
pub(super) static DEDUP_BATCHES: AtomicU64 = AtomicU64::new(0);
pub(super) static RECORDS: AtomicU64 = AtomicU64::new(0);
pub(super) static SKIPPED: AtomicU64 = AtomicU64::new(0);
/// Indirect commands that got no batch because their pipeline bind was null ([`super::null_skip`]).
pub(super) static SKIPPED_NULL: AtomicU64 = AtomicU64::new(0);
/// Indirect dispatches that joined a span over a barrier or a pass edge ([`super::switches::join`]).
pub(super) static JOINED: AtomicU64 = AtomicU64::new(0);
/// Clamp passes `VICTORY_PRECISE_DEEP` saved ([`super::Plan::deep_spared`]).
pub(super) static DEEP_SPARED: AtomicU64 = AtomicU64::new(0);
/// Barriers in front of a batch, and behind one, that another batch at the same command stood for
/// ([`super::switches::share`]).
pub(super) static PRE_SHARED: AtomicU64 = AtomicU64::new(0);
pub(super) static POST_SHARED: AtomicU64 = AtomicU64::new(0);
/// Batches that did not wait for compute work whose write ranges miss their records
/// ([`super::switches::pre_ranges`]).
pub(super) static PRE_RANGE_FREE: AtomicU64 = AtomicU64::new(0);
/// Clamp `pre` barriers turned into `None` by `VICTORY_CLAMP_PRE_TIGHT=1`.
pub(super) static PRE_TIGHT_ELIDED: AtomicU64 = AtomicU64::new(0);
/// `CopyMemory` post-run barriers fed back to `Ahead` that cleared `TRANSFER` bits.
pub(super) static PRE_TIGHT_COPY_NOTED: AtomicU64 = AtomicU64::new(0);
/// No-buffer-write commands skipped by `Ahead` under `VICTORY_CLAMP_PRE_TIGHT=1`.
pub(super) static PRE_TIGHT_SKIPPED: AtomicU64 = AtomicU64::new(0);
/// Extra anchor merges enabled by `VICTORY_CLAMP_PRE_TIGHT=1` (each saves 1 dispatch + 2 barriers).
pub(super) static PRE_TIGHT_MERGED: AtomicU64 = AtomicU64::new(0);
/// `POST` barriers deferred, coalesced across clamp passes, elided by subsuming barriers/stream end,
/// or merged into an existing pending/pass-open barrier under `VICTORY_CLAMP_LAZY_POST=1`.
pub(super) static POST_DEFERRED: AtomicU64 = AtomicU64::new(0);
pub(super) static POST_COALESCED: AtomicU64 = AtomicU64::new(0);
pub(super) static POST_ELIDED: AtomicU64 = AtomicU64::new(0);
pub(super) static POST_MERGED: AtomicU64 = AtomicU64::new(0);
static LOGGED: AtomicU64 = AtomicU64::new(0);
static LOGGED_DRAW: AtomicU64 = AtomicU64::new(0);

/// The counters, as `(name, value)` for the stats file.
pub fn fields() -> Vec<(&'static str, u64)> {
    super::gpu::scan();
    vec![
        ("indirect.zeroed_mesh", ZEROED_MESH.load(Relaxed)),
        ("indirect.zeroed_dispatch", ZEROED_DISPATCH.load(Relaxed)),
        ("indirect.zeroed_draw", ZEROED_DRAW.load(Relaxed)),
        ("indirect.absurd", ABSURD.load(Relaxed)),
        ("indirect.zeroed", ZEROED.load(Relaxed)),
        ("indirect.count_clamped", COUNT_CLAMPED.load(Relaxed)),
        ("indirect.clamp_batches", BATCHES.load(Relaxed)),
        ("indirect.clamp_draw_batches", DRAW_BATCHES.load(Relaxed)),
        ("indirect.clamp_groups", GROUPS.load(Relaxed)),
        ("indirect.clamp_dispatches", DISPATCHES.load(Relaxed)),
        ("indirect.clamp_table_dispatches", TABLE_DISPATCHES.load(Relaxed)),
        ("indirect.clamp_big_table_dispatches", BIG_TABLE_DISPATCHES.load(Relaxed)),
        ("indirect.clamp_dedup_groups", DEDUP_GROUPS.load(Relaxed)),
        ("indirect.clamp_dedup_batches", DEDUP_BATCHES.load(Relaxed)),
        ("indirect.clamp_records", RECORDS.load(Relaxed)),
        ("indirect.clamp_skipped", SKIPPED.load(Relaxed)),
        ("indirect.clamp_skipped_null", SKIPPED_NULL.load(Relaxed)),
        ("indirect.clamp_pre_barrier_elided", super::gpu::ELIDED_PRE.load(Relaxed)),
        ("indirect.clamp_joined", JOINED.load(Relaxed)),
        ("indirect.clamp_deep_spared", DEEP_SPARED.load(Relaxed)),
        ("indirect.clamp_pre_shared", PRE_SHARED.load(Relaxed)),
        ("indirect.clamp_post_shared", POST_SHARED.load(Relaxed)),
        ("indirect.clamp_pre_range_free", PRE_RANGE_FREE.load(Relaxed)),
        ("indirect.clamp_pre_tight_elided", PRE_TIGHT_ELIDED.load(Relaxed)),
        ("indirect.clamp_pre_tight_copy_noted", PRE_TIGHT_COPY_NOTED.load(Relaxed)),
        ("indirect.clamp_pre_tight_skipped", PRE_TIGHT_SKIPPED.load(Relaxed)),
        ("indirect.clamp_pre_tight_merged", PRE_TIGHT_MERGED.load(Relaxed)),
        ("indirect.clamp_post_deferred", POST_DEFERRED.load(Relaxed)),
        ("indirect.clamp_post_coalesced", POST_COALESCED.load(Relaxed)),
        ("indirect.clamp_post_elided", POST_ELIDED.load(Relaxed)),
        ("indirect.clamp_post_merged", POST_MERGED.load(Relaxed)),
    ]
}

/// Maps a Vulkan pipeline handle to its shader names (`stage:name+...`).
pub type Namer = fn(u64) -> Option<String>;

static NAMER: Mutex<Option<Namer>> = Mutex::new(None);

/// Registers the name lookup used in the log (victory-gpu owns the labels).
pub fn set_namer(namer: Namer) {
    *NAMER.lock() = Some(namer);
}

fn name_of(raw: u64) -> String {
    let namer = *NAMER.lock();
    match namer.and_then(|n| n(raw)) {
        Some(label) => format!("{label} ({raw:#x})"),
        None => format!("{raw:#x}"),
    }
}

/// Device address and record count of a batch's first six ranges, formatted only when logged.
pub(super) struct Args {
    list: [(u64, u32); 6],
    len: usize,
}

impl Args {
    pub(super) fn new(ranges: impl Iterator<Item = (u64, u32)>) -> Args {
        let mut args = Args { list: [(0, 0); 6], len: 0 };
        for range in ranges.take(args.list.len()) {
            args.list[args.len] = range;
            args.len += 1;
        }
        args
    }
}

impl std::fmt::Display for Args {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (i, (address, records)) in self.list[..self.len].iter().enumerate() {
            let comma = if i == 0 { "" } else { "," };
            write!(f, "{comma}{address:#x}x{records}")?;
        }
        Ok(())
    }
}

/// What a statistics slot was used for.
pub(super) struct Note {
    pub(super) kind: Kind,
    /// The last compute pipelines bound before the batch (the likely writers of the records).
    pub(super) writers: SmallVec<[u64; 3]>,
    /// Graphics pipelines bound at the batch's draws (the consumers).
    pub(super) consumers: SmallVec<[u64; 3]>,
    pub(super) seen: [u32; 4],
    /// `device address + records` of the first copies' sources: the args
    /// buffers the batch read, to match against the title's own buffers.
    pub(super) args: Args,
}

/// Turns the growth of one slot (`now`: its counter words and samples) into counters and, the
/// first few times, a WARN.
pub(super) fn account(note: &mut Note, now: &[u32; 4 + 4 * SAMPLES as usize]) {
    let d = [
        now[0].wrapping_sub(note.seen[0]),
        now[1].wrapping_sub(note.seen[1]),
        now[2].wrapping_sub(note.seen[2]),
    ];
    if d == [0; 3] {
        return;
    }
    let first_sample = note.seen[3].min(SAMPLES) as usize;
    let last_sample = now[3].min(SAMPLES) as usize;
    note.seen = [now[0], now[1], now[2], now[3]];
    match note.kind {
        Kind::Mesh => ZEROED_MESH.fetch_add(u64::from(d[1]), Relaxed),
        Kind::Dispatch => ZEROED_DISPATCH.fetch_add(u64::from(d[1]), Relaxed),
        Kind::Draw => ZEROED_DRAW.fetch_add(u64::from(d[1]), Relaxed),
    };
    ABSURD.fetch_add(u64::from(d[0]), Relaxed);
    ZEROED.fetch_add(u64::from(d[1]), Relaxed);
    COUNT_CLAMPED.fetch_add(u64::from(d[2]), Relaxed);
    let names = |list: &[u64]| list.iter().map(|w| name_of(*w)).collect::<Vec<_>>().join(", ");
    // Raw words of the first records zeroed in this slot: all-ones or a small negative is an
    // underflow, a high-bit pattern with no structure is uninitialised memory, a plausible big
    // number is a stale buffer.
    let samples = |first: usize, last: usize| {
        (first..last)
            .map(|k| {
                let r = &now[4 + 4 * k..8 + 4 * k];
                format!("[{:#x}, {:#x}, {:#x}]@{}", r[0], r[1], r[2], r[3])
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    if note.kind == Kind::Draw {
        if LOGGED_DRAW.fetch_add(1, Relaxed) < LOG_FIRST_DRAW {
            tracing::warn!(
                zeroed = d[1],
                absurd_high_bit = d[0],
                count_clamped = d[2],
                zeroed_records = %samples(first_sample, last_sample),
                args_read = %note.args,
                draw_pipelines = %names(&note.consumers),
                compute_pipelines_before = %names(&note.writers),
                "indirect clamp zeroed an indirect draw's vertex/index or instance count \
                 ([count, instances, first]@record)"
            );
        }
    } else if LOGGED.fetch_add(1, Relaxed) < LOG_FIRST {
        tracing::warn!(
            kind = ?note.kind,
            zeroed = d[1],
            absurd_high_bit = d[0],
            count_clamped = d[2],
            zeroed_records = %samples(first_sample, last_sample),
            args_read = %note.args,
            draw_pipelines = %names(&note.consumers),
            compute_pipelines_before = %names(&note.writers),
            "indirect clamp zeroed invalid GPU-written group counts"
        );
    }
}
