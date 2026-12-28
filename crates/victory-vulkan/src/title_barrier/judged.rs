//! What the recorder tells the [`Ledger`] and asks it: one call per kind of thing
//! `Stream::record_with` hands to the driver, in the order it does.

use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

use super::ledger::{Ledger, Verdict};
use super::{NarrowCtx, columns::*, later, narrow};
use crate::command::Barrier;
use crate::frame_graph::stages::{TRANSFER, work_stages};
use crate::indirect_clamp::POST;
use crate::stream::Command;

static JUDGED: AtomicU64 = AtomicU64::new(0);
static KEPT: AtomicU64 = AtomicU64::new(0);
static NARROWED: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// The two barriers around a run of `CopyMemory` (`copy_memory::record_run`).
pub(super) const COPIES: [Barrier; 2] = [
    Barrier::MemoryScoped {
        src_stage: S::ALL_COMMANDS,
        dst_stage: S::ALL_TRANSFER,
        src_access: A::MEMORY_WRITE,
        dst_access: A::from_raw(A::TRANSFER_READ.as_raw() | A::TRANSFER_WRITE.as_raw()),
    },
    Barrier::MemoryScoped {
        src_stage: S::ALL_TRANSFER,
        dst_stage: S::ALL_COMMANDS,
        src_access: A::TRANSFER_WRITE,
        dst_access: A::from_raw(A::MEMORY_READ.as_raw() | A::MEMORY_WRITE.as_raw()),
    },
];

impl Ledger {
    /// Pass transitions handed to the pending set.
    pub fn images(&mut self, barriers: &[Barrier]) {
        barriers.iter().for_each(|b| self.image(b));
    }

    /// The transitions a `BeginTarget` is about to record (its first draw, or a reopen).
    pub fn opens(&mut self, begin: &Command) {
        if self.is_on()
            && let Command::BeginTarget { color, depth, .. } = begin
        {
            self.images(&crate::stream_opt::begin_target_barriers(color, *depth).0);
        }
    }

    /// A pass began, or something was drawn in it.
    pub fn graphics(&mut self) {
        self.work_in(later::GFX);
    }

    /// A clear outside any pass, behind a transition of its own (or in a pass of its own).
    pub fn outside_clear(&mut self) {
        self.opaque(crate::frame_graph::stages::GRAPHICS | TRANSFER);
    }

    /// A run of `CopyMemory` between its own two barriers, behind everything pending.
    pub fn copies(&mut self) {
        self.flush();
        self.issued(&COPIES[0]);
        self.work(TRANSFER);
        self.issued(&COPIES[1]);
        self.flush();
    }

    /// Clamp passes ([`crate::indirect_clamp::replay`]), each behind its drain. `shared`: the
    /// barriers around went through the pending set.
    ///
    /// The passes themselves are no work here. They read records and write the ring; what must
    /// come after the read is ordered by whatever orders the *consumer* of the records, which runs
    /// later and behind [`POST`], and the ring is only written again behind a drain of everything.
    #[allow(dead_code)]
    pub fn clamp(&mut self, drains: &[Option<Barrier>], shared: bool) {
        self.clamp_with_post(drains, shared, true);
    }

    /// Like [`Self::clamp`], optionally deferring `POST` (`VICTORY_CLAMP_LAZY_POST=1`).
    pub fn clamp_with_post(&mut self, drains: &[Option<Barrier>], shared: bool, emit_post: bool) {
        for pre in drains {
            if !shared {
                self.flush();
            }
            if let Some(pre) = pre {
                self.issued(pre);
            }
            self.flush();
            if emit_post {
                self.issued(&POST);
                if !shared {
                    self.flush();
                }
            }
        }
    }

    /// `command` was recorded (not a barrier, a pass edge, a clear or a `CopyMemory`).
    /// `dropped`: its pipeline is null, so the driver never saw it.
    pub fn command(&mut self, command: &Command, dropped: bool) {
        if !self.is_on() || crate::stream_opt::is_pure_state(command) {
            return;
        }
        match command {
            _ if dropped => {}
            Command::Dispatch { .. } => self.work_in(CS),
            Command::DispatchIndirect { .. } => self.work_in(CS | IND),
            // (Without the clamp's compute, which `work_stages` counts in.)
            c if crate::stream_opt::is_draw(c) => self.work_in(later::work_of(c).unwrap_or(ALL_COLS)),
            Command::BeginQuery { .. }
            | Command::EndQuery { .. }
            | Command::BeginConditional { .. }
            | Command::EndConditional => self.work(work_stages(command)),
            // Raw transfer/clear commands emit no barriers of their own (`command/transfer.rs`).
            Command::CopyBuffer { .. }
            | Command::CopyBufferToImage { .. }
            | Command::CopyImage { .. }
            | Command::ClearColorImage { .. } => self.work_in(XFER),
            // Copies and builds that record barriers of their own.
            c => self.opaque(work_stages(c)),
        }
    }

    /// Title barrier `b` as it is to be recorded, noted; `None`: nothing of it is needed.
    /// Without `may_drop` one that adds nothing stays as it is. `covered`: the columns a later
    /// barrier orders. `disjoint_elide`: if true and the effective barrier is compute-only, elide
    /// it without calling `self.issued` so the ledger stays exact.
    fn title(&mut self, b: Barrier, may_drop: bool, covered: u16, disjoint_elide: bool) -> Option<Barrier> {
        JUDGED.fetch_add(1, Relaxed);
        let mut verdict = self.judge(&b, covered);
        if covered != 0 && !matches!(verdict, Verdict::Keep) {
            later::note(matches!(verdict, Verdict::Drop));
            if matches!(verdict, Verdict::Drop) && !may_drop {
                verdict = self.judge(&b, 0);
            }
        }
        let out = match verdict {
            Verdict::Drop if may_drop => {
                DROPPED.fetch_add(1, Relaxed);
                return None;
            }
            Verdict::Narrow(n) => {
                NARROWED.fetch_add(1, Relaxed);
                n
            }
            Verdict::Keep | Verdict::Drop => {
                KEPT.fetch_add(1, Relaxed);
                b
            }
        };
        if disjoint_elide && may_drop {
            if crate::barrier_ranges::disjoint::is_compute_barrier(&out) {
                DROPPED.fetch_add(1, Relaxed);
                return None;
            }
            crate::barrier_ranges::disjoint::note_runtime_refused();
        }
        self.issued(&out);
        Some(out)
    }
}

/// [`super::narrowed_full_cow`]'s rule with a ledger: first the consumers a later barrier covers
/// (`narrow_dst`), then what is left of that by the ledger. Everything that keeps its own account
/// (`domains`, the clamp's [`note_recorded`](crate::indirect_clamp::gpu::Replay::note_recorded))
/// is told the barrier *before* the ledger cut it: the order that stands afterwards is that
/// barrier's.
pub(super) fn title<'a>(
    barriers: &'a [Barrier],
    clamp: &mut crate::indirect_clamp::gpu::Replay<'_>,
    ctx: &mut NarrowCtx<'_>,
) -> Cow<'a, [Barrier]> {
    let look = ctx.later.is_none() && ctx.allow_dst && narrow::narrow_dst_enabled();
    let covered = ctx.later.map_or(&[][..], |l| l.of(ctx.index));
    let mut meant: smallvec::SmallVec<[Barrier; 4]> = smallvec::SmallVec::new();
    let mut out: smallvec::SmallVec<[Barrier; 4]> = smallvec::SmallVec::new();
    let mut same = true;
    for (entry, &b) in barriers.iter().enumerate() {
        let used = look
            .then(|| {
                narrow::covering_dst_stages_for(
                    ctx.commands,
                    ctx.index,
                    &b,
                    ctx.allow_drop,
                    crate::bisect::enabled,
                    ctx.starts_batch,
                    ctx.elide,
                )
            })
            .flatten();
        let (cur, cut) = used.map_or((Some(b), false), |used| narrow::narrow_dst(b, used, ctx.allow_drop));
        let Some(cur) = cur else {
            same = false;
            continue;
        };
        let cov = covered.get(entry).copied().unwrap_or(0);
        let disjoint_elide = barriers.len() == 1
            && ctx.allow_drop
            && ctx.disjoint.is_some_and(|d| d.drops(ctx.index));
        let left = ctx.ledger.title(cur, ctx.allow_drop, cov, disjoint_elide);
        if cov == 0 {
            if !cut {
                ctx.domains.note_barrier(&cur, false);
            }
            meant.push(cur);
        } else if let Some(l) = left {
            meant.push(l);
        }
        same &= left.is_some_and(|l| narrow::barrier_eq(&l, &b));
        out.extend(left);
    }
    clamp.note_recorded(&meant);
    if same { Cow::Borrowed(barriers) } else { Cow::Owned(out.into_vec()) }
}

/// The counters as fields of the stats file.
pub(super) fn fields() -> [(String, u64); 4] {
    [
        ("barrier_title_ledger_judged", &JUDGED),
        ("barrier_title_ledger_kept", &KEPT),
        ("barrier_title_ledger_narrowed", &NARROWED),
        ("barrier_title_ledger_dropped", &DROPPED),
    ]
    .map(|(n, c)| (n.to_string(), c.load(Relaxed)))
}
