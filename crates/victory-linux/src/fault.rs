//! Faults on their way from a signal handler to an exception, and the blocks
//! of title memory the GPU side holds a copy of.
//!
//! The handler itself is in [`crate::sys`] — it has to be, because it runs on
//! an alternate stack with a `sigaction` the kernel installed. Everything it
//! needs to decide is here, `cfg`-free, so the decision is a test rather than
//! a guess:
//!
//! * whether an address is in a page the region table handed out (a title
//!   fault) or in the host's own memory (our bug, reported and re-raised);
//! * whether it is a guard page, which opens once instead of faulting, as
//!   Windows' `PAGE_GUARD` does;
//! * whether it is a block the GPU side copied and then made read-only, in
//!   which case the write is the message, not the fault;
//! * what one fault costs, without keeping every sample.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crossbeam_channel::{Sender, TrySendError};
use dashmap::DashMap;
use fixedbitset::FixedBitSet;
use hdrhistogram::Histogram;
use parking_lot::Mutex;

/// The signal a fault arrived on, in Windows' numbering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fault {
    /// `SIGSEGV`: a bad address, which is `EXCEPTION_ACCESS_VIOLATION`.
    AccessViolation { address: u64, write: bool },
    /// `SIGBUS`: an alignment, which is `EXCEPTION_DATATYPE_MISALIGNMENT`.
    Misalignment { address: u64 },
    /// `SIGILL`: `EXCEPTION_ILLEGAL_INSTRUCTION`.
    IllegalInstruction { address: u64 },
    /// `SIGFPE`: `EXCEPTION_INT_DIVIDE_BY_ZERO` or `EXCEPTION_FLT_*`.
    Arithmetic { address: u64 },
    /// `SIGTRAP`: a breakpoint the title asked for.
    Breakpoint { address: u64 },
}

impl Fault {
    /// The `EXCEPTION_RECORD.ExceptionCode` this maps to.
    #[inline]
    pub fn code(self) -> u32 {
        match self {
            Fault::AccessViolation { .. } => 0xC000_0005,
            Fault::Misalignment { .. } => 0x8000_0002,
            Fault::IllegalInstruction { .. } => 0xC000_001D,
            Fault::Arithmetic { .. } => 0xC000_0094,
            Fault::Breakpoint { .. } => 0x8000_0003,
        }
    }

    /// The address the fault names.
    #[inline]
    pub fn address(self) -> u64 {
        match self {
            Fault::AccessViolation { address, .. }
            | Fault::Misalignment { address }
            | Fault::IllegalInstruction { address }
            | Fault::Arithmetic { address }
            | Fault::Breakpoint { address } => address,
        }
    }
}

/// The blocks of title memory the GPU side keeps a copy of, and which are
/// therefore read-only underneath the region table.
///
/// A map rather than a set: the same 64 KiB block can be guarded for two
/// different owners (the GPU's copy and a watch of the title's own writes),
/// and the block opens only when the last of them is done with it.
#[derive(Default)]
pub struct Guards {
    blocks: DashMap<u64, u32>,
    opened: AtomicU64,
}

impl Guards {
    pub fn new() -> Guards {
        Guards::default()
    }

    /// Guards `bytes` at `address`, which must be block-aligned.
    pub fn guard(&self, address: u64, blocks: u32) {
        *self.blocks.entry(address).or_insert(0) += blocks;
    }

    /// Whether `address` is inside a guarded block, without opening it.
    #[inline]
    pub fn guarded(&self, address: u64) -> bool {
        let block = address & !(crate::region::GRANULARITY - 1);
        self.blocks.contains_key(&block)
    }

    /// Opens the block containing `address` once, as a guard page does: the
    /// answer is `true` the first time and `false` afterwards, so a handler
    /// can tell a write it means to see from one that has to fault.
    #[inline]
    pub fn take(&self, address: u64) -> bool {
        let block = address & !(crate::region::GRANULARITY - 1);
        let mut opened = false;
        if let Some(mut count) = self.blocks.get_mut(&block) {
            if *count > 0 {
                *count -= 1;
                opened = true;
            }
        }
        if opened {
            self.opened.fetch_add(1, Ordering::Relaxed);
        }
        opened
    }

    /// How many blocks were opened since the process started.
    pub fn opened(&self) -> u64 {
        self.opened.load(Ordering::Relaxed)
    }

    /// The guarded blocks of `blocks` starting at `first`, as a bit per
    /// block. This is what a copy loop asks before it decides whether to
    /// interpose at all: one bitset walk beats one map probe per block.
    pub fn in_range(&self, first: u64, blocks: usize) -> FixedBitSet {
        let mut set = FixedBitSet::with_capacity(blocks);
        let shift = crate::region::GRANULARITY.trailing_zeros();
        for index in 0..blocks {
            let at = (first + index as u64) << shift;
            if self.blocks.contains_key(&at) {
                set.insert(index);
            }
        }
        set
    }

    /// How many blocks stand guarded.
    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }
}

/// What a fault handler may do: nothing that allocates, and nothing that
/// blocks. So a fault is queued and the queue is drained by the dispatcher,
/// and a full queue drops its oldest fault rather than waiting.
pub struct Bus {
    sender: Sender<Fault>,
    receiver: crossbeam_channel::Receiver<Fault>,
    dropped: AtomicU64,
    histogram: Mutex<Histogram<u64>>,
}

impl Default for Bus {
    fn default() -> Self {
        Self::new()
    }
}

impl Bus {
    pub fn new() -> Bus {
        let (sender, receiver) = crossbeam_channel::bounded(64);
        Bus {
            sender,
            receiver,
            dropped: AtomicU64::new(0),
            // 1 ns to 10 s, three significant figures: `hdrhistogram` keeps
            // the percentiles without keeping the samples.
            histogram: Mutex::new(
                Histogram::new_with_bounds(1, 10_000_000_000, 3).expect("bounds"),
            ),
        }
    }

    /// Queues `fault` from a handler. Never blocks and never allocates.
    #[inline]
    pub fn post(&self, fault: Fault) {
        match self.sender.try_send(fault) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// The next fault, if one arrived.
    pub fn next(&self) -> Option<Fault> {
        self.receiver.try_recv().ok()
    }

    /// Records how long one dispatch took, in nanoseconds.
    pub fn record(&self, nanos: u64) {
        let _ = self.histogram.lock().record(nanos.max(1));
    }

    /// The 50th, 99th and 99.9th percentile dispatch time, in nanoseconds.
    pub fn percentiles(&self) -> (u64, u64, u64) {
        let histogram = self.histogram.lock();
        (
            histogram.value_at_quantile(0.5),
            histogram.value_at_quantile(0.99),
            histogram.value_at_quantile(0.999),
        )
    }

    /// Faults that arrived when the queue was full.
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

/// A fault queue shared with the signal handler, which holds it for the
/// process's life.
pub type SharedBus = Arc<Bus>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fault_carries_the_code_a_title_reads() {
        let fault = Fault::AccessViolation {
            address: 0x1000,
            write: true,
        };
        assert_eq!(fault.code(), 0xC000_0005, "EXCEPTION_ACCESS_VIOLATION");
        assert_eq!(fault.address(), 0x1000);
    }

    #[test]
    fn a_guard_opens_once_and_then_reports_unguarded() {
        let guards = Guards::new();
        let base = 4 * crate::region::GRANULARITY;
        guards.guard(base, 1);
        assert!(guards.guarded(base + 8));
        assert!(guards.take(base + 8), "the first write opens it");
        assert!(!guards.take(base + 8), "the next one is a real fault");
        assert_eq!(guards.opened(), 1);
        assert_eq!(guards.len(), 1, "the block stays registered after opening");
    }

    #[test]
    fn two_owners_of_one_block_each_get_an_open() {
        let guards = Guards::new();
        let base = 2 * crate::region::GRANULARITY;
        guards.guard(base, 1);
        guards.guard(base, 1);
        assert!(guards.take(base));
        assert!(guards.take(base), "the second owner's open");
        assert!(!guards.take(base), "and then it faults");
        assert_eq!(guards.opened(), 2);
    }

    #[test]
    fn a_range_reports_which_of_its_blocks_are_guarded() {
        let guards = Guards::new();
        let first = 8 * crate::region::GRANULARITY;
        guards.guard(first, 1);
        guards.guard(first + 2 * crate::region::GRANULARITY, 1);
        let set = guards.in_range(8, 4);
        assert_eq!(set.ones().collect::<Vec<_>>(), vec![0, 2]);
        assert!(
            guards.in_range(100, 4).is_clear(),
            "nothing guarded up there"
        );
    }

    #[test]
    fn an_unguarded_address_is_never_opened() {
        let guards = Guards::new();
        assert!(!guards.guarded(0x1000));
        assert!(!guards.take(0x1000));
        assert!(guards.is_empty());
    }

    #[test]
    fn a_full_queue_counts_its_drops_instead_of_blocking() {
        let bus = Bus::new();
        for address in 0..100 {
            bus.post(Fault::Breakpoint { address });
        }
        assert_eq!(bus.dropped(), 100 - 64, "the queue holds 64");
        let mut drained = 0;
        while bus.next().is_some() {
            drained += 1;
        }
        assert_eq!(drained, 64);
    }

    #[test]
    fn dispatch_times_are_percentiles_not_samples() {
        let bus = Bus::new();
        for nanos in 1..=1000 {
            bus.record(nanos);
        }
        let (p50, p99, _) = bus.percentiles();
        assert!(
            (450..=550).contains(&p50),
            "the median is near 500 ns, was {p50}"
        );
        assert!(
            (950..=1000).contains(&p99),
            "the 99th is near 990 ns, was {p99}"
        );
    }
}
