//! Named exact spans for the critical-path trace (`VICTORY_CRIT_PATH`, `victory_core::critpath`): the stages of
//! the title's `ExecuteCommandLists` / `Present` call and every lock on that path that can block.
//!
//! Off, a span is one relaxed load. On, it is two reads of the thread's scheduler accounting and one trace
//! event, so the analyzer can say how much of a span's wall time was running, runnable or blocked. A lock span
//! is only written when the acquisition actually waited (`LockStat` tries the lock first).
//!
//! Family ids are handed out on first use from [`FIRST_ID`] up and named in the trace's header records; the
//! stage timers (`counters::Stage`) keep ids 0..32 and the recorder's own list-record hooks 64..69.

use std::sync::atomic::{AtomicU16, Ordering::{AcqRel, Acquire, Relaxed}};

use victory_core::critpath::{self, SpanGuard};

/// First id of the families named here (below: stage timers and list-record hooks).
const FIRST_ID: u16 = 256;
static NEXT: AtomicU16 = AtomicU16::new(FIRST_ID);

/// One span family: its name (`prefix` + `name`) and its id, assigned the first time it is recorded.
pub struct Fam {
    prefix: &'static str,
    name: &'static str,
    id: AtomicU16,
}

impl Fam {
    pub const fn new(name: &'static str) -> Fam {
        Fam { prefix: "", name, id: AtomicU16::new(0) }
    }

    pub const fn prefixed(prefix: &'static str, name: &'static str) -> Fam {
        Fam { prefix, name, id: AtomicU16::new(0) }
    }

    /// Opens a span of this family; it closes when the guard drops (nothing at all while the recorder is off).
    #[inline]
    pub fn span(&self) -> SpanGuard {
        if critpath::on() { critpath::span(self.id()) } else { critpath::span(0) }
    }

    pub(crate) fn id(&self) -> u16 {
        match self.id.load(Acquire) {
            0 => self.assign(),
            id => id,
        }
    }

    #[cold]
    fn assign(&self) -> u16 {
        let fresh = NEXT.fetch_add(1, Relaxed).max(FIRST_ID);
        match self.id.compare_exchange(0, fresh, AcqRel, Acquire) {
            Ok(_) => {
                let name: &'static str = if self.prefix.is_empty() { self.name } else { Box::leak(format!("{}{}", self.prefix, self.name).into_boxed_str()) };
                critpath::register_family(fresh, name);
                fresh
            }
            Err(taken) => taken,
        }
    }
}

macro_rules! fams {
    ($($(#[$doc:meta])* $id:ident = $name:literal;)*) => {
        $($(#[$doc])* pub static $id: Fam = Fam::new($name);)*
    };
}

fams! {
    // The call side of `ExecuteCommandLists` (`queue::submit_to_vulkan`), in order. Nested in the `submit` stage.
    /// Waiting for the deferred root-table stamps the lists need, before their streams are built.
    SUBMIT_STAMP_JOIN = "submit.stamp_join";
    /// `list::vulkan_streams`: the lists' streams copied out.
    SUBMIT_STREAMS = "submit.streams";
    /// `roots::publish`: the submission's own root arguments.
    SUBMIT_PUBLISH = "submit.publish";
    /// The slice measurement, the lists' null binds and `prepare::inject` (the pipeline bind in front of each pass).
    SUBMIT_INJECT = "submit.inject";
    /// The lane choice, the value waits, the carried slices and the `Pending` record.
    SUBMIT_PLAN = "submit.plan";
    /// `xq().submit_pending`: the cross-queue model (its lock, admission, merge or backlog).
    SUBMIT_HANDOVER = "submit.handover";
    /// `value_hold::submit` (`VICTORY_VALUE_WAIT_HOLD`).
    SUBMIT_VALUE_HOLD = "submit.value_hold";
    /// `queue_issue::issue`: recorded and handed to its lane (on the title's thread, or the release worker's).
    ISSUE = "issue";
    // Inside `issue`.
    ISSUE_STAMP_JOIN = "issue.stamp_join";
    /// `args_snap::inject`: indirect arguments read out of title memory for the GPU.
    ISSUE_ARGS_SNAP = "issue.args_snap";
    ISSUE_FRAME_DUMP = "issue.frame_dump";
    ISSUE_FRAMECAP = "issue.framecap";
    /// `sanitize::flush_if_dirty` and `table_mirror::revalidate`, under both locks.
    ISSUE_REVALIDATE = "issue.revalidate";
    /// Everything after `execute_streams_with_waits` while the recorder and the submit lock are held.
    ISSUE_AFTER_EXECUTE = "issue.after_execute";
    /// The recorder and the submit lock let go, and what was kept for after them.
    ISSUE_RELEASE = "issue.release";
    /// Retired imports and buffers freed after both locks were let go (`VICTORY_ISSUE_UNLOCKED`).
    ISSUE_FREE_RETIRED = "issue.free_retired";
    /// The submission's bottom-of-pipe writes and the completed-value hooks.
    ISSUE_WRITES = "issue.writes";
    // The title's `Present`.
    PRESENT_CALL = "present.call";
    PRESENT_SOUND_WAIT = "present.sound_wait";
    PRESENT_SYNC_COMPUTE = "present.sync_compute";
    PRESENT_FRAME_DUMP = "present.frame_dump";
    PRESENT_FRAMECAP = "present.framecap";
    PRESENT_SCREENSHOT = "present.screenshot";
    // Waits on another thread's work, inside a stamp or a texture bind (a span exists only for a real wait).
    /// A thread sleeping on a texture in another thread's un-submitted detile batch (`gpu_detile::pending`).
    WAIT_PENDING_BATCH = "wait.pending_batch";
    /// `list::bake`: a submission with a bake waits for its sources.
    WAIT_BAKE = "wait.bake";
    /// A thread waiting for another thread that is making the same texture (`target::prep` claims).
    WAIT_TEX_CLAIM = "wait.tex_claim";
    /// A joiner waiting for the leader of the same import (`import_dedup`).
    WAIT_IMPORT_JOIN = "wait.import_join";
    /// A `keep_whole` demotion waiting for a tile's gate (another thread is uploading, finishing or faulting it).
    WAIT_TILE_GATE = "wait.tile_gate";
    /// A thread sleeping on a tile another thread is still making (`vram_ready::Ready`): `ensure_span`, a demotion, an async batch's settle.
    WAIT_TILE_READY = "wait.tile_ready";
    /// A demotion waiting for the GPU writers of the tiles it must read back (`wait_for_tiles`).
    WAIT_TILE_GPU = "wait.tile_gpu";
    /// A demotion's tile readback: copy submission, fence and the write into the memfd.
    WAIT_TILE_READBACK = "wait.tile_readback";
    // Locks not behind a `LockStat`.
    LOCK_RECORDER = "lock.recorder";
    /// A thread running a list's deferred calls itself, or waiting for their worker (`list::defer`).
    WAIT_DEFER = "wait.defer_drain";
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_family_gets_one_id_for_good_and_off_spans_are_free() {
        static F: Fam = Fam::new("test.family");
        // The recorder is off in a unit test (no `VICTORY_CRIT_PATH`): no id is spent.
        drop(F.span());
        assert_eq!(F.id.load(Relaxed), 0);
        let a = F.assign();
        assert!(a >= FIRST_ID);
        assert_eq!(F.id(), a);
        assert_eq!(F.assign(), a, "a second assignment keeps the first id");
    }
}

#[cfg(test)]
mod trace_tests {
    use super::*;
    use crate::counters::lockstat::LockStat;
    use victory_core::critpath::{self, event::{Kind, span_flags}, file};

    /// A lock that really blocked leaves a `lock.<name>` span carrying the thread's scheduler accounting, an
    /// uncontended one leaves nothing, and a span guard of our own family is named in the file. One process per
    /// test (nextest), so the recorder can be switched on through the environment before its first use.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_contended_lock_leaves_a_named_span_that_says_it_was_blocked() {
        static STAT: LockStat = LockStat::new("critspan_test");
        static M: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
        static STAGE: Fam = Fam::new("stage.critspan_test");
        let path = std::env::temp_dir().join(format!("critspan-test-{}.bin", std::process::id()));
        // SAFETY: first thing in a single-threaded test process, before any thread reads the environment.
        unsafe { std::env::set_var("VICTORY_CRIT_PATH", &path) };
        assert!(critpath::on());
        drop(STAT.lock(&M));
        let held = M.lock();
        static WAITER_TID: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
        let waiter = std::thread::Builder::new().name("lock-waiter".into()).spawn(|| {
            // SAFETY: no arguments; returns the caller's thread id.
            WAITER_TID.store(unsafe { libc::syscall(libc::SYS_gettid) } as i32, std::sync::atomic::Ordering::Release);
            let _g = STAT.lock(&M);
        });
        // Hold on for 30 ms from when the waiter is asleep on the lock: a loaded machine may start it late.
        let asleep = || {
            let tid = WAITER_TID.load(std::sync::atomic::Ordering::Acquire);
            tid != 0 && std::fs::read_to_string(format!("/proc/self/task/{tid}/stat")).is_ok_and(|s| s.rsplit_once(')').is_some_and(|(_, rest)| rest.trim_start().starts_with('S')))
        };
        while !asleep() {
            std::thread::yield_now();
        }
        std::thread::sleep(std::time::Duration::from_millis(30));
        drop(held);
        waiter.unwrap().join().unwrap();
        drop(STAGE.span());
        critpath::flush();
        let trace = file::parse(&std::fs::read(&path).unwrap()).unwrap();
        let _ = std::fs::remove_file(&path);
        let id = |name: &str| trace.families.iter().find(|(_, n)| n == name).map(|(i, _)| *i);
        let lock_id = id("lock.critspan_test").expect("the lock's family is named in the file");
        assert!(id("stage.critspan_test").is_some());
        let waiter = trace.threads.iter().find(|t| t.name == "lock-waiter").unwrap();
        let spans: Vec<_> = waiter.events.iter().filter(|e| e.kind() == Some(Kind::Span) && e.b == u64::from(lock_id)).collect();
        assert_eq!(spans.len(), 1, "one wait, one span");
        let s = spans[0];
        let wall = s.t - s.a;
        assert!(wall >= 25_000_000, "it waited ~30 ms: {wall}");
        if s.flags & span_flags::CPU != 0 {
            assert!(s.e < wall / 2, "blocked, not running: cpu {} of {wall}", s.e);
        }
        let main_spans = trace.threads.iter().flat_map(|t| &t.events).filter(|e| e.b == u64::from(lock_id)).count();
        assert_eq!(main_spans, 1, "the uncontended acquisition on the first thread wrote nothing");
    }
}
