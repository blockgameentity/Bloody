//! The import trace: which runtime calls the title made, and in what order.
//!
//! Every HLE import is bound through a tracing trampoline (see
//! [`crate::thunks::ThunkBlock::emit_trace`]), so the *name* of the call is
//! recoverable long after the address was handed over. One ring, 4096 deep:
//! written to a file at exit, and printed (last 24 calls) *inside the crash
//! report*, so a fault arrives already named in the runtime's own words
//! instead of as a bare `module+rva` that has to be disassembled first.
//!
//! A per-thread ring was tried and removed: a thread-local that has a
//! destructor allocates when first touched, this is reached from inside
//! `malloc`'s own import, and the recursion took the stack out. The report
//! prints the process ring interleaved instead, after the stack.
//!
//! It is **on by default** — see [`tracing`] for why, and for the switch that
//! turns it off when a measurement needs the untraced path.

/// One bound import, recorded so a trampoline can report it.
#[derive(Debug)]
pub struct TraceSite {
    /// `dll!symbol`, leaked: lives for the process.
    pub name: &'static str,
    /// Where the export really is.
    pub target: usize,
}

/// The calls made so far, as a fixed ring: written out at exit.
///
/// Recorded through a lock-free index rather than a file handle: the earlier
/// version opened and closed the trace file per call and took a mutex each
/// time, which was slow enough to move the boot onto a different path than
/// the untraced one. A trace that changes what it observes is not a trace.
static CALLS: [std::sync::atomic::AtomicUsize; TRACE_DEPTH] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; TRACE_DEPTH];
static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// How many calls the ring keeps before it wraps.
///
/// 256 was one instruction's worth of a boot: by the time the title faulted
/// the ring had already lost the call that started the sequence. 4096 is
/// still a few pages and costs one relaxed store per traced call, so it is
/// the depth that makes the tail a *story* rather than a snapshot.
pub const TRACE_DEPTH: usize = 4096;

/// Whether every HLE import is bound through a tracing trampoline.
///
/// **On by default.** It used to be opt-in, and the cost of that was every
/// bring-up diagnosis starting from a bare `module+rva` and a disassembly:
/// the trace was exactly the thing that was missing, and it was missing
/// because nobody remembered to ask for it. One relaxed store and one
/// trampoline call per HLE import is cheap next to a boot that stops and has
/// to be understood.
///
/// `VICTORY_TRACE_CALLS=0` turns it off, which is what a measurement of the
/// untraced path (a frame time, a stall) needs: the trampoline is invisible
/// in what it preserves, not in what it costs.
/// 0 unknown, 1 on, 2 off. See [`tracing`].
static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub fn tracing() -> bool {
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => true,
        2 => false,
        // Answered once, on whichever thread binds imports -- which is title
        // start, on a normal stack. The answer is *cached as a flag*, because
        // `trace_enter` is reached from inside `malloc`'s own import: an
        // environment lookup there allocates, allocation is traced, and the
        // trampoline calls itself until the stack is gone. That is what
        // `0xc00000fd` before any output was.
        _ => {
            // On by default, and now measured rather than assumed: with the
            // trampoline in every HLE import's path the boot reaches the same
            // fault the untraced one does (`0x80000003` at the title's own
            // assert, then `_exit`). It used to die of `0xc00000fd` first, and
            // the cause was the stub, not the tracing: it clobbered `rdi` and
            // `rsi`, which a title's caller expects back. With those spilled the
            // trace is invisible in what the title sees.
            //
            // `VICTORY_TRACE_CALLS=0` turns it off for a measurement of the
            // untraced path.
            let on = std::env::var_os("VICTORY_TRACE_CALLS").is_none_or(|v| v != "0");
            ON.store(if on { 1 } else { 2 }, std::sync::atomic::Ordering::Relaxed);
            on
        }
    }
}

/// Whether tracing is on, as one load: the only question `trace_enter` asks.
///
/// Never reads the environment, never allocates. Off until [`tracing`] has
/// answered, which happens before any stub is emitted.
fn enabled() -> bool {
    ON.load(std::sync::atomic::Ordering::Relaxed) == 1 && !REPORTING.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set while a crash report is being written.
///
/// The reporter runs on the faulting thread's alternate signal stack, and its
/// own formatting allocates -- which is an HLE import, which is traced, which
/// calls back into the report that is still being written. That recursion is
/// what killed the report with `0xc00000fd` and left nothing printed. One
/// relaxed flag, read by `enabled`, makes the report untraceable; it costs a
/// load and allocates nothing, which is what a signal handler needs.
static REPORTING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Turns tracing off for the caller's thread's *whole process* while a report
/// is written, and answers the previous state.
///
/// Process-wide rather than per-thread on purpose: the reporter may fault on a
/// thread that is not the faulting one (a stack overflow in the handler), and a
/// trace of that recursion is the last thing anyone needs.
pub fn enter_report() -> bool {
    REPORTING.swap(true, std::sync::atomic::Ordering::Relaxed)
}

/// Restores the state [`enter_report`] answered.
pub fn leave_report(was: bool) {
    REPORTING.store(was, std::sync::atomic::Ordering::Relaxed);
}

/// Records one traced call. A relaxed increment and a relaxed store: no lock,
/// no syscall, and nothing the title can observe.
pub extern "C" fn trace_enter(site: &'static TraceSite, a: u64, b: u64, c: u64, d: u64) {
    if !enabled() {
        return;
    }
    let slot = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let at = slot % TRACE_DEPTH;
    CALLS[at].store(site as *const TraceSite as usize, std::sync::atomic::Ordering::Relaxed);
    // The four argument words, side by side with the site. Which function was
    // called says which subsystem; *with what* says why the call was wrong,
    // and a null here is most of a diagnosis.
    for (i, word) in [a, b, c, d].into_iter().enumerate() {
        ARGS[at * 4 + i].store(word, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The caller's return address for each traced call, one per slot.
///
/// Reserved: the trampoline does not pass it yet. Reading it off the spill
/// (`0x148(%rsp)`) was tried and regressed the boot to a `0xc00000fd` before
/// any report, so the word stays zero until the stub is reworked with the
/// boot actually measured.
static CALLERS: [std::sync::atomic::AtomicU64; TRACE_DEPTH] =
    [const { std::sync::atomic::AtomicU64::new(0) }; TRACE_DEPTH];

/// The argument words of each traced call, four per slot.
static ARGS: [std::sync::atomic::AtomicU64; TRACE_DEPTH * 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; TRACE_DEPTH * 4];

/// The traced calls with their arguments, oldest first, at most `limit`.
///
/// The arguments are the title's own Win64 ones (`rcx`, `rdx`, `r8`, `r9`) at
/// the moment it called in, so a report can say "the locale constructor was
/// given a null" instead of leaving a disassembly to find that out.
pub fn recent_with_arguments(limit: usize) -> Vec<(&'static str, [u64; 4])> {
    recent_full(limit)
        .into_iter()
        .map(|call| (call.name, call.arguments))
        .collect()
}

/// A traced call: its name, the address it came from, and its arguments.
pub struct Traced {
    /// `dll!symbol`.
    pub name: &'static str,
    /// Where the call came from, as a raw return address, or 0 when the site
    /// was reached without a title return address on the stack.
    ///
    /// Raw on purpose: this is read while a crash is being reported, and the
    /// naming (`locate`) allocates. See `recent_full`.
    pub caller: u64,
    /// The four argument words, in the title's own order.
    pub arguments: [u64; 4],
}

/// The last `limit` calls with everything known about each, oldest first.
///
/// The caller is rendered through the loader's own `locate`, so a line says
/// `in game_scarlett_master.exe+0x55dd4f4 (function +0x55dd4f4, 0x66 bytes)`:
/// the caller's identity, not just the import that was called.
pub fn recent_full(limit: usize) -> Vec<Traced> {
    use std::sync::atomic::Ordering::Relaxed;
    let next = NEXT.load(Relaxed);
    if next == 0 || limit == 0 {
        return Vec::new();
    }
    let from = next.saturating_sub(TRACE_DEPTH);
    let mut out = Vec::new();
    for i in from..next {
        let at = i % TRACE_DEPTH;
        let site = CALLS[at].load(Relaxed);
        if site != 0 {
            let mut words = [0u64; 4];
            for (j, word) in words.iter_mut().enumerate() {
                *word = ARGS[at * 4 + j].load(Relaxed);
            }
            // The caller's *address*, named later by the printer.
            //
            // Naming it here was a stack overflow: `locate` formats strings,
            // formatting allocates, allocation is an HLE import, and that
            // import is traced -- so the trace of the report fed itself. The
            // ring keeps the raw word; `Traced::caller` is rendered by the
            // caller of this function, outside the ring's iteration.
            let caller = CALLERS[at].load(Relaxed);
            // SAFETY: as in `recent`: only `trace_enter` stores here, and each
            // site is a leaked `TraceSite` that lives for the process.
            out.push(Traced {
                name: unsafe { (*(site as *const TraceSite)).name },
                caller,
                arguments: words,
            });
        }
    }
    let keep = out.len().saturating_sub(limit);
    out.split_off(keep)
}

/// `address` as `module+rva`, with no lookups that allocate more than the
/// one string.
///
/// This is what a crash report may print: it runs on the faulting thread's
/// alternate signal stack, and a full `locate` (export table, `.pdata`,
/// demangler) is more allocation than that stack holds.
pub fn plain_location(address: usize) -> String {
    match crate::linux::seh::image_base(address) {
        Some(base) => {
            let name = crate::linux::seh::image_name(base).unwrap_or_default();
            format!("{name}+{:#x}", address - base)
        }
        None => format!("{address:#x}"),
    }
}

/// The traced calls still in the ring, oldest first, at most `limit`.
///
/// This is what turns a fault report from "it stopped in msvcp140" into "it
/// stopped 300 calls after the CRT's locale constructor, inside the allocator
/// that constructor called": the last few imports name the subsystem, and
/// naming the subsystem is what saves the disassembly.
pub fn recent(limit: usize) -> Vec<&'static str> {
    use std::sync::atomic::Ordering::Relaxed;
    let next = NEXT.load(Relaxed);
    if next == 0 || limit == 0 {
        return Vec::new();
    }
    let from = next.saturating_sub(TRACE_DEPTH);
    let mut out = Vec::with_capacity((next - from).min(limit));
    for i in from..next {
        let at = CALLS[i % TRACE_DEPTH].load(Relaxed);
        if at != 0 {
            // SAFETY: only `trace_enter` stores here, and each one is a leaked
            // `TraceSite` that lives for the process.
            out.push(unsafe { (*(at as *const TraceSite)).name });
        }
    }
    out.truncate(limit);
    out
}

/// Writes the recorded calls, oldest first.
///
/// The file is per process by default, because the way these runs happen is
/// several at once: a shared `target/calls.txt` meant the last writer won and
/// every other run's tail was gone. `VICTORY_TRACE_FILE` overrides it, which
/// is how the soak puts each run's trace beside its report.
pub fn write_trace() {
    let next = NEXT.load(std::sync::atomic::Ordering::Relaxed);
    if next == 0 {
        return;
    }
    use std::io::Write;
    let path = std::env::var_os("VICTORY_TRACE_FILE")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::PathBuf::from(format!("target/calls-{}.txt", std::process::id()))
        });
    let Ok(file) = std::fs::File::create(&path) else {
        return;
    };
    let mut f = std::io::BufWriter::with_capacity(64 * 1024, file);
    // Raw bytes, not `writeln!`: this is called from the crash dispatcher, on
    // the faulting thread's alternate stack, and 4096 formatted lines are
    // enough stack to kill the report that is writing them. `write_all` of the
    // name and a newline allocates nothing.
    let from = next.saturating_sub(TRACE_DEPTH);
    for i in from..next {
        let at = CALLS[i % TRACE_DEPTH].load(std::sync::atomic::Ordering::Relaxed);
        if at != 0 {
            // SAFETY: only `trace_enter` stores here, and each one is a leaked
            // `TraceSite` that lives for the process.
            let site = unsafe { &*(at as *const TraceSite) };
            let _ = f.write_all(site.name.as_bytes());
            let _ = f.write_all(b"\n");
        }
    }
}
