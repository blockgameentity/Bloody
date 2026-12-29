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
    /// Precomputed argument-preview strategy so `trace_enter` does no string matching.
    pub preview: crate::trace_args::PreviewKind,
    /// Whether a call goes into the call ring (an import bound only for the critical-path recorder does not: the
    /// ring is one counter every guest core would bounce).
    pub ring: bool,
    /// The critical-path recorder's family of this import (`critpath::hle_family`), 0 = not recorded.
    pub crit_family: u16,
    /// An import that can block: its calls read the scheduler accounting at both ends.
    pub crit_exact: bool,
    /// A yield import (`Sleep`, `SwitchToThread`): its calls are also fed to the spin recorder / park (`critpath::spin_call`).
    pub spin: crate::trace_crit::SpinImport,
    /// A yield import whose yields stay out of the call ring (`trace_quiet`).
    pub(crate) quiet: crate::trace_crit::SpinImport,
}

impl TraceSite {
    pub fn new(name: &'static str, target: usize) -> Self {
        Self {
            name,
            target,
            preview: crate::trace_args::kind_of(name),
            ring: true,
            crit_family: 0,
            crit_exact: false,
            spin: crate::trace_crit::SpinImport::None,
            quiet: crate::trace_crit::SpinImport::None,
        }
    }

    /// Feeds this import's calls to the spin recorder when it is a yield (`Sleep`, `SwitchToThread`).
    pub fn watch_spins(&mut self) {
        self.spin = crate::trace_crit::SpinImport::of(self.name);
    }

    /// Records this import's calls in the critical-path trace (`VICTORY_CRIT_PATH`). Call it at bind time: it names the
    /// family, which allocates.
    pub fn record_for_critpath(&mut self) {
        let family: &'static str = Box::leak(format!("hle.{}", self.name).into_boxed_str());
        self.crit_family = victory_core::critpath::hle_family(family);
        self.crit_exact = crate::trace_crit::can_block(self.name);
    }
}

/// The calls made so far, as a fixed ring: written out at exit.
///
/// Recorded through a lock-free index rather than a file handle: the earlier
/// version opened and closed the trace file per call and took a mutex each
/// time, which was slow enough to move the boot onto a different path than
/// the untraced one. A trace that changes what it observes is not a trace.
/// One ring entry packed into a single 64-byte cache line so a traced call
/// touches one cache line instead of five separate arrays (which also falsely
/// shared neighboring slots across threads).
#[repr(C, align(64))]
struct TraceSlot {
    site: std::sync::atomic::AtomicUsize,
    caller: std::sync::atomic::AtomicU64,
    args: [std::sync::atomic::AtomicU64; 4],
    retval: std::sync::atomic::AtomicU64,
    has_ret: std::sync::atomic::AtomicBool,
}

impl TraceSlot {
    const fn new() -> Self {
        Self {
            site: std::sync::atomic::AtomicUsize::new(0),
            caller: std::sync::atomic::AtomicU64::new(0),
            args: [const { std::sync::atomic::AtomicU64::new(0) }; 4],
            retval: std::sync::atomic::AtomicU64::new(0),
            has_ret: std::sync::atomic::AtomicBool::new(false),
        }
    }
}

const _: () = assert!(std::mem::size_of::<TraceSlot>() == 64);
const _: () = assert!(TRACE_DEPTH.is_power_of_two());

static SLOTS: [TraceSlot; TRACE_DEPTH] = [const { TraceSlot::new() }; TRACE_DEPTH];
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
#[inline]
fn enabled() -> bool {
    ON.load(std::sync::atomic::Ordering::Relaxed) == 1
        && !REPORTING.load(std::sync::atomic::Ordering::Relaxed)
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

/// `RetEntry::at` of a call that is not in the call ring.
const NO_SLOT: usize = usize::MAX;

/// One call in flight on a thread: where it returns to, its ring slot, and what the critical-path recorder read at
/// its start.
#[derive(Clone, Copy)]
struct RetEntry {
    orig_ret: u64,
    at: usize,
    family: u16,
    begin: victory_core::critpath::HleBegin,
}

impl RetEntry {
    const EMPTY: RetEntry = RetEntry { orig_ret: 0, at: 0, family: 0, begin: victory_core::critpath::HleBegin { ns: 0, cpu: 0, delay: 0, sched: false } };
}

/// Fixed-capacity `Copy` per-thread return stack (zero heap allocation, zero destructor).
#[derive(Clone, Copy)]
struct RetStack {
    depth: usize,
    entries: [RetEntry; 64],
}

impl RetStack {
    const fn new() -> Self {
        Self {
            depth: 0,
            entries: [RetEntry::EMPTY; 64],
        }
    }
}

thread_local! {
    static RET_STACK: std::cell::UnsafeCell<RetStack> = const { std::cell::UnsafeCell::new(RetStack::new()) };
}

/// Records one traced call and optionally returns the address of `victory_trace_ret`
/// to capture the return value without shifting the Win64 stack frame.
///
/// `guest_rdi` / `guest_rsi` are the title's own registers at the call (the stub passes them on the stack).
///
/// A call is also a span of the critical-path trace (`VICTORY_CRIT_PATH`, `victory_core::critpath::hle_begin`) when its
/// site has a family: the begin is kept in the thread's return stack and the span is written when it returns.
pub extern "C" fn trace_enter(
    site: &'static TraceSite,
    a: u64,
    b: u64,
    c: u64,
    d: u64,
    orig_ret: u64,
    guest_rdi: u64,
    guest_rsi: u64,
) -> u64 {
    let ring = site.ring && !site.quiet.is_yield(a) && enabled();
    let crit = if site.crit_family != 0 {
        victory_core::critpath::hle_begin(site.crit_exact)
    } else {
        victory_core::critpath::HleBegin::default()
    };
    // A `Sleep(0)` loop on a counter keeps its address and target in `rdi` / `rsi` (callee-saved): the spin recorder and park.
    if site.spin.is_yield(a) {
        victory_core::critpath::spin_call(crit.ns, orig_ret, guest_rdi, guest_rsi);
    }
    if !ring && crit.ns == 0 {
        return orig_ret;
    }
    let at = if ring {
        let slot = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let at = slot & (TRACE_DEPTH - 1);
        let entry = &SLOTS[at];
        entry.has_ret.store(false, std::sync::atomic::Ordering::Relaxed);
        entry.site.store(
            site as *const TraceSite as usize,
            std::sync::atomic::Ordering::Relaxed,
        );
        entry.caller.store(orig_ret, std::sync::atomic::Ordering::Relaxed);
        entry.args[0].store(a, std::sync::atomic::Ordering::Relaxed);
        entry.args[1].store(b, std::sync::atomic::Ordering::Relaxed);
        entry.args[2].store(c, std::sync::atomic::Ordering::Relaxed);
        entry.args[3].store(d, std::sync::atomic::Ordering::Relaxed);
        if site.preview != crate::trace_args::PreviewKind::None {
            crate::trace_args::capture(at, site.preview, a, b, c);
        }
        at
    } else {
        NO_SLOT
    };
    #[cfg(not(all(target_arch = "x86_64", not(target_os = "windows"))))]
    let _ = at;
    #[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
    {
        let pushed = RET_STACK.with(|cell| {
            // SAFETY: thread-local, accessed only inside non-reentrant `trace_enter`/`trace_leave`.
            let st = unsafe { &mut *cell.get() };
            if st.depth < st.entries.len() {
                st.entries[st.depth] = RetEntry { orig_ret, at, family: site.crit_family, begin: crit };
                st.depth += 1;
                true
            } else {
                false
            }
        });
        if pushed {
            return crate::thunks::trace_ret_addr();
        }
    }
    orig_ret
}

/// Called by `victory_trace_ret` when a traced HLE import returns; stores `ret`
/// into the ring slot and returns the caller's original return address.
pub extern "C" fn trace_leave(ret: u64) -> u64 {
    RET_STACK.with(|cell| {
        // SAFETY: thread-local, accessed only inside non-reentrant `trace_enter`/`trace_leave`.
        let st = unsafe { &mut *cell.get() };
        if st.depth == 0 {
            return 0;
        }
        st.depth -= 1;
        let e = st.entries[st.depth];
        if e.at != NO_SLOT {
            let entry = &SLOTS[e.at];
            entry.retval.store(ret, std::sync::atomic::Ordering::Relaxed);
            entry.has_ret.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if e.begin.ns != 0 {
            victory_core::critpath::hle_end(e.family, e.begin, e.orig_ret);
        }
        e.orig_ret
    })
}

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

/// A traced call: its name, caller return address, arguments, and optional return value.
pub struct Traced {
    /// `dll!symbol`.
    pub name: &'static str,
    /// Where the call came from, as a raw return address, or 0 when unavailable.
    pub caller: u64,
    /// The four argument words, in the title's own order.
    pub arguments: [u64; 4],
    /// Return value (`rax`), or `None` if the call had not returned yet.
    pub ret: Option<u64>,
}

/// The last `limit` calls with everything known about each, oldest first.
pub fn recent_full(limit: usize) -> Vec<Traced> {
    use std::sync::atomic::Ordering::Relaxed;
    let next = NEXT.load(Relaxed);
    if next == 0 || limit == 0 {
        return Vec::new();
    }
    let from = next.saturating_sub(TRACE_DEPTH);
    let mut out = Vec::new();
    for i in from..next {
        let entry = &SLOTS[i & (TRACE_DEPTH - 1)];
        let site = entry.site.load(Relaxed);
        if site != 0 {
            let words = [
                entry.args[0].load(Relaxed),
                entry.args[1].load(Relaxed),
                entry.args[2].load(Relaxed),
                entry.args[3].load(Relaxed),
            ];
            let caller = entry.caller.load(Relaxed);
            let ret = entry.has_ret.load(Relaxed).then(|| entry.retval.load(Relaxed));
            // SAFETY: only `trace_enter` stores here, and each site is a leaked `TraceSite`.
            out.push(Traced {
                name: unsafe { (*(site as *const TraceSite)).name },
                caller,
                arguments: words,
                ret,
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
#[cfg(target_os = "linux")]
pub fn plain_location(address: usize) -> String {
    match crate::linux::seh::image_base(address) {
        Some(base) => {
            let name = crate::linux::seh::image_name(base).unwrap_or_default();
            format!("{name}+{:#x}", address - base)
        }
        None => format!("{address:#x}"),
    }
}

/// `address` as `module+rva`: the Windows half. A prepared image is a real
/// module there, so the loader's own tables name it; the only allocation is
/// the returned string (the file name is read into a stack buffer).
#[cfg(windows)]
pub fn plain_location(address: usize) -> String {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW,
    };
    let mut module = std::ptr::null_mut();
    // SAFETY: `address` is only compared against loaded modules' ranges;
    // `module` is a valid out slot.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as *const u16,
            &mut module,
        )
    };
    if found == 0 || module.is_null() {
        return format!("{address:#x}");
    }
    let mut path = [0u16; 260];
    // SAFETY: the buffer is `path.len()` wide characters.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
    let len = len.min(path.len());
    let full = String::from_utf16_lossy(&path[..len]);
    let name = full.rsplit(['\\', '/']).next().unwrap_or(&full);
    format!("{name}+{:#x}", address - module as usize)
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
        let at = SLOTS[i & (TRACE_DEPTH - 1)].site.load(Relaxed);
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
        let idx = i & (TRACE_DEPTH - 1);
        let entry = &SLOTS[idx];
        let at = entry.site.load(std::sync::atomic::Ordering::Relaxed);
        if at != 0 {
            // SAFETY: only `trace_enter` stores here, and each one is a leaked
            // `TraceSite` that lives for the process.
            let site = unsafe { &*(at as *const TraceSite) };
            let _ = f.write_all(site.name.as_bytes());
            let mut preview = [0u8; crate::trace_args::PREVIEW_CAP];
            // A slot keeps the preview of its last user that captured one.
            let plen = if site.preview == crate::trace_args::PreviewKind::None { 0 } else { crate::trace_args::copy_preview(idx, &mut preview) };
            if plen > 0 {
                let _ = f.write_all(b"(\"");
                let _ = f.write_all(&preview[..plen]);
                let _ = f.write_all(b"\")");
            }
            if entry.has_ret.load(std::sync::atomic::Ordering::Relaxed) {
                let mut hex = [0u8; 22];
                let slice = fmt_ret_hex(
                    entry.retval.load(std::sync::atomic::Ordering::Relaxed),
                    &mut hex,
                );
                let _ = f.write_all(slice);
            }
            let _ = f.write_all(b"\n");
        }
    }
}

/// Zero-allocation formatter for ` -> 0x...` on the alternate signal stack.
fn fmt_ret_hex(mut val: u64, buf: &mut [u8; 22]) -> &[u8] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    buf[0..6].copy_from_slice(b" -> 0x");
    let mut digits = [0u8; 16];
    let mut n = 0usize;
    loop {
        digits[n] = HEX[(val & 0xf) as usize];
        n += 1;
        val >>= 4;
        if val == 0 {
            break;
        }
    }
    for i in 0..n {
        buf[6 + i] = digits[n - 1 - i];
    }
    &buf[..6 + n]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_slot_records_caller_args_and_ret() {
        ON.store(1, std::sync::atomic::Ordering::Relaxed);
        let site: &'static TraceSite = Box::leak(Box::new(TraceSite::new("probe.dll!SlotTest", 0)));
        let orig_ret = 0x1400_1234_u64;
        let _ = trace_enter(site, 11, 22, 33, 44, orig_ret, 0, 0);
        #[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
        let returned_to = trace_leave(0xdead_beef);
        #[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
        assert_eq!(returned_to, orig_ret);

        let full = recent_full(TRACE_DEPTH);
        let entry = full.iter().rev().find(|e| e.name == "probe.dll!SlotTest").expect("slot recorded");
        assert_eq!(entry.caller, orig_ret);
        assert_eq!(entry.arguments, [11, 22, 33, 44]);
        #[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
        assert_eq!(entry.ret, Some(0xdead_beef));
    }
}
