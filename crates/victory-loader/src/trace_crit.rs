//! Which HLE imports the critical-path recorder (`VICTORY_CRIT_PATH`, `victory_core::critpath`) reads the scheduler
//! accounting around, and how the loader names the images its call sites are offsets in.

/// Whether a call of `dll!symbol` can block outside the waits the recorder already sees (`WaitForSingleObject`,
/// `Sleep`, condition variables): file, memory-mapping, handle, thread, module and Xbox / D3D runtime calls. Their
/// calls are recorded one by one with a scheduler reading at both ends, so each splits into running / runnable /
/// blocked. Everything else (heap, CRT, locks, clocks, TLS) is summed per import and call site: a lock acquire that
/// blocked is long, and a long call is a span of its own.
pub fn can_block(name: &str) -> bool {
    const PREFIXES: [&str; 40] = [
        "CreateFile", "ReadFile", "WriteFile", "SetFilePointer", "GetFileSize", "GetFileAttributes", "GetFileInformation",
        "FindFirstFile", "FindNextFile", "FindClose", "GetOverlapped", "DeviceIoControl", "FlushFileBuffers", "SetEndOfFile",
        "CloseHandle", "DuplicateHandle", "CreateEvent", "CreateSemaphore", "CreateMutex", "CreateThread", "CreateWaitable",
        "CreateFileMapping", "MapViewOfFile", "UnmapViewOfFile", "Virtual", "LoadLibrary", "FreeLibrary", "SwitchToThread",
        "WaitOnAddress", "NtYield", "NtRead", "NtWrite", "NtCreate", "NtMap", "NtUnmap", "NtQuery", "D3D12", "DXGI", "XMem",
        "OutputDebugString",
    ];
    let symbol = name.rsplit('!').next().unwrap_or(name);
    PREFIXES.iter().any(|p| symbol.starts_with(p)) || is_gdk_call(symbol)
}

/// `XAsyncGetStatus`, `XTaskQueueDispatch`, `XUserAddAsync`, ...: the Xbox runtime's `X` + capital names.
fn is_gdk_call(symbol: &str) -> bool {
    let mut c = symbol.chars();
    c.next() == Some('X') && c.next().is_some_and(|c| c.is_ascii_uppercase())
}

/// The imports a title spins on: a loop that re-reads a counter and yields (`Sleep(0)`, `SwitchToThread`) until it reaches a
/// target. The call's caller keeps the counter's address and the target in callee-saved registers, which the trampoline
/// passes to `victory_core::critpath::spin_call`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpinImport {
    None,
    /// `Sleep` / `SleepEx`: a yield only for a 0 argument.
    Sleep,
    /// `SwitchToThread`: always a yield.
    Yield,
}

impl SpinImport {
    /// The kind of `dll!symbol`.
    pub fn of(name: &str) -> SpinImport {
        match name.rsplit('!').next().unwrap_or(name) {
            "Sleep" | "SleepEx" => SpinImport::Sleep,
            "SwitchToThread" => SpinImport::Yield,
            _ => SpinImport::None,
        }
    }

    /// Whether a call with first argument `rcx` is a yield.
    #[inline]
    pub fn is_yield(self, rcx: u64) -> bool {
        match self {
            SpinImport::None => false,
            SpinImport::Sleep => rcx as u32 == 0,
            SpinImport::Yield => true,
        }
    }
}

/// The file name of an image path, for the trace's image table.
#[cfg_attr(target_os = "windows", allow(dead_code))]
pub fn image_file_name(path: &std::path::Path) -> String {
    path.file_name().and_then(|n| n.to_str()).unwrap_or("image").to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_blocking_capable_imports_are_the_file_memory_handle_and_runtime_ones() {
        for yes in ["kernel32.dll!ReadFile", "api-ms-win-core-file-l1-1-0.dll!CreateFileW", "kernel32.dll!VirtualAlloc", "xgameruntime.dll!XAsyncGetStatus", "x.dll!XMemVirtualAlloc", "d3d12.dll!D3D12CreateDevice", "kernel32.dll!SwitchToThread"] {
            assert!(can_block(yes), "{yes}");
        }
        for no in ["kernel32.dll!HeapAlloc", "kernel32.dll!EnterCriticalSection", "ucrt.dll!malloc", "kernel32.dll!QueryPerformanceCounter", "kernel32.dll!Xylophone", "kernel32.dll!TlsGetValue"] {
            assert!(!can_block(no), "{no}");
        }
    }
}

#[cfg(all(test, target_arch = "x86_64", not(target_os = "windows")))]
mod stub_tests {
    use crate::thunks::{ThunkBlock, TraceSite};
    use victory_core::critpath::{self, event::{Kind, span_flags, unpack_site}, file};

    extern "win64" fn work(a: u64, b: u64) -> u64 {
        a * 10 + b
    }

    /// A stub bound for the recorder alone (no call ring) leaves its calls in the trace as HLE spans carrying the
    /// import's family and the title call site, and does not touch what the call returns. One process per test
    /// (nextest): the recorder is switched on through the environment before its first use.
    #[test]
    fn a_stub_bound_for_the_recorder_records_the_call_with_its_site_and_not_in_the_ring() {
        let path = std::env::temp_dir().join(format!("trace-crit-{}.bin", std::process::id()));
        // SAFETY: first thing in a single-threaded test process, before any thread reads the environment.
        unsafe { std::env::set_var("VICTORY_CRIT_PATH", &path) };
        assert_eq!(critpath::hle_mode(), critpath::HleMode::All);
        // The test binary's own code stands in for the title's image: the caller's return address is in it.
        let here = a_stub_bound_for_the_recorder_records_the_call_with_its_site_and_not_in_the_ring as *const () as usize;
        let base = (here & !0xf_ffff) as u64;
        critpath::register_image(base, 0x40_0000, "test-image");
        let mut site = TraceSite::new("probe.dll!Work", work as *const () as usize);
        site.ring = false;
        site.record_for_critpath();
        assert_ne!(site.crit_family, 0);
        assert!(!site.crit_exact);
        let site: &'static TraceSite = Box::leak(Box::new(site));
        let mut block = ThunkBlock::new_for_trace(1).unwrap();
        let at = block.emit_trace(site).unwrap();
        block.seal().unwrap();
        // SAFETY: the sealed block's stub, whose target is `work` with this signature.
        let call: extern "win64" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(at) };
        for i in 0..3 {
            assert_eq!(call(i, 7), i * 10 + 7);
        }
        critpath::list_closed();
        critpath::flush();
        let trace = file::parse(&std::fs::read(&path).unwrap()).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(trace.images.first().map(|i| i.name.as_str()), Some("test-image"));
        let calls: Vec<_> = trace.threads.iter().flat_map(|t| &t.events).filter(|e| e.kind() == Some(Kind::Span) && e.flags & span_flags::HLE != 0).collect();
        assert_eq!(calls.iter().map(|e| e.c).sum::<u64>(), 3, "{calls:?}");
        assert_eq!(trace.family_name(calls[0].b as u16), "hle.probe.dll!Work");
        let (image, offset) = unpack_site(calls[0].x);
        assert_eq!(image, 0);
        assert!(u64::from(offset) < 0x40_0000 && offset != 0, "the caller is in the stand-in image: {offset:#x}");
        assert!(crate::trace::recent(8).is_empty(), "the call ring never saw it");
    }

    /// Calls the stub as the title would: Win64, `rcx` the first argument, with its own `rdi` and `rsi` live.
    #[inline(never)]
    fn call_with_registers(stub: usize, rcx: u64, rdi: u64, rsi: u64) {
        // SAFETY: `stub` is a sealed trampoline to a Win64 function; the stack is aligned and has the shadow space.
        unsafe {
            std::arch::asm!(
                "mov r12, rsp", "and rsp, -16", "sub rsp, 32", "call {s}", "mov rsp, r12",
                s = in(reg) stub, in("rcx") rcx, in("rdi") rdi, in("rsi") rsi, out("r12") _,
                clobber_abi("win64"),
            );
        }
    }

    /// A `Sleep(0)` through the stub reaches the spin recorder with the title's `rdi` / `rsi` (a fence wait's counter
    /// address and target), a `Sleep(5)` does not, and the stub preserves both registers.
    #[test]
    fn a_sleep_stub_hands_the_callers_rdi_and_rsi_to_the_spin_recorder() {
        let path = std::env::temp_dir().join(format!("trace-spin-{}.bin", std::process::id()));
        // SAFETY: first thing in a single-threaded test process, before any thread reads the environment.
        unsafe { std::env::set_var("VICTORY_CRIT_PATH", &path) };
        assert_eq!(critpath::hle_mode(), critpath::HleMode::All);
        // The machine may deschedule the test between two calls.
        critpath::set_spin_gap_ns(60_000_000_000);
        let mut site = TraceSite::new("kernel32.dll!Sleep", work as *const () as usize);
        site.ring = false;
        site.record_for_critpath();
        site.watch_spins();
        assert_eq!(site.spin, super::SpinImport::Sleep);
        let site: &'static TraceSite = Box::leak(Box::new(site));
        let mut block = ThunkBlock::new_for_trace(1).unwrap();
        let at = block.emit_trace(site).unwrap();
        block.seal().unwrap();
        for _ in 0..6 {
            call_with_registers(at, 0, 0x7f00_1000, 41);
        }
        call_with_registers(at, 5, 0x7f00_1000, 41);
        for _ in 0..3 {
            call_with_registers(at, 0, 0x7f00_2000, 42);
        }
        critpath::list_closed();
        critpath::flush();
        let trace = file::parse(&std::fs::read(&path).unwrap()).unwrap();
        let _ = std::fs::remove_file(&path);
        let spins: Vec<(u64, u64, u64)> = trace.threads.iter().flat_map(|t| &t.events).filter(|e| e.kind() == Some(Kind::Spin)).map(|e| (e.b, e.c, e.d)).collect();
        assert_eq!(spins, vec![(0x7f00_1000, 41, 6), (0x7f00_2000, 42, 3)]);
    }
}

#[cfg(all(test, target_arch = "x86_64", not(target_os = "windows")))]
mod cost {
    use crate::thunks::{ThunkBlock, TraceSite};
    use std::hint::black_box;
    use std::time::Instant;
    use victory_core::critpath;

    extern "win64" fn work(a: u64, b: u64) -> u64 {
        a.wrapping_mul(10).wrapping_add(b)
    }

    fn per_call(label: &str, f: extern "win64" fn(u64, u64) -> u64) {
        const N: u64 = 1_000_000;
        for i in 0..N / 10 {
            black_box(f(black_box(i), 7));
        }
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = Instant::now();
            for i in 0..N {
                black_box(f(black_box(i), 7));
            }
            best = best.min(t.elapsed().as_nanos() as f64 / N as f64);
        }
        println!("{label:<52} {best:7.1} ns/call");
    }

    fn stub(site: TraceSite) -> extern "win64" fn(u64, u64) -> u64 {
        let site: &'static TraceSite = Box::leak(Box::new(site));
        let mut block = ThunkBlock::new_for_trace(1).unwrap();
        let at = block.emit_trace(site).unwrap();
        block.seal().unwrap();
        // SAFETY: the sealed block's stub, whose target is `work` with this signature.
        unsafe { std::mem::transmute(at) }
    }

    /// What one import call costs through the trampoline, on and off: `cargo nextest run -p victory-loader
    /// trampoline_cost --run-ignored only --no-capture`. One process: the recorder is switched on through the
    /// environment first, so the rows without a family show the trampoline alone (its spill and return trampoline).
    #[test]
    #[ignore = "a measurement"]
    fn trampoline_cost() {
        let path = std::env::temp_dir().join(format!("trace-crit-cost-{}.bin", std::process::id()));
        // SAFETY: first thing in a single-threaded test process, before any thread reads the environment.
        unsafe { std::env::set_var("VICTORY_CRIT_PATH", &path) };
        assert_eq!(critpath::hle_mode(), critpath::HleMode::All);
        per_call("direct call (no stub)", work);
        let mut site = TraceSite::new("probe.dll!A", work as *const () as usize);
        site.ring = false;
        per_call("stub, no ring, no family (trace_enter returns)", stub(site));
        let mut site = TraceSite::new("probe.dll!B", work as *const () as usize);
        site.ring = false;
        site.record_for_critpath();
        per_call("stub, recorder, aggregated call", stub(site));
        let mut site = TraceSite::new("probe.dll!ReadFile", work as *const () as usize);
        site.ring = false;
        site.record_for_critpath();
        assert!(site.crit_exact);
        per_call("stub, recorder, exact call (2 schedstat reads)", stub(site));
        // A yield import with no family: only the spin run (one `spin_call` per call, never written: a run of one site).
        let mut site = TraceSite::new("probe.dll!SwitchToThread", work as *const () as usize);
        site.ring = false;
        site.watch_spins();
        per_call("stub, spin run only (a yield from one site)", stub(site));
        let _ = std::fs::remove_file(&path);
    }
}
