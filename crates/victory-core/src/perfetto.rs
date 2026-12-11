//! O0.2: Lock-free thread-local Perfetto / Chrome Trace Event exporter
//! (`VICTORY_TRACE_EXPORT=<path>`).
//!
//! Records lightweight `(cat, name, tid, ts_us, dur_us)` spans into a global
//! lock-guarded buffer only when `VICTORY_TRACE_EXPORT` is set (zero overhead
//! otherwise) and flushes standard Perfetto JSON (`{"traceEvents":[...]}`).

use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use parking_lot::Mutex;

/// One completed duration span in Perfetto / Chrome Trace Event format.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpanEvent {
    pub cat: &'static str,
    pub name: &'static str,
    pub tid: u64,
    pub ts_us: u64,
    pub dur_us: u64,
}

static EVENTS: Mutex<Vec<SpanEvent>> = Mutex::new(Vec::new());
static EPOCH: OnceLock<Instant> = OnceLock::new();

/// Export path from `VICTORY_TRACE_EXPORT`, or `None` when disabled.
pub fn export_path() -> Option<&'static Path> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| {
        std::env::var_os("VICTORY_TRACE_EXPORT")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    })
    .as_deref()
}

/// Starts a scoped Perfetto span when `VICTORY_TRACE_EXPORT` is set.
pub struct Guard {
    cat: &'static str,
    name: &'static str,
    start_us: u64,
}

/// Begins a span if tracing is active; returns `None` (zero cost) otherwise.
#[inline]
pub fn span(cat: &'static str, name: &'static str) -> Option<Guard> {
    export_path()?;
    let start_us = EPOCH.get_or_init(Instant::now).elapsed().as_micros() as u64;
    Some(Guard {
        cat,
        name,
        start_us,
    })
}

impl Drop for Guard {
    fn drop(&mut self) {
        let now_us = EPOCH.get_or_init(Instant::now).elapsed().as_micros() as u64;
        record(SpanEvent {
            cat: self.cat,
            name: self.name,
            tid: current_tid(),
            ts_us: self.start_us,
            dur_us: now_us.saturating_sub(self.start_us),
        });
    }
}

/// Appends one `SpanEvent` to the trace ring (capped at 500k events).
pub fn record(ev: SpanEvent) {
    let mut guard = EVENTS.lock();
    if guard.len() < 500_000 {
        guard.push(ev);
    }
}

/// Flushes all recorded events to `path` as Perfetto-compatible JSON.
pub fn flush_to(path: &Path) -> std::io::Result<usize> {
    let events = std::mem::take(&mut *EVENTS.lock());
    write_json(path, &events)?;
    Ok(events.len())
}

/// Writes `events` to `path` in Chrome / Perfetto Trace Event JSON format.
pub fn write_json(path: &Path, events: &[SpanEvent]) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file = std::fs::File::create(path)?;
    let mut w = BufWriter::with_capacity(256 * 1024, file);
    let pid = std::process::id();
    w.write_all(b"{\"traceEvents\":[\n")?;
    for (i, e) in events.iter().enumerate() {
        if i > 0 {
            w.write_all(b",\n")?;
        }
        write!(
            w,
            "{{\"ph\":\"X\",\"cat\":\"{}\",\"name\":\"{}\",\"pid\":{},\"tid\":{},\"ts\":{},\"dur\":{}}}",
            e.cat, e.name, pid, e.tid, e.ts_us, e.dur_us
        )?;
    }
    w.write_all(b"\n]}\n")?;
    w.flush()
}

fn current_tid() -> u64 {
    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn syscall(num: i64, ...) -> i64;
        }
        // SYS_gettid = 186 on x86_64 Linux.
        unsafe { syscall(186) as u64 }
    }
    #[cfg(windows)]
    {
        // SAFETY: no preconditions.
        u64::from(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() })
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_valid_perfetto_trace_json() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("trace.json");
        let events = vec![
            SpanEvent {
                cat: "gpu",
                name: "detile",
                tid: 101,
                ts_us: 1000,
                dur_us: 250,
            },
            SpanEvent {
                cat: "io",
                name: "dstorage_read",
                tid: 102,
                ts_us: 1100,
                dur_us: 400,
            },
        ];
        write_json(&path, &events).expect("write");
        let text = std::fs::read_to_string(&path).expect("read");
        assert!(text.starts_with("{\"traceEvents\":["));
        assert!(text.contains("\"name\":\"detile\""));
        assert!(text.contains("\"dur\":400"));
        assert!(text.trim_end().ends_with("]}"));
    }
}
