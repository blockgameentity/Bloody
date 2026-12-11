//! Live `/proc` inspection and stall stack capture for child processes.

use std::collections::VecDeque;
use std::sync::Arc;
#[cfg(not(windows))]
use std::time::{Duration, Instant};

use parking_lot::Mutex;

/// O0.3: Kernel memory and scheduler counters sampled from `/proc/<pid>/status`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(windows, allow(dead_code))]
pub(crate) struct KernelStatus {
    pub vm_pte_kib: u64,
    pub vm_pmd_kib: u64,
    pub vm_swap_kib: u64,
    pub anon_huge_pages_kib: u64,
    pub voluntary_ctxt_switches: u64,
    pub nonvoluntary_ctxt_switches: u64,
}

#[cfg_attr(windows, allow(dead_code))]
impl KernelStatus {
    /// Parses `/proc/<pid>/status` text into `KernelStatus`.
    pub(crate) fn parse(text: &str) -> Self {
        let mut out = Self::default();
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            let Some(key) = parts.next() else { continue };
            let Some(val) = parts.next().and_then(|v| v.parse::<u64>().ok()) else {
                continue;
            };
            match key {
                "VmPTE:" => out.vm_pte_kib = val,
                "VmPMD:" => out.vm_pmd_kib = val,
                "VmSwap:" => out.vm_swap_kib = val,
                "AnonHugePages:" => out.anon_huge_pages_kib = val,
                "voluntary_ctxt_switches:" => out.voluntary_ctxt_switches = val,
                "nonvoluntary_ctxt_switches:" => out.nonvoluntary_ctxt_switches = val,
                _ => {}
            }
        }
        out
    }

    /// Reads `/proc/<pid>/status` for `pid`.
    pub(crate) fn of(pid: u32) -> Self {
        std::fs::read_to_string(format!("/proc/{pid}/status"))
            .map(|t| Self::parse(&t))
            .unwrap_or_default()
    }
}

/// Resident set size of `pid`, in bytes, or 0 where the host does not say.
///
/// Windows: the working set (`K32GetProcessMemoryInfo`).
pub(crate) fn resident_of(pid: u32) -> u64 {
    #[cfg(windows)]
    return crate::winhost::proc::open(pid)
        .and_then(|p| crate::winhost::proc::mem_info(&p))
        .map_or(0, |m| m.working_set);
    #[cfg(not(windows))]
    resident_of_linux(pid)
}

#[cfg(not(windows))]
fn resident_of_linux(pid: u32) -> u64 {
    let Ok(status) = std::fs::read_to_string(format!("/proc/{pid}/status")) else {
        return 0;
    };
    parse_status_kb(&status, "VmRSS:")
        .map(|kib| kib * 1024)
        .unwrap_or(0)
}

/// Proportional set size of `pid`, in bytes, from `/proc/<pid>/smaps_rollup`.
///
/// Counts private pages in full and splits shared pages (such as `MAP_SHARED`
/// `victory-xmem` mappings) by the number of processes mapping them, falling
/// back to [`resident_of`] when `smaps_rollup` is unreadable or returns 0.
///
/// Windows: the proportional working set (`winhost::proc::proportional_ws`), which is not PSS
/// (`winhost::MEMORY_NOTE` says how); falls back to the working set when unreadable.
pub(crate) fn pss_of(pid: u32) -> u64 {
    #[cfg(windows)]
    return crate::winhost::proc::open(pid)
        .and_then(|p| crate::winhost::proc::proportional_working_set(&p))
        .unwrap_or_else(|| resident_of(pid));
    #[cfg(not(windows))]
    pss_of_linux(pid)
}

#[cfg(not(windows))]
fn pss_of_linux(pid: u32) -> u64 {
    let Ok(rollup) = std::fs::read_to_string(format!("/proc/{pid}/smaps_rollup")) else {
        return resident_of(pid);
    };
    let pss = parse_status_kb(&rollup, "Pss:")
        .map(|kib| kib * 1024)
        .unwrap_or(0);
    if pss > 0 { pss } else { resident_of(pid) }
}

#[cfg(not(windows))]
fn parse_status_kb(text: &str, field: &str) -> Option<u64> {
    text.lines()
        .find(|l| l.starts_with(field))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|kib| kib.parse::<u64>().ok())
}

/// Where `pid`'s main thread is waiting, as `/proc/<pid>/wchan` names it.
pub(crate) fn wchan_of(pid: u32) -> String {
    std::fs::read_to_string(format!("/proc/{pid}/wchan"))
        .map(|text| text.trim().to_owned())
        .unwrap_or_default()
}

/// Every waiting thread's state, wait channel, and blocked syscall, sorted.
pub(crate) fn threads_of(pid: u32) -> Vec<String> {
    let Ok(tasks) = std::fs::read_dir(format!("/proc/{pid}/task")) else {
        return Vec::new();
    };
    let mut out: Vec<String> = Vec::new();
    for task in tasks.flatten() {
        let tid = task.file_name().to_string_lossy().into_owned();
        let channel = std::fs::read_to_string(format!("/proc/{pid}/task/{tid}/wchan"))
            .map(|text| text.trim().to_owned())
            .unwrap_or_default();
        if channel.is_empty() || channel == "0" {
            continue;
        }
        let name = std::fs::read_to_string(format!("/proc/{pid}/task/{tid}/comm"))
            .map(|text| text.trim().to_owned())
            .unwrap_or_else(|_| tid.clone());
        let syscall = std::fs::read_to_string(format!("/proc/{pid}/task/{tid}/syscall"))
            .map(|text| text.trim().to_owned())
            .unwrap_or_default();
        let state = std::fs::read_to_string(format!("/proc/{pid}/task/{tid}/stat"))
            .ok()
            .and_then(|text| {
                let close = text.rfind(')')?;
                text[close + 1..]
                    .split_whitespace()
                    .next()
                    .map(str::to_owned)
            })
            .unwrap_or_default();
        if syscall == "running" || syscall.is_empty() {
            out.push(format!("{name} {state} {channel}"));
        } else {
            out.push(format!("{name} {state} {channel} [{syscall}]"));
        }
    }
    out.sort();
    out
}

/// Keeps `/proc/<pid>/mem` open across polls so `--watch` does not reopen it every 5 ms.
///
/// Windows: `ReadProcessMemory` on a handle opened once.
pub(crate) struct MemReader {
    pid: u32,
    #[cfg(unix)]
    file: Option<std::fs::File>,
    #[cfg(windows)]
    mem: Option<crate::winhost::proc::ProcMem>,
}

impl MemReader {
    pub(crate) fn new(pid: u32) -> Self {
        Self {
            pid,
            #[cfg(unix)]
            file: None,
            #[cfg(windows)]
            mem: None,
        }
    }

    pub(crate) fn read_word(&mut self, address: u64) -> Option<u64> {
        #[cfg(windows)]
        {
            use crate::ptrace_frames::ReadMem;
            if self.mem.is_none() {
                self.mem = crate::winhost::proc::ProcMem::open(self.pid);
            }
            let mut word = [0u8; 8];
            return (self.mem.as_ref()?.read_at(&mut word, address).ok()? == 8).then(|| u64::from_le_bytes(word));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            if self.file.is_none() {
                self.file = std::fs::File::open(format!("/proc/{}/mem", self.pid)).ok();
            }
            let file = self.file.as_ref()?;
            let mut word = [0u8; 8];
            if file.read_exact_at(&mut word, address).is_ok() {
                return Some(u64::from_le_bytes(word));
            }
            None
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = address;
            None
        }
    }
}

/// Whether `address` is mapped in `pid`'s address space, and with what permissions.
/// Windows: `VirtualQueryEx` (`base-end protect=.. image|mapped|private commit|reserve`).
pub(crate) fn mapping_of(pid: u32, address: u64) -> Option<String> {
    #[cfg(windows)]
    return crate::winhost::proc::mapping_of(&crate::winhost::proc::open(pid)?, address);
    #[cfg(not(windows))]
    mapping_of_linux(pid, address)
}

#[cfg(not(windows))]
fn mapping_of_linux(pid: u32, address: u64) -> Option<String> {
    let maps = std::fs::read_to_string(format!("/proc/{pid}/maps")).ok()?;
    for line in maps.lines() {
        let Some((range, rest)) = line.split_once(' ') else {
            continue;
        };
        let Some((lo, hi)) = range.split_once('-') else {
            continue;
        };
        let (Ok(lo), Ok(hi)) = (u64::from_str_radix(lo, 16), u64::from_str_radix(hi, 16)) else {
            continue;
        };
        if address >= lo && address < hi {
            return Some(format!("{range} {}", rest.trim()));
        }
    }
    None
}

/// How long to wait for the child's own all-threads stack dump.
#[cfg(not(windows))]
const STACK_DUMP_WAIT: Duration = Duration::from_secs(8);

/// Captures thread stacks from a stalled child before `SIGKILL`.
///
/// 1. Samples GP registers via parent-side `ptrace` first (non-destructive,
///    works even on binaries that have no `SIGUSR2` handler).
/// 2. Sends `SIGUSR2` so `victory-loader`'s in-process dumper prints `.pdata`/image
///    resolved stacks for every thread to stderr (captured into `tail`).
///    If `VIctory: stacks of` arrives, those richer symbolized stacks replace the
///    raw `ptrace` lines.
///
/// Windows: there is no in-process dumper to ask, so the host-side suspend and stack scan
/// (`winhost::stacks::stall_stacks`) is the whole answer.
#[cfg(windows)]
pub(crate) fn capture_stall_stacks(pid: u32, _tail: &Arc<Mutex<VecDeque<String>>>) -> Vec<String> {
    crate::winhost::stacks::stall_stacks(pid)
}

#[cfg(not(windows))]
pub(crate) fn capture_stall_stacks(pid: u32, tail: &Arc<Mutex<VecDeque<String>>>) -> Vec<String> {
    let ptrace_lines = ptrace_fallback_stacks(pid);
    let before_len = tail.lock().len();
    #[cfg(unix)]
    {
        // SAFETY: sending SIGUSR2 to our own live child process.
        unsafe {
            libc::kill(pid as i32, libc::SIGUSR2);
        }
    }
    // The child dumper signals each thread in turn and waits up to 200 ms for an
    // answer, so ~60 threads need seconds, not 350 ms; the loop ends as soon as
    // "stacks done" arrives.
    let deadline = Instant::now() + STACK_DUMP_WAIT;
    while Instant::now() < deadline {
        {
            let t = tail.lock();
            if t.iter()
                .skip(before_len.saturating_sub(4))
                .any(|l| l.contains("VIctory: stacks done"))
            {
                break;
            }
        }
        // Stop waiting early if the child exited (e.g. default SIGUSR2 termination).
        if !std::path::Path::new(&format!("/proc/{pid}")).exists() {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let captured: Vec<String> = {
        let t = tail.lock();
        let mut collecting = false;
        let mut lines = Vec::new();
        for line in t.iter() {
            if line.contains("VIctory: stacks of ") {
                collecting = true;
                lines.clear();
            }
            if collecting {
                lines.push(line.trim_end().to_owned());
                if line.contains("VIctory: stacks done") {
                    break;
                }
            }
        }
        lines
    };
    if !captured.is_empty() {
        captured
    } else {
        ptrace_lines
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn ptrace_fallback_stacks(pid: u32) -> Vec<String> {
    let Ok(tasks) = std::fs::read_dir(format!("/proc/{pid}/task")) else {
        return Vec::new();
    };
    let mut tids: Vec<i32> = tasks
        .flatten()
        .filter_map(|e| e.file_name().to_string_lossy().parse::<i32>().ok())
        .collect();
    tids.sort();

    let execs = std::fs::read_to_string(format!("/proc/{pid}/maps"))
        .map(|m| crate::ptrace_frames::executables(&m))
        .unwrap_or_default();
    let mem = std::fs::File::open(format!("/proc/{pid}/mem")).ok();
    // (header line, rip, return addresses): read while each thread is
    // stopped, named after every thread is let go (naming loads DWARF).
    let mut stopped: Vec<(String, u64, Vec<u64>)> = Vec::new();
    for tid in tids {
        let name = std::fs::read_to_string(format!("/proc/{pid}/task/{tid}/comm"))
            .map(|s| s.trim().to_owned())
            .unwrap_or_else(|_| tid.to_string());
        // SAFETY: `victory-soak` is the child's parent (permitted under Yama ptrace_scope=1).
        // We attach, wait for stop, read GP registers, and immediately detach.
        unsafe {
            if libc::ptrace(
                libc::PTRACE_ATTACH,
                tid,
                std::ptr::null_mut::<libc::c_void>(),
                std::ptr::null_mut::<libc::c_void>(),
            ) != 0
            {
                continue;
            }
            let mut status: libc::c_int = 0;
            let waited = wait_stopped(tid, &mut status, Duration::from_millis(50));
            if waited {
                let mut regs: libc::user_regs_struct = std::mem::zeroed();
                if libc::ptrace(
                    libc::PTRACE_GETREGS,
                    tid,
                    std::ptr::null_mut::<libc::c_void>(),
                    (&raw mut regs).cast::<libc::c_void>(),
                ) == 0
                {
                    let map = mapping_of(pid, regs.rip)
                        .and_then(|m| m.split_whitespace().last().map(str::to_owned))
                        .unwrap_or_else(|| "?".to_owned());
                    let header = format!(
                        "ptrace thread {tid} \"{name}\" rip={:#x} ({map}) rsp={:#x} rbp={:#x}",
                        regs.rip, regs.rsp, regs.rbp
                    );
                    let rets = mem.as_ref().map(|m| crate::ptrace_frames::scan(m, &execs, regs.rsp)).unwrap_or_default();
                    stopped.push((header, regs.rip, rets));
                }
            }
            libc::ptrace(
                libc::PTRACE_DETACH,
                tid,
                std::ptr::null_mut::<libc::c_void>(),
                std::ptr::null_mut::<libc::c_void>(),
            );
        }
    }
    let mut namer = crate::ptrace_frames::Namer::default();
    let mut out = Vec::new();
    for (header, rip, rets) in stopped {
        out.push(header);
        out.extend(crate::ptrace_frames::frame_lines(&execs, &mut namer, rip, &rets));
    }
    out
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
unsafe fn wait_stopped(tid: i32, status: &mut libc::c_int, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        // SAFETY: caller holds ptrace attach on `tid`.
        let r = unsafe { libc::waitpid(tid, status, libc::__WALL | libc::WNOHANG) };
        if r == tid {
            return true;
        }
        if r < 0 {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    false
}

#[cfg(all(not(windows), not(all(target_os = "linux", target_arch = "x86_64"))))]
fn ptrace_fallback_stacks(_pid: u32) -> Vec<String> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    #[cfg(not(windows))]
    use super::parse_status_kb;

    /// The Windows halves against this very process: memory, the proportional figure, a word
    /// read through `ReadProcessMemory`, `VirtualQueryEx`, and a real child's stall stacks.
    #[cfg(windows)]
    #[test]
    fn this_process_and_a_real_child_answer_through_win32() {
        let me = std::process::id();
        let (rss, pss) = (super::resident_of(me), super::pss_of(me));
        assert!(rss > (1 << 20) && pss > (1 << 20) && pss <= rss + (64 << 20), "rss {rss} pss {pss}");
        let word = 0xfeed_beef_cafe_f00du64;
        let mut reader = super::MemReader::new(me);
        assert_eq!(reader.read_word((&raw const word) as usize as u64), Some(word));
        assert_eq!(reader.read_word(8), None);
        assert!(super::mapping_of(me, (&raw const word) as usize as u64).is_some_and(|m| m.contains("commit")));
        assert_eq!(super::mapping_of(me, 8), None);
        assert_eq!(super::wchan_of(me), "", "no wait channels on Windows");
        let mut child = std::process::Command::new("cmd")
            .args(["/c", "ping -n 4 127.0.0.1 >nul"])
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(300));
        let tail = std::sync::Arc::new(parking_lot::Mutex::new(std::collections::VecDeque::new()));
        let stacks = super::capture_stall_stacks(child.id(), &tail);
        let _ = child.kill();
        let _ = child.wait();
        assert!(stacks.iter().any(|l| l.starts_with("suspend thread")), "{stacks:?}");
    }

    /// A real stopped process: `sleep` waits in libc, and the fallback now
    /// names that wait instead of printing a bare `rip`.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn the_ptrace_fallback_names_a_sleeping_childs_libc_wait() {
        let Ok(mut child) = std::process::Command::new("sleep").arg("3").spawn() else {
            return;
        };
        std::thread::sleep(std::time::Duration::from_millis(300));
        let lines = super::ptrace_fallback_stacks(child.id());
        let _ = child.kill();
        let _ = child.wait();
        let text = lines.join("\n");
        eprintln!("{text}");
        assert!(text.contains("ptrace thread"), "{text}");
        assert!(text.contains("      at libc.so.6+0x") && text.contains("sleep"), "{text}");
    }

    #[test]
    #[cfg(not(windows))]
    fn parse_status_kb_reads_pss_and_vmrss() {
        let rollup = "\
7f000000-7f001000 ---p 00000000 00:00 0                                  [rollup]
Rss:            22288384 kB
Pss:            12711936 kB
Pss_Anon:        3100000 kB
";
        assert_eq!(parse_status_kb(rollup, "Pss:"), Some(12_711_936));
        assert_eq!(parse_status_kb("VmRSS:\t  524288 kB\n", "VmRSS:"), Some(524_288));
        assert_eq!(parse_status_kb("Rss:\t100 kB\n", "Pss:"), None);
    }
}
