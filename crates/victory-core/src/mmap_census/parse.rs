//! What one thread looked like at one sample, and what the kernel's text for it means.
//!
//! `/proc/self/task/<tid>/stat` gives the state, `.../wchan` the kernel function a sleeping thread sits in, `.../syscall`
//! the syscall it is blocked in (number, six arguments, user `sp` and `pc`), `running` for a thread on a CPU, or `-1 sp pc`
//! for one blocked outside a syscall (a page fault). All of it is plain text; the parsers here are pure so the attribution
//! in `track` can be tested on synthetic samples.

use super::Op;

/// The `syscall` file of a thread.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum Sys {
    /// The thread is on a CPU (user or kernel mode: the file cannot say).
    Running,
    /// Blocked, not inside a syscall (a page fault).
    User { sp: u64, pc: u64 },
    Call { nr: i64, args: [u64; 6], sp: u64, pc: u64 },
    #[default]
    Unknown,
}

fn num(s: &str) -> Option<u64> {
    match s.strip_prefix("0x") {
        Some(h) => u64::from_str_radix(h, 16).ok(),
        None => s.parse().ok(),
    }
}

/// Parses the text of a `syscall` file.
pub fn parse_syscall(text: &str) -> Sys {
    let t = text.trim();
    if t == "running" {
        return Sys::Running;
    }
    let f: Vec<&str> = t.split_ascii_whitespace().collect();
    match f.as_slice() {
        ["-1", sp, pc] => match (num(sp), num(pc)) {
            (Some(sp), Some(pc)) => Sys::User { sp, pc },
            _ => Sys::Unknown,
        },
        [nr, a0, a1, a2, a3, a4, a5, sp, pc] => {
            let (Ok(nr), Some(sp), Some(pc)) = (nr.parse::<i64>(), num(sp), num(pc)) else { return Sys::Unknown };
            let mut args = [0u64; 6];
            for (slot, s) in args.iter_mut().zip([a0, a1, a2, a3, a4, a5]) {
                let Some(v) = num(s) else { return Sys::Unknown };
                *slot = v;
            }
            Sys::Call { nr, args, sp, pc }
        }
        _ => Sys::Unknown,
    }
}

impl Sys {
    pub fn pc(&self) -> u64 {
        match self {
            Sys::User { pc, .. } | Sys::Call { pc, .. } => *pc,
            _ => 0,
        }
    }

    /// `madvise(0x7f..,0x4000000,23)`, `fault`, `running`, `?`.
    pub fn text(&self) -> String {
        match self {
            Sys::Running => "running".to_owned(),
            Sys::User { .. } => "fault".to_owned(),
            Sys::Call { nr, args, .. } => format!("{}({:#x},{:#x},{:#x})", syscall_name(*nr), args[0], args[1], args[2]),
            Sys::Unknown => "?".to_owned(),
        }
    }
}

/// x86-64 names of the syscalls that matter here (anything else is `sys<N>`).
pub fn syscall_name(nr: i64) -> String {
    match nr {
        0 => "read",
        1 => "write",
        9 => "mmap",
        10 => "mprotect",
        11 => "munmap",
        12 => "brk",
        16 => "ioctl",
        17 => "pread64",
        25 => "mremap",
        27 => "mincore",
        28 => "madvise",
        35 => "nanosleep",
        149 => "mlock",
        150 => "munlock",
        202 => "futex",
        230 => "clock_nanosleep",
        232 => "epoll_wait",
        285 => "fallocate",
        310 => "process_vm_readv",
        311 => "process_vm_writev",
        440 => "process_madvise",
        n => return format!("sys{n}"),
    }
    .to_owned()
}

/// A syscall that takes the address-space lock (`mmap_lock`) for the call, read or write side.
pub fn takes_mmap_lock(nr: i64) -> bool {
    matches!(nr, 9 | 10 | 11 | 12 | 25 | 27 | 28 | 149 | 150 | 310 | 311 | 440)
}

/// The thread name of a `/proc/<pid>/stat` line: between the first `(` and the last `)`.
pub fn parse_name(stat: &str) -> &str {
    stat.split_once('(').and_then(|(_, rest)| rest.rsplit_once(')')).map_or("", |(name, _)| name)
}

/// The state letter of a `/proc/<pid>/stat` line (`pid (comm) S ...`; the name may hold anything, so after the last `)`).
pub fn parse_state(stat: &str) -> Option<u8> {
    stat.rsplit_once(')')?.1.trim_start().bytes().next()
}

/// Kernel functions that are the address-space lock, or its callers that sleep on it (a sleeping thread's `wchan` names the
/// function above the rwsem slow path, so both forms are listed).
const LOCK_WCHANS: [&str; 17] = [
    "rwsem_down",
    "down_read",
    "down_write",
    "vm_mmap_pgoff",
    "do_mprotect_pkey",
    "vm_munmap",
    "vma_prepare",
    "process_vm_rw",
    "do_madvise",
    "madvise_populate",
    "do_mremap",
    "do_brk",
    "mmap_region",
    "lock_mm_and_find_vma",
    "mmap_read_lock",
    "mmap_write_lock",
    "__mm_populate",
];

/// Kernel functions of a thread that waits for something that holds no address-space lock (a futex, a poll, a timer, a pipe).
const IDLE_WCHANS: [&str; 16] = [
    "futex",
    "epoll",
    "ep_poll",
    "poll",
    "nanosleep",
    "hrtimeout",
    "pipe_read",
    "pipe_write",
    "unix_stream",
    "sock_",
    "do_wait",
    "signal",
    "sigtimedwait",
    "pause",
    "schedule_timeout",
    "wait_woken",
];

/// A sleeping thread whose `wchan` is the address-space lock or one of its sleeping callers: a waiter in the convoy.
pub fn is_lock_wchan(w: &str) -> bool {
    LOCK_WCHANS.iter().any(|k| w.contains(k))
}

/// A wait that cannot hold the address-space lock.
pub fn is_idle_wchan(w: &str) -> bool {
    IDLE_WCHANS.iter().any(|k| w.contains(k))
}

/// One thread at one sample.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Thread {
    pub tid: u32,
    pub name: String,
    /// The state letter of `stat` (`R`, `S`, `D`, ...).
    pub state: u8,
    /// Empty for a running thread.
    pub wchan: String,
    pub sys: Sys,
    /// The op of ours the thread was inside (`Op::None` = none).
    pub op: Op,
}

impl Thread {
    pub fn new(tid: u32, name: &str, state: u8, wchan: &str, sys: Sys, op: Op) -> Thread {
        Thread { tid, name: name.to_owned(), state, wchan: wchan.to_owned(), sys, op }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_three_shapes_of_the_syscall_file_parse() {
        assert_eq!(parse_syscall("running\n"), Sys::Running);
        assert_eq!(parse_syscall("-1 0x7ffe1234 0x7f001000\n"), Sys::User { sp: 0x7ffe1234, pc: 0x7f001000 });
        let s = parse_syscall("10 0x7f0000000000 0x200000 0x0 0x0 0x0 0x0 0x7ffe0000 0x1400abc\n");
        assert_eq!(s, Sys::Call { nr: 10, args: [0x7f0000000000, 0x200000, 0, 0, 0, 0], sp: 0x7ffe0000, pc: 0x1400abc });
        assert_eq!(s.text(), "mprotect(0x7f0000000000,0x200000,0x0)");
        assert!(takes_mmap_lock(10) && !takes_mmap_lock(202));
        assert_eq!(parse_syscall("garbage"), Sys::Unknown);
        assert_eq!(parse_syscall("10 0x1"), Sys::Unknown);
    }

    #[test]
    fn the_state_is_read_after_the_last_paren_of_the_name() {
        assert_eq!(parse_name("123 (guest-19) S 1 2 3"), "guest-19");
        assert_eq!(parse_name("123 (we) ird) D 1"), "we) ird");
        assert_eq!(parse_name("garbage"), "");
        assert_eq!(parse_state("123 (guest-19) S 1 2 3"), Some(b'S'));
        assert_eq!(parse_state("123 (we) ird) D 1"), Some(b'D'));
        assert_eq!(parse_state("garbage"), None);
    }

    #[test]
    fn lock_and_idle_waits_are_told_apart() {
        for w in ["rwsem_down_read_slowpath", "rwsem_down_write_slowpath", "vm_mmap_pgoff", "do_mprotect_pkey", "__vm_munmap", "vma_prepare", "process_vm_rw"] {
            assert!(is_lock_wchan(w), "{w}");
            assert!(!is_idle_wchan(w), "{w}");
        }
        for w in ["futex_do_wait", "do_epoll_wait", "hrtimer_nanosleep", "do_sys_poll", "pipe_read"] {
            assert!(is_idle_wchan(w), "{w}");
            assert!(!is_lock_wchan(w), "{w}");
        }
        assert!(!is_lock_wchan("io_schedule") && !is_idle_wchan("io_schedule"));
    }
}
