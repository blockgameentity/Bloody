//! Host frames for the `ptrace` fallback stacks: when the child's own
//! `SIGUSR2` dumper does not answer (wf-1: its thread sat on a glibc lock),
//! a stall report held one bare `rip` per thread, and every thread in a wait
//! showed the same few libc addresses. Each stopped thread's stack is read
//! through `/proc/<pid>/mem` from `rsp` up and every word that points into an
//! executable file mapping right after a call instruction is kept (a scan, as
//! the in-process dumper does, so a stale return address can appear), then
//! named from the file's own symbols and DWARF (`addr2line`): the libc wait
//! (`__lll_lock_wait` = a contended pthread mutex) and the victory/driver
//! frames above it.

use std::collections::HashMap;
use std::path::PathBuf;

/// Reads another process's memory at an address: `/proc/<pid>/mem` through a `File` on Linux,
/// `ReadProcessMemory` through `winhost::proc::ProcMem` on Windows. A short read is not an error.
pub trait ReadMem {
    fn read_at(&self, buf: &mut [u8], address: u64) -> std::io::Result<usize>;
}

#[cfg(unix)]
impl ReadMem for std::fs::File {
    fn read_at(&self, buf: &mut [u8], address: u64) -> std::io::Result<usize> {
        std::os::unix::fs::FileExt::read_at(self, buf, address)
    }
}

/// How far above `rsp` the scan reads, and how many frames a thread keeps.
const STACK_BYTES: u64 = 48 << 10;
const MAX_FRAMES: usize = 14;

/// One executable file mapping: `[start, end)`, the address the file's
/// vaddr 0 is at, and the file.
#[derive(Clone, Debug, PartialEq)]
pub struct Exec {
    pub start: u64,
    pub end: u64,
    pub base: u64,
    pub path: String,
}

/// The executable file mappings of `/proc/<pid>/maps` text, each with the
/// load base of its file (the start of the file's offset-0 mapping minus 0;
/// ELF objects here put vaddr 0 at file offset 0).
#[cfg_attr(windows, allow(dead_code))]
pub fn executables(maps: &str) -> Vec<Exec> {
    let mut bases: HashMap<String, u64> = HashMap::new();
    let mut out = Vec::new();
    for line in maps.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 6 || !fields[5].starts_with('/') {
            continue;
        }
        let Some((lo, hi)) = fields[0].split_once('-') else { continue };
        let (Ok(lo), Ok(hi), Ok(off)) = (
            u64::from_str_radix(lo, 16),
            u64::from_str_radix(hi, 16),
            u64::from_str_radix(fields[2], 16),
        ) else {
            continue;
        };
        let path = fields[5..].join(" ");
        let base = *bases.entry(path.clone()).or_insert(lo - off);
        if fields[1].contains('x') {
            out.push(Exec { start: lo, end: hi, base, path });
        }
    }
    out
}

fn exec_of(execs: &[Exec], address: u64) -> Option<&Exec> {
    execs.iter().find(|e| (e.start..e.end).contains(&address))
}

/// Whether the bytes before `ret` end in a call: `e8 rel32`, or `ff /2`
/// with a 2, 3, 6 or 7 byte encoding (register, `[reg]`/disp8, disp32).
pub fn after_call(before: &[u8; 8]) -> bool {
    if before[3] == 0xe8 {
        return true;
    }
    [6usize, 5, 2, 1].iter().any(|&at| before[at] == 0xff && (before[at + 1] >> 3) & 7 == 2)
}

/// Return-address candidates on a stopped thread's stack, innermost first.
pub fn scan(mem: &impl ReadMem, execs: &[Exec], rsp: u64) -> Vec<u64> {
    let mut stack = vec![0u8; STACK_BYTES as usize];
    let Ok(got) = mem.read_at(&mut stack, rsp & !7) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for word in stack[..got - got % 8].chunks_exact(8) {
        let value = u64::from_le_bytes(word.try_into().unwrap_or_default());
        if value < 8 || exec_of(execs, value).is_none() {
            continue;
        }
        let mut before = [0u8; 8];
        if mem.read_at(&mut before, value - 8).ok() == Some(8) && after_call(&before) {
            out.push(value);
            if out.len() >= MAX_FRAMES {
                break;
            }
        }
    }
    out
}

/// Names addresses as `file+0xoff symbol`, one `addr2line` loader per file.
#[derive(Default)]
pub struct Namer {
    loaders: HashMap<String, Option<addr2line::Loader>>,
}

impl Namer {
    pub fn name(&mut self, execs: &[Exec], address: u64) -> String {
        let Some(exec) = exec_of(execs, address) else {
            return format!("{address:#x}");
        };
        let offset = address - exec.base;
        let file = PathBuf::from(&exec.path);
        let short = file.file_name().map_or(exec.path.clone(), |n| n.to_string_lossy().into_owned());
        if crate::guest_images::is_guest(&exec.path) {
            // A title image: no host debug info; the RVA is what `victory inspect` takes.
            return format!("{short}+{offset:#x}");
        }
        let loader = self
            .loaders
            .entry(exec.path.clone())
            .or_insert_with(|| addr2line::Loader::new(&file).ok());
        let symbol = loader.as_ref().and_then(|l| {
            let from_dwarf = l.find_frames(offset).ok().and_then(|mut frames| {
                let frame = frames.next().ok()??;
                let name = frame.function.as_ref()?.demangle().ok()?.into_owned();
                let line = frame.location.and_then(|at| Some(format!(" ({}:{})", short_path(at.file?), at.line?)));
                Some(name + &line.unwrap_or_default())
            });
            from_dwarf.or_else(|| {
                l.find_symbol(offset).map(|s| addr2line::demangle_auto(s.into(), None).into_owned())
            })
        });
        match symbol {
            Some(symbol) => format!("{short}+{offset:#x} {symbol}"),
            None => format!("{short}+{offset:#x}"),
        }
    }
}

fn short_path(file: &str) -> &str {
    file.rsplit('/').next().unwrap_or(file)
}

/// The lines a thread adds under its `ptrace thread` line: where it was and
/// the return addresses [`scan`] found while it was stopped.
pub fn frame_lines(execs: &[Exec], namer: &mut Namer, rip: u64, rets: &[u64]) -> Vec<String> {
    let mut lines = vec![format!("      at {}", namer.name(execs, rip))];
    for (i, ret) in rets.iter().enumerate() {
        lines.push(format!("      ~{i:<2} {}", namer.name(execs, *ret)));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAPS: &str = "\
582f3f531000-582f3f988000 r--p 00000000 00:2a 123 /home/x/target/release/victory
582f3f988000-582f40671000 r-xp 00456000 00:2a 123 /home/x/target/release/victory
7aa314600000-7aa314628000 r--p 00000000 00:2a 9 /nix/store/abc-glibc/lib/libc.so.6
7aa314628000-7aa3147b2000 r-xp 00028000 00:2a 9 /nix/store/abc-glibc/lib/libc.so.6
7aa3147b2000-7aa314806000 r--p 001b2000 00:2a 9 /nix/store/abc-glibc/lib/libc.so.6
7ffd0fc0e000-7ffd0fc30000 rw-p 00000000 00:00 0 [stack]
7ffd0fd8c000-7ffd0fd8e000 r-xp 00000000 00:00 0 [vdso]
";

    #[test]
    fn executable_mappings_carry_their_files_load_base() {
        let execs = executables(MAPS);
        assert_eq!(execs.len(), 2, "two file-backed r-x mappings; [vdso] has no file");
        assert_eq!(execs[0].base, 0x582f3f531000);
        assert_eq!(execs[1].base, 0x7aa314600000);
        // wf-1's guest-20: libc+0x9c20d, inside __lll_lock_wait.
        assert_eq!(exec_of(&execs, 0x7aa31469c20d).map(|e| 0x7aa31469c20d - e.base), Some(0x9c20d));
        assert!(exec_of(&execs, 0x7ffd0fc20000).is_none(), "the stack is not code");
    }

    #[test]
    fn return_addresses_follow_a_call() {
        // e8 rel32 ends right before the return address.
        assert!(after_call(&[0, 0, 0, 0xe8, 1, 2, 3, 4]));
        // ff d0 (call rax), ff 50 08 (call [rax+8]), ff 90 disp32.
        assert!(after_call(&[0, 0, 0, 0, 0, 0, 0xff, 0xd0]));
        assert!(after_call(&[0, 0, 0, 0, 0, 0xff, 0x50, 0x08]));
        assert!(after_call(&[0, 0xff, 0x90, 1, 2, 3, 4, 0]));
        // ff e0 is jmp rax (/4), and plain data is neither.
        assert!(!after_call(&[0, 0, 0, 0, 0, 0, 0xff, 0xe0]));
        assert!(!after_call(&[0x11; 8]));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_libc_address_is_named_from_libcs_own_symbols() {
        // Our own process: name an address inside `write` through its libc.
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
        let execs = executables(&maps);
        let write = libc::write as *const () as usize as u64;
        let Some(exec) = exec_of(&execs, write).filter(|e| e.path.contains("libc")) else {
            return; // a PLT stub or a static libc: nothing to name from libc
        };
        let name = Namer::default().name(&execs, write);
        assert!(name.starts_with(&format!("{}+", exec.path.rsplit('/').next().unwrap_or_default())), "{name}");
        eprintln!("named: {name}");
        assert!(name.contains("write"), "{name}");
    }
}
