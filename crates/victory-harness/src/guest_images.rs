//! The title's own images (the PE files our loader mapped) as code ranges for the profiler and
//! the ptrace stacks: they are anonymous mappings in `/proc/<pid>/maps`, so without this a title
//! frame is never kept as a return address and a title `rip` prints as a bare number.
//!
//! The child's log names every image it mapped (`image mapped base=0x140000000 ... path=...`,
//! `victory_loader`); the log is found through the child's `VICTORY_LOG_FILE` (its
//! `/proc/<pid>/environ`), and each image's extent is the `SizeOfImage` of the PE header at its
//! base, read from the child's memory. A frame then prints as `game_scarlett_master.exe+0xRVA`.

use std::path::PathBuf;

use crate::ptrace_frames::{Exec, ReadMem};

/// `(base, path)` of every `image mapped` line of a log.
pub fn mapped(log: &str) -> Vec<(u64, String)> {
    log.lines()
        .filter(|l| l.contains("image mapped base=0x"))
        .filter_map(|l| {
            let base = l.split("base=0x").nth(1)?.split(|c: char| !c.is_ascii_hexdigit()).next()?;
            let path = l.split(" path=").nth(1)?.trim();
            Some((u64::from_str_radix(base, 16).ok()?, path.to_owned()))
        })
        .collect()
}

/// `SizeOfImage` of the PE image at `base` (`MZ`, `e_lfanew`, `PE\0\0`, optional header + 0x38).
pub fn size_of_image(mem: &impl ReadMem, base: u64) -> Option<u64> {
    let mut dos = [0u8; 0x40];
    (mem.read_at(&mut dos, base).ok()? == dos.len() && &dos[..2] == b"MZ").then_some(())?;
    let nt = base + u64::from(u32::from_le_bytes(dos[0x3c..0x40].try_into().ok()?));
    let mut head = [0u8; 0x54];
    (mem.read_at(&mut head, nt).ok()? == head.len() && &head[..4] == b"PE\0\0").then_some(())?;
    let size = u32::from_le_bytes(head[0x50..0x54].try_into().ok()?);
    (size > 0).then_some(u64::from(size))
}

/// The child's `VICTORY_LOG_FILE`.
pub fn log_path(pid: u32) -> Option<PathBuf> {
    let env = std::fs::read(format!("/proc/{pid}/environ")).ok()?;
    env.split(|b| *b == 0)
        .find_map(|kv| kv.strip_prefix(b"VICTORY_LOG_FILE="))
        .map(|v| PathBuf::from(String::from_utf8_lossy(v).into_owned()))
}

/// The title images of `log` with their extents, as code ranges (`base` = the image base, so an
/// offset is an RVA).
pub fn images(log: &str, mem: &impl ReadMem) -> Vec<Exec> {
    mapped(log)
        .into_iter()
        .filter_map(|(base, path)| Some(Exec { start: base, end: base + size_of_image(mem, base)?, base, path }))
        .collect()
}

/// Whether a code range is a title image (named by offset only: no host debug info to read).
pub fn is_guest(path: &str) -> bool {
    let p = path.to_ascii_lowercase();
    p.ends_with(".exe") || p.ends_with(".dll")
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake(u64, Vec<u8>);

    impl ReadMem for Fake {
        fn read_at(&self, buf: &mut [u8], address: u64) -> std::io::Result<usize> {
            let at = address.checked_sub(self.0).ok_or(std::io::ErrorKind::InvalidInput)? as usize;
            if at >= self.1.len() {
                return Ok(0);
            }
            let n = buf.len().min(self.1.len() - at);
            buf[..n].copy_from_slice(&self.1[at..at + n]);
            Ok(n)
        }
    }

    #[test]
    fn images_from_the_log_and_the_pe_header() {
        let log = "2026-12-12T09:21:30.167415Z  INFO victory_loader::linux::image: image mapped base=0x140000000 preferred=0x140000000 tls_index=Some(0) path=/g/game_scarlett_master.exe\n\
                   2026-12-12T09:21:30.181251Z  INFO victory_loader::linux::image: image mapped base=0x74812ca50000 preferred=0x180000000 tls_index=None path=/g/vcruntime140.dll\n";
        assert_eq!(mapped(log), vec![(0x1_4000_0000, "/g/game_scarlett_master.exe".to_owned()), (0x7481_2ca5_0000, "/g/vcruntime140.dll".to_owned())]);
        let mut pe = vec![0u8; 0x200];
        pe[..2].copy_from_slice(b"MZ");
        pe[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        pe[0x80..0x84].copy_from_slice(b"PE\0\0");
        pe[0x80 + 0x50..0x80 + 0x54].copy_from_slice(&0x9a0_0000u32.to_le_bytes());
        let mem = Fake(0x1_4000_0000, pe);
        assert_eq!(size_of_image(&mem, 0x1_4000_0000), Some(0x9a0_0000));
        let got = images(log, &mem);
        assert_eq!(got.len(), 1, "the dll's header is not readable in the fake: left out");
        assert_eq!((got[0].start, got[0].end, got[0].base), (0x1_4000_0000, 0x1_4000_0000 + 0x9a0_0000, 0x1_4000_0000));
        assert!(is_guest(&got[0].path) && !is_guest("/x/target/release/victory"));
        assert!(size_of_image(&Fake(0, vec![0; 0x100]), 0).is_none());
    }
}
