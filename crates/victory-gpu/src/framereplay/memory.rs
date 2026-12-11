//! The captured title memory, back in this process and imported.
//!
//! A capture holds windows of title memory: each one a range at some offset of
//! a captured import buffer (a 256 MiB chunk of physical pages with up to a
//! thousand windows, or a plain import at offset 0), with the device address it
//! had. Windows that continue each other (same buffer, consecutive offsets and
//! device addresses) are joined into one region, filled into a fresh mapping,
//! and imported here; where each captured `(buffer, offset)` landed is
//! recorded ([`Placed`]) so the commands can be rewritten, and each old device
//! range is paired with its new one so addresses stored in memory can follow.

use victory_vulkan::capture::model::{MemRec, Meta};
use victory_vulkan::capture::rebase::Placed;
use victory_vulkan::capture::windows::{self, Win};

use super::reloc::{self, Moves};

pub(super) struct Loaded {
    /// Every captured window, where it landed.
    pub placed: Vec<Placed>,
    pub moves: Moves,
    pub ranges: usize,
    pub regions: usize,
    pub bytes: u64,
    pub moved_ranges: usize,
    /// `(captured buffer, offset, len, host pointer)` of each region's mapping.
    pub hosts: Vec<(u64, u64, u64, usize)>,
    /// `VICTORY_REPLAY_DEVICE_LOCAL=1`: the device-local heaps the regions live in.
    pub dl: Option<super::memory_dl::DeviceLocal>,
}

/// Windows that continue each other: `(record index, bytes skipped at its
/// start, bytes used)` in offset order.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Group {
    pub buffer: u64,
    pub offset: u64,
    pub device: Option<u64>,
    pub len: u64,
    pub members: Vec<(usize, u64, u64)>,
}

/// Trims overlapping windows (aliased views of the same pages) to their first
/// owner, then joins those of one buffer that touch both in offset and in
/// device address.
pub(super) fn groups(recs: &[MemRec]) -> Vec<Group> {
    let wins: Vec<Win> = recs
        .iter()
        .map(|r| Win { base: r.base, len: r.len, device: r.device_address, buffer: r.buffer, offset: r.buffer_offset })
        .collect();
    let mut out: Vec<Group> = Vec::new();
    for p in windows::disjoint(&wins) {
        let w = p.win;
        let member = (p.index, p.skip, w.len);
        if let Some(g) = out.last_mut()
            && g.buffer == w.buffer
            && g.offset + g.len == w.offset
            && g.device.zip(w.device).is_none_or(|(d, n)| d + g.len == n)
            && g.device.is_some() == w.device.is_some()
        {
            g.len += w.len;
            g.members.push(member);
            continue;
        }
        out.push(Group { buffer: w.buffer, offset: w.offset, device: w.device, len: w.len, members: vec![member] });
    }
    out
}

const PAGE: u64 = 4096;

/// A fresh mapping of `len` bytes (rounded up to pages) followed by one
/// inaccessible page, so neighbouring regions never merge into one mapping
/// and an import never reaches into another's bytes.
#[cfg(target_os = "linux")]
fn map_region(len: u64) -> Result<*mut u8, String> {
    let body = len.div_ceil(PAGE) * PAGE;
    // SAFETY: an anonymous private mapping at an address the kernel picks.
    let p = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            (body + PAGE) as usize,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        return Err(format!("cannot map {len:#x} bytes for captured memory: {}", std::io::Error::last_os_error()));
    }
    // SAFETY: the last page of the mapping just made, ours alone.
    unsafe { libc::mprotect(p.cast::<u8>().add(body as usize).cast(), PAGE as usize, libc::PROT_NONE) };
    Ok(p.cast())
}

#[cfg(not(target_os = "linux"))]
fn map_region(_: u64) -> Result<*mut u8, String> {
    Err("a replay maps title memory itself, which needs Linux".into())
}

/// Maps and imports every captured window.
pub(super) fn load(
    meta: &Meta,
    device: &victory_vulkan::device::Device,
    mut blob_into: impl FnMut(&str, &mut [u8]) -> Result<(), String>,
) -> Result<(Loaded, Vec<(*mut u8, usize)>), String> {
    let mut out = Loaded { placed: Vec::new(), moves: Vec::new(), ranges: 0, regions: 0, bytes: 0, moved_ranges: 0, hosts: Vec::new(), dl: super::memory_dl::enabled().then(Default::default) };
    let mut mapped = Vec::new();
    let mut all: Moves = Vec::new();
    for g in groups(&meta.memory) {
        let p = map_region(g.len)?;
        mapped.push((p, g.len as usize));
        out.hosts.push((g.buffer, g.offset, g.len, p as usize));
        let mut at = 0u64;
        for &(i, skip, used) in &g.members {
            let rec = &meta.memory[i];
            debug_assert!(at + used <= g.len);
            if skip == 0 && used == rec.len {
                // Inflated straight into the mapping: no second copy of the range.
                // SAFETY: `at + used <= g.len`, the mapping is at least that long and ours alone.
                let dst = unsafe { std::slice::from_raw_parts_mut(p.add(at as usize), used as usize) };
                blob_into(&rec.section, dst)?;
            } else {
                // A trimmed alias: only part of the range is wanted.
                let mut bytes = vec![0u8; rec.len as usize];
                blob_into(&rec.section, &mut bytes)?;
                let part = &bytes[skip as usize..(skip + used) as usize];
                // SAFETY: as above.
                unsafe { std::ptr::copy_nonoverlapping(part.as_ptr(), p.add(at as usize), part.len()) };
            }
            at += used;
            out.ranges += 1;
        }
        if let Some(dl) = out.dl.as_mut() {
            let (buffer, into, dev) = dl.place(device, p as u64, g.len)?;
            if let Some(d) = g.device {
                all.push((d, g.len, dev));
            }
            out.placed.push(Placed { buffer: g.buffer, offset: g.offset, len: g.len, new_buffer: buffer, new_offset: into });
            out.regions += 1;
            out.bytes += g.len;
            continue;
        }
        // An import covers a slice of the mapping at most (64 MiB): walk it.
        let mut done = 0u64;
        while done < g.len {
            let addr = p as u64 + done;
            crate::resource::import_at(addr).ok_or_else(|| format!("import of captured region {:#x}+{done:#x} was refused", g.offset))?;
            let (buffer, offset, left) = crate::resource::device_span(addr)
                .ok_or_else(|| format!("captured region {:#x}+{done:#x} is not imported after import_at", g.offset))?;
            let n = left.min(g.len - done);
            if n == 0 {
                return Err(format!("the import of captured region {:#x}+{done:#x} ends there", g.offset));
            }
            if let Some(dev) = g.device {
                all.push((dev + done, n, crate::resource::device_address_of(addr)));
            }
            out.placed.push(Placed { buffer: g.buffer, offset: g.offset + done, len: n, new_buffer: buffer, new_offset: offset });
            done += n;
        }
        out.regions += 1;
        out.bytes += g.len;
    }
    out.moves = reloc::moved(all);
    super::handoff::check_disjoint(&out.moves)?;
    out.moved_ranges = out.moves.len();
    Ok((out, mapped))
}

/// Relocates the words of every mapped range in place; answers the count.
pub(super) fn relocate_mapped(mapped: &[(*mut u8, usize)], moves: &Moves) -> usize {
    mapped
        .iter()
        // SAFETY: each pair is a live mapping this module made and still owns.
        .map(|&(p, len)| reloc::words(unsafe { std::slice::from_raw_parts_mut(p, len & !7) }, moves))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(buffer: u64, offset: u64, len: u64, device: Option<u64>) -> MemRec {
        MemRec { base: 0, len, section: String::new(), device_address: device, buffer, buffer_offset: offset }
    }

    #[test]
    fn windows_that_continue_each_other_are_one_region() {
        let _serial = crate::test_serial::lock();
        let recs = [
            rec(1, 0x3000, 0x1000, Some(0x9000_3000)),
            rec(1, 0x0000, 0x1000, Some(0x9000_0000)),
            rec(1, 0x1000, 0x2000, Some(0x9000_1000)),
            rec(1, 0x8000, 0x1000, Some(0x9000_8000)), // a gap before it
            rec(2, 0x0000, 0x1000, Some(0x7000_0000)), // another buffer
            rec(3, 0x0000, 0x1000, None),
            rec(3, 0x1000, 0x1000, Some(0x6000_0000)), // device known on one side only
        ];
        let g = groups(&recs);
        assert_eq!(g.len(), 5, "{g:?}");
        assert_eq!(
            g[0],
            Group { buffer: 1, offset: 0, device: Some(0x9000_0000), len: 0x4000, members: vec![(1, 0, 0x1000), (2, 0, 0x2000), (0, 0, 0x1000)] }
        );
        assert_eq!((g[1].offset, g[1].len), (0x8000, 0x1000));
        assert_eq!(g[2].buffer, 2);
        assert_eq!((g[3].members.clone(), g[4].members.clone()), (vec![(5, 0, 0x1000)], vec![(6, 0, 0x1000)]));
    }

    #[test]
    fn an_aliased_window_is_taken_from_its_first_owner_only() {
        let _serial = crate::test_serial::lock();
        let recs = [rec(1, 0, 0x3000, Some(0x9000_0000)), rec(1, 0x2000, 0x2000, Some(0x9000_2000))];
        let g = groups(&recs);
        assert_eq!(g.len(), 1, "{g:?}");
        assert_eq!((g[0].len, g[0].members.clone()), (0x4000, vec![(0, 0, 0x3000), (1, 0x1000, 0x1000)]));
    }

    #[test]
    fn a_device_address_that_does_not_continue_splits_the_region() {
        let _serial = crate::test_serial::lock();
        let recs = [rec(1, 0, 0x1000, Some(0x1000_0000)), rec(1, 0x1000, 0x1000, Some(0x5000_0000))];
        assert_eq!(groups(&recs).len(), 2);
    }
}
