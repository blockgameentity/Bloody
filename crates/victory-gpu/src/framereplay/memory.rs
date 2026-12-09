//! The captured title memory, back at its own addresses, and imported.

use std::collections::HashMap;

use victory_vulkan::capture::model::{MemRec, Meta};

use super::reloc::{self, Moves};

pub(super) struct Loaded {
    /// Captured import buffer -> this process's buffer (raw).
    pub buffers: HashMap<u64, u64>,
    pub moves: Moves,
    pub ranges: usize,
    pub bytes: u64,
    pub moved_ranges: usize,
}

const PAGE: u64 = 4096;

#[cfg(target_os = "linux")]
fn map_at(rec: &MemRec, bytes: &[u8]) -> Result<*mut u8, String> {
    let len = rec.len.div_ceil(PAGE) * PAGE;
    // SAFETY: an anonymous private mapping at a fixed address that must not
    // already be mapped (`MAP_FIXED_NOREPLACE`): nothing of ours is replaced.
    let p = unsafe {
        libc::mmap(
            rec.base as *mut libc::c_void,
            len as usize,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED || p as u64 != rec.base {
        return Err(format!(
            "cannot map the captured range {:#x}+{:#x} at its own address: {}",
            rec.base,
            rec.len,
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: the mapping is `len >= bytes.len()` bytes and ours.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.cast::<u8>(), bytes.len()) };
    Ok(p.cast())
}

#[cfg(not(target_os = "linux"))]
fn map_at(_: &MemRec, _: &[u8]) -> Result<*mut u8, String> {
    Err("a replay maps title memory at its captured addresses, which needs Linux".into())
}

/// Maps and imports every captured range; checks each import starts its buffer.
pub(super) fn load(
    meta: &Meta,
    mut blob: impl FnMut(&str) -> Result<Vec<u8>, String>,
) -> Result<(Loaded, Vec<(*mut u8, usize)>), String> {
    let mut out = Loaded { buffers: HashMap::new(), moves: Vec::new(), ranges: 0, bytes: 0, moved_ranges: 0 };
    let mut mapped = Vec::new();
    let mut all: Moves = Vec::new();
    for rec in &meta.memory {
        let bytes = blob(&rec.section)?;
        if bytes.len() as u64 != rec.len {
            return Err(format!("section {:?} holds {} bytes, the record says {}", rec.section, bytes.len(), rec.len));
        }
        let p = map_at(rec, &bytes)?;
        mapped.push((p, rec.len as usize));
        crate::resource::import_at(rec.base).ok_or_else(|| format!("import of {:#x} was refused", rec.base))?;
        let (buffer, offset) = crate::resource::device_place(rec.base)
            .ok_or_else(|| format!("{:#x} is not imported after import_at", rec.base))?;
        if offset != 0 {
            return Err(format!(
                "the replay's import of {:#x} starts {offset:#x} bytes into its buffer; captured offsets would be wrong",
                rec.base
            ));
        }
        let new = crate::resource::device_address_of(rec.base);
        if let Some(old) = rec.device_address {
            all.push((old, rec.len, new));
        }
        out.buffers.insert(rec.buffer, buffer);
        out.ranges += 1;
        out.bytes += rec.len;
    }
    out.moves = reloc::moved(all);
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
