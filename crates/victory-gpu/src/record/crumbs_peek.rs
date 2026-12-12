//! What a breadcrumbs line says about a command beyond its name: the indirect argument words
//! it reads (`args=[x,y,z]`, read from title memory on the host when the hang is reported, so
//! what the GPU is executing now, producer included) and the first words of its root block in
//! the parameter ring (`root=[..]`).
//!
//! Every read is fault-free: title memory goes through `process_vm_readv`
//! (`host_os::read_own_memory`, an unmapped or `PROT_NONE` page is an error, not a signal) or
//! the mirror table; the ring is our own mapping. A slice of an in-flight submission is not
//! rewritten (`write_slice` waits for the value that last named it), and a GPU that is stuck in
//! the consumer has finished every producer before it.

use std::cell::OnceCell;

use super::crumbs::{Crumb, Detail};
use crate::resource::ImportRange;

/// Root-block dwords shown: slot 0 (the table pointer) and the next three 8-byte slots' low
/// halves are enough to tell an all-zero block from a real one.
pub(super) const ROOT_WORDS: usize = 8;

/// The argument dwords of one record of an indirect command named `kind`.
pub(super) fn record_words(kind: &str) -> usize {
    match kind {
        "draw_indexed_indirect" | "draw_indexed_indirect_count" => 5,
        "draw_indirect" | "draw_indirect_count" => 4,
        // dispatch_indirect, draw_mesh_tasks_indirect[_count]
        _ => 3,
    }
}

/// Reads for a crumb: `args(buffer, offset, dwords)` and `root(ring offset, dwords)`.
pub(super) struct Peek<'a> {
    pub(super) args: &'a dyn Fn(u64, u64, usize) -> Result<Vec<u32>, &'static str>,
    pub(super) root: &'a dyn Fn(u64, usize) -> Option<Vec<u32>>,
    /// Where the argument words live when that changes what the host read means
    /// (` in=vram-chunk`: the GPU reads a VRAM copy, the host words may differ), else empty.
    pub(super) place: &'a dyn Fn(u64, u64) -> &'static str,
}

impl Peek<'_> {
    /// ` args=[..]` (the first record) and, for a dispatch shape, ` groups=N`, for an indirect
    /// command; empty otherwise.
    pub(super) fn args_of(&self, c: &Crumb) -> String {
        let Detail::Indirect(buffer, offset, _) = c.detail else { return String::new() };
        let place = (self.place)(buffer, offset);
        match (self.args)(buffer, offset, record_words(c.kind)) {
            Ok(w) => {
                let mut out = format!(" args={}{place}", list(&w, false));
                if let Some(groups) = total(c.kind, &w) {
                    out.push_str(&format!(" groups={groups}"));
                }
                out
            }
            Err(why) => format!(" args=unreadable({why}){place}"),
        }
    }

    /// ` root@<ring offset>=[..]` when the command had a root block and the ring is mapped.
    pub(super) fn root_of(&self, c: &Crumb) -> String {
        c.block
            .and_then(|block| (self.root)(block, ROOT_WORDS).map(|w| format!(" root@{block:#x}={}", list(&w, true))))
            .unwrap_or_default()
    }

    /// Nothing read: the lines as they were.
    #[cfg(test)]
    pub(super) fn none() -> Peek<'static> {
        Peek { args: &|_, _, _| Err("off"), root: &|_, _| None, place: &|_, _| "" }
    }
}

/// Workgroups (or mesh groups) of a dispatch-shaped record, where the product is meaningful.
fn total(kind: &str, w: &[u32]) -> Option<u64> {
    let dispatch = kind == "dispatch_indirect" || kind.starts_with("draw_mesh_tasks_indirect");
    (dispatch && w.len() >= 3).then(|| w[..3].iter().map(|&v| u64::from(v)).product())
}

fn list(words: &[u32], hex: bool) -> String {
    let parts: Vec<String> = words.iter().map(|w| if hex { format!("{w:#x}") } else { w.to_string() }).collect();
    format!("[{}]", parts.join(","))
}

/// The title address of byte `offset` of `buffer` (an import window or a mirrored heap).
pub(super) fn title_of(ranges: &[ImportRange], buffer: u64, offset: u64) -> Option<u64> {
    crate::framecap::hostargs::title_of(ranges, buffer, offset)
}

/// Reads `dwords` argument words at `buffer + offset` from title memory now.
pub(super) fn read_args(ranges: &[ImportRange], buffer: u64, offset: u64, dwords: usize) -> Result<Vec<u32>, &'static str> {
    let at = title_of(ranges, buffer, offset).ok_or("no import holds the buffer")?;
    let mut bytes = vec![0u8; dwords * 4];
    if !(crate::host_os::read_own_memory(at, &mut bytes) || crate::resource::read_mirror(at, &mut bytes)) {
        return Err("title memory not readable");
    }
    Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes"))).collect())
}

/// Runs `f` with the live reads: the import table is listed once, on the first indirect crumb.
pub(super) fn with_live<T>(f: impl FnOnce(&Peek<'_>) -> T) -> T {
    let ranges: OnceCell<Vec<ImportRange>> = OnceCell::new();
    let args = |buffer: u64, offset: u64, dwords: usize| read_args(ranges.get_or_init(crate::resource::import_ranges), buffer, offset, dwords);
    let root = |offset: u64, dwords: usize| {
        let bytes = victory_vulkan::pipeline::read_parameter_span(offset, (dwords * 4) as u64)?;
        Some(bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes"))).collect())
    };
    let place = |buffer: u64, offset: u64| {
        title_of(ranges.get_or_init(crate::resource::import_ranges), buffer, offset).map_or("", pool_place)
    };
    f(&Peek { args: &args, root: &root, place: &place })
}

/// ` in=vram-chunk` when title address `at` is a protected view of a VRAM pool chunk (the GPU
/// reads the VRAM copy; the host page is stale or unreadable), ` in=pool-host` for alias-pool
/// memory still served by a host import, empty otherwise.
fn pool_place(at: u64) -> &'static str {
    if crate::phys::vram::owns(at, 4) {
        " in=vram-chunk"
    } else if crate::phys::vram::claims(at) {
        " in=pool-host"
    } else {
        ""
    }
}
