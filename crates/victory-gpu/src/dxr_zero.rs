//! `VICTORY_AS_ZERO`: an acceleration structure nobody builds is an honest empty one.
//!
//! With the builder's compute programs off (`VICTORY_BVH_BUILDER` / `VICTORY_BINARY_SHADERS`
//! unset, the default) and host ray tracing not answering ([`crate::dxr_host`] not in `Host`
//! mode, or off), the title still calls `XboxBvhBuilder.dll`'s batched build, batched rehydrate
//! and copy; the DLL records its dispatches and we drop them. The destination then keeps whatever
//! the title's pool held there, and the traversal programs walk it: `sr_tracing:
//! CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar` (0f82c70098f4c4df) takes its root
//! node pointer from the top level's header (dword 12, `+0x30`) and follows instance nodes (kind 6)
//! by pointer bits whatever the node test answers, so a chain through stale bytes ends only at the
//! walk's own iteration cap (`archdiff::tests_rt_loops`). A zero root pointer reads as a triangle
//! at the structure's base and ends the walk in one trip.
//!
//! So at each of those calls, after the DLL's method has run (it may read the source, which a
//! rehydrate in place shares with the destination), the destination's **64-byte header** is
//! written with zeros (`docs/fork-ray-tracing.md` "The structures": dword 0 version and marks,
//! 1 size, 3 elements, 4-9 bounds, 10 box-node offset, 12 root node pointer, 13 element offset,
//! 14 parent-table offset). The same 64 bytes are a whole triangle node (vertices zero: no hit for
//! the real node test either), so the node a zero root names is zero too.
//!
//! **Ordering.** The write is a host store into title memory at the call, i.e. while the title
//! records its list. The GPU sees title memory as an import of the same pages; the list's
//! submission comes later, and `vkQueueSubmit` makes earlier host writes visible to it, so every
//! reader recorded with or after the build reads the zero header. Work already in flight (a frame
//! that walks the previous tenant of these bytes) may read old or new bytes: the old ones are what
//! it read before this switch (no structure we built is ever there: nothing builds), the new ones
//! end its walk at once, and the root pointer is one load, so a mix is one or the other. The
//! title's own pool gives these bytes to the build; on the console the builder's stores replace
//! them no later than the build runs, so nothing else of the title's can rely on them.
//!
//! `VICTORY_AS_ZERO=0` leaves the destination alone (the old behaviour). The write goes through
//! [`crate::host_os::write_own_memory`]: a page that is not writable (not committed, a protected
//! VRAM-pool view) is counted and left. Counters `dxr.zeroed`, `dxr.zeroed_bytes`,
//! `dxr.zero_unwritable`, `dxr.zero_skipped` (copy modes that make no structure).

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::dxr::{self, ELEMENT_BYTES, Element};
use crate::dxr_host::{Rehydrate, REHYDRATE_BYTES};

/// Bytes zeroed at each destination: the structure's header.
pub const HEADER_BYTES: usize = 64;
/// The most elements one batched call is read for (as [`crate::dxr`]).
const MOST: usize = 4096;

/// `VICTORY_AS_ZERO`'s meaning, given whether anything builds structures: on only when nothing
/// does, unless the value is `0`.
pub fn parse(value: Option<&str>, unbuilt: bool) -> bool {
    unbuilt && value.is_none_or(|v| v.trim() != "0")
}

/// Whether destinations are zeroed in this run. The builder's programs are the only builder in a
/// run that reaches these wrappers ([`crate::dxr_host`] answers the calls itself in `Host` mode).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(std::env::var("VICTORY_AS_ZERO").ok().as_deref(), !crate::pipeline::binary_shaders_enabled());
        if on {
            tracing::info!(
                "VICTORY_AS_ZERO: the builder programs are off, so the 64-byte header of every build, rehydrate and copy destination is zeroed at the call (an empty structure) unless host ray tracing answers the calls; =0 keeps the pool's bytes"
            );
        }
        on
    })
}

/// A destination the builder would accept: non-zero, below 2^40 and on 256 bytes (the DLL's
/// XDXR check, `D3D12 XDXR Error: DestAccelerationStructureData ...`).
pub fn plausible(dest: u64) -> bool {
    dest != 0 && dest < 1 << 40 && dest.is_multiple_of(256)
}

fn distinct(mut dests: Vec<u64>) -> Vec<u64> {
    dests.sort_unstable();
    dests.dedup();
    dests
}

/// Destinations of a batched build's elements (80 bytes each), each once.
pub fn build_dests(bytes: &[u8]) -> Vec<u64> {
    distinct(bytes.chunks_exact(ELEMENT_BYTES).filter_map(Element::parse).map(|e| e.desc.dest).filter(|&d| plausible(d)).collect())
}

/// Destinations of a batched rehydrate's elements (48 bytes each), each once.
pub fn rehydrate_dests(bytes: &[u8]) -> Vec<u64> {
    distinct(bytes.chunks_exact(REHYDRATE_BYTES).filter_map(Rehydrate::parse).map(|e| e.dest).filter(|&d| plausible(d)).collect())
}

/// A copy's destination, when the copy makes a structure there: clone (0), compact (1) and
/// deserialize (4). Visualization (2) and serialize (3) write a blob nothing walks.
pub fn copy_dest(dest: u64, mode: u32) -> Option<u64> {
    (matches!(mode, 0 | 1 | 4) && plausible(dest)).then_some(dest)
}

/// What one call zeroed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Zeroed {
    pub structures: u64,
    pub bytes: u64,
    pub unwritable: u64,
}

/// Writes [`HEADER_BYTES`] zero bytes at each of `dests` with `write` (true when all were
/// written).
pub fn zero_with(dests: &[u64], mut write: impl FnMut(u64, &[u8]) -> bool) -> Zeroed {
    const ZERO: [u8; HEADER_BYTES] = [0; HEADER_BYTES];
    let mut z = Zeroed::default();
    for &dest in dests {
        if write(dest, &ZERO) {
            z.structures += 1;
            z.bytes += HEADER_BYTES as u64;
        } else {
            z.unwritable += 1;
        }
    }
    z
}

const NAMES: [&str; 4] = ["zeroed", "zeroed_bytes", "zero_unwritable", "zero_skipped"];
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const SKIPPED: usize = 3;

fn count(k: usize, n: u64) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    COUNTS[k].fetch_add(n, Ordering::Relaxed);
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in NAMES.iter().zip(&COUNTS) {
        out.push((format!("dxr.{name}"), v.load(Ordering::Relaxed)));
    }
}

/// Zeroes `dests` in this process's memory and counts it; `call` names the builder method in
/// the first log lines.
fn zero(call: &'static str, dests: &[u64]) {
    let z = zero_with(dests, crate::host_os::write_own_memory);
    count(0, z.structures);
    count(1, z.bytes);
    count(2, z.unwritable);
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 20 {
        tracing::info!(
            call,
            zeroed = z.structures,
            bytes = z.bytes,
            unwritable = z.unwritable,
            first = format_args!("{:#x}", dests.first().copied().unwrap_or(0)),
            "VICTORY_AS_ZERO: unbuilt acceleration structures zeroed"
        );
    }
}

/// The destinations a batched build at `descs` names, read before the DLL runs (empty when off).
pub(crate) fn build_dests_at(n: u32, descs: u64) -> Vec<u64> {
    if !enabled() {
        return Vec::new();
    }
    dxr::title_bytes(descs, ELEMENT_BYTES * (n as usize).min(MOST)).map_or_else(Vec::new, |b| build_dests(&b))
}

/// The destinations a batched rehydrate at `descs` names (empty when off).
pub(crate) fn rehydrate_dests_at(n: u32, descs: u64) -> Vec<u64> {
    if !enabled() {
        return Vec::new();
    }
    dxr::title_bytes(descs, REHYDRATE_BYTES * (n as usize).min(MOST)).map_or_else(Vec::new, |b| rehydrate_dests(&b))
}

/// After a batched build or rehydrate: zero what it would have made.
pub(crate) fn after_batch(call: &'static str, dests: &[u64]) {
    if !dests.is_empty() {
        zero(call, dests);
    }
}

/// After a copy: zero the destination when the copy makes a structure.
pub(crate) fn after_copy(dest: u64, mode: u32) {
    if !enabled() {
        return;
    }
    match copy_dest(dest, mode) {
        Some(d) => zero("copy", &[d]),
        None => count(SKIPPED, 1),
    }
}

/// The DLL's rehydrate and copy, where the title's imports pointed.
static REAL: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
const REHYDRATE: usize = 0;
const COPY: usize = 1;

type RehydrateFn = extern "win64" fn(*mut c_void, *mut c_void, u32, *const c_void, *const u64) -> i32;
type CopyFn = extern "win64" fn(*mut c_void, *mut c_void, u64, u64, u32);

/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X(list, count, descs, cpu)`.
extern "win64" fn rehydrate(this: *mut c_void, list: *mut c_void, n: u32, descs: *const c_void, cpu: *const u64) -> i32 {
    let dests = rehydrate_dests_at(n, descs as u64);
    let real = REAL[REHYDRATE].load(Ordering::Relaxed);
    let hr = if real == 0 {
        0
    } else {
        // SAFETY: the method the title imported, of the signature its symbol names.
        let real: RehydrateFn = unsafe { std::mem::transmute(real) };
        real(this, list, n, descs, cpu)
    };
    after_batch("rehydrate", &dests);
    hr
}

/// `XboxBvhBuilder::CopyRaytracingAccelerationStructure(list, dest, source, mode)`.
extern "win64" fn copy(this: *mut c_void, list: *mut c_void, dest: u64, source: u64, mode: u32) {
    let real = REAL[COPY].load(Ordering::Relaxed);
    if real != 0 {
        // SAFETY: the method the title imported, of the signature its symbol names.
        let real: CopyFn = unsafe { std::mem::transmute(real) };
        real(this, list, dest, source, mode);
    }
    after_copy(dest, mode);
}

/// Which wrapper here a decorated builder name takes, by [`crate::dxr_host::SYMBOLS`] index.
fn slot_of(symbol: &str) -> Option<usize> {
    match crate::dxr_host::which(symbol)? {
        2 => Some(REHYDRATE),
        3 => Some(COPY),
        _ => None,
    }
}

/// The wrapper to bind for the DLL's rehydrate or copy when destinations are zeroed (the batched
/// build is [`crate::dxr`]'s wrapper, which calls [`after_batch`]).
pub(crate) fn hook(symbol: &str, real: usize) -> Option<usize> {
    let slot = slot_of(symbol)?;
    if !enabled() {
        return None;
    }
    REAL[slot].store(real, Ordering::Relaxed);
    Some(if slot == REHYDRATE { rehydrate as *const () as usize } else { copy as *const () as usize })
}

#[cfg(test)]
#[path = "dxr_zero_tests.rs"]
mod tests;
