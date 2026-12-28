//! The root-parameter ring.

use super::*;

/// Where the parameters block is mapped, once [`Bound`] has made one.
///
/// A title's root arguments are GPU addresses, and the block the emitters read
/// them from is a runtime array of them. Writing through this is how a console
/// `SetGraphicsRootDescriptorTable`/`SRV`/`CBV` reaches a shader: without it
/// every address a shader converts from the block is zero, which is a vertex
/// with no position and no fragment at all.
///
/// Set once when the ring is mapped (0 = not yet); read on every slice write by every recording
/// thread, so an atomic load rather than the mutex it was (a contended lock per draw).
pub(super) static PARAMETERS: ParametersBase = ParametersBase(std::sync::atomic::AtomicUsize::new(0));

pub(super) struct ParametersBase(pub(super) std::sync::atomic::AtomicUsize);

impl ParametersBase {
    pub(super) fn get(&self) -> Option<usize> {
        Some(self.0.load(std::sync::atomic::Ordering::Acquire)).filter(|&p| p != 0)
    }
    pub(super) fn set(&self, pointer: usize) {
        self.0.store(pointer, std::sync::atomic::Ordering::Release);
    }
}

/// The mapped base of the parameters ring (`table_mirror::patch_slice`). Who writes through it tells `slice_lines`.
pub(crate) fn parameters_base() -> Option<usize> {
    PARAMETERS.get()
}

/// Whether the parameters block's memory is `HOST_COHERENT`. `Class::Upload`
/// asks for it; the memory type the driver picks is the answer, and a host write
/// reaches the GPU without a flush only when it is.
pub(super) static PARAMETERS_COHERENT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(true);

/// One draw's parameter slice: 64 `u64` root-argument slots (bytes 0..512)
/// plus 64 `u64` slots (128 `u32`s, bytes 512..1024) for inline 32-bit root
/// constants (`Set*Root32BitConstant(s)`), 1024 bytes total (a multiple of
/// 256, satisfying every GPU's `minStorageBufferOffsetAlignment`).
pub const PARAMETERS_SLICE_BYTES: u64 = 1024;

/// Ring capacity: 65,536 per-draw parameter slices = 32 MiB.
///
/// It was 4,096 (2 MiB), which a scene load overruns: the 60 s saved-profile
/// run recorded a submission with 31,807 slices, and 39,547 slices were
/// overwritten while the submission that named them had not run. A slice that
/// is rewritten under a draw that has not executed is that draw reading
/// another draw's root arguments -- wrong addresses, wrong descriptors, and on
/// this driver a hang (Xid 109 CTX SWITCH TIMEOUT at 41.6 s).
///
/// [`write_slice`] now also waits for the GPU before reusing a slice it has
/// not reached, so the size only decides how often that wait happens.
pub const PARAMETERS_SLICES: u64 = 65_536;

/// Total size of the parameters ring buffer.
pub const PARAMETERS_BYTES: u64 = PARAMETERS_SLICE_BYTES * PARAMETERS_SLICES;

/// The device address of the parameter ring (0 until the descriptor-buffer
/// path made it): what a heap pipeline's `PUSH_ADDRESS` block is offset from.
pub(super) static PARAMETERS_ADDRESS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The device address of byte `offset` of the parameter ring, or `None`.
pub fn parameters_address(offset: u64) -> Option<u64> {
    match PARAMETERS_ADDRESS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => None,
        base => Some(base + offset),
    }
}

#[repr(align(64))]
pub(super) struct CacheAligned<T>(pub(super) T);

pub(super) static PARAMETERS_RING: CacheAligned<std::sync::atomic::AtomicU64> =
    CacheAligned(std::sync::atomic::AtomicU64::new(0));
static LAST_PARAM_OFFSET: CacheAligned<std::sync::atomic::AtomicU32> =
    CacheAligned(std::sync::atomic::AtomicU32::new(0));

/// The `u64` of a slice that says *which* slice it is (slot 63, the last of the
/// 64 a 512-byte slice holds).
///
/// `VICTORY_SLICE_STAMP=1` writes a counter there, and
/// `VICTORY_VERTEX_TEST=slice` exports it from a vertex program as colour. A
/// draw whose block reads zeros is then two different facts -- the block is
/// not bound, or it is bound to a slice nobody wrote -- and only the number
/// distinguishes them from a draw that read the slice the host had just
/// published. It is off by default because a signature could name slot 63;
/// when one does, the stamp is skipped rather than clobbering it.
pub const SLICE_STAMP_SLOT: u32 = 63;

/// The slot that carries the slice's own *index* (`offset / 512`) when the
/// stamping is on, so a shader's pixel can be compared with the index the
/// host's log names for the slice it last wrote: equal means the binding
/// reached the shader, different means it read an older slice, and the
/// difference is how many writes stale.
pub const SLICE_INDEX_SLOT: u32 = 62;

/// The slot that carries the *serial* of the publish that wrote the slice: one
/// per [`write_parameters`] call, so a shader can say which publish its draw
/// read while the host's log says which publish was last. The two numbers are
/// the staleness in publishes, not an inference about a sampled log line.
pub const SLICE_SERIAL_SLOT: u32 = 61;

/// The slot that carries the address of `VICTORY_PTR_CHECK`'s imported-range
/// table (`crate::sanitize`), so a guarded shader reads it from the same
/// parameter block as every other root argument.
///
/// A parameter-block slot rather than a push constant: a console root
/// argument already reaches the shader through this block
/// (`PARAMETERS_SET`), and a push constant would need a producer that does
/// not exist plus a user of the one that does. Slots 61-63 are the slice
/// stamping's (off by default, `VICTORY_SLICE_STAMP=1`); this one is only
/// written when the pointer check is on, so the two can be on together
/// without fighting over a slot only if the stamping keeps to its own two.
pub const POINTER_CHECK_SLOT: u32 = 62;

/// Cached env switch encoded as `0` = uninitialized, `1` = false, `2` = true.
#[inline(always)]
pub(super) fn cached_flag(slot: &std::sync::atomic::AtomicU8, init: fn() -> bool) -> bool {
    match slot.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_cached_flag(slot, init),
    }
}

#[cold]
#[inline(never)]
fn init_cached_flag(slot: &std::sync::atomic::AtomicU8, init: fn() -> bool) -> bool {
    let on = init();
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Release);
    on
}

static SLICE_STAMPING: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static SLICE_SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static LAST_STAMP: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn init_stamping() -> bool {
    std::env::var_os("VICTORY_SLICE_STAMP").is_some_and(|v| v == "1")
}

#[inline(always)]
fn stamping() -> bool {
    cached_flag(&SLICE_STAMPING, init_stamping)
}

/// The stamp the last written slice carries: the number a shader's `slice`
/// pixel is compared against, and zero when the stamping is off.
pub fn last_stamp() -> u32 {
    LAST_STAMP.load(std::sync::atomic::Ordering::Relaxed)
}

/// Returns the dynamic byte offset of the most recently published parameter slice.
pub fn last_parameters_offset() -> u32 {
    LAST_PARAM_OFFSET.0.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether a slice is nothing but its words, the guard table's address among them: no serial stamp and no probe.
pub fn slice_reusable() -> bool {
    !stamping() && crate::mesh_probe::address().is_none()
}

/// A graphics publish kept the slice at `offset` instead of writing one: it is the last published all the same.
pub fn note_reused_parameters(offset: u32) {
    LAST_PARAM_OFFSET.0.store(offset, std::sync::atomic::Ordering::Relaxed);
}

/// [`write_parameters`] for a compute dispatch: a slice of its own that does
/// not become [`last_parameters_offset`], which graphics binds re-read.
pub fn write_compute_parameters(words: &[(u32, u64)]) -> u32 {
    write_slice(words)
}

/// Like [`write_compute_parameters`], also returning the ring lap just written so callers skip
/// re-loading `slice_carry::lap_of`.
pub fn write_compute_parameters_with_lap(words: &[(u32, u64)]) -> (u32, u64) {
    write_slice_with_lap(words)
}

/// A copy of `len` bytes of the parameters ring at byte `offset`: what a frame
/// capture keeps of the slices its draws read. `None` before the block exists
/// or past its end.
pub fn read_parameters(offset: u64, len: u64) -> Option<Vec<u8>> {
    let base = PARAMETERS.get()?;
    if offset.checked_add(len)? > PARAMETERS_BYTES {
        return None;
    }
    let mut out = vec![0u8; len as usize];
    // SAFETY: the ring is mapped for the process's life with `PARAMETERS_BYTES`
    // bytes and the range was just bounds-checked.
    unsafe { std::ptr::copy_nonoverlapping((base + offset as usize) as *const u8, out.as_mut_ptr(), len as usize) };
    Some(out)
}

/// Like [`read_parameters`] over the whole ring, but only the 1 KiB slices that start at
/// `offsets` (byte offsets, `span` bytes each) are read from the mapping; every other byte of the
/// returned `PARAMETERS_BYTES` vector stays zero. The ring is write-combined memory and a full
/// read of it took ~2 s on the title's thread (a world capture stalled the title that long).
/// `len` bytes of the parameters ring from `offset` (clamped to the ring), copied now: a capture
/// reading one block's root slots at submission, without copying the whole ring.
pub fn read_parameter_span(offset: u64, len: u64) -> Option<Vec<u8>> {
    let base = PARAMETERS.get()?;
    let end = offset.saturating_add(len).min(PARAMETERS_BYTES);
    if offset >= end {
        return None;
    }
    let mut out = vec![0u8; (end - offset) as usize];
    // SAFETY: `offset..end` is inside the ring, which stays mapped for the process's life.
    unsafe { std::ptr::copy_nonoverlapping((base + offset as usize) as *const u8, out.as_mut_ptr(), out.len()) };
    Some(out)
}

const PARAMETER_SLICE_WORDS: usize = (PARAMETERS_SLICES as usize).div_ceil(64);

/// Marks the 1 KiB parameter slices touched by each `(byte_offset, byte_span)` pair in a bitset.
pub(super) fn mark_slice_bits(offsets: impl IntoIterator<Item = (u64, u64)>) -> [u64; PARAMETER_SLICE_WORDS] {
    let mut bits = [0u64; PARAMETER_SLICE_WORDS];
    for (off, span) in offsets {
        let first = off / PARAMETERS_SLICE_BYTES;
        if first >= PARAMETERS_SLICES {
            continue;
        }
        let last = (off.saturating_add(span.max(1) - 1) / PARAMETERS_SLICE_BYTES)
            .min(PARAMETERS_SLICES - 1);
        for s in first..=last {
            let idx = s as usize;
            bits[idx / 64] |= 1u64 << (idx % 64);
        }
    }
    bits
}

pub fn read_parameter_slices(offsets: impl IntoIterator<Item = (u64, u64)>) -> Option<Vec<u8>> {
    let base = PARAMETERS.get()?;
    let mut out = vec![0u8; PARAMETERS_BYTES as usize];
    let bits = mark_slice_bits(offsets);
    for (word_idx, mut word) in bits.into_iter().enumerate() {
        while word != 0 {
            let bit = word.trailing_zeros() as usize;
            word &= word - 1;
            let s = word_idx * 64 + bit;
            if s < PARAMETERS_SLICES as usize {
                let at = s * PARAMETERS_SLICE_BYTES as usize;
                // SAFETY: `at + slice` is inside the ring (`s < PARAMETERS_SLICES`), mapped for the process's life.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        (base + at) as *const u8,
                        out.as_mut_ptr().add(at),
                        PARAMETERS_SLICE_BYTES as usize,
                    )
                };
            }
        }
    }
    Some(out)
}

/// Overwrites the start of the parameters ring with `bytes`: a frame replay
/// restoring the slices a capture kept. `false` when the block does not exist
/// or `bytes` is longer than it.
pub fn restore_parameters(bytes: &[u8]) -> bool {
    let Some(base) = PARAMETERS.get() else { return false };
    if bytes.len() as u64 > PARAMETERS_BYTES {
        return false;
    }
    // SAFETY: the ring is mapped for the process's life with `PARAMETERS_BYTES` bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), base as *mut u8, bytes.len()) };
    slice_lines::restored(bytes.len());
    true
}

/// Writes the root argument at each slot into a fresh 512-byte slice of the
/// parameters ring buffer and returns its dynamic byte offset.
pub fn write_parameters(words: &[(u32, u64)]) -> u32 {
    write_parameters_with_lap(words).0
}

/// Like [`write_parameters`], also returning the ring lap just written.
pub fn write_parameters_with_lap(words: &[(u32, u64)]) -> (u32, u64) {
    let (off, lap) = write_slice_with_lap(words);
    LAST_PARAM_OFFSET.0.store(off, std::sync::atomic::Ordering::Relaxed);
    // The offset a push must name to read this write. Two numbers, one line:
    // a shader that loads zeros while the host wrote an address is either a
    // different slice (these disagree) or the same one (they agree, and the
    // fault is elsewhere).
    {
        // Counted per thread: a shared counter was a contended line on every publish.
        thread_local! { static SAID: std::cell::Cell<u64> = const { std::cell::Cell::new(0) }; }
        let n = SAID.with(|c| {
            c.set(c.get() + 1);
            c.get()
        });
        if n <= 8 || n.is_power_of_two() {
            tracing::info!(
                serial = PUBLISH_SERIAL.0.load(std::sync::atomic::Ordering::Relaxed),
                offset = off,
                slice = off / PARAMETERS_SLICE_BYTES as u32,
                stamp = last_stamp(),
                words = words.len(),
                first = words
                    .first()
                    .map(|(slot, at)| format!("{slot}:{at:#x}"))
                    .unwrap_or_default(),
                "the block a frame reads was written"
            );
        }
    }
    (off, lap)
}

/// The number of stamped publishes [`write_slice`] has made: the serial a slice
/// carries in [`SLICE_SERIAL_SLOT`] when `VICTORY_SLICE_STAMP=1`.
pub(super) static PUBLISH_SERIAL: CacheAligned<std::sync::atomic::AtomicU64> =
    CacheAligned(std::sync::atomic::AtomicU64::new(0));

/// Test hook: 0 = the switch decides, 1 = compose, 2 = in place.
#[cfg(test)]
pub(super) static COMPOSE_FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

static SLICE_COMPOSE_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static ROOT_DISPATCH_FAST_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static ROOT_DISPATCH_FAST_FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn init_slice_compose() -> bool {
    std::env::var_os("VICTORY_SLICE_COMPOSE").is_none_or(|v| v != "0")
}

fn init_root_dispatch_fast() -> bool {
    std::env::var("VICTORY_ROOT_DISPATCH_FAST")
        .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"))
}

/// `VICTORY_ROOT_DISPATCH_FAST=1` (default OFF, runtime, no warm): enables the streamlined
/// root-argument, parameter-slice publish, and compute-dispatch fast paths across
/// `victory-vulkan` and `victory-gpu`.
#[inline(always)]
pub fn root_dispatch_fast() -> bool {
    match ROOT_DISPATCH_FAST_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    cached_flag(&ROOT_DISPATCH_FAST_STATE, init_root_dispatch_fast)
}

/// Test/bench override for [`root_dispatch_fast`]: `0` = env, `1` = on, `2` = off.
#[doc(hidden)]
pub fn force_root_dispatch_fast(mode: u8) {
    ROOT_DISPATCH_FAST_FORCE.store(mode, std::sync::atomic::Ordering::Relaxed);
}

/// `VICTORY_SLICE_COMPOSE` (default on, `=0` = zero the slice in the ring and patch it in place).
#[inline(always)]
fn slice_compose() -> bool {
    #[cfg(test)]
    match COMPOSE_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    cached_flag(&SLICE_COMPOSE_STATE, init_slice_compose)
}

static PTR_CHECK_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[inline(always)]
fn ptr_check_enabled() -> bool {
    cached_flag(&PTR_CHECK_STATE, crate::command::pointer_check_enabled)
}

#[inline(always)]
pub(super) fn next_publish_serial(is_stamping: bool) -> u64 {
    if is_stamping {
        PUBLISH_SERIAL.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
    } else {
        0
    }
}

/// Populates `u64_ptr` (pointing to `PARAMETERS_SLICE_BYTES` zeroed bytes).
///
/// # Safety
/// `u64_ptr` must be valid for unaligned writes across `PARAMETERS_SLICE_BYTES` bytes.
#[inline]
pub(super) unsafe fn fill_slice(
    u64_ptr: *mut u64,
    words: &[(u32, u64)],
    seq_index: u64,
    is_stamping: bool,
    serial: u64,
) {
    unsafe {
        const SLOTS: usize = (PARAMETERS_SLICE_BYTES / 8) as usize;
        const SEEN_SERIAL: u8 = 1 << 0;
        const SEEN_INDEX_OR_PTR: u8 = 1 << 1;
        const SEEN_STAMP: u8 = 1 << 2;
        const SEEN_MESH_PROBE: u8 = 1 << 3;
        const _: () = assert!(POINTER_CHECK_SLOT == SLICE_INDEX_SLOT);
        let mut seen = 0u8;
        for &(slot, value) in words {
            let idx = slot as usize;
            if idx >= SLOTS {
                continue;
            }
            if slot == SLICE_SERIAL_SLOT {
                seen |= SEEN_SERIAL;
            } else if slot == SLICE_INDEX_SLOT {
                seen |= SEEN_INDEX_OR_PTR;
            } else if slot == SLICE_STAMP_SLOT {
                seen |= SEEN_STAMP;
            }
            if slot == crate::mesh_probe::SLOT {
                seen |= SEEN_MESH_PROBE;
            }
            u64_ptr.add(idx).write_unaligned(value);
        }
        // `VICTORY_PTR_CHECK`: the guard reads the imported-range table's
        // address from [`POINTER_CHECK_SLOT`], so every slice carries it. Only
        // when the switch is on — unset, the slot keeps whatever the title
        // wrote there and the guard's null test refuses every access, so an
        // unchecked run is unaffected.
        if ptr_check_enabled()
            && (seen & SEEN_INDEX_OR_PTR) == 0
            && let Some(address) = crate::sanitize::table_address()
        {
            u64_ptr
                .add(POINTER_CHECK_SLOT as usize)
                .write_unaligned(address);
        }
        if is_stamping && (seen & (SEEN_STAMP | SEEN_INDEX_OR_PTR)) == 0 {
            let seq = SLICE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            LAST_STAMP.store(seq, std::sync::atomic::Ordering::Relaxed);
            u64_ptr
                .add(SLICE_STAMP_SLOT as usize)
                .write_unaligned(u64::from(seq));
            u64_ptr
                .add(SLICE_INDEX_SLOT as usize)
                .write_unaligned(seq_index);
        }
        // `VICTORY_MESH_PROBE`: the counter buffer, in the slot the stamping would take.
        if !is_stamping
            && (seen & SEEN_MESH_PROBE) == 0
            && let Some(address) = crate::mesh_probe::address()
        {
            u64_ptr
                .add(crate::mesh_probe::SLOT as usize)
                .write_unaligned(address);
        }
        if is_stamping && (seen & SEEN_SERIAL) == 0 {
            u64_ptr
                .add(SLICE_SERIAL_SLOT as usize)
                .write_unaligned(serial);
        }
    }
}

pub(super) fn write_slice(words: &[(u32, u64)]) -> u32 {
    write_slice_with_lap(words).0
}

pub(super) fn write_slice_with_lap(words: &[(u32, u64)]) -> (u32, u64) {
    let Some(base) = PARAMETERS.get() else {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 3 {
            tracing::warn!(
                words = words.len(),
                "root arguments written before the block exists"
            );
        }
        return (0, 0);
    };
    let fast = root_dispatch_fast();
    let is_stamping = stamping();
    let serial = next_publish_serial(is_stamping);
    trace_words(words);
    // The GPU must have run everything that carried this slice before it is
    // rewritten: a draw whose root arguments are replaced under it reads
    // another draw's addresses. Only after a full lap is any wait possible, so
    // the steady state is one `vkGetSemaphoreCounterValue` per slice and a
    // wait only when the ring actually laps the GPU. A slice whose carrier is
    // not issued yet (a list held behind a title `Wait`) is skipped, a bounded
    // number of times (`crate::slice_carry`).
    let mut tries = 0;
    let (turn, clean_claim) = loop {
        let turn = PARAMETERS_RING.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        tries += 1;
        let idx = turn % PARAMETERS_SLICES;
        let lap = turn / PARAMETERS_SLICES;
        let (claimed, clean) = crate::stats::claim_slice_fast(idx, lap);
        if claimed {
            break (turn, clean);
        }
        if tries >= 64 {
            crate::slice_carry::FORCED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            break (turn, false);
        }
    };
    let idx = turn % PARAMETERS_SLICES;
    let lap = turn / PARAMETERS_SLICES;
    let byte_offset = (idx * PARAMETERS_SLICE_BYTES) as usize;
    let seq_index = u64::from(idx);
    if fast {
        crate::stats::slice_written_fast(seq_index, lap, clean_claim);
    } else {
        crate::stats::slice_written(seq_index, lap);
    }
    // SAFETY: the ring buffer is mapped for the process's life with size
    // `PARAMETERS_BYTES`; `byte_offset + PARAMETERS_SLICE_BYTES <= PARAMETERS_BYTES`.
    unsafe {
        let slice_ptr = (base as *mut u8).add(byte_offset);
        // `VICTORY_SLICE_COMPOSE` (default on): the slice is built in a stack copy and written to the ring once, line by line.
        // The ring is write-combined memory: zeroing 1 KiB and then patching its lines word by word opens the combining
        // buffers again for lines already pushed out.
        if slice_compose() {
            let mut staged = [0u64; (PARAMETERS_SLICE_BYTES / 8) as usize];
            if fast && !is_stamping && !ptr_check_enabled() && crate::mesh_probe::address().is_none() {
                const SLOTS: usize = (PARAMETERS_SLICE_BYTES / 8) as usize;
                let dst = staged.as_mut_ptr();
                for &(slot, value) in words {
                    let s = slot as usize;
                    if s < SLOTS {
                        dst.add(s).write(value);
                    }
                }
            } else {
                fill_slice(staged.as_mut_ptr(), words, seq_index, is_stamping, serial);
            }
            if slice_lines::enabled() {
                slice_lines::write(idx as usize, slice_ptr, &staged);
            } else {
                std::ptr::copy_nonoverlapping(staged.as_ptr(), slice_ptr.cast::<u64>(), staged.len());
                slice_lines::whole(idx as usize);
            }
        } else {
            std::ptr::write_bytes(slice_ptr, 0, PARAMETERS_SLICE_BYTES as usize);
            fill_slice(slice_ptr.cast::<u64>(), words, seq_index, is_stamping, serial);
            slice_lines::whole(idx as usize);
        }
    }
    (byte_offset as u32, lap)
}

#[inline(always)]
fn trace_words(words: &[(u32, u64)]) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SAID: AtomicU64 = AtomicU64::new(0);
    // Read first: past the first four this is a load of a line nobody writes any more.
    if SAID.load(Ordering::Relaxed) < 4 {
        trace_words_cold(&SAID, words);
    }
}

#[cold]
#[inline(never)]
fn trace_words_cold(said: &std::sync::atomic::AtomicU64, words: &[(u32, u64)]) {
    if said.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::info!(
            words = ?words.iter().take(4).collect::<Vec<_>>(),
            "root arguments written into the block"
        );
    }
}
