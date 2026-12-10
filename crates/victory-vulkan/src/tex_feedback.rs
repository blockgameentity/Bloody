//! `VICTORY_TEX_FEEDBACK=1` host half: two sampled-slot bitmaps (32 KiB each) in BAR-visible upload memory.
//! The pointer-guard header's `u64` at [`HEADER_SAMPLED_AT`] names the one the GPU marks; each [`take`] flips
//! it to the other and returns the one flipped away at the *previous* take (idle for a whole interval, so no
//! wait is needed), clearing it. A census, not a ledger: marks by invocations that loaded the old pointer
//! land in a bitmap read later or cleared with it. Contract: `victory_shader::emit`.

use parking_lot::Mutex;
/// Mirrors `victory_shader::emit` (this crate does not depend on it; `victory-gpu` tests the equality).
pub const HEADER_SAMPLED_AT: u32 = 24;
pub const SAMPLED_MARK_BITS: u32 = 262_144;

/// Words of one bitmap.
pub const WORDS: usize = (SAMPLED_MARK_BITS / 32) as usize;
const BYTES: usize = WORDS * 4;

struct Maps {
    ptr: [usize; 2],
    addr: [u64; 2],
    live: usize,
    header: usize,
}

static MAPS: Mutex<Option<Maps>> = Mutex::new(None);

pub fn requested() -> bool {
    std::env::var_os("VICTORY_TEX_FEEDBACK").is_some_and(|v| v == "1")
}

/// Allocates both bitmaps and points the header at the first. `header` is the mapped guard header.
pub fn open(device: &crate::device::Device, header: usize) -> Result<(), String> {
    if !requested() || MAPS.lock().is_some() {
        return Ok(());
    }
    // SAFETY: as the table heap in `sanitize::open`: the heap is never freed.
    let heap = unsafe { device.heap(crate::resource::Class::Upload, 2 * BYTES as u64)? };
    let (Some(addr), Some(at)) = (heap.address(), heap.pointer()) else {
        return Err("the feedback heap is not addressable or not mapped".into());
    };
    std::mem::forget(heap);
    let base = at.as_ptr() as usize;
    // SAFETY: fresh mapping of 2 * BYTES.
    unsafe { std::ptr::write_bytes(base as *mut u8, 0, 2 * BYTES) };
    let m = Maps { ptr: [base, base + BYTES], addr: [addr, addr + BYTES as u64], live: 0, header };
    // SAFETY: the header is mapped; an aligned 8-byte store.
    unsafe { std::ptr::write_volatile((header + HEADER_SAMPLED_AT as usize) as *mut u64, m.addr[0].to_le()) };
    tracing::info!(address = format_args!("{addr:#x}"), bytes = 2 * BYTES, "VICTORY_TEX_FEEDBACK: sampled-slot bitmaps published");
    *MAPS.lock() = Some(m);
    Ok(())
}

/// Whether the bitmaps exist (the switch is on and the device could make them).
pub fn active() -> bool {
    MAPS.lock().is_some()
}

/// Flips the GPU to the other bitmap and returns the slots (set bits) of the one it was writing, cleared.
/// A mark by an invocation that loaded the old pointer just before the flip lands in the cleared bitmap and
/// is seen at the take after next: late, never lost, and no sleep on the caller.
pub fn take() -> Option<Vec<u32>> {
    let mut g = MAPS.lock();
    let m = g.as_mut()?;
    let old = m.live;
    m.live ^= 1;
    // SAFETY: the header is mapped; an aligned 8-byte store.
    unsafe { std::ptr::write_volatile((m.header + HEADER_SAMPLED_AT as usize) as *mut u64, m.addr[m.live].to_le()) };
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    Some(drain(m.ptr[old]))
}

/// Slots whose bit is set in the bitmap at `ptr`, cleared afterwards.
fn drain(ptr: usize) -> Vec<u32> {
    let mut slots = Vec::new();
    // SAFETY: a mapped bitmap of WORDS u32; volatile reads of GPU-written memory.
    unsafe {
        for w in 0..WORDS {
            let word = std::ptr::read_volatile((ptr as *const u32).add(w));
            if word != 0 {
                let mut bits = word;
                while bits != 0 {
                    slots.push(w as u32 * 32 + bits.trailing_zeros());
                    bits &= bits - 1;
                }
            }
        }
        std::ptr::write_bytes(ptr as *mut u8, 0, BYTES);
    }
    slots
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drain_lists_set_bits_in_order_and_clears() {
        let mut words = vec![0u32; WORDS];
        for slot in [1u32, 31, 32, 262_143] {
            words[(slot / 32) as usize] |= 1 << (slot % 32);
        }
        let slots = drain(words.as_ptr() as usize);
        assert_eq!(slots, vec![1, 31, 32, 262_143]);
        assert!(words.iter().all(|&w| w == 0), "cleared");
        assert!(drain(words.as_ptr() as usize).is_empty());
    }
}
