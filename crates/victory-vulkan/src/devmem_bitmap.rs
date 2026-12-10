//! `VICTORY_DEVMEM_BITMAP=1` host half: two bitmaps in BAR-visible upload
//! memory (512 KiB each), the guard header's pointer flipped between them, the
//! idle one read and cleared. Contract: `victory_devmem::bitmap`.

use parking_lot::Mutex;
use victory_devmem::bitmap::{BYTES, HEADER_BITMAP_AT, WORDS};

struct Maps {
    ptr: [usize; 2],
    addr: [u64; 2],
    live: usize,
    header: usize,
}

static MAPS: Mutex<Option<Maps>> = Mutex::new(None);

pub fn requested() -> bool {
    std::env::var_os("VICTORY_DEVMEM_BITMAP").is_some_and(|v| v == "1")
}

/// Allocates both bitmaps and points the header at the first. `header` is the
/// mapped guard header (`sanitize_publish::Publisher::header_ptr`).
pub fn open(device: &crate::device::Device, header: usize) -> Result<(), String> {
    if !requested() || MAPS.lock().is_some() {
        return Ok(());
    }
    // SAFETY: as the table heap in `sanitize::open`: the heap is never freed.
    let heap = unsafe { device.heap(crate::resource::Class::Upload, 2 * BYTES as u64)? };
    let (Some(addr), Some(at)) = (heap.address(), heap.pointer()) else {
        return Err("the bitmap heap is not addressable or not mapped".into());
    };
    std::mem::forget(heap);
    let base = at.as_ptr() as usize;
    // SAFETY: fresh mapping of 2 * BYTES.
    unsafe { std::ptr::write_bytes(base as *mut u8, 0, 2 * BYTES) };
    let m = Maps { ptr: [base, base + BYTES], addr: [addr, addr + BYTES as u64], live: 0, header };
    // SAFETY: the header is mapped; an aligned 8-byte store.
    unsafe { std::ptr::write_volatile((header + HEADER_BITMAP_AT as usize) as *mut u64, m.addr[0].to_le()) };
    tracing::info!(address = format_args!("{addr:#x}"), bytes = 2 * BYTES, "VICTORY_DEVMEM_BITMAP: write bitmaps published");
    *MAPS.lock() = Some(m);
    Ok(())
}

/// Flips to the other bitmap and returns what the GPU left in the one it was
/// writing (cleared afterwards). Marks by invocations that had already loaded
/// the old pointer land in the returned words or are cleared with them: a
/// census, not a ledger.
pub fn take() -> Option<Vec<u32>> {
    let mut g = MAPS.lock();
    let m = g.as_mut()?;
    let old = m.live;
    m.live ^= 1;
    // SAFETY: the header is mapped; an aligned 8-byte store.
    unsafe { std::ptr::write_volatile((m.header + HEADER_BITMAP_AT as usize) as *mut u64, m.addr[m.live].to_le()) };
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    std::thread::sleep(std::time::Duration::from_millis(2));
    let mut out = vec![0u32; WORDS];
    // SAFETY: the old bitmap's mapping, WORDS u32; volatile reads of GPU-written memory.
    unsafe {
        for (i, w) in out.iter_mut().enumerate() {
            *w = std::ptr::read_volatile((m.ptr[old] as *const u32).add(i));
        }
        std::ptr::write_bytes(m.ptr[old] as *mut u8, 0, BYTES);
    }
    Some(out)
}
