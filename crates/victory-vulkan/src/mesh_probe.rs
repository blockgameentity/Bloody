//! Host half of `VICTORY_MESH_PROBE` (`victory-spirv-emit`'s `mesh_probe`):
//! the counter buffer the translated mesh programs add to, its address in
//! parameter slot [`SLOT`] of every slice, and a once-a-second log of the
//! counts by program.

use std::collections::{BTreeSet, HashMap};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;

/// Must equal `victory_spirv_emit::emitter::mesh_probe::SLOT` (checked by a
/// `victory-gpu` test, the crate that sees both).
pub const SLOT: u32 = 61;
pub const BUCKETS: u32 = 4096;
pub const WORDS: u32 = 3;
const BYTES: u64 = BUCKETS as u64 * WORDS as u64 * 4;

/// Whether the probe is on (`VICTORY_MESH_PROBE=wcull` or `wcull:far`).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MESH_PROBE").is_ok_and(|v| v == "wcull" || v == "wcull:far"))
}

static ADDRESS: AtomicU64 = AtomicU64::new(0);
static HOST: AtomicU64 = AtomicU64::new(0);

/// The counter buffer's device address, once [`open`] made it.
pub fn address() -> Option<u64> {
    Some(ADDRESS.load(Relaxed)).filter(|a| *a != 0)
}

fn names() -> &'static Mutex<HashMap<u32, BTreeSet<String>>> {
    static N: OnceLock<Mutex<HashMap<u32, BTreeSet<String>>>> = OnceLock::new();
    N.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The bucket of a program hash: its first 16 hex digits modulo [`BUCKETS`].
pub fn bucket(hash: &str) -> u32 {
    let digits = &hash[..hash.len().min(16)];
    (u64::from_str_radix(digits, 16).unwrap_or(0) % u64::from(BUCKETS)) as u32
}

/// A mesh program `hash` named `label` was bound: what its bucket is called in the log.
pub fn note(hash: &str, label: &str) {
    if !enabled() {
        return;
    }
    let b = bucket(hash);
    let mut n = names().lock();
    let set = n.entry(b).or_default();
    if set.len() < 4 {
        set.insert(label.to_owned());
    }
}

/// Makes the counter buffer and starts the reader. Idempotent; nothing when off.
pub fn open(device: &crate::device::Device) -> Result<(), String> {
    if !enabled() || address().is_some() {
        return Ok(());
    }
    if !device.extensions.buffer_device_address {
        return Err("no bufferDeviceAddress: the mesh probe counts nothing".to_owned());
    }
    // SAFETY: the device is live and outlives the heap, which is never freed.
    let heap = unsafe { device.heap(crate::resource::Class::Upload, BYTES)? };
    let address = heap.address().ok_or("the mesh probe's heap has no device address")?;
    let at = heap.pointer().ok_or("the mesh probe's heap is not host-visible")?;
    std::mem::forget(heap);
    // SAFETY: `BYTES` mapped bytes, never freed (forgotten above).
    unsafe { std::ptr::write_bytes(at.as_ptr(), 0, BYTES as usize) };
    HOST.store(at.as_ptr() as u64, Relaxed);
    ADDRESS.store(address, Relaxed);
    tracing::warn!(address = format_args!("{address:#x}"), "VICTORY_MESH_PROBE: counting mesh positions (slot 61)");
    std::thread::Builder::new()
        .name("mesh-probe".into())
        .spawn(reader)
        .map_err(|e| format!("mesh probe reader: {e}"))?;
    Ok(())
}

/// The counters as the GPU left them: `(bucket, [vertices, bad w, far])` with any count.
fn read() -> Vec<(u32, [u64; 3])> {
    let host = HOST.load(Relaxed);
    if host == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for bucket in 0..BUCKETS {
        let mut w = [0u64; 3];
        for (k, v) in w.iter_mut().enumerate() {
            let at = host + (u64::from(bucket * WORDS) + k as u64) * 4;
            // SAFETY: inside the mapped, never-freed counter buffer; a torn read of a counter
            // the GPU is adding to is one count off, which a once-a-second log can take.
            *v = u64::from(unsafe { std::ptr::read_volatile(at as *const u32) });
        }
        if w[0] != 0 {
            out.push((bucket, w));
        }
    }
    out
}

fn reader() {
    let mut last: HashMap<u32, [u64; 3]> = HashMap::new();
    loop {
        std::thread::sleep(std::time::Duration::from_secs(1));
        let now = read();
        let changed = now.iter().any(|(b, w)| last.get(b) != Some(w));
        if !changed {
            continue;
        }
        let (mut verts, mut bad, mut far) = (0u64, 0u64, 0u64);
        for (_, w) in &now {
            verts += w[0];
            bad += w[1];
            far += w[2];
        }
        let mut rows: Vec<&(u32, [u64; 3])> = now.iter().filter(|(_, w)| w[1] + w[2] > 0).collect();
        rows.sort_by_key(|(_, w)| std::cmp::Reverse(w[1] * 4 + w[2]));
        let n = names().lock();
        let lines: Vec<String> = rows
            .iter()
            .take(15)
            .map(|(b, w)| {
                let delta = last.get(b).map_or(w[1], |l| w[1].saturating_sub(l[1]));
                let label = n.get(b).map(|s| s.iter().cloned().collect::<Vec<_>>().join("|")).unwrap_or_else(|| format!("bucket {b}"));
                format!("{label}: bad w {} (+{delta}/s), far {} of {} vertices", w[1], w[2], w[0])
            })
            .collect();
        drop(n);
        tracing::warn!(vertices = verts, bad_w = bad, far, programs = now.len(), top = ?lines, "mesh probe: positions by mesh program (cumulative)");
        last = now.into_iter().collect();
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn buckets_take_the_first_16_digits() {
        assert_eq!(super::bucket("0000000000001001"), 1);
        assert_eq!(super::bucket("be45bb1201a39982ffff"), super::bucket("be45bb1201a39982"));
    }
}
