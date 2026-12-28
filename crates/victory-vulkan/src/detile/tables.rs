//! Detile pattern tables, uploaded once per device and found again without the runner lock.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use ash::vk::Handle as _;

use super::{DetileShaders, RUNNER, RUNNER_WAIT, TABLE_BUF_BYTES, get_or_init};
use crate::device::Device;

const TLS_TABLE_SLOTS: usize = 32;

struct TlsTableEntry {
    hash: u64,
    bda: u64,
    words: Vec<u32>,
}

struct TlsTableCache {
    epoch: u64,
    device_raw: u64,
    entries: [Option<TlsTableEntry>; TLS_TABLE_SLOTS],
}

impl TlsTableCache {
    const fn empty() -> Self {
        Self {
            epoch: 0,
            device_raw: 0,
            entries: [const { None }; TLS_TABLE_SLOTS],
        }
    }

    fn reset_if_stale(&mut self, epoch: u64, raw: u64) {
        if self.epoch != epoch || self.device_raw != raw {
            self.epoch = epoch;
            self.device_raw = raw;
            for slot in &mut self.entries {
                *slot = None;
            }
        }
    }

    fn get(&mut self, epoch: u64, raw: u64, hash: u64, words: &[u32]) -> Option<u64> {
        self.reset_if_stale(epoch, raw);
        let slot = table_slot(hash);
        let e = self.entries[slot].as_ref()?;
        (e.hash == hash && e.words.as_slice() == words).then_some(e.bda)
    }

    fn insert(&mut self, epoch: u64, raw: u64, hash: u64, words: &[u32], bda: u64) {
        self.reset_if_stale(epoch, raw);
        let slot = table_slot(hash);
        self.entries[slot] = Some(TlsTableEntry {
            hash,
            bda,
            words: words.to_vec(),
        });
    }
}

#[inline]
fn hash_table_words(words: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &w in words {
        h = (h ^ u64::from(w)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn table_slot(hash: u64) -> usize {
    ((hash ^ (hash >> 32)) as usize) & (TLS_TABLE_SLOTS - 1)
}

thread_local! {
    static TLS_TABLES: RefCell<TlsTableCache> = const { RefCell::new(TlsTableCache::empty()) };
}

/// Uploads (or returns the cached BDA of) a detile pattern table `[px..., py...]`.
pub fn upload_pattern_table(
    device: &Device,
    shaders: DetileShaders<'_>,
    words: &[u32],
) -> Result<u64, String> {
    // Read-mostly fast path: first check the thread-local direct-mapped cache
    // (zero RwLock traffic), then the shared map without taking the global
    // `RUNNER` lock (which a serial detile holds across its queue submit).
    // `VICTORY_TABLE_FAST=0` = old.
    let raw = device.device().handle().as_raw();
    let fast = table_fast();
    let hash = if fast { hash_table_words(words) } else { 0 };
    if fast {
        let epoch = SEEN_GEN.load(Acquire);
        if let Some(bda) = TLS_TABLES.with(|c| c.borrow_mut().get(epoch, raw, hash, words)) {
            return Ok(bda);
        }
        let hit = {
            let seen = SEEN_TABLES.read();
            if seen.0 == raw {
                seen.1.get(words).copied()
            } else {
                None
            }
        };
        if let Some(bda) = hit {
            TLS_TABLES.with(|c| c.borrow_mut().insert(epoch, raw, hash, words, bda));
            return Ok(bda);
        }
    }
    let mut guard = RUNNER_WAIT.lock(&RUNNER);
    let runner = get_or_init(&mut guard, device, shaders)?;
    if let Some(&bda) = runner.tables.get(words) {
        if fast {
            let epoch = publish_table(raw, words, bda);
            TLS_TABLES.with(|c| c.borrow_mut().insert(epoch, raw, hash, words, bda));
        }
        return Ok(bda);
    }
    let bytes = std::mem::size_of_val(words) as u64;
    let aligned = (runner.table_cursor + 15) & !15;
    if aligned + bytes > TABLE_BUF_BYTES {
        return Err("P5(b) detile pattern table buffer full".to_owned());
    }
    // SAFETY: `table.ptr` is persistently mapped for `TABLE_BUF_BYTES` and
    // `aligned + bytes <= TABLE_BUF_BYTES`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            words.as_ptr().cast::<u8>(),
            runner.table.ptr.add(aligned as usize),
            bytes as usize,
        );
    }
    let bda = runner.table.bda + aligned;
    runner.table_cursor = aligned + bytes;
    runner.tables.insert(words.to_vec(), bda);
    if fast {
        let epoch = publish_table(raw, words, bda);
        TLS_TABLES.with(|c| c.borrow_mut().insert(epoch, raw, hash, words, bda));
    }
    Ok(bda)
}

type SeenTables = (u64, HashMap<Vec<u32>, u64>);
/// `(device, table words -> device address)`, a copy of `DetileRunner::tables`
/// readable without the runner lock.
static SEEN_TABLES: std::sync::LazyLock<parking_lot::RwLock<SeenTables>> =
    std::sync::LazyLock::new(|| parking_lot::RwLock::new((0, HashMap::new())));
/// Bumped whenever `SEEN_TABLES` is cleared/reset for a new device.
static SEEN_GEN: AtomicU64 = AtomicU64::new(0);

fn table_fast() -> bool {
    // 0 = uninitialized, 1 = disabled, 2 = enabled.
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let on = !std::env::var_os("VICTORY_TABLE_FAST").is_some_and(|v| v == "0");
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

fn publish_table(raw: u64, words: &[u32], bda: u64) -> u64 {
    let mut seen = SEEN_TABLES.write();
    let epoch = if seen.0 != raw {
        *seen = (raw, HashMap::new());
        SEEN_GEN.fetch_add(1, Release) + 1
    } else {
        SEEN_GEN.load(Relaxed)
    };
    seen.1.insert(words.to_vec(), bda);
    epoch
}

#[cfg(test)]
mod tests {
    #[test]
    fn tls_table_cache_hits_and_invalidates_on_gen_or_device_change() {
        use super::{TlsTableCache, hash_table_words};
        let mut cache = TlsTableCache::empty();
        let linear = [0u32, 0];
        let tiled: Vec<u32> = (0..128).collect();
        let h_lin = hash_table_words(&linear);
        let h_til = hash_table_words(&tiled);

        assert_eq!(cache.get(1, 0x100, h_lin, &linear), None);
        cache.insert(1, 0x100, h_lin, &linear, 0xAAA0);
        cache.insert(1, 0x100, h_til, &tiled, 0xBBB0);
        assert_eq!(cache.get(1, 0x100, h_lin, &linear), Some(0xAAA0));
        assert_eq!(cache.get(1, 0x100, h_til, &tiled), Some(0xBBB0));

        // Same hash, different words must miss.
        let other = [0u32, 1];
        assert_eq!(cache.get(1, 0x100, h_lin, &other), None);

        // Generation bump invalidates entries.
        assert_eq!(cache.get(2, 0x100, h_lin, &linear), None);
        assert_eq!(cache.get(2, 0x100, h_til, &tiled), None);

        // Device change invalidates entries.
        cache.insert(2, 0x100, h_lin, &linear, 0xCCC0);
        assert_eq!(cache.get(2, 0x100, h_lin, &linear), Some(0xCCC0));
        assert_eq!(cache.get(2, 0x200, h_lin, &linear), None);
    }
}
