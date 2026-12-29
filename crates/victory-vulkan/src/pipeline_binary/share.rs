//! One `VkPipelineBinaryKHR` for a binary that many pipelines carry
//! (default since 2026-12-25; `VICTORY_BINARY_SHARE=0` = a new object per create).
//!
//! NVIDIA's binaries of one pipeline are two: its code (tens of KiB) and one of exactly 2 MiB whose
//! key reads `..._NVDICT_...`, a zstd dictionary that is the same bytes in every pipeline (two
//! distinct contents in the 24,103 entries of one store; 48 of its 51 GB). A load imports ~2,165
//! entries, so `vkCreatePipelineBinariesKHR` made 2,165 objects of those 4.2 GiB. The extension lets
//! one binary object go into any number of creates, and deduplicating shared binaries is what its
//! keys are for. Here a binary of [`MIN_BYTES`] or more is made once per content and kept until the
//! device goes; every later create is handed the same object.
//!
//! Contents decide, never the key: that store holds two different dictionaries under one key.
//! The driver then keeps one copy: w259 held 11.5 GiB of PSS at 90 s against 16.2 GiB in w254 (2,764 creates
//! reused an object, 5.8 GB not imported), and all 16 places were taken, hence [`MOST`].

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use victory_pipeline::Binary;

/// Binaries below this are made per create: a pipeline's own code is tens of KiB.
pub(super) const MIN_BYTES: usize = 512 << 10;
/// Distinct binaries held at most (two dictionaries seen); past this they are made per create.
const MOST: usize = 64;

/// Whether this run asks for shared binaries.
pub(super) fn wanted() -> bool {
    wanted_in(std::env::var("VICTORY_BINARY_SHARE").ok().as_deref())
}

fn wanted_in(value: Option<&str>) -> bool {
    value.map(str::trim) != Some("0")
}

/// Whether this run asks to share any binary >= [`MIN_BYTES`], not only driver dictionaries
/// (`VICTORY_BINARY_SHARE_ALL=1`). Off by default: under `__GL_SHADER_DISK_CACHE=0` (no `NVDICT`),
/// shelving every >= 512 KiB code blob held 38 unique `VkPipelineBinaryKHR` handles forever in
/// driver host memory with 0 reuses (`s60-emit-slim-v2`).
fn share_all() -> bool {
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ALL.get_or_init(|| std::env::var("VICTORY_BINARY_SHARE_ALL").is_ok_and(|v| v.trim() == "1"))
}

/// Parses `VICTORY_BOOT_WARM_FAST` (default OFF; accepts `1|on|true`).
pub(super) fn boot_warm_fast_from(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true")
    )
}

/// Whether `VICTORY_BOOT_WARM_FAST` is enabled in this process.
pub(super) fn boot_warm_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| boot_warm_fast_from(std::env::var("VICTORY_BOOT_WARM_FAST").ok().as_deref()))
}

/// Zero-allocation pre-check: whether any binary is large enough to possibly be shared.
/// Because both dictionary and `share_all` paths require `data.len() >= MIN_BYTES`,
/// returning `false` guarantees `ids(binaries)` would yield all `None`.
#[inline]
pub(super) fn any_at_least_min(binaries: &[Binary]) -> bool {
    binaries.iter().any(|b| b.data.len() >= MIN_BYTES)
}

/// Whether `binary` looks like a shared driver dictionary (`..._NVDICT_...` or zstd dict magic).
pub(super) fn is_dictionary(b: &Binary) -> bool {
    b.data.len() >= MIN_BYTES
        && (b.key.windows(6).any(|w| w == b"NVDICT") || b.data.starts_with(&[0x37, 0xa4, 0x30, 0xec]))
}

/// What makes two binaries the same object: the driver's key and the data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Id {
    key: Vec<u8>,
    len: usize,
    hash: victory_core::hash::Hash,
}

/// The identity of each of `binaries` that should be shared on the shelf.
pub(super) fn ids(binaries: &[Binary]) -> smallvec::SmallVec<[Option<Id>; 4]> {
    ids_with(binaries, share_all())
}

pub(super) fn ids_with(binaries: &[Binary], all_large: bool) -> smallvec::SmallVec<[Option<Id>; 4]> {
    binaries
        .iter()
        .map(|b| {
            let keep = if all_large { b.data.len() >= MIN_BYTES } else { is_dictionary(b) };
            keep.then(|| Id {
                key: b.key.clone(),
                len: b.data.len(),
                hash: victory_core::hash::hash(&b.data),
            })
        })
        .collect()
}

/// The handles for one create.
#[derive(Debug)]
pub(super) struct Set<H> {
    /// In the order of the entry's binaries.
    pub handles: smallvec::SmallVec<[H; 4]>,
    /// Those made for this create alone: destroyed after it.
    pub owned: smallvec::SmallVec<[H; 4]>,
    /// Whether any handle in `handles` stays on the shelf.
    pub shared: bool,
}

/// The kept binary objects. `H` is the handle (a plain id in the tests).
pub(super) struct Shelf<H> {
    held: Mutex<Vec<(Id, H)>>,
    /// Set when a create with a kept handle failed and the same entry without it did not.
    off: AtomicBool,
    reused: AtomicU64,
    reused_bytes: AtomicU64,
}

impl<H> Default for Shelf<H> {
    fn default() -> Self {
        Shelf { held: Mutex::new(Vec::new()), off: AtomicBool::new(false), reused: AtomicU64::new(0), reused_bytes: AtomicU64::new(0) }
    }
}

impl<H: Copy> Shelf<H> {
    /// The handles of one entry: kept ones for the ids already on the shelf, the rest from
    /// `make(indices)` (one handle per index, in that order), the shareable ones of those kept.
    pub fn assemble(
        &self,
        ids: &[Option<Id>],
        make: impl FnOnce(&[usize]) -> Result<smallvec::SmallVec<[H; 4]>, String>,
    ) -> Result<Set<H>, String> {
        let mut found: smallvec::SmallVec<[Option<H>; 4]> = {
            let held = self.held.lock();
            ids.iter().map(|id| id.as_ref().and_then(|id| held.iter().find(|(k, _)| k == id).map(|(_, h)| *h))).collect()
        };
        let mut shared = false;
        for (id, h) in ids.iter().zip(&found) {
            if let (Some(id), Some(_)) = (id, h) {
                shared = true;
                self.reused.fetch_add(1, Relaxed);
                self.reused_bytes.fetch_add(id.len as u64, Relaxed);
            }
        }
        let missing: smallvec::SmallVec<[usize; 4]> = (0..ids.len()).filter(|&i| found[i].is_none()).collect();
        let mut owned = smallvec::SmallVec::new();
        if !missing.is_empty() {
            let made = make(&missing)?;
            debug_assert_eq!(made.len(), missing.len());
            for (&i, h) in missing.iter().zip(made) {
                found[i] = Some(h);
                match &ids[i] {
                    Some(id) if self.keep(id, h) => shared = true,
                    _ => owned.push(h),
                }
            }
        }
        let handles = found.into_iter().map(|h| h.expect("a handle for every binary")).collect();
        Ok(Set { handles, owned, shared })
    }

    /// Puts `h` on the shelf; `false` if it stays the caller's (another thread was first, or full).
    fn keep(&self, id: &Id, h: H) -> bool {
        let mut held = self.held.lock();
        if held.len() >= MOST || held.iter().any(|(k, _)| k == id) {
            return false;
        }
        tracing::info!(kib = id.len >> 10, held = held.len() + 1, "pipeline binaries: a large binary is now one object for every create");
        held.push((id.clone(), h));
        true
    }

    pub fn off(&self) -> bool {
        self.off.load(Relaxed)
    }

    /// No more sharing in this run; what is held stays until [`Shelf::take`].
    pub fn switch_off(&self) {
        self.off.store(true, Relaxed);
    }

    /// Every kept handle, for the caller to destroy.
    pub fn take(&self) -> Vec<H> {
        std::mem::take(&mut *self.held.lock()).into_iter().map(|(_, h)| h).collect()
    }

    /// `(objects held, creates that reused one, bytes those did not import)`.
    pub fn counts(&self) -> (u64, u64, u64) {
        (self.held.lock().len() as u64, self.reused.load(Relaxed), self.reused_bytes.load(Relaxed))
    }
}

/// Runs `attempt` with the shelf, then without it when the shared form fails: a driver that refuses
/// a kept object must not make the store's entries read as broken (they are removed on a failure).
pub(super) fn with_fallback<H: Copy, T>(
    shelf: Option<&Shelf<H>>,
    mut attempt: impl FnMut(Option<&Shelf<H>>) -> (Result<T, String>, bool),
) -> Result<T, String> {
    let shelf = shelf.filter(|s| !s.off());
    let (result, used) = attempt(shelf);
    let Err(why) = result else { return result };
    if !used {
        return Err(why);
    }
    let again = attempt(None).0;
    if again.is_ok() {
        if let Some(shelf) = shelf {
            shelf.switch_off();
        }
        tracing::warn!(%why, "pipeline binaries: the create with a shared binary failed and its own copy worked; sharing is off for this run");
    }
    again
}

#[cfg(test)]
mod tests {
    use super::*;

    fn binary(key: u8, byte: u8, len: usize) -> Binary {
        Binary { key: vec![key; 20], data: vec![byte; len] }
    }

    fn dict_binary(key: &[u8], byte: u8, len: usize) -> Binary {
        let mut data = vec![byte; len];
        if data.len() >= 4 {
            data[..4].copy_from_slice(&[0x37, 0xa4, 0x30, 0xec]);
        }
        Binary { key: key.to_vec(), data }
    }

    #[test]
    fn only_a_zero_turns_it_off() {
        assert!(!wanted_in(Some("0")));
        assert!(!wanted_in(Some(" 0\n")));
        for on in [None, Some("1"), Some("")] {
            assert!(wanted_in(on), "{on:?}");
        }
    }

    #[test]
    fn only_shared_dictionaries_are_shelved_by_default() {
        let code = binary(1, 0xaa, MIN_BYTES * 2);
        let nvdict = Binary { key: b"x_NVDICT_y".to_vec(), data: vec![0xbb; MIN_BYTES] };
        let zstd_dict = dict_binary(b"plain_key", 0xcc, MIN_BYTES);
        let small_dict = dict_binary(b"x_NVDICT_y", 0xcc, MIN_BYTES - 1);
        let default_ids = ids_with(&[code.clone(), nvdict, zstd_dict, small_dict], false);
        assert!(default_ids[0].is_none(), "unique large shader code must not be pinned on the shelf");
        assert!(default_ids[1].is_some(), "NVDICT key must still be shared");
        assert!(default_ids[2].is_some(), "zstd dictionary magic must still be shared");
        assert!(default_ids[3].is_none(), "below MIN_BYTES stays per-create");
        let all_ids = ids_with(&[code], true);
        assert!(all_ids[0].is_some(), "VICTORY_BINARY_SHARE_ALL=1 preserves old behavior");
    }

    #[test]
    fn only_large_binaries_have_an_identity_and_contents_decide_it() {
        let ids = ids_with(&[
            binary(1, 1, MIN_BYTES - 1),
            binary(1, 1, MIN_BYTES),
            binary(1, 1, MIN_BYTES),
            binary(1, 2, MIN_BYTES),
            binary(2, 1, MIN_BYTES),
        ], true);
        assert!(ids[0].is_none());
        assert_eq!(ids[1], ids[2]);
        assert_ne!(ids[1], ids[3], "the same key over other bytes is another binary");
        assert_ne!(ids[1], ids[4]);
    }

    /// Three creates of one dictionary and their own code: the dictionary is made once, the code
    /// every time and handed back for destruction.
    #[test]
    fn a_dictionary_is_made_once_and_kept_the_rest_is_the_creates_own() {
        let shelf = Shelf::<u32>::default();
        let mut next = 0u32;
        let mut made = Vec::new();
        for code in 0..3u8 {
            let ids = ids_with(&[binary(1, code, 4096), dict_binary(b"x_NVDICT_y", 9, MIN_BYTES)], false);
            let set = shelf
                .assemble(&ids, |missing| {
                    made.push(missing.to_vec());
                    Ok(missing.iter().map(|_| { next += 1; next }).collect())
                })
                .unwrap();
            assert!(set.shared);
            assert_eq!(set.handles.len(), 2);
            assert_eq!(set.handles[1], 2, "the first create's dictionary object, every time");
            assert_eq!(set.owned.as_slice(), &[set.handles[0]]);
        }
        assert_eq!(made, vec![vec![0, 1], vec![0], vec![0]]);
        assert_eq!(shelf.counts(), (1, 2, 2 * MIN_BYTES as u64));
        assert_eq!(shelf.take(), vec![2]);
        assert_eq!(shelf.counts().0, 0);
    }

    #[test]
    fn the_shelf_is_bounded_and_a_failed_make_keeps_nothing() {
        let shelf = Shelf::<u32>::default();
        let failed = shelf.assemble(&ids_with(&[binary(1, 1, MIN_BYTES)], true), |_| Err("no".to_owned()));
        assert_eq!(failed.unwrap_err(), "no");
        assert_eq!(shelf.counts().0, 0);
        for i in 0..MOST as u8 + 3 {
            let set = shelf.assemble(&ids_with(&[binary(i, i, MIN_BYTES)], true), |_| Ok(smallvec::smallvec![u32::from(i)])).unwrap();
            assert_eq!(set.owned.is_empty(), usize::from(i) < MOST);
        }
        assert_eq!(shelf.counts().0, MOST as u64);
    }

    #[test]
    fn a_shared_create_that_fails_is_redone_alone_and_turns_sharing_off_only_if_that_works() {
        let shelf = Shelf::<u32>::default();
        // Fails both ways: an entry's own fault, sharing stays on.
        let mut asked = Vec::new();
        let out: Result<u32, _> = with_fallback(Some(&shelf), |s| {
            asked.push(s.is_some());
            (Err("bad entry".to_owned()), s.is_some())
        });
        assert!(out.is_err());
        assert_eq!(asked, [true, false]);
        assert!(!shelf.off());
        // A failure that used nothing kept is not retried.
        asked.clear();
        let out: Result<u32, _> = with_fallback(Some(&shelf), |s| {
            asked.push(s.is_some());
            (Err("plain".to_owned()), false)
        });
        assert!(out.is_err());
        assert_eq!(asked, [true]);
        // Works alone: that answer, and no sharing from here on.
        let out = with_fallback(Some(&shelf), |s| (s.map_or(Ok(7), |_| Err("shared".to_owned())), s.is_some()));
        assert_eq!(out, Ok(7));
        assert!(shelf.off());
        asked.clear();
        let _: Result<u32, _> = with_fallback(Some(&shelf), |s| {
            asked.push(s.is_some());
            (Ok(1), s.is_some())
        });
        assert_eq!(asked, [false]);
    }

    #[test]
    fn boot_warm_fast_and_any_at_least_min_precheck() {
        assert!(!boot_warm_fast_from(None));
        assert!(!boot_warm_fast_from(Some("0")));
        assert!(!boot_warm_fast_from(Some("off")));
        assert!(boot_warm_fast_from(Some("1")));
        assert!(boot_warm_fast_from(Some(" on ")));
        assert!(boot_warm_fast_from(Some("TRUE")));

        let small = [binary(1, 0xaa, 4096), binary(2, 0xbb, MIN_BYTES - 1)];
        assert!(!any_at_least_min(&small));
        assert!(ids_with(&small, true).iter().all(Option::is_none));
        assert!(ids_with(&small, false).iter().all(Option::is_none));

        let large = [binary(1, 0xaa, 4096), binary(2, 0xbb, MIN_BYTES)];
        assert!(any_at_least_min(&large));

        // Micro-benchmark: 100,000 typical non-dict entries (< MIN_BYTES).
        let iters = 100_000usize;
        let t0 = std::time::Instant::now();
        let mut none_count = 0usize;
        for _ in 0..iters {
            if ids_with(std::hint::black_box(&small), false).iter().all(Option::is_none) {
                none_count += 1;
            }
        }
        let old_us = t0.elapsed().as_micros();

        let t1 = std::time::Instant::now();
        let mut fast_none = 0usize;
        for _ in 0..iters {
            if !any_at_least_min(std::hint::black_box(&small)) {
                fast_none += 1;
            }
        }
        let fast_us = t1.elapsed().as_micros();
        assert_eq!((none_count, fast_none), (iters, iters));
        eprintln!(
            "pipeline_binary share precheck ({iters} typical entries): ids_with={old_us} us, any_at_least_min={fast_us} us ({:.2}x)",
            old_us as f64 / fast_us.max(1) as f64
        );
    }

    /// What sharing adds to an import: one hash of the dictionary. Prints the cost.
    #[test]
    fn the_cost_of_one_identity_of_a_two_mib_binary() {
        let binaries = [Binary { key: vec![7; 20], data: (0..2u32 << 20).map(|i| ((i * 31) >> 3) as u8).collect() }];
        let best = (0..20)
            .map(|_| {
                let began = std::time::Instant::now();
                std::hint::black_box(ids(std::hint::black_box(&binaries)));
                began.elapsed()
            })
            .min()
            .expect("20 runs");
        eprintln!("identity of 2 MiB: {:.0} us (best of 20)", best.as_secs_f64() * 1e6);
    }
}
