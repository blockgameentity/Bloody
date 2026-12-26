//! Stored pipelines without the driver's 2 MiB dictionary.
//!
//! NVIDIA 620.85 trains a zstd dictionary from pipelines it has compiled and compresses the code of every later one with it. A
//! captured pipeline then carries the dictionary as one more binary of 2,097,152 bytes (key `..._NVDICT_...`), and a pipeline
//! made from that entry keeps its own copy of it in host memory: ~2.15 MiB each, ~5 GiB in a game load with 2,586 of them. An
//! entry without it costs ~0.1 MiB (gate G32). The dictionary comes from two places (measured 2026-12-26):
//! - the driver's disk cache (`~/.cache/nvidia/GLCache`): then every pipeline of a process has it. [`turn_off_for_store`].
//! - the process itself, after 300 to 400 compiled pipelines. The driver offers no switch
//!   (`pipelineBinaryInternalCacheControl` is false). So such an entry is refused ([`refuse`]), and the offline warm, which
//!   compiles thousands, goes on in a fresh process once [`seen`] says so.
//!
//! `VICTORY_DRIVER_DISK_CACHE=1` = the old way, and a `__GL_SHADER_DISK_CACHE` the user set always stands.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use victory_pipeline::Entry;

const VAR: &str = "__GL_SHADER_DISK_CACHE";

/// Whether an entry of this process had the dictionary.
static SEEN: AtomicBool = AtomicBool::new(false);

/// Whether to turn the driver's cache off, from any environment.
fn turn_off_in(get: impl Fn(&str) -> Option<String>) -> bool {
    super::binary_wanted_in(&get) && get(VAR).is_none() && get("VICTORY_DRIVER_DISK_CACHE").as_deref() != Some("1")
}

/// Turns the driver's disk cache off where the store is asked for. For the first lines of `main`.
///
/// # Safety
/// No other thread of the process may run yet (the environment is written), and no Vulkan instance may exist (the driver
/// reads the variable when it loads).
pub unsafe fn turn_off_for_store() {
    if turn_off_in(|name| std::env::var(name).ok()) {
        // SAFETY: the caller's promise.
        unsafe { std::env::set_var(VAR, "0") };
    }
}

/// Whether this process stores entries without the dictionary only.
pub fn off() -> bool {
    !identity_word().is_empty()
}

/// Whether the driver of this process has trained its dictionary: nothing it compiles from now on is stored.
pub fn seen() -> bool {
    SEEN.load(Relaxed)
}

/// What the store's identity says of it: entries with and without the dictionary have the same pipeline keys, so they
/// must not share a directory. Nothing for a driver cache that is on, the state of every older store.
pub(super) fn identity_word() -> &'static [u8] {
    word_of(std::env::var(VAR).ok().as_deref())
}

fn word_of(value: Option<&str>) -> &'static [u8] {
    if value.map(str::trim) == Some("0") { b" no-dictionary" } else { b"" }
}

/// `Err` for an entry the store must not take: it carries the dictionary.
pub(super) fn refuse(entry: &Entry) -> Result<(), String> {
    if !off() || !carries(entry) {
        return Ok(());
    }
    if !SEEN.swap(true, Relaxed) {
        tracing::info!("the driver compresses pipelines with a dictionary from here on: what this process compiles is not stored any more");
    }
    Err("it carries the driver's dictionary".to_owned())
}

fn carries(entry: &Entry) -> bool {
    entry.binaries.iter().any(|b| b.key.windows(6).any(|w| w == b"NVDICT") || (b.data.len() == 2 << 20 && b.data.starts_with(&[0x37, 0xa4, 0x30, 0xec])))
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_pipeline::Binary;

    fn off_with(vars: &[(&str, &str)]) -> bool {
        turn_off_in(|name| vars.iter().find(|(k, _)| *k == name).map(|(_, v)| (*v).to_owned()))
    }

    #[test]
    fn only_a_process_with_the_store_and_no_word_of_the_user_turns_it_off() {
        let store = ("VICTORY_PIPELINE_STORE", "binary");
        assert!(off_with(&[store]));
        assert!(!off_with(&[]), "the cache file mode keeps the driver's cache");
        assert!(!off_with(&[("VICTORY_PIPELINE_STORE", "cache")]));
        assert!(!off_with(&[store, ("VICTORY_DRIVER_DISK_CACHE", "1")]));
        assert!(!off_with(&[store, (VAR, "1")]), "the user's own setting stands");
    }

    #[test]
    fn a_store_without_the_dictionary_is_another_store() {
        assert!(word_of(None).is_empty() && word_of(Some("1")).is_empty());
        assert_eq!(word_of(Some("0")), b" no-dictionary");
    }

    #[test]
    fn an_entry_with_the_dictionary_is_known_by_its_key_or_its_bytes() {
        let entry = |key: &[u8], data: Vec<u8>| Entry { pipeline_key: vec![1], binaries: vec![Binary { key: key.to_vec(), data }] };
        let mut dict = vec![0u8; 2 << 20];
        assert!(!carries(&entry(b"code", dict.clone())), "a big binary of code is no dictionary");
        dict[..4].copy_from_slice(&[0x37, 0xa4, 0x30, 0xec]);
        assert!(carries(&entry(b"code", dict)));
        assert!(carries(&entry(b"x_NVDICT_y", vec![0])));
        assert!(!carries(&entry(b"code", vec![0x37, 0xa4, 0x30, 0xec])), "an ordinary small binary");
    }
}
