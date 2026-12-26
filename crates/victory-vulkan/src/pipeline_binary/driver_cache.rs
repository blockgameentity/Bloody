//! The driver's own disk cache, off for a process that keeps pipelines in the binary store.
//!
//! NVIDIA 620.85 trains a zstd dictionary from its disk cache (`~/.cache/nvidia/GLCache`, 966 MB for this title) and
//! compresses the code of every pipeline with it. A captured pipeline then carries the dictionary as one more binary of
//! 2,097,152 bytes (key `..._NVDICT_...`), and a pipeline made from that entry keeps its own copy of it in host memory:
//! ~2.15 MiB each, ~5 GiB in a game load with 2,586 of them. Without the disk cache there is no dictionary. Measured
//! 2026-12-26 on the same 28 compute programs (32 entries): 59.3 MB of store with it, 0.84 MB without; an entry made without it
//! costs ~0.1 MiB of host memory (gate G32).
//!
//! The store answers what the disk cache would. `VICTORY_DRIVER_DISK_CACHE=1` leaves the driver's cache alone, and a
//! `__GL_SHADER_DISK_CACHE` the user set always stands.

const VAR: &str = "__GL_SHADER_DISK_CACHE";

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

/// What the store's identity says of it: entries with and without the dictionary have the same pipeline keys, so they
/// must not share a directory. Nothing for a driver cache that is on, the state of every older store.
pub(super) fn identity_word() -> &'static [u8] {
    word_of(std::env::var(VAR).ok().as_deref())
}

fn word_of(value: Option<&str>) -> &'static [u8] {
    if value.map(str::trim) == Some("0") { b" driver-cache=off" } else { b"" }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn off(vars: &[(&str, &str)]) -> bool {
        turn_off_in(|name| vars.iter().find(|(k, _)| *k == name).map(|(_, v)| (*v).to_owned()))
    }

    #[test]
    fn only_a_process_with_the_store_and_no_word_of_the_user_turns_it_off() {
        let store = ("VICTORY_PIPELINE_STORE", "binary");
        assert!(off(&[store]));
        assert!(!off(&[]), "the cache file mode keeps the driver's cache");
        assert!(!off(&[("VICTORY_PIPELINE_STORE", "cache")]));
        assert!(!off(&[store, ("VICTORY_DRIVER_DISK_CACHE", "1")]));
        assert!(!off(&[store, (VAR, "1")]), "the user's own setting stands");
    }

    #[test]
    fn a_store_without_the_dictionary_is_another_store() {
        assert!(word_of(None).is_empty() && word_of(Some("1")).is_empty());
        assert_eq!(word_of(Some("0")), b" driver-cache=off");
    }
}
