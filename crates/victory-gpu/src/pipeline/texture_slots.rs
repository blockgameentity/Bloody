//! An image_load through a UAV uses Set 1 and image_store uses Set 2.
//! Both instructions read the same slot number from the title descriptor.
//! Reserve it once, and only reuse it after the owner has cleared both views.
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::{LazyLock, OnceLock};

const END: u32 = victory_vulkan::pipeline::SAMPLED_COUNT;
const HALF: u32 = END / 2;

pub(in crate::pipeline) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UAV_READ_ALIAS").is_none_or(|v| v != "0"))
}

struct Pool {
    next: u32,
    end: u32,
    retired: VecDeque<u32>,
}

impl Pool {
    fn new(next: u32, end: u32) -> Self {
        Self { next, end, retired: VecDeque::new() }
    }

    fn take(&mut self) -> Option<u32> {
        if self.next < self.end {
            let slot = self.next;
            self.next += 1;
            Some(slot)
        } else {
            self.retired.pop_front()
        }
    }
}

static POOLS: LazyLock<[Mutex<Pool>; 2]> =
    LazyLock::new(|| [Mutex::new(Pool::new(1, HALF)), Mutex::new(Pool::new(HALF, END))]);

pub(in crate::pipeline) fn reserve(placed: bool) -> Option<u32> {
    let slot = POOLS[usize::from(placed)].lock().take();
    if slot.is_none() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(placed, "no retired image descriptor remains for a new view"));
    }
    slot
}

pub(in crate::pipeline) fn release(slot: u32) {
    if enabled() {
        POOLS[usize::from(slot >= HALF)].lock().retired.push_back(slot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_storage_pair_and_an_srv_never_share_a_live_slot() {
        let mut pool = Pool::new(1, 4);
        let sampled = pool.take().unwrap();
        let storage = pool.take().unwrap();
        assert_ne!(sampled, storage);
        pool.retired.push_back(sampled);
        assert_eq!(pool.take(), Some(3));
        assert_eq!(pool.take(), Some(sampled));
        assert_eq!(pool.take(), None);
        assert_eq!(Pool::new(HALF, END).take(), Some(HALF));
    }
}
