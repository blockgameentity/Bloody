//! Read-hot placement: title buffers the GPU only reads, over and over each frame, are read over
//! PCIe from host imports until they are placed in VRAM. `VICTORY_DEVMEM_HOT_READS=N` promotes the
//! ones read at least N times per frame (through the same executor, trap and release as every
//! other placement: a CPU touch faults the granule back); unset = off. Also the per-class
//! accounting of GPU-read bytes (`devmem.read.*`), which runs whenever the census does.
//!
//! What it sees: reads through root tables and root pointers of compute dispatches, and of draws
//! (one in `VICTORY_DEVMEM_DRAW_SAMPLE`, default 8, counted with that weight). Not seen: vertex and
//! index buffers (bound outside the roots) and bindless resource-heap reads.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_devmem::GRANULE;

static HOST_BYTES: AtomicU64 = AtomicU64::new(0);
static VRAM_BYTES: AtomicU64 = AtomicU64::new(0);
static HOT_PLACED_BUDGET: AtomicU64 = AtomicU64::new(0);
static DRAWS: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_DEVMEM_HOT_READS`: reads per frame (x16), 0 = off.
pub(crate) fn heat_from_env() -> u32 {
    std::env::var("VICTORY_DEVMEM_HOT_READS").ok().and_then(|v| v.parse::<u32>().ok()).map_or(0, |n| n.saturating_mul(16))
}

/// Share of the driver's device-memory budget the placement may bring use up to
/// (`VICTORY_DEVMEM_HOT_PCT`, default 50: below the 55% where texture eviction starts).
fn share_pct() -> u64 {
    std::env::var("VICTORY_DEVMEM_HOT_PCT").ok().and_then(|v| v.parse().ok()).unwrap_or(50)
}

pub(crate) fn draw_sample() -> u64 {
    static S: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("VICTORY_DEVMEM_DRAW_SAMPLE").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0).unwrap_or(8))
}

/// A draw is being recorded: true for the one in `draw_sample()` whose roots are resolved.
pub(crate) fn sample_draw() -> bool {
    DRAWS.fetch_add(1, Relaxed) % draw_sample() == 0
}

/// Bytes the hot path may still place now. Without a driver budget sample (or off exact usage) the
/// policy budget alone applies.
pub(crate) fn room(policy_left: u64) -> u64 {
    match victory_vulkan::budget::current().filter(|s| s.exact && s.budget != 0) {
        Some(s) => {
            let r = victory_devmem::policy::hot_room(s.budget, s.usage, share_pct());
            HOT_PLACED_BUDGET.store(r, Relaxed);
            policy_left.min(r)
        }
        None => policy_left,
    }
}

/// Splits the read bytes counted since the last call into host-import and VRAM by where each
/// granule lives now (`in_vram`).
pub(crate) fn account(ledger: &mut victory_devmem::ledger::Ledger, in_vram: &dyn Fn(u64) -> bool) {
    let (mut host, mut vram) = (0u64, 0u64);
    ledger.drain_read_bytes(|n, b| if in_vram(n * GRANULE) { vram += b } else { host += b });
    HOST_BYTES.fetch_add(host, Relaxed);
    VRAM_BYTES.fetch_add(vram, Relaxed);
}

pub(crate) fn fields(out: &mut Vec<(String, u64)>) {
    let (h, v) = (HOST_BYTES.load(Relaxed), VRAM_BYTES.load(Relaxed));
    out.push(("devmem.read.host_bytes".into(), h));
    out.push(("devmem.read.vram_bytes".into(), v));
    out.push(("devmem.read.vram_permille".into(), (v * 1000).checked_div(h + v).unwrap_or(0)));
    out.push(("devmem.read.frame".into(), crate::frame::current()));
    out.push(("devmem.read.hot_room_bytes".into(), HOT_PLACED_BUDGET.load(Relaxed)));
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_devmem::ledger::Ledger;

    #[test]
    fn bytes_split_by_where_the_granule_lives() {
        let _serial = crate::test_serial::lock();
        let mut l = Ledger::default();
        l.note_read_heat(0, 100, 1, 3); // granule 0: 300 B
        l.note_read_heat(GRANULE, 50, 1, 1); // granule 1: 50 B
        let (h0, v0) = (HOST_BYTES.load(Relaxed), VRAM_BYTES.load(Relaxed));
        account(&mut l, &|va| va == 0);
        assert_eq!(VRAM_BYTES.load(Relaxed) - v0, 300);
        assert_eq!(HOST_BYTES.load(Relaxed) - h0, 50);
        let (h1, v1) = (HOST_BYTES.load(Relaxed), VRAM_BYTES.load(Relaxed));
        account(&mut l, &|_| true);
        assert_eq!((HOST_BYTES.load(Relaxed), VRAM_BYTES.load(Relaxed)), (h1, v1), "counted once");
    }

    #[test]
    fn one_in_n_draws_is_sampled() {
        let _serial = crate::test_serial::lock();
        let n = draw_sample();
        let hits = (0..n * 10).filter(|_| sample_draw()).count();
        assert_eq!(hits as u64, 10);
    }
}
