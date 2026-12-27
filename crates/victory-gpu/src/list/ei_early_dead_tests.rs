//! `VICTORY_EI_EARLY_DEAD`: dead uncounted compute `ExecuteIndirect` calls exit before
//! `buffer_bytes`, `frame_dump`, `ei_notes`, and `indirect_stats`, with identical streams
//! and identical live notes.

use super::execute::EI_EARLY_DEAD_FORCE;
use super::{List, execute_indirect, roots};
use crate::object::This;
use crate::taint::{Bound, dead::DEAD};

const LIVE: &str = "cc155dd9f54e09fe";
const SKIPPED: &str = "2506e7c55e535e91";
const PENDING: &str = "8961485a51d21f55";

struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        EI_EARLY_DEAD_FORCE.store(0, std::sync::atomic::Ordering::Relaxed);
        DEAD.force(None);
        crate::phys::vram_tiles::written::args::PAGE_KEYED_FORCE
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

fn counter(name: &str) -> u64 {
    crate::counters::fields()
        .into_iter()
        .find(|(k, _)| k == name)
        .map_or(0, |(_, v)| v)
}

fn run_stream(seed: u64, on: bool) -> (Vec<String>, u64, u64) {
    DEAD.force(Some(true));
    EI_EARLY_DEAD_FORCE.store(if on { 1 } else { 2 }, std::sync::atomic::Ordering::Relaxed);
    crate::phys::vram_tiles::written::args::PAGE_KEYED_FORCE
        .store(2, std::sync::atomic::Ordering::Relaxed);
    super::ei_notes::forget_here();
    crate::phys::vram_tiles::written::args::clear_seen_here();

    let buf_live = crate::resource::test_buffer(1 << 16);
    let buf_dead = crate::resource::test_buffer(1 << 16);
    let (live_ptr, _) = crate::resource::buffer_bytes(buf_live).unwrap();
    let (dead_ptr, _) = crate::resource::buffer_bytes(buf_dead).unwrap();
    crate::resource::hold_import_at(live_ptr as u64, 1 << 16, 701, 0xd500_0000_0000, 0);
    crate::resource::hold_import_at(dead_ptr as u64, 1 << 16, 702, 0xd600_0000_0000, 0);
    let sig_dispatch = crate::signature::test_signature(12, 2);
    let sig_draw = crate::signature::test_signature(16, 0);

    let list = Box::into_raw(super::boxed(1, std::ptr::null(), false));
    let this: This = list.cast_const().cast();
    roots::clear_list(this);
    crate::taint::set_pipeline(this as usize, PENDING, &[], Bound::Pending);
    let mut bound = Bound::Pending;
    let asked_before = super::asked_ever().1;
    let notes_before = counter("vram_tiles.args_host.notes");

    let mut s = seed | 1;
    let mut next = |n: u64| {
        s = s.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
        (s >> 33) % n
    };
    for _ in 0..400 {
        match next(6) {
            0 => {
                let (hash, to) = [
                    (LIVE, Bound::Ready),
                    (SKIPPED, Bound::Policy("ray tracing off")),
                    (PENDING, Bound::Pending),
                ][next(3) as usize];
                bound = to;
                crate::taint::set_pipeline(this as usize, hash, &[], to);
            }
            1 | 2 => {
                let args = if matches!(bound, Bound::Policy(_)) { buf_dead } else { buf_live };
                let off = (next(16) * 16) as u64;
                execute_indirect(this, sig_dispatch, 1, args, off, std::ptr::null(), 0);
            }
            3 => {
                let args = if matches!(bound, Bound::Policy(_)) { buf_dead } else { buf_live };
                execute_indirect(this, sig_dispatch, 1, args, 0, buf_live, 0);
            }
            _ => {
                execute_indirect(this, sig_draw, 1, buf_live, 0, std::ptr::null(), 0);
            }
        }
    }

    let cmds: Vec<String> = super::vulkan(this)
        .unwrap()
        .stream()
        .commands()
        .iter()
        .map(super::defer::tests::line)
        .collect();
    let asked = super::asked_ever().1 - asked_before;
    let notes_delta = counter("vram_tiles.args_host.notes") - notes_before;

    // SAFETY: created by `Box::into_raw` above and owned by this thread.
    drop(unsafe { Box::from_raw(list.cast::<List>()) });
    crate::resource::retire_imports(live_ptr as u64, live_ptr as u64 + (1 << 16));
    crate::resource::retire_imports(dead_ptr as u64, dead_ptr as u64 + (1 << 16));
    for obj in [sig_dispatch, sig_draw, buf_live, buf_dead] {
        let release = crate::object::slot::<extern "win64" fn(This) -> u32>(obj, 0x10);
        let _ = release(obj);
    }
    (cmds, asked, notes_delta)
}

#[test]
fn early_dead_matches_commands_and_counts_while_skipping_dead_notes() {
    let _serial = crate::test_serial::lock();
    let _reset = Reset;
    unsafe { std::env::set_var("VICTORY_VRAM_TILES_GPU_WRITTEN", "1") };
    crate::phys::vram_tiles::written::TEST_TRACKING
        .store(true, std::sync::atomic::Ordering::Relaxed);
    crate::phys::vram_tiles::test_set_live(1);

    let mut fewer_notes = 0u64;
    for seed in 1..=16u64 {
        let (off_cmds, off_asked, off_notes) = run_stream(seed, false);
        let (on_cmds, on_asked, on_notes) = run_stream(seed, true);
        assert_eq!(on_cmds, off_cmds, "seed {seed}: recorded Vulkan stream differs");
        assert_eq!(on_asked, off_asked, "seed {seed}: count_indirect differs");
        assert!(on_notes <= off_notes, "seed {seed}: ON noted more than OFF");
        fewer_notes += off_notes - on_notes;
    }
    assert!(fewer_notes > 0, "expected dead-only argument ranges to avoid notes");
}

/// Alternating warm and cold microbench of dead uncounted compute `ExecuteIndirect` calls.
///
/// `cargo nextest run -p victory-gpu --release --run-ignored only bench_ei_early_dead --no-capture`
#[test]
#[ignore = "timing"]
fn bench_ei_early_dead() {
    let _serial = crate::test_serial::lock();
    let _reset = Reset;
    DEAD.force(Some(true));
    let buf = crate::resource::test_buffer(1 << 16);
    let (ptr, _) = crate::resource::buffer_bytes(buf).unwrap();
    crate::resource::hold_import_at(ptr as u64, 1 << 16, 703, 0xd700_0000_0000, 0);
    let sig = crate::signature::test_signature(12, 2);
    let list = Box::into_raw(super::boxed(1, std::ptr::null(), false));
    let this: This = list.cast_const().cast();
    crate::taint::set_pipeline(this as usize, SKIPPED, &[], Bound::Policy("ray tracing off"));
    let trash = vec![1u8; 4 << 20];

    for cold in [false, true] {
        let run_one = |on: bool| -> f64 {
            EI_EARLY_DEAD_FORCE.store(if on { 1 } else { 2 }, std::sync::atomic::Ordering::Relaxed);
            let n = if cold { 500usize } else { 40_000usize };
            let mut sum = 0u64;
            let mut spent = std::time::Duration::ZERO;
            for i in 0..n {
                if cold {
                    for j in (0..trash.len()).step_by(64) {
                        sum = sum.wrapping_add(u64::from(trash[j]));
                    }
                }
                let off = ((i % 64) * 16) as u64;
                let t = std::time::Instant::now();
                execute_indirect(this, sig, 1, buf, off, std::ptr::null(), 0);
                spent += t.elapsed();
            }
            std::hint::black_box(sum);
            spent.as_nanos() as f64 / n as f64
        };
        let mut runs: Vec<(f64, f64)> = (0..7)
            .map(|k| if k % 2 == 0 { (run_one(false), run_one(true)) } else { let b = run_one(true); (run_one(false), b) })
            .collect();
        runs.sort_by(|a, b| (a.0 - a.1).total_cmp(&(b.0 - b.1)));
        let (old, new) = runs[3];
        println!(
            "ei_early_dead {}: old {old:6.1} ns, new {new:6.1} ns  diff {:+.1} ns  x{:.2}",
            if cold { "cold" } else { "warm" },
            new - old,
            old / new.max(0.1),
        );
    }

    drop(unsafe { Box::from_raw(list.cast::<List>()) });
    crate::resource::retire_imports(ptr as u64, ptr as u64 + (1 << 16));
    for obj in [sig, buf] {
        let release = crate::object::slot::<extern "win64" fn(This) -> u32>(obj, 0x10);
        let _ = release(obj);
    }
}
