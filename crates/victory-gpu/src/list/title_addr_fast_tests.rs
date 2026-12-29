//! Randomised old-against-new equality tests and micro-benchmark for Stage 2b
//! (`VICTORY_TITLE_ADDR_FAST=1`, paired with `VICTORY_TITLE_ADDR=1`).
//!
//! Compares every word a shader can read from a stamped descriptor slot:
//!   - `+12` (`size`)
//!   - `title_pages.translate(+16)` (device address, whether tagged or untagged)
//!   - `+24` (`word6`: stride / texture slot)
//!   - `+28` (`seal`)
//! across constant buffers, placed buffer SRVs/UAVs, `View::Shader` buffers and
//! textures, slot reuse (proving `+16..+24` zeroing prevents stale tags),
//! copied tables / repeated binds (hitting `fast_skip_tagged`), import moves,
//! retires, remaps, and device-local `title_stamp::window` toggles.

use std::time::Instant;

use victory_shader::emit::{TITLE_ADDR_TAG, TITLE_WINDOW_BASE};
use victory_vulkan::title_pages::{GRANULE, TitleTable, table_for_test};

use super::{stamp_cbv, stamp_memo, table_cache};
use crate::descriptor::View;
use crate::resource::{self, ResourceDesc, hold_import, hold_import_at, retire_imports, title_stamp};
use crate::target::Plane;

const BASE: u64 = TITLE_WINDOW_BASE + 0x2_0000_0000;
const SPAN: u64 = 8 << 20;
const TABLE_SLOTS: usize = 16;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn buffer_res(width: u64) -> [u32; 14] {
    let mut r = [0u32; 14];
    r[0] = 1;
    r[4] = width as u32;
    r[5] = (width >> 32) as u32;
    r[6] = 1;
    r[7] = 1 | (1 << 16);
    r[9] = 1;
    r
}

fn buffer_view(unordered: bool, addr: u64, first: u64, count: u32, stride: u32, raw: bool) -> [u32; 16] {
    let mut v = [0u32; 16];
    v[1] = 1;
    let (at, n, st) = if unordered { (2, 4, 5) } else { (4, 6, 7) };
    v[at] = first as u32;
    v[at + 1] = (first >> 32) as u32;
    v[n] = count;
    v[st] = stride;
    v[8] = u32::from(raw);
    v[10] = addr as u32;
    v[11] = (addr >> 32) as u32;
    v
}

const PLACED_SPECS: [(bool, u64, u64, u32, u32, bool); 5] = [
    (false, 1 << 18, 0, 64, 16, false),
    (false, 1 << 16, 4, 0, 32, false),
    (false, 1 << 16, 0, 0, 0, true),
    (true, 1 << 18, 0, 128, 8, false),
    (true, 1 << 16, 1, 256, 4, false),
];

fn lay_out(round: u64) {
    retire_imports(BASE - (1 << 20), BASE + SPAN + (1 << 20));
    let dev = 0x5_0000_0000 + round * 0x1_0000_0000;
    hold_import(BASE, 4 << 20, 31, dev);
    hold_import(BASE + (4 << 20), 2 << 20, 31, dev + (4 << 20));
    // Gap at +6..+7 MiB; single granule at +7 MiB.
    hold_import(BASE + (7 << 20), 1 << 20, 32, dev + 0x2000_0000);
}

fn mutate(rng: &mut Rng, round: u64, active_window: &mut Option<(u64, u64)>) {
    let at = BASE + rng.below(SPAN) / GRANULE * GRANULE;
    let len = (1 + rng.below(6)) * GRANULE;
    let dev = 0x90_0000_0000 + round * 0x10_0000_0000 + rng.below(1 << 16) * GRANULE;
    match rng.below(5) {
        0 => {
            retire_imports(at, at + len);
        }
        1 => {
            retire_imports(at, at + len);
            hold_import(at, len, 41, dev);
        }
        2 => hold_import_at(at, len, 42, dev, GRANULE),
        3 => {
            if let Some((wa, wl)) = active_window.take() {
                title_stamp::window(wa, wl, false);
            } else {
                title_stamp::window(at, len, true);
                *active_window = Some((at, len));
            }
        }
        _ => hold_import(BASE + SPAN + (1 << 20) + rng.below(8) * GRANULE, GRANULE, 43, dev),
    }
}

/// What a shader can observe from one 32-byte slot after translating `+16` through `table`.
fn observable(slot: u64, table: &TitleTable) -> (u32, u64, u32, u32, bool) {
    // SAFETY: `slot..slot + 32` is owned by this test's slot buffer.
    let w = unsafe { (slot as *const [u32; 8]).read_unaligned() };
    let size = w[3];
    let raw16 = u64::from(w[4]) | (u64::from(w[5]) << 32);
    let eff16 = if raw16 & TITLE_ADDR_TAG != 0 { table.translate(raw16) } else { raw16 };
    (size, eff16, w[6], w[7], raw16 & TITLE_ADDR_TAG != 0)
}

#[derive(Clone, Copy)]
struct ModeCfg {
    table: bool,
    fast: bool,
    blood: bool,
    memo: bool,
}

fn disable_dxr_host() {
    // SAFETY: called before `dxr_host::enabled()` initializes its `OnceLock` (each nextest test runs in its own process).
    unsafe { std::env::set_var("VICTORY_HOST_RT", "0") };
}

fn run_stream(
    cfg: ModeCfg,
    seed: u64,
    round: u64,
    rounds: usize,
    textures: &[usize],
    buffers: &[usize],
) -> (Vec<(bool, Vec<(u32, u64, u32, u32)>)>, u64, u64) {
    disable_dxr_host();
    let table: &'static TitleTable = Box::leak(Box::new(table_for_test(0x7a00_0000)));
    title_stamp::set_test_table(if cfg.table { Some(table) } else { None });
    title_stamp::set_test_fast(Some(cfg.fast));
    stamp_cbv::TEST_MODE.with(|m| m.set(Some(stamp_cbv::Mode::Front)));
    stamp_cbv::TEST_PLACED.with(|m| m.set(Some(stamp_cbv::Mode::Front)));
    stamp_memo::TEST_ON.with(|t| t.set(Some(cfg.memo)));
    stamp_memo::blood::TEST_ON.with(|t| t.set(Some(cfg.blood)));
    stamp_memo::blood::TEST_BATCH.with(|t| t.set(Some(cfg.blood)));
    stamp_memo::clear();
    stamp_cbv::clear();
    lay_out(round);

    let tbl_buf = vec![[0u64; 4]; TABLE_SLOTS + 2];
    let copy_buf = vec![[0u64; 4]; TABLE_SLOTS + 2];
    let tbl_base = (tbl_buf.as_ptr() as u64 + 31) & !31;
    let copy_base = (copy_buf.as_ptr() as u64 + 31) & !31;

    let mut rng = Rng(seed);
    let mut ring = BASE + 0x100;
    let mut active_window = None;
    let mut out = Vec::with_capacity(rounds * 2);
    let mut tagged_slots = 0u64;
    let mut skipped_slots = 0u64;

    for r in 0..rounds {
        if r % 6 == 0 {
            mutate(&mut rng, round, &mut active_window);
        }
        let n_slots = 4 + (rng.below(TABLE_SLOTS as u64 - 3)) as usize;
        // Overwrite a subset of slots (or all slots on r == 0) to test slot reuse and stale tag clearing.
        for i in 0..n_slots {
            if r == 0 || rng.below(3) == 0 {
                let slot = tbl_base + (i as u64) * 32;
                let choice = rng.below(100);
                let view = match choice {
                    0..40 => {
                        let size = [16u32, 64, 256, 4096, 0x1_0000, 0x2_0000][rng.below(6) as usize];
                        let addr = match rng.below(6) {
                            0 => BASE - 0x1000 + rng.below(SPAN + 0x2000),
                            _ => {
                                ring += u64::from(size).max(256).next_multiple_of(256);
                                if ring + 0x3_0000 >= BASE + SPAN {
                                    ring = BASE + 0x100;
                                }
                                ring
                            }
                        };
                        View::Constant(addr, size)
                    }
                    40..72 => {
                        let spec = rng.below(PLACED_SPECS.len() as u64) as usize;
                        let (unordered, width, first, count, stride, raw) = PLACED_SPECS[spec];
                        let addr = BASE + rng.below(SPAN - 0x4_0000) / 0x100 * 0x100;
                        View::Placed(unordered, buffer_res(width), buffer_view(unordered, addr, first, count, stride, raw))
                    }
                    72..86 => View::Shader(buffers[rng.below(buffers.len() as u64) as usize], None),
                    _ => View::Shader(textures[rng.below(textures.len() as u64) as usize], None),
                };
                crate::descriptor::test_record(slot, view);
            }
        }
        // Zero trailing slots so table scan ends cleanly at `n_slots` (or foreign slot).
        for i in n_slots..TABLE_SLOTS {
            // SAFETY: inside `tbl_buf`.
            unsafe { ((tbl_base + (i as u64) * 32) as *mut [u64; 4]).write([0; 4]) };
        }

        // First bind: stamps the table.
        let before_skip = title_stamp::fast_skip_count();
        let s1 = table_cache::stamp_table_with_fill(tbl_base, TABLE_SLOTS as u64, true, None);
        let row1: Vec<_> = (0..n_slots)
            .map(|i| {
                let (sz, eff, w6, seal, is_tag) = observable(tbl_base + (i as u64) * 32, table);
                if is_tag {
                    tagged_slots += 1;
                }
                (sz, eff, w6, seal)
            })
            .collect();
        out.push((s1.settled, row1));

        // Copy stamped table bytes and re-bind (exercises `fast_skip_tagged` on copied tables).
        // SAFETY: both buffers are valid for `TABLE_SLOTS * 32` bytes and non-overlapping.
        unsafe {
            std::ptr::copy_nonoverlapping(tbl_base as *const u8, copy_base as *mut u8, TABLE_SLOTS * 32);
        }
        let s2 = table_cache::stamp_table_with_fill(copy_base, TABLE_SLOTS as u64, true, None);
        let after_skip = title_stamp::fast_skip_count();
        skipped_slots += after_skip.saturating_sub(before_skip);
        let row2: Vec<_> = (0..n_slots)
            .map(|i| {
                let (sz, eff, w6, seal, _) = observable(copy_base + (i as u64) * 32, table);
                (sz, eff, w6, seal)
            })
            .collect();
        out.push((s2.settled, row2));
    }

    if let Some((wa, wl)) = active_window.take() {
        title_stamp::window(wa, wl, false);
    }
    retire_imports(BASE - (1 << 20), BASE + SPAN + (1 << 22));
    stamp_memo::clear();
    stamp_cbv::clear();
    stamp_memo::blood::TEST_ON.with(|t| t.set(None));
    stamp_memo::blood::TEST_BATCH.with(|t| t.set(None));
    stamp_memo::TEST_ON.with(|t| t.set(None));
    stamp_cbv::TEST_MODE.with(|m| m.set(None));
    stamp_cbv::TEST_PLACED.with(|m| m.set(None));
    title_stamp::set_test_fast(None);
    title_stamp::set_test_table(None);
    (out, tagged_slots, skipped_slots)
}

#[test]
fn title_addr_fast_matches_stage2_and_untagged_bytes() {
    let _serial = crate::test_serial::lock();
    let textures: Vec<usize> = (0..16)
        .map(|k| {
            let t = resource::test_committed(ResourceDesc::sampled(28, 64, 64));
            let mem = resource::texture_memory(t).map(|(p, d)| (p as usize, d));
            crate::pipeline::vulkan::test_seed_sampled_slot_with(t as usize, Plane::Default, 0, 1 + k as u32, mem);
            t as usize
        })
        .collect();
    let buffers: Vec<usize> = (0..16).map(|_| resource::test_buffer(4096) as usize).collect();
    let (lo, hi) = buffers.iter().fold((u64::MAX, 0u64), |(lo, hi), &b| {
        let p = resource::buffer_bytes(b as crate::object::This).expect("buf").0 as u64;
        (lo.min(p), hi.max(p + 4096))
    });
    let lo = lo & !0xfff;
    // Keep `View::Shader` buffers inside the title window if mapped there, else test untagged fallback too.
    hold_import(lo, (hi - lo).next_multiple_of(GRANULE), 55, 0xe_0000_0000);

    let mut total_tagged = 0u64;
    let mut total_skipped = 0u64;
    for (round, seed) in [0x9e37_79b9_7f4a_7c15u64, 0x1234_5678_9abc_def1, 0xdead_beef_cafe_f00d].into_iter().enumerate() {
        for (blood, memo) in [(true, true), (false, true), (false, false)] {
            let base = run_stream(
                ModeCfg { table: false, fast: false, blood, memo },
                seed,
                round as u64,
                200,
                &textures,
                &buffers,
            )
            .0;
            let stage2 = run_stream(
                ModeCfg { table: true, fast: false, blood, memo },
                seed,
                round as u64,
                200,
                &textures,
                &buffers,
            )
            .0;
            let (fast, tagged, skipped) = run_stream(
                ModeCfg { table: true, fast: true, blood, memo },
                seed,
                round as u64,
                200,
                &textures,
                &buffers,
            );
            total_tagged += tagged;
            total_skipped += skipped;
            assert_eq!(base.len(), stage2.len());
            assert_eq!(base.len(), fast.len());
            for i in 0..base.len() {
                assert_eq!(
                    base[i], stage2[i],
                    "seed {seed:#x} blood={blood} memo={memo} step {i}: stage2 differs from untagged"
                );
                assert_eq!(
                    base[i], fast[i],
                    "seed {seed:#x} blood={blood} memo={memo} step {i}: stage2b (fast) differs from untagged"
                );
            }
        }
    }

    for &t in &textures {
        crate::pipeline::vulkan::forget_texture_slots(t);
    }
    retire_imports(lo, hi.next_multiple_of(GRANULE));
    assert!(total_tagged > 1000, "test must actually tag buffer slots (got {total_tagged})");
    assert!(total_skipped > 500, "test must exercise fast_skip_tagged on copied tables (got {total_skipped})");
}

#[test]
fn reused_slot_clears_stale_title_tag_under_fast_mode() {
    let _serial = crate::test_serial::lock();
    let table: &'static TitleTable = Box::leak(Box::new(table_for_test(0x7a10_0000)));
    title_stamp::set_test_table(Some(table));
    title_stamp::set_test_fast(Some(true));
    stamp_cbv::TEST_MODE.with(|m| m.set(Some(stamp_cbv::Mode::Front)));
    stamp_cbv::clear();
    lay_out(7);

    let buf = vec![[0u64; 4]; 4];
    let slot = (buf.as_ptr() as u64 + 31) & !31;
    // Stamp a constant buffer -> gets TITLE_ADDR_TAG at +16.
    crate::descriptor::test_record(slot, View::Constant(BASE + 0x200, 256));
    let _ = super::stamp::stamp_slot(slot);
    let (_, _, _, _, tagged_before) = observable(slot, table);
    assert!(tagged_before, "CBV should be tagged under FAST=1");

    // Reuse the same slot for a texture view -> +16..+24 must be cleared to 0 before sealing!
    let tex = resource::test_committed(ResourceDesc::sampled(28, 64, 64));
    let mem = resource::texture_memory(tex).map(|(p, d)| (p as usize, d));
    crate::pipeline::vulkan::test_seed_sampled_slot_with(tex as usize, Plane::Default, 0, 77, mem);
    crate::descriptor::test_record(slot, View::Shader(tex as usize, None));
    let (_, eff_after, _, _, tagged_after) = observable(slot, table);
    assert!(!tagged_after && eff_after == 0, "reused slot must clear stale TITLE_ADDR_TAG before stamping");

    crate::pipeline::vulkan::forget_texture_slots(tex as usize);
    retire_imports(BASE - (1 << 20), BASE + SPAN + (1 << 22));
    stamp_cbv::clear();
    stamp_cbv::TEST_MODE.with(|m| m.set(None));
    title_stamp::set_test_fast(None);
    title_stamp::set_test_table(None);
}

/// `VICTORY_TITLE_ADDR_CENSUS=1`: each of the stamp's ways to a buffer's address is sampled, a texture's is not, and
/// the slot holds what it holds without the census.
#[test]
fn the_census_sees_each_way_a_buffer_is_stamped_and_changes_no_word() {
    use title_stamp::census::{self, Class};
    const N: u64 = 6_400;
    let _serial = crate::test_serial::lock();
    title_stamp::set_test_table(None);
    stamp_memo::TEST_ON.with(|t| t.set(Some(false)));
    lay_out(9);
    let buf = vec![[0u64; 4]; 4];
    let slot = (buf.as_ptr() as u64 + 31) & !31;
    let placed = |res: [u32; 14]| View::Placed(false, res, buffer_view(false, BASE + 0x400, 0, 64, 16, false));
    let mut texture = buffer_res(64);
    texture[0] = 3;
    let views = [
        (View::Constant(BASE + 0x200, 256), Some(Class::Constants)),
        (placed(buffer_res(1 << 18)), Some(Class::Buffers)),
        (placed(texture), None),
    ];
    for mode in [stamp_cbv::Mode::Off, stamp_cbv::Mode::Memo, stamp_cbv::Mode::Front] {
        stamp_cbv::TEST_MODE.with(|m| m.set(Some(mode)));
        stamp_cbv::TEST_PLACED.with(|m| m.set(Some(mode)));
        for (view, class) in &views {
            stamp_cbv::clear();
            let stamp = |on: bool| {
                census::set_test_on(on);
                crate::descriptor::test_record(slot, view.clone());
                let _ = super::stamp::stamp_slot(slot);
                // SAFETY: `slot..slot + 32` is owned by `buf`.
                unsafe { (slot as *const [u32; 8]).read() }
            };
            let plain = stamp(false);
            let before = [census::samples(Class::Constants), census::samples(Class::Buffers)];
            for _ in 0..N {
                assert_eq!(stamp(true), plain, "{mode:?}");
            }
            census::set_test_on(false);
            let got = [census::samples(Class::Constants) - before[0], census::samples(Class::Buffers) - before[1]];
            for (i, n) in got.into_iter().enumerate() {
                if class.is_some_and(|c| c as usize == i) {
                    assert!((60..150).contains(&n), "{mode:?} {class:?}: {n} samples of {N}");
                } else {
                    assert_eq!(n, 0, "{mode:?} {class:?}");
                }
            }
        }
    }
    retire_imports(BASE - (1 << 20), BASE + SPAN + (1 << 22));
    stamp_cbv::clear();
    stamp_cbv::TEST_MODE.with(|m| m.set(None));
    stamp_cbv::TEST_PLACED.with(|m| m.set(None));
    stamp_memo::TEST_ON.with(|t| t.set(None));
}

#[test]
#[ignore = "timing: Stage 2b (VICTORY_TITLE_ADDR_FAST=1) vs Stage 2 vs untagged on w254-like 12-slot tables"]
fn bench_title_addr_fast() {
    let _serial = crate::test_serial::lock();
    let table: &'static TitleTable = Box::leak(Box::new(table_for_test(0x7a20_0000)));
    lay_out(11);
    let textures: Vec<usize> = (0..16)
        .map(|k| {
            let t = resource::test_committed(ResourceDesc::sampled(28, 64, 64));
            let mem = resource::texture_memory(t).map(|(p, d)| (p as usize, d));
            crate::pipeline::vulkan::test_seed_sampled_slot_with(t as usize, Plane::Default, 0, 1 + k as u32, mem);
            t as usize
        })
        .collect();

    const TABLES: usize = 256;
    const SLOTS: usize = 12;
    const ITERS: usize = 80;
    let src_buf = vec![[0u64; 4]; TABLES * SLOTS + 4];
    let dst_buf = vec![[0u64; 4]; TABLES * SLOTS + 4];
    let src_base = (src_buf.as_ptr() as u64 + 31) & !31;
    let dst_base = (dst_buf.as_ptr() as u64 + 31) & !31;

    let modes = [
        ("untagged (off)", false, false),
        ("stage2 (TA=1, FAST=0)", true, false),
        ("stage2b (TA=1, FAST=1)", true, true),
    ];

    // Mirror w254's mix: ~25% ring CBV, ~50% placed buffer SRV, ~25% texture.
    let fill_source = |rng: &mut Rng, fast_on: bool| {
        title_stamp::set_test_fast(Some(fast_on));
        let mut ring = BASE + 0x100;
        for t in 0..TABLES {
            for s in 0..SLOTS {
                let slot = src_base + ((t * SLOTS + s) as u64) * 32;
                let view = match s % 4 {
                    0 => {
                        ring += 256;
                        if ring + 0x1_0000 >= BASE + (4 << 20) {
                            ring = BASE + 0x100;
                        }
                        View::Constant(ring, 256)
                    }
                    1 | 2 => {
                        let addr = BASE + (4 << 20) + ((t * 4 + s) as u64 * 0x1000) % (1 << 20);
                        let (unordered, width, first, count, stride, raw) = PLACED_SPECS[0];
                        View::Placed(unordered, buffer_res(width), buffer_view(unordered, addr, first, count, stride, raw))
                    }
                    _ => View::Shader(textures[rng.below(textures.len() as u64) as usize], None),
                };
                crate::descriptor::test_record(slot, view);
            }
        }
    };

    for recording in [false, true] {
        println!("\n--- table_shared::recording = {recording} ---");
        super::table_shared::set_recording_for_test(recording);
        for (label, ta_on, fast_on) in modes {
            title_stamp::set_test_table(if ta_on { Some(table) } else { None });
            title_stamp::set_test_fast(Some(fast_on));
            stamp_cbv::TEST_MODE.with(|m| m.set(Some(stamp_cbv::Mode::Front)));
            stamp_cbv::TEST_PLACED.with(|m| m.set(Some(stamp_cbv::Mode::Front)));
            stamp_memo::TEST_ON.with(|t| t.set(Some(true)));
            stamp_memo::blood::TEST_ON.with(|t| t.set(Some(true)));
            stamp_memo::blood::TEST_BATCH.with(|t| t.set(Some(true)));
            stamp_memo::clear();
            stamp_cbv::clear();

            let mut rng = Rng(0x517c_c1b7_2722_0a95);
            fill_source(&mut rng, fast_on);

            // Warm pass stamps `src` once (simulating pre-stamped heap/table records).
            for t in 0..TABLES {
                let tbl = src_base + ((t * SLOTS) as u64) * 32;
                let _ = table_cache::stamp_table_with_fill(tbl, SLOTS as u64, true, None);
            }

            // Timed re-scan of copied pre-stamped tables (the dominant w254 case: 98.4% unwritten hits).
            let t0 = Instant::now();
            for _ in 0..ITERS {
                // SAFETY: non-overlapping buffers of exact size.
                unsafe {
                    std::ptr::copy_nonoverlapping(src_base as *const u8, dst_base as *mut u8, TABLES * SLOTS * 32);
                }
                for t in 0..TABLES {
                    let tbl = dst_base + ((t * SLOTS) as u64) * 32;
                    let _ = table_cache::stamp_table_with_fill(tbl, SLOTS as u64, true, None);
                    if recording {
                        super::table_shared::set_recording_for_test(false);
                        super::table_shared::set_recording_for_test(true);
                    }
                }
            }
            let elapsed = t0.elapsed();
            let slots = (ITERS * TABLES * SLOTS) as f64;
            println!(
                "{label:<26} {:6.1} ns/slot  ({:.2} ms total for {ITERS}x{TABLES}x{SLOTS})",
                elapsed.as_nanos() as f64 / slots,
                elapsed.as_secs_f64() * 1000.0
            );

            // Also time fresh CBV ring rewrites (new descriptor words every iteration).
            let mut ring = BASE + 0x100;
            let t1 = Instant::now();
            for _ in 0..ITERS {
                for t in 0..TABLES {
                    let tbl = src_base + ((t * SLOTS) as u64) * 32;
                    ring += 256;
                    if ring + 0x1_0000 >= BASE + (4 << 20) {
                        ring = BASE + 0x100;
                    }
                    crate::descriptor::test_record(tbl, View::Constant(ring, 256));
                    let _ = table_cache::stamp_table_with_fill(tbl, SLOTS as u64, true, None);
                    if recording {
                        super::table_shared::set_recording_for_test(false);
                        super::table_shared::set_recording_for_test(true);
                    }
                }
            }
            let e1 = t1.elapsed();
            println!("  + fresh CBV slot/table   {:6.1} ns/slot", e1.as_nanos() as f64 / slots);

            stamp_memo::clear();
            stamp_cbv::clear();
            stamp_memo::blood::TEST_ON.with(|t| t.set(None));
            stamp_memo::blood::TEST_BATCH.with(|t| t.set(None));
            stamp_memo::TEST_ON.with(|t| t.set(None));
            stamp_cbv::TEST_MODE.with(|m| m.set(None));
            stamp_cbv::TEST_PLACED.with(|m| m.set(None));
        }
        super::table_shared::set_recording_for_test(false);
    }

    for &t in &textures {
        crate::pipeline::vulkan::forget_texture_slots(t);
    }
    retire_imports(BASE - (1 << 20), BASE + SPAN + (1 << 22));
    title_stamp::set_test_fast(None);
    title_stamp::set_test_table(None);
}
