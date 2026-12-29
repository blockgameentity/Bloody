//! Exhaustive + randomized parity tests and pinned-core Rust-vs-Blood benchmarks
//! for `blood/kernels/stream_opt_v2.blood` (W10-04).

use std::hint::black_box;
use std::time::Instant;

use victory_blood::stream_opt_v2::{
    MEM_KIND_FULL, MEM_KIND_SCOPED, TAG_BARRIER, TAG_BEGIN_COND, TAG_BEGIN_REND, TAG_BEGIN_TGT,
    TAG_BIND_GFX, TAG_CLEAR, TAG_END_RENDER, TAG_OTHER, TAG_OUTSIDE_OK, TAG_PURE, anchor,
    coalesce_mem_batch, count_tags, disjoint_images, enabled, find_image_handle, last_cond,
    mergeable_target, next_non_pure, pass_lean_empty, supported, vertex_eq_u64x4,
};

const VALID_TAGS: [u8; 10] = [
    TAG_PURE, TAG_BIND_GFX, TAG_CLEAR, TAG_BARRIER, TAG_END_RENDER,
    TAG_BEGIN_TGT, TAG_BEGIN_REND, TAG_OUTSIDE_OK, TAG_OTHER, TAG_BEGIN_COND,
];

// VkPipelineStageFlagBits2
const PS_DRAW_INDIRECT: u64 = 0x2;
const PS_VERTEX_INPUT: u64 = 0x4;
const PS_VERTEX_SHADER: u64 = 0x8;
const PS_TESS_CONTROL: u64 = 0x10;
const PS_TESS_EVAL: u64 = 0x20;
const PS_GEOMETRY_SHADER: u64 = 0x40;
const PS_FRAGMENT_SHADER: u64 = 0x80;
const PS_EARLY_FRAG_TESTS: u64 = 0x100;
const PS_LATE_FRAG_TESTS: u64 = 0x200;
const PS_COLOR_OUT: u64 = 0x400;
const PS_COMPUTE_SHADER: u64 = 0x800;
const PS_ALL_TRANSFER: u64 = 0x1000;
const PS_ALL_GRAPHICS: u64 = 0x8000;
const PS_ALL_COMMANDS: u64 = 0x1_0000;
const PS_COND_RENDERING: u64 = 0x4_0000;
const PS_TASK_SHADER: u64 = 0x8_0000;
const PS_MESH_SHADER: u64 = 0x10_0000;
const PS_RAY_TRACING: u64 = 0x20_0000;
const PS_FSR_ATTACHMENT: u64 = 0x40_0000;
const PS_TRANSFORM_FEEDBACK: u64 = 0x100_0000;
const PS_AS_BUILD: u64 = 0x200_0000;
const PS_AS_COPY: u64 = 0x1000_0000;
const PS_COPY: u64 = 0x1_0000_0000;
const PS_RESOLVE: u64 = 0x2_0000_0000;
const PS_BLIT: u64 = 0x4_0000_0000;
const PS_CLEAR: u64 = 0x8_0000_0000;
const PS_INDEX_INPUT: u64 = 0x10_0000_0000;
const PS_VERTEX_ATTR_INPUT: u64 = 0x20_0000_0000;
const PS_PRE_RAST: u64 = 0x40_0000_0000;
const PS_PRE_RAST_EXP: u64 = PS_VERTEX_SHADER | PS_TESS_CONTROL | PS_TESS_EVAL | PS_GEOMETRY_SHADER | PS_TASK_SHADER | PS_MESH_SHADER;
const PS_TRANSFER_ALL: u64 = PS_ALL_TRANSFER | PS_COPY | PS_RESOLVE | PS_BLIT | PS_CLEAR;
const PS_GRAPHICS_ALL: u64 = PS_DRAW_INDIRECT | PS_VERTEX_INPUT | PS_INDEX_INPUT | PS_VERTEX_ATTR_INPUT | PS_VERTEX_SHADER | PS_TESS_CONTROL | PS_TESS_EVAL | PS_GEOMETRY_SHADER | PS_PRE_RAST | PS_TASK_SHADER | PS_MESH_SHADER | PS_FRAGMENT_SHADER | PS_EARLY_FRAG_TESTS | PS_LATE_FRAG_TESTS | PS_COLOR_OUT | PS_COND_RENDERING | PS_TRANSFORM_FEEDBACK | PS_FSR_ATTACHMENT | PS_ALL_GRAPHICS;
const PS_EVERYTHING: u64 = PS_GRAPHICS_ALL | PS_TRANSFER_ALL | PS_COMPUTE_SHADER | PS_AS_BUILD | PS_AS_COPY | PS_RAY_TRACING | PS_ALL_COMMANDS;

// VkAccessFlagBits2
const AC_INDIRECT_CMD_READ: u64 = 0x1;
const AC_INDEX_READ: u64 = 0x2;
const AC_VERTEX_ATTR_READ: u64 = 0x4;
const AC_UNIFORM_READ: u64 = 0x8;
const AC_INPUT_ATTACH_READ: u64 = 0x10;
const AC_SHADER_READ: u64 = 0x20;
const AC_SHADER_WRITE: u64 = 0x40;
const AC_COLOR_READ: u64 = 0x80;
const AC_COLOR_WRITE: u64 = 0x100;
const AC_DS_READ: u64 = 0x200;
const AC_DS_WRITE: u64 = 0x400;
const AC_TRANSFER_READ: u64 = 0x800;
const AC_TRANSFER_WRITE: u64 = 0x1000;
const AC_MEMORY_READ: u64 = 0x8000;
const AC_MEMORY_WRITE: u64 = 0x1_0000;
const AC_COND_READ: u64 = 0x10_0000;
const AC_AS_READ: u64 = 0x20_0000;
const AC_AS_WRITE: u64 = 0x40_0000;
const AC_SHADER_SAMPLED_READ: u64 = 0x1_0000_0000;
const AC_SHADER_STORAGE_READ: u64 = 0x2_0000_0000;
const AC_SHADER_STORAGE_WRITE: u64 = 0x4_0000_0000;
const AC_READS_MODEL: u64 = AC_INDIRECT_CMD_READ | AC_INDEX_READ | AC_VERTEX_ATTR_READ | AC_UNIFORM_READ | AC_INPUT_ATTACH_READ | AC_SHADER_READ | AC_SHADER_SAMPLED_READ | AC_SHADER_STORAGE_READ | AC_COLOR_READ | AC_DS_READ | AC_TRANSFER_READ | AC_COND_READ | AC_AS_READ | AC_MEMORY_READ;
const AC_WRITES_MODEL: u64 = AC_SHADER_WRITE | AC_SHADER_STORAGE_WRITE | AC_COLOR_WRITE | AC_DS_WRITE | AC_TRANSFER_WRITE | AC_AS_WRITE | AC_MEMORY_WRITE;
const AC_MODELLED: u64 = AC_READS_MODEL | AC_WRITES_MODEL;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn range(&mut self, hi: usize) -> usize {
        if hi == 0 { 0 } else { (self.next() as usize) % hi }
    }
}

fn ref_last_cond(tags: &[u8]) -> Option<usize> {
    tags.iter().rposition(|&t| (t & 0x80) != 0)
}

fn ref_next_non_pure(tags: &[u8], start: usize) -> Option<usize> {
    tags.get(start..)?.iter().position(|&t| t >= 2).map(|o| start + o)
}

fn ref_pass_lean_empty(tags: &[u8], begin: usize) -> bool {
    for &t in tags.iter().skip(begin + 1) {
        if matches!(t, TAG_END_RENDER | TAG_BEGIN_TGT | TAG_BEGIN_REND) {
            return true;
        }
        if matches!(t, TAG_PURE | TAG_BARRIER | TAG_OUTSIDE_OK) {
            continue;
        }
        return false;
    }
    true
}

fn ref_mergeable_target(tags: &[u8], end_idx: usize) -> Option<usize> {
    if tags.get(end_idx) != Some(&TAG_END_RENDER) {
        return None;
    }
    let next = ref_next_non_pure(tags, end_idx + 1)?;
    if tags[next] != TAG_BEGIN_TGT {
        return None;
    }
    if let Some(after) = ref_next_non_pure(tags, next + 1)
        && matches!(tags[after], TAG_CLEAR | TAG_BARRIER)
    {
        return None;
    }
    Some(next)
}

fn ref_count_tags(tags: &[u8]) -> [u64; 6] {
    let mut out = [0u64; 6];
    for &t in tags {
        match t {
            TAG_BARRIER => out[0] += 1,
            TAG_CLEAR => out[1] += 1,
            TAG_BEGIN_TGT => out[2] += 1,
            TAG_END_RENDER => out[3] += 1,
            TAG_BEGIN_COND => out[4] += 1,
            TAG_BIND_GFX => out[5] += 1,
            _ => {}
        }
    }
    out
}

fn ref_expand_stages(s: u64) -> Option<u64> {
    if (s & !PS_EVERYTHING) != 0 { return None; }
    let mut e = s;
    if (s & PS_ALL_COMMANDS) != 0 { e |= PS_EVERYTHING; }
    if (s & PS_ALL_GRAPHICS) != 0 { e |= PS_GRAPHICS_ALL; }
    if (s & PS_VERTEX_INPUT) != 0 { e |= PS_INDEX_INPUT | PS_VERTEX_ATTR_INPUT; }
    if (s & PS_PRE_RAST) != 0 { e |= PS_PRE_RAST_EXP; }
    if (s & PS_ALL_TRANSFER) != 0 { e |= PS_TRANSFER_ALL; }
    Some(e)
}

fn ref_expand_access(a: u64) -> Option<u64> {
    if (a & !AC_MODELLED) != 0 { return None; }
    let mut e = a;
    if (a & AC_MEMORY_READ) != 0 { e |= AC_READS_MODEL; }
    if (a & AC_MEMORY_WRITE) != 0 { e |= AC_WRITES_MODEL; }
    if (a & AC_SHADER_READ) != 0 { e |= AC_SHADER_SAMPLED_READ | AC_SHADER_STORAGE_READ; }
    if (a & AC_SHADER_WRITE) != 0 { e |= AC_SHADER_STORAGE_WRITE; }
    Some(e)
}

fn ref_subsumes(sup: (u8, u64, u64, u64, u64), sub: (u8, u64, u64, u64, u64), v3: bool) -> bool {
    if v3 {
        let stage_ok = |a: u64, b: u64| {
            (a & b) == b
                || matches!((ref_expand_stages(a), ref_expand_stages(b)), (Some(ea), Some(eb)) if (ea & eb) == eb)
        };
        let acc_ok = |a: u64, b: u64| {
            (a & b) == b
                || matches!((ref_expand_access(a), ref_expand_access(b)), (Some(ea), Some(eb)) if (ea & eb) == eb)
        };
        stage_ok(sup.1, sub.1)
            && stage_ok(sup.2, sub.2)
            && acc_ok(sup.3, sub.3)
            && acc_ok(sup.4, sub.4)
    } else {
        let stage_ok = |a: u64, b: u64| (a & PS_ALL_COMMANDS) != 0 || (a & b) == b;
        stage_ok(sup.1, sub.1)
            && stage_ok(sup.2, sub.2)
            && ((sup.3 & sub.3) == sub.3 || (sup.3 & AC_MEMORY_WRITE) != 0)
            && ((sup.4 & sub.4) == sub.4
                || (sup.4 & (AC_MEMORY_READ | AC_MEMORY_WRITE)) == (AC_MEMORY_READ | AC_MEMORY_WRITE))
    }
}

fn ref_coalesce_mem(items: &[(u8, u64, u64, u64, u64)], v3: bool) -> Vec<(u8, u64, u64, u64, u64)> {
    let mut out: Vec<(u8, u64, u64, u64, u64)> = Vec::new();
    for &(k, ss, ds, sa, da) in items {
        if k == MEM_KIND_FULL {
            if let Some(slot) = out.iter_mut().find(|e| e.0 == MEM_KIND_FULL) {
                slot.3 |= sa;
                slot.4 |= da;
                let m = *slot;
                out.retain(|e| e.0 == MEM_KIND_FULL || !ref_subsumes(m, *e, v3));
            } else {
                let m = (MEM_KIND_FULL, PS_ALL_COMMANDS, PS_ALL_COMMANDS, sa, da);
                out.retain(|e| !ref_subsumes(m, *e, v3));
                out.push(m);
            }
        } else {
            let b = (MEM_KIND_SCOPED, ss, ds, sa, da);
            if out.iter().any(|e| ref_subsumes(*e, b, v3)) {
                continue;
            }
            if let Some(slot) = out.iter_mut().find(|e| e.0 == MEM_KIND_SCOPED && e.1 == ss && e.2 == ds) {
                slot.3 |= sa;
                slot.4 |= da;
                let m = *slot;
                let mut kept = false;
                out.retain(|e| {
                    let is_self = e.0 == MEM_KIND_SCOPED && e.1 == ss && e.2 == ds;
                    if is_self && !kept {
                        kept = true;
                        true
                    } else {
                        !ref_subsumes(m, *e, v3)
                    }
                });
            } else {
                out.retain(|e| !ref_subsumes(b, *e, v3));
                out.push(b);
            }
        }
    }
    out
}

#[test]
fn anchor_and_support_flags() {
    assert_eq!(anchor(), 0x534f_5054_5f56_3201);
    assert_eq!(enabled(), supported());
}

#[test]
fn tag_scanners_match_reference_exhaustive_and_random() {
    if !supported() {
        return;
    }
    let mut rng = Rng(0x5054_5632_1234_5678);

    // Exhaustive lengths around SIMD boundaries 0..=160.
    for len in 0..=160 {
        let mut tags = vec![TAG_PURE; len];
        assert_eq!(last_cond(&tags), None, "len={len}");
        assert_eq!(next_non_pure(&tags, 0), None, "len={len}");
        assert_eq!(count_tags(&tags), [0; 6], "len={len}");
        if len > 0 {
            let pos = rng.range(len);
            tags[pos] = TAG_BEGIN_COND;
            assert_eq!(last_cond(&tags), Some(pos), "single cond len={len} pos={pos}");
            assert_eq!(next_non_pure(&tags, 0), Some(pos), "len={len}");
            assert_eq!(next_non_pure(&tags, pos + 1), None, "len={len}");
            assert_eq!(count_tags(&tags), [0, 0, 0, 0, 1, 0], "len={len}");
        }
    }

    // Randomized streams of varied lengths including multi-thousand-command streams.
    for trial in 0..400 {
        let len = match trial % 5 {
            0 => rng.range(40),
            1 => 32 + rng.range(100),
            2 => 128 + rng.range(256),
            3 => 1024 + rng.range(512),
            _ => 4096,
        };
        let tags: Vec<u8> = (0..len)
            .map(|_| {
                if rng.range(4) != 0 {
                    if rng.range(5) == 0 { TAG_BIND_GFX } else { TAG_PURE }
                } else {
                    VALID_TAGS[rng.range(VALID_TAGS.len())]
                }
            })
            .collect();
        assert_eq!(last_cond(&tags), ref_last_cond(&tags), "trial={trial} len={len}");
        assert_eq!(count_tags(&tags), ref_count_tags(&tags), "trial={trial} len={len}");
        for _ in 0..16 {
            let start = rng.range(len + 2);
            assert_eq!(
                next_non_pure(&tags, start),
                ref_next_non_pure(&tags, start),
                "next_non_pure trial={trial} start={start} len={len}"
            );
            assert_eq!(
                pass_lean_empty(&tags, start),
                ref_pass_lean_empty(&tags, start),
                "pass_lean_empty trial={trial} start={start} len={len}"
            );
            assert_eq!(
                mergeable_target(&tags, start),
                ref_mergeable_target(&tags, start),
                "mergeable_target trial={trial} start={start} len={len}"
            );
        }
    }
}

#[test]
fn handle_and_vertex_kernels_match_reference() {
    if !supported() {
        return;
    }
    let mut rng = Rng(0xABCD_1234_5678_90EF);
    for len in 0..=140 {
        let handles: Vec<u64> = (0..len).map(|i| 0x1000 + (i as u64) * 16).collect();
        assert_eq!(find_image_handle(&handles, 0xDEAD), None);
        if len > 0 {
            let pos = rng.range(len);
            let target = handles[pos];
            assert_eq!(find_image_handle(&handles, target), Some(pos));
        }
        let pairs = len / 2;
        let mut incoming = handles[..pairs * 2].to_vec();
        assert!(vertex_eq_u64x4(&handles[..pairs * 2], &incoming, pairs));
        if pairs > 0 {
            let flip = rng.range(pairs * 2);
            incoming[flip] ^= 1;
            assert!(!vertex_eq_u64x4(&handles[..pairs * 2], &incoming, pairs));
        }
    }

    // Disjoint image check including > 64 handles (unbounded vs barrier_v2).
    for &(pn, nn) in &[(0, 0), (1, 1), (4, 4), (17, 23), (80, 95), (130, 129)] {
        let prev: Vec<u64> = (0..pn).map(|i| 0x10_0000 + i as u64).collect();
        let mut next: Vec<u64> = (0..nn).map(|i| 0x20_0000 + i as u64).collect();
        assert!(disjoint_images(&prev, &next), "pn={pn} nn={nn}");
        if pn > 0 && nn > 0 {
            let pi = rng.range(pn);
            let ni = rng.range(nn);
            next[ni] = prev[pi];
            assert!(!disjoint_images(&prev, &next), "collide pn={pn} nn={nn}");
        }
    }
}

#[test]
fn coalesce_mem_batch_matches_reference_v1_and_v3() {
    if !supported() {
        return;
    }
    let stages = [
        PS_DRAW_INDIRECT, PS_VERTEX_SHADER, PS_FRAGMENT_SHADER, PS_EARLY_FRAG_TESTS,
        PS_COLOR_OUT, PS_COMPUTE_SHADER, PS_ALL_TRANSFER, PS_ALL_GRAPHICS,
        PS_PRE_RAST, PS_ALL_COMMANDS, PS_COPY, 1u64 << 50,
    ];
    let accesses = [
        0u64, AC_INDIRECT_CMD_READ, AC_SHADER_READ, AC_SHADER_SAMPLED_READ,
        AC_SHADER_STORAGE_READ, AC_SHADER_WRITE, AC_SHADER_STORAGE_WRITE,
        AC_COLOR_WRITE, AC_DS_WRITE, AC_TRANSFER_READ, AC_TRANSFER_WRITE,
        AC_MEMORY_READ, AC_MEMORY_WRITE, AC_MEMORY_READ | AC_MEMORY_WRITE, 1u64 << 50,
    ];
    let mut rng = Rng(0xC0A1_E5CE_0000_0001);
    let mut scratch = vec![0u64; 5 * 128];
    for trial in 0..800 {
        let n = rng.range(48);
        let items: Vec<(u8, u64, u64, u64, u64)> = (0..n)
            .map(|_| {
                let is_full = rng.range(7) == 0;
                let sa = accesses[rng.range(accesses.len())];
                let da = accesses[rng.range(accesses.len())];
                if is_full {
                    (MEM_KIND_FULL, PS_ALL_COMMANDS, PS_ALL_COMMANDS, sa, da)
                } else {
                    (
                        MEM_KIND_SCOPED,
                        stages[rng.range(stages.len())],
                        stages[rng.range(stages.len())],
                        sa,
                        da,
                    )
                }
            })
            .collect();
        for v3 in [false, true] {
            let expected = ref_coalesce_mem(&items, v3);
            let mut kind: Vec<u8> = items.iter().map(|e| e.0).collect();
            let mut ss: Vec<u64> = items.iter().map(|e| e.1).collect();
            let mut ds: Vec<u64> = items.iter().map(|e| e.2).collect();
            let mut sa: Vec<u64> = items.iter().map(|e| e.3).collect();
            let mut da: Vec<u64> = items.iter().map(|e| e.4).collect();
            let got_n = coalesce_mem_batch(
                &mut kind, &mut ss, &mut ds, &mut sa, &mut da, n, v3, &mut scratch,
            )
            .unwrap();
            let mut got: Vec<(u8, u64, u64, u64, u64)> = (0..got_n)
                .map(|i| (kind[i], ss[i], ds[i], sa[i], da[i]))
                .collect();
            let mut exp = expected;
            // Compare canonical sorted sets; when an earlier MemoryScoped entry
            // subsumed a later one before folding, verify coverage using the
            // modelled subset (an unrelated unknown bit OR'd later into a
            // `Barrier::Memory` never revokes coverage of its modelled bits).
            got.sort_unstable();
            exp.sort_unstable();
            if got != exp {
                let covers = |sup: (u8, u64, u64, u64, u64), sub: (u8, u64, u64, u64, u64)| {
                    if ref_subsumes(sup, sub, v3) {
                        return true;
                    }
                    if !v3 {
                        return false;
                    }
                    let sm = (
                        sup.0,
                        sup.1 & PS_EVERYTHING,
                        sup.2 & PS_EVERYTHING,
                        sup.3 & AC_MODELLED,
                        sup.4 & AC_MODELLED,
                    );
                    let bm = (
                        sub.0,
                        sub.1 & PS_EVERYTHING,
                        sub.2 & PS_EVERYTHING,
                        sub.3 & AC_MODELLED,
                        sub.4 & AC_MODELLED,
                    );
                    (sup.1 & !PS_EVERYTHING) & (sub.1 & !PS_EVERYTHING) == (sub.1 & !PS_EVERYTHING)
                        && (sup.2 & !PS_EVERYTHING) & (sub.2 & !PS_EVERYTHING) == (sub.2 & !PS_EVERYTHING)
                        && (sup.3 & !AC_MODELLED) & (sub.3 & !AC_MODELLED) == (sub.3 & !AC_MODELLED)
                        && (sup.4 & !AC_MODELLED) & (sub.4 & !AC_MODELLED) == (sub.4 & !AC_MODELLED)
                        && ref_subsumes(sm, bm, true)
                };
                for &it in &items {
                    assert!(
                        got.iter().any(|g| covers(*g, it)),
                        "trial={trial} v3={v3} dropped input it={it:?} got={got:?}"
                    );
                    assert!(
                        exp.iter().any(|e| covers(*e, it)),
                        "trial={trial} v3={v3} ref dropped input it={it:?} exp={exp:?}"
                    );
                }
                for g in &got {
                    let ok = exp.iter().any(|e| covers(*e, *g))
                        || items
                            .iter()
                            .filter(|it| it.0 == g.0 && it.1 == g.1 && it.2 == g.2)
                            .all(|it| exp.iter().any(|e| covers(*e, *it)));
                    assert!(ok, "trial={trial} v3={v3} unexpected got={g:?} exp={exp:?}");
                }
            }
        }
    }
}

#[test]
#[ignore = "pinned-core benchmark: taskset -c 0 cargo test --release -p victory-blood --test stream_opt_v2_parity bench -- --ignored --nocapture"]
fn bench_stream_opt_v2_vs_rust() {
    if !supported() {
        println!("AVX2+BMI1+BMI2 not supported; skipping bench");
        return;
    }
    let mut tags = vec![TAG_PURE; 4096];
    for i in (0..4096).step_by(32) {
        tags[i + 7] = TAG_BIND_GFX;
    }
    tags[123] = TAG_BEGIN_COND; // forces long reverse scan from end
    tags[2000] = TAG_BEGIN_TGT;
    tags[2600] = TAG_END_RENDER;
    tags[2950] = TAG_BEGIN_TGT;
    tags[3400] = TAG_OTHER;
    tags[3800] = TAG_BARRIER;

    let handles: Vec<u64> = (0..64).map(|i| 0x5000_0000 + i * 0x100).collect();
    let handles_next: Vec<u64> = (0..64).map(|i| 0x6000_0000 + i * 0x100).collect();
    let cache_v: Vec<u64> = (0..32).map(|i| 0x7000_0000 + i * 0x40).collect();
    let inc_v: Vec<u64> = cache_v.clone();

    let iters = 100_000u32;

    let t0 = Instant::now();
    for _ in 0..iters { black_box(ref_last_cond(black_box(&tags))); }
    let r_lc = t0.elapsed().as_nanos() as f64 / iters as f64;
    let t1 = Instant::now();
    for _ in 0..iters { black_box(last_cond(black_box(&tags))); }
    let b_lc = t1.elapsed().as_nanos() as f64 / iters as f64;
    println!("last_cond(4096):         rust={r_lc:7.1} ns  blood={b_lc:7.1} ns  speedup={:.2}x", r_lc / b_lc);
    let t0 = Instant::now();
    for _ in 0..iters { black_box(ref_next_non_pure(black_box(&tags), 2001)); }
    let r_np = t0.elapsed().as_nanos() as f64 / iters as f64;
    let t1 = Instant::now();
    for _ in 0..iters { black_box(next_non_pure(black_box(&tags), 2001)); }
    let b_np = t1.elapsed().as_nanos() as f64 / iters as f64;
    println!("next_non_pure(599 span): rust={r_np:7.1} ns  blood={b_np:7.1} ns  speedup={:.2}x", r_np / b_np);
    let t0 = Instant::now();
    for _ in 0..iters { black_box(ref_pass_lean_empty(black_box(&tags), 2000)); }
    let r_pe = t0.elapsed().as_nanos() as f64 / iters as f64;
    let t1 = Instant::now();
    for _ in 0..iters { black_box(pass_lean_empty(black_box(&tags), 2000)); }
    let b_pe = t1.elapsed().as_nanos() as f64 / iters as f64;
    println!("pass_lean_empty(600):    rust={r_pe:7.1} ns  blood={b_pe:7.1} ns  speedup={:.2}x", r_pe / b_pe);
    let t0 = Instant::now();
    for _ in 0..iters { black_box(ref_mergeable_target(black_box(&tags), 2600)); }
    let r_mt = t0.elapsed().as_nanos() as f64 / iters as f64;
    let t1 = Instant::now();
    for _ in 0..iters { black_box(mergeable_target(black_box(&tags), 2600)); }
    let b_mt = t1.elapsed().as_nanos() as f64 / iters as f64;
    println!("mergeable_target(800):   rust={r_mt:7.1} ns  blood={b_mt:7.1} ns  speedup={:.2}x", r_mt / b_mt);
    let t0 = Instant::now();
    for _ in 0..iters { black_box(ref_count_tags(black_box(&tags))); }
    let r_ct = t0.elapsed().as_nanos() as f64 / iters as f64;
    let t1 = Instant::now();
    for _ in 0..iters { black_box(count_tags(black_box(&tags))); }
    let b_ct = t1.elapsed().as_nanos() as f64 / iters as f64;
    println!("count_tags(4096):        rust={r_ct:7.1} ns  blood={b_ct:7.1} ns  speedup={:.2}x", r_ct / b_ct);
    let t0 = Instant::now();
    for _ in 0..iters { black_box(handles.iter().position(|&h| h == 0x5000_0000 + 60 * 0x100)); }
    let r_fh = t0.elapsed().as_nanos() as f64 / iters as f64;
    let t1 = Instant::now();
    for _ in 0..iters { black_box(find_image_handle(black_box(&handles), 0x5000_0000 + 60 * 0x100)); }
    let b_fh = t1.elapsed().as_nanos() as f64 / iters as f64;
    println!("find_image_handle(64):   rust={r_fh:7.1} ns  blood={b_fh:7.1} ns  speedup={:.2}x", r_fh / b_fh);
    let t0 = Instant::now();
    for _ in 0..50_000 {
        let mut d = true;
        for &n in black_box(&handles_next) { if black_box(&handles).contains(&n) { d = false; break; } }
        black_box(d);
    }
    let r_dj = t0.elapsed().as_nanos() as f64 / 50_000.0;
    let t1 = Instant::now();
    for _ in 0..50_000 { black_box(disjoint_images(black_box(&handles), black_box(&handles_next))); }
    let b_dj = t1.elapsed().as_nanos() as f64 / 50_000.0;
    println!("disjoint_images(64x64):  rust={r_dj:7.1} ns  blood={b_dj:7.1} ns  speedup={:.2}x", r_dj / b_dj);
    let t0 = Instant::now();
    for _ in 0..iters { black_box(black_box(&cache_v[..32]) == black_box(&inc_v[..32])); }
    let r_ve = t0.elapsed().as_nanos() as f64 / iters as f64;
    let t1 = Instant::now();
    for _ in 0..iters { black_box(vertex_eq_u64x4(black_box(&cache_v), black_box(&inc_v), 16)); }
    let b_ve = t1.elapsed().as_nanos() as f64 / iters as f64;
    println!("vertex_eq_u64x4(16p):    rust={r_ve:7.1} ns  blood={b_ve:7.1} ns  speedup={:.2}x", r_ve / b_ve);

    // Coalesce mem batch (24 entries, v3=true)
    let stages_b = [
        PS_COMPUTE_SHADER, PS_ALL_GRAPHICS, PS_FRAGMENT_SHADER,
        PS_COLOR_OUT, PS_ALL_TRANSFER, PS_PRE_RAST, PS_VERTEX_SHADER, PS_DRAW_INDIRECT,
    ];
    let items: Vec<(u8, u64, u64, u64, u64)> = (0..24)
        .map(|i| {
            (
                MEM_KIND_SCOPED,
                stages_b[i % stages_b.len()],
                stages_b[(i * 3 + 1) % stages_b.len()],
                AC_SHADER_WRITE | AC_COLOR_WRITE,
                AC_SHADER_READ | AC_INDIRECT_CMD_READ,
            )
        })
        .collect();
    let mut k0: Vec<u8> = items.iter().map(|e| e.0).collect();
    let mut s0: Vec<u64> = items.iter().map(|e| e.1).collect();
    let mut d0: Vec<u64> = items.iter().map(|e| e.2).collect();
    let mut a0: Vec<u64> = items.iter().map(|e| e.3).collect();
    let mut b0: Vec<u64> = items.iter().map(|e| e.4).collect();
    let mut scratch = vec![0u64; 5 * 64];

    let t0 = Instant::now();
    for _ in 0..20_000 {
        black_box(ref_coalesce_mem(black_box(&items), true));
    }
    let r_cm = t0.elapsed().as_nanos() as f64 / 20_000.0;
    let t1 = Instant::now();
    for _ in 0..20_000 {
        for (i, &it) in items.iter().enumerate() {
            k0[i] = it.0; s0[i] = it.1; d0[i] = it.2; a0[i] = it.3; b0[i] = it.4;
        }
        black_box(coalesce_mem_batch(
            &mut k0, &mut s0, &mut d0, &mut a0, &mut b0, 24, true, &mut scratch,
        ));
    }
    let b_cm = t1.elapsed().as_nanos() as f64 / 20_000.0;
    println!("coalesce_mem_batch(24):  rust={r_cm:7.1} ns  blood={b_cm:7.1} ns  speedup={:.2}x", r_cm / b_cm);
}
