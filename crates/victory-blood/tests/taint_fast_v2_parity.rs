//! Exhaustive parity tests + pinned-core microbenchmark for `victory_blood::taint_fast_v2` (W12-08).
//!
//! Run parity:
//!   `CARGO_BUILD_JOBS=2 nice -n 19 cargo test --release -p victory-blood --test taint_fast_v2_parity`
//! Run benchmark:
//!   `taskset -c 0 cargo test --release -p victory-blood --test taint_fast_v2_parity bench_taint_fast_v2 -- --ignored --nocapture`

use std::hint::black_box;
use std::time::Instant;

use victory_blood::taint_fast as tf1;
use victory_blood::taint_fast_v2 as tf2;
use victory_blood::taint_scan as ts1;

const VIEW_TAG: u32 = 0x4549_5676;
const KIND_SHIFT: u32 = 30;
const CONSTANT_KIND: u32 = 1;
const CONST_ADDR_BITS: u32 = 47;

fn next(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

fn write_slot(table: &mut [u8], idx: usize, w: [u32; 3], payload_tail: u32) {
    let off = idx * 32;
    table[off..off + 4].copy_from_slice(&w[0].to_le_bytes());
    table[off + 4..off + 8].copy_from_slice(&w[1].to_le_bytes());
    table[off + 8..off + 12].copy_from_slice(&w[2].to_le_bytes());
    // Put non-zero noise in bytes 12..32 to verify kernels ignore descriptor payload bytes!
    table[off + 12..off + 16].copy_from_slice(&payload_tail.to_le_bytes());
    table[off + 28..off + 32].copy_from_slice(&(!payload_tail).to_le_bytes());
}

fn make_const_rec(addr: u64, code: u32) -> ([u32; 3], u64, u32) {
    let a = addr & ((1u64 << CONST_ADDR_BITS) - 1);
    let c = code & 0x7fff;
    let payload = ((c as u64) << CONST_ADDR_BITS) | a;
    let w1 = payload as u32;
    let w2 = (CONSTANT_KIND << KIND_SHIFT) | ((payload >> 32) as u32);
    let size = if c >> 14 == 0 { c } else { (c & 0x3fff) << 8 };
    ([VIEW_TAG, w1, w2], a, size)
}

fn ref_scan_head(table: &[u8], n_slots: usize) -> (Vec<[u32; 3]>, bool) {
    let mut out = Vec::new();
    let mut is_head = false;
    for i in 0..n_slots {
        let off = i * 32;
        let w = [
            u32::from_le_bytes(table[off..off + 4].try_into().unwrap()),
            u32::from_le_bytes(table[off + 4..off + 8].try_into().unwrap()),
            u32::from_le_bytes(table[off + 8..off + 12].try_into().unwrap()),
        ];
        if w[0] == VIEW_TAG {
            if i < 4 {
                is_head = true;
            }
            out.push(w);
        }
    }
    (out, is_head)
}

type HeadSplitRef = (Vec<[u32; 3]>, Vec<(u64, u64)>, bool, bool, usize);

fn ref_scan_head_split(table: &[u8], n_slots: usize) -> HeadSplitRef {
    let mut rest = Vec::new();
    let mut consts = Vec::new();
    let mut any_const = false;
    let mut is_head = false;
    let mut total = 0usize;
    for i in 0..n_slots {
        let off = i * 32;
        let w = [
            u32::from_le_bytes(table[off..off + 4].try_into().unwrap()),
            u32::from_le_bytes(table[off + 4..off + 8].try_into().unwrap()),
            u32::from_le_bytes(table[off + 8..off + 12].try_into().unwrap()),
        ];
        if w[0] == VIEW_TAG {
            if i < 4 {
                is_head = true;
            }
            total += 1;
            if (w[2] >> KIND_SHIFT) == CONSTANT_KIND {
                any_const = true;
                let g = w[2] & ((1 << KIND_SHIFT) - 1);
                let payload = (w[1] as u64) | ((g as u64) << 32);
                let code = (payload >> CONST_ADDR_BITS) as u32;
                let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
                let at = payload & ((1u64 << CONST_ADDR_BITS) - 1);
                if at >= 0x10000 {
                    consts.push((at, u64::from(size)));
                }
            } else {
                rest.push(w);
            }
        }
    }
    (rest, consts, any_const, is_head, total)
}

fn ref_find_tail_tag(table: &[u8], n_slots: usize) -> Option<usize> {
    for i in 0..n_slots {
        let off = i * 32;
        let w0 = u32::from_le_bytes(table[off..off + 4].try_into().unwrap());
        if w0 == VIEW_TAG {
            return Some(i);
        }
        let w1 = u32::from_le_bytes(table[off + 4..off + 8].try_into().unwrap());
        let w2 = u32::from_le_bytes(table[off + 8..off + 12].try_into().unwrap());
        if (w0 | w1 | w2) != 0 {
            return None;
        }
    }
    None
}

fn ref_classify_tail(table: &[u8], n_slots: usize, cap: usize) -> (Vec<[u32; 3]>, usize, bool) {
    let mut out = Vec::new();
    let mut i = 0;
    let mut ov = false;
    while i < n_slots {
        let off = i * 32;
        let w = [
            u32::from_le_bytes(table[off..off + 4].try_into().unwrap()),
            u32::from_le_bytes(table[off + 4..off + 8].try_into().unwrap()),
            u32::from_le_bytes(table[off + 8..off + 12].try_into().unwrap()),
        ];
        if w[0] != VIEW_TAG {
            if w == [0; 3] {
                i += 1;
                continue;
            }
            break;
        }
        if out.len() == cap {
            ov = true;
            break;
        }
        out.push(w);
        i += 1;
    }
    (out, i, ov)
}

#[test]
fn parse_enabled_and_anchor() {
    assert!(tf2::parse_enabled(None));
    assert!(tf2::parse_enabled(Some("1")));
    assert!(tf2::parse_enabled(Some("on")));
    assert!(!tf2::parse_enabled(Some("0")));
    assert!(!tf2::parse_enabled(Some("off")));
    assert!(!tf2::parse_enabled(Some("FALSE")));
    assert!(!tf2::parse_enabled(Some(" off ")));
    assert_ne!(tf2::anchor(), 0);
}

#[test]
fn scan_head_and_split_parity() {
    let mut seed = 0x1020_3040_5060_7081u64;
    for n_slots in 0..=16 {
        let mut table = vec![0u8; 16 * 32];
        for trial in 0..80 {
            table.fill(0);
            for i in 0..n_slots {
                let tail = next(&mut seed) as u32;
                let r = next(&mut seed) % 6;
                match r {
                    0 => write_slot(&mut table, i, [0, 0, 0], tail),
                    1 => write_slot(&mut table, i, [0xdead_beef, i as u32, 7], tail),
                    2 | 3 => {
                        let kind = if r == 2 { 0 } else { 2 };
                        write_slot(&mut table, i, [VIEW_TAG, (i + trial) as u32, (kind << KIND_SHIFT) | 3], tail);
                    }
                    _ => {
                        let addr = if next(&mut seed) % 5 == 0 {
                            0x100
                        } else {
                            0xf3_0000_0000 + (next(&mut seed) & 0x3fff_fff0)
                        };
                        let code = if next(&mut seed) & 1 == 0 {
                            (next(&mut seed) & 0x3fff) as u32
                        } else {
                            0x4000 | ((next(&mut seed) & 0x3fff) as u32)
                        };
                        let (w, _, _) = make_const_rec(addr, code);
                        write_slot(&mut table, i, w, tail);
                    }
                }
            }
            let (want_w, want_head) = ref_scan_head(&table, n_slots);
            let mut got_w = [[0u32; 3]; 16];
            let (n_got, got_head) = tf2::scan_head_slots(&table, n_slots, &mut got_w).unwrap();
            assert_eq!(got_head, want_head, "n={n_slots} t={trial}");
            assert_eq!(&got_w[..n_got], want_w.as_slice(), "n={n_slots} t={trial}");

            let (wr, wc, w_any, w_head, w_tot) = ref_scan_head_split(&table, n_slots);
            let mut gr = [[0u32; 3]; 16];
            let mut gc = [(0u64, 0u64); 16];
            let info = tf2::scan_head_split(&table, n_slots, &mut gr, &mut gc).unwrap();
            assert_eq!(info.n_rest, wr.len());
            assert_eq!(info.n_const, wc.len());
            assert_eq!(info.any_const, w_any);
            assert_eq!(info.is_head, w_head);
            assert_eq!(info.total_views, w_tot);
            assert_eq!(&gr[..info.n_rest], wr.as_slice());
            assert_eq!(&gc[..info.n_const], wc.as_slice());
        }
    }
    let mut gr = [[0u32; 3]; 16];
    let mut gc = [(0u64, 0u64); 16];
    assert_eq!(tf2::scan_head_slots(&[], 1, &mut gr), None);
    assert_eq!(tf2::scan_head_split(&[], 1, &mut gr, &mut gc), None);
    assert_eq!(tf2::scan_head_slots(&[0u8; 32], 17, &mut gr), None);
}

#[test]
fn tail_find_and_classify_parity() {
    let mut seed = 0xfeed_cafe_babe_0001u64;
    for n_slots in [0usize, 1, 2, 7, 8, 9, 15, 16, 17, 64, 240] {
        let mut table = vec![0u8; n_slots * 32];
        for _ in 0..40 {
            table.fill(0);
            for i in 0..n_slots {
                write_slot(&mut table, i, [0, 0, 0], next(&mut seed) as u32 | 1);
            }
            if n_slots > 0 {
                let pos = (next(&mut seed) as usize) % n_slots;
                let mode = next(&mut seed) % 4;
                match mode {
                    0 => write_slot(&mut table, pos, [VIEW_TAG, pos as u32, 9], 0xaaaa),
                    1 => write_slot(&mut table, pos, [0, 1, 0], 0xbbbb),
                    2 => write_slot(&mut table, pos, [0x1234, 0, 0], 0xcccc),
                    _ => {}
                }
            }
            let want = ref_find_tail_tag(&table, n_slots);
            assert_eq!(tf2::find_tail_tag(&table, n_slots), want, "n={n_slots}");
            assert_eq!(tf2::find_tail_tag_blend(&table, n_slots), want, "blend n={n_slots}");

            // Random mixed tail for classify_tail_slots
            for i in 0..n_slots {
                match next(&mut seed) % 8 {
                    0..=4 => write_slot(&mut table, i, [VIEW_TAG, i as u32, i as u32 * 3], 0x5555),
                    5 | 6 => write_slot(&mut table, i, [0, 0, 0], 0x9999),
                    _ => write_slot(&mut table, i, [0xbad0_0000, 1, 2], 0x7777),
                }
            }
            for cap in [0usize, 1, 7, 8, 16, 32] {
                let (want_w, want_consumed, want_ov) = ref_classify_tail(&table, n_slots, cap);
                let mut got_w = vec![[0u32; 3]; cap];
                let res = tf2::classify_tail_slots(&table, n_slots, &mut got_w).unwrap();
                assert_eq!(&got_w[..res.n_emitted], want_w.as_slice(), "n={n_slots} cap={cap}");
                assert_eq!(res.consumed, want_consumed, "n={n_slots} cap={cap}");
                assert_eq!(res.overflow, want_ov, "n={n_slots} cap={cap}");
            }
        }
    }
}

#[test]
fn l0_verify_and_overlap_and_subtract_parity() {
    let mut table = vec![0u32; tf2::FREES_LEN];
    for (i, t) in table.iter_mut().enumerate().take(128) {
        *t = (i as u32).wrapping_mul(7) + 3;
    }
    for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 11, 15, 16, 32] {
        let words: Vec<[u32; 3]> = (0..n).map(|i| [VIEW_TAG, i as u32, i as u32 * 13]).collect();
        let mut slot = words.clone();
        let frees: Vec<(u32, u32)> = (0..n.min(16)).map(|i| (i as u32, table[i])).collect();
        assert_eq!(unsafe { tf2::l0_verify(&slot, &words, &frees, table.as_ptr()) }, tf2::L0Verdict::Hit);
        if n > 0 {
            for pos in [0, n / 2, n - 1] {
                slot[pos][2] ^= 0x80;
                assert_eq!(unsafe { tf2::l0_verify(&slot, &words, &frees, table.as_ptr()) }, tf2::L0Verdict::Mismatch);
                slot[pos][2] ^= 0x80;
            }
            table[0] ^= 1;
            assert_eq!(unsafe { tf2::l0_verify(&slot, &words, &frees, table.as_ptr()) }, tf2::L0Verdict::Stale);
            table[0] ^= 1;
        }
    }

    let mut seed = 0xabcd_ef01_2345_6789u64;
    for n in [0usize, 1, 3, 4, 7, 8, 9, 16, 65, 257] {
        let mut st = Vec::with_capacity(n);
        let mut en = Vec::with_capacity(n);
        let mut bmin = u64::MAX;
        let mut bmax = 0u64;
        for i in 0..n {
            let s = 0xf3_0000_0000u64 + (i as u64) * 0x10_000;
            let e = s + 0x100 + (next(&mut seed) & 0x2ff);
            bmin = bmin.min(s);
            bmax = bmax.max(e);
            st.push(s);
            en.push(e);
        }
        // Sorted test
        for _ in 0..30 {
            let s0 = 0xf3_0000_0000u64 + (next(&mut seed) & 0x3f_ffff);
            let e0 = s0 + (next(&mut seed) & 0x4000);
            let want = (0..n).find(|&i| s0 < en[i] && st[i] < e0 && s0 < e0);
            assert_eq!(tf2::overlap_sorted_1(&st, &en, bmax, s0, e0), want, "sorted n={n}");
            assert_eq!(tf2::overlap_bbox_1(&st, &en, bmin, bmax, s0, e0), want, "bbox1 n={n}");
            let s1 = 0xf3_0000_0000u64 + (next(&mut seed) & 0x3f_ffff);
            let e1 = s1 + (next(&mut seed) & 0x4000);
            let want2 = (0..n).find(|&i| {
                (s0 < e0 && s0 < en[i] && st[i] < e0) || (s1 < e1 && s1 < en[i] && st[i] < e1)
            });
            assert_eq!(tf2::overlap_bbox_2(&st, &en, bmin, bmax, s0, e0, s1, e1), want2, "bbox2 n={n}");
        }
        // Subtract trim test (all 5 cases: disjoint, left, right, split, drop)
        let mut s_got = st.clone();
        let mut e_got = en.clone();
        let mut flags = vec![0u8; n];
        let cut_s = 0xf3_0000_0000u64 + ((n as u64 / 3) * 0x10_000) + 0x180;
        let cut_e = cut_s + 0x20_000;
        let info = tf2::subtract_trim(&mut s_got, &mut e_got, cut_s, cut_e, &mut flags).unwrap();
        let mut want_changed = 0u64;
        let mut want_split = false;
        let mut want_drop = false;
        for i in 0..n {
            let (s, e) = (st[i], en[i]);
            if s < cut_e && cut_s < e {
                want_changed += 1;
                let (kl, kr) = (s < cut_s, e > cut_e);
                let (ws, we, wf) = match (kl, kr) {
                    (true, true) => {
                        want_split = true;
                        (s, cut_s, tf2::SUB_OVERLAP | tf2::SUB_SPLIT)
                    }
                    (true, false) => (s, cut_s, tf2::SUB_OVERLAP),
                    (false, true) => (cut_e, e, tf2::SUB_OVERLAP | tf2::SUB_RTRIM),
                    (false, false) => {
                        want_drop = true;
                        (s, e, tf2::SUB_OVERLAP | tf2::SUB_DROP)
                    }
                };
                assert_eq!((s_got[i], e_got[i], flags[i]), (ws, we, wf), "n={n} i={i}");
            } else {
                assert_eq!((s_got[i], e_got[i], flags[i]), (s, e, 0), "disjoint n={n} i={i}");
            }
        }
        assert_eq!(info.changed, want_changed);
        assert_eq!(info.has_split, want_split);
        assert_eq!(info.has_drop, want_drop);
    }
}

fn pin_core0() {
    #[cfg(target_os = "linux")]
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(0, &mut set);
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

fn bench_row(
    name: &str,
    iters: u64,
    mut f_rust: impl FnMut() -> u64,
    mut f_v1: Option<impl FnMut() -> u64>,
    mut f_v2: impl FnMut() -> u64,
) {
    const ROUNDS: usize = 15;
    let mut t = [Vec::new(), Vec::new(), Vec::new()];
    let arms = if f_v1.is_some() { 3 } else { 2 };
    for r in 0..ROUNDS {
        for step in 0..arms {
            let arm = (r + step) % arms;
            let t0 = Instant::now();
            let mut acc = 0u64;
            for _ in 0..iters {
                acc ^= black_box(match arm {
                    0 => f_rust(),
                    1 if arms == 3 => f_v1.as_mut().unwrap()(),
                    _ => f_v2(),
                });
            }
            let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
            black_box(acc);
            t[if arms == 2 && arm == 1 { 2 } else { arm }].push(ns);
        }
    }
    for v in &mut t {
        v.sort_by(f64::total_cmp);
    }
    let mr = t[0][ROUNDS / 2];
    let m2 = t[2][ROUNDS / 2];
    if arms == 3 {
        let m1 = t[1][ROUNDS / 2];
        println!("{name:<30} | {mr:7.2} | {m1:7.2} | {m2:7.2} | {:>6.2}x | {:>6.2}x", mr / m2, m1 / m2);
    } else {
        println!("{name:<30} | {mr:7.2} |    -    | {m2:7.2} | {:>6.2}x |    -", mr / m2);
    }
}

#[test]
#[ignore = "pinned-core release microbenchmark"]
fn bench_taint_fast_v2() {
    pin_core0();
    assert!(tf2::supported(), "AVX2+BMI1+BMI2 required");
    println!("{:<30} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7}", "kernel (ns/op, med15)", "rust", "v1", "v2", "v2/rust", "v2/v1");
    println!("{:-<84}", "");

    // 1. scan_head_slots (16 slots, 10 views)
    let mut head = vec![0u8; 16 * 32];
    for i in [0, 1, 2, 4, 5, 8, 9, 11, 13, 15] {
        let (w, _, _) = if i % 3 == 0 {
            make_const_rec(0xf3_1000_0000 + i as u64 * 256, 0x4001)
        } else {
            ([VIEW_TAG, i as u32, 3], 0, 0)
        };
        write_slot(&mut head, i, w, 0x1234);
    }
    let mut out_w_r = [[0u32; 3]; 16];
    let mut out_c_r = [(0u64, 0u64); 16];
    let mut out_w_b = [[0u32; 3]; 16];
    let mut out_c_b = [(0u64, 0u64); 16];
    bench_row(
        "scan_head_slots (16, 10 hit)",
        100_000,
        || {
            let mut n = 0usize;
            let mut is_h = false;
            for i in 0..16 {
                let off = i * 32;
                let w = [
                    u32::from_le_bytes(head[off..off + 4].try_into().unwrap()),
                    u32::from_le_bytes(head[off + 4..off + 8].try_into().unwrap()),
                    u32::from_le_bytes(head[off + 8..off + 12].try_into().unwrap()),
                ];
                if w[0] == VIEW_TAG {
                    if i < 4 { is_h = true; }
                    out_w_r[n] = w;
                    n += 1;
                }
            }
            (n as u64) | ((is_h as u64) << 31)
        },
        None::<fn() -> u64>,
        || {
            let (n, h) = tf2::scan_head_slots(black_box(&head), 16, black_box(&mut out_w_b)).unwrap();
            (n as u64) | ((h as u64) << 31)
        },
    );

    // 2. scan_head_split (single-pass vs scalar head+split)
    bench_row(
        "scan_head_split (16, mix)",
        100_000,
        || {
            let mut nr = 0usize;
            let mut nc = 0usize;
            for i in 0..16 {
                let off = i * 32;
                let w = [
                    u32::from_le_bytes(head[off..off + 4].try_into().unwrap()),
                    u32::from_le_bytes(head[off + 4..off + 8].try_into().unwrap()),
                    u32::from_le_bytes(head[off + 8..off + 12].try_into().unwrap()),
                ];
                if w[0] == VIEW_TAG {
                    if (w[2] >> KIND_SHIFT) == CONSTANT_KIND {
                        let g = w[2] & ((1 << KIND_SHIFT) - 1);
                        let payload = (w[1] as u64) | ((g as u64) << 32);
                        let code = (payload >> CONST_ADDR_BITS) as u32;
                        let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
                        let at = payload & ((1u64 << CONST_ADDR_BITS) - 1);
                        if at >= 0x10000 {
                            out_c_r[nc] = (at, u64::from(size));
                            nc += 1;
                        }
                    } else {
                        out_w_r[nr] = w;
                        nr += 1;
                    }
                }
            }
            (nr as u64) | ((nc as u64) << 8)
        },
        None::<fn() -> u64>,
        || {
            let info = tf2::scan_head_split(black_box(&head), 16, black_box(&mut out_w_b), black_box(&mut out_c_b)).unwrap();
            (info.n_rest as u64) | ((info.n_const as u64) << 8)
        },
    );

    // 3. find_tail_tag (240 zero slots)
    let tail_empty = vec![0u8; 240 * 32];
    bench_row(
        "find_tail_tag (240 zeros)",
        50_000,
        || ref_find_tail_tag(black_box(&tail_empty), 240).unwrap_or(usize::MAX) as u64,
        Some(|| tf2::find_tail_tag_blend(black_box(&tail_empty), 240).unwrap_or(usize::MAX) as u64),
        || tf2::find_tail_tag(black_box(&tail_empty), 240).unwrap_or(usize::MAX) as u64,
    );
    let mut tail_64 = vec![0u8; 240 * 32];
    write_slot(&mut tail_64, 64, [VIEW_TAG, 1, 2], 0x99);
    bench_row(
        "find_tail_tag (hit @64)",
        50_000,
        || ref_find_tail_tag(black_box(&tail_64), 240).unwrap_or(usize::MAX) as u64,
        Some(|| tf2::find_tail_tag_blend(black_box(&tail_64), 240).unwrap_or(usize::MAX) as u64),
        || tf2::find_tail_tag(black_box(&tail_64), 240).unwrap_or(usize::MAX) as u64,
    );

    // 4. l0_verify (W=16)
    let table = vec![7u32; tf2::FREES_LEN];
    for w_n in [4usize, 16] {
        let words: Vec<[u32; 3]> = (0..w_n).map(|i| [VIEW_TAG, i as u32, i as u32 * 5]).collect();
        let frees: Vec<(u32, u32)> = (0..w_n).map(|i| (i as u32, 7)).collect();
        bench_row(
            &format!("l0_verify hit W={w_n}"),
            100_000,
            || {
                let eq = black_box(&words) == black_box(&words);
                if eq && frees.iter().all(|&(i, f)| table[(i as usize) & 0x3_ffff] == f) { 1 } else { 0 }
            },
            Some(|| unsafe { tf1::l0_verify(black_box(&words), black_box(&words), black_box(&frees), table.as_ptr()) as u64 }),
            || unsafe { tf2::l0_verify(black_box(&words), black_box(&words), black_box(&frees), table.as_ptr()) as u64 },
        );
    }

    // 5. overlap_bbox_1 / overlap_sorted_1 (N=1024 miss outside bbox vs inside)
    let n = 1024usize;
    let starts: Vec<u64> = (0..n).map(|i| 0xf3_0000_0000u64 + (i as u64) * 0x10_000).collect();
    let ends: Vec<u64> = starts.iter().map(|s| s + 0x1000).collect();
    let bmin = starts[0];
    let bmax = *ends.last().unwrap();
    bench_row(
        "overlap_bbox_1 N=1024 OOB",
        50_000,
        || (0..n).find(|&i| 0xf4_0000_0000 < ends[i] && starts[i] < 0xf4_0000_1000).unwrap_or(usize::MAX) as u64,
        Some(|| ts1::overlap_1_x2(&starts, &ends, black_box(0xf4_0000_0000), black_box(0xf4_0000_1000)).unwrap_or(usize::MAX) as u64),
        || tf2::overlap_bbox_1(&starts, &ends, bmin, bmax, black_box(0xf4_0000_0000), black_box(0xf4_0000_1000)).unwrap_or(usize::MAX) as u64,
    );
    bench_row(
        "overlap_sorted_1 N=1024 early",
        50_000,
        || (0..n).find(|&i| 0xf3_0010_8000 < ends[i] && starts[i] < 0xf3_0010_9000).unwrap_or(usize::MAX) as u64,
        Some(|| ts1::overlap_1_x2(&starts, &ends, black_box(0xf3_0010_8000), black_box(0xf3_0010_9000)).unwrap_or(usize::MAX) as u64),
        || tf2::overlap_sorted_1(&starts, &ends, bmax, black_box(0xf3_0010_8000), black_box(0xf3_0010_9000)).unwrap_or(usize::MAX) as u64,
    );
    bench_row(
        "overlap_bbox_2 N=1024 OOB",
        50_000,
        || (0..n).find(|&i| (0xf4_0000_0000 < ends[i] && starts[i] < 0xf4_0000_1000) || (0xf5_0000_0000 < ends[i] && starts[i] < 0xf5_0000_1000)).unwrap_or(usize::MAX) as u64,
        Some(|| ts1::overlap_2_x2(&starts, &ends, black_box(0xf4_0000_0000), black_box(0xf4_0000_1000), black_box(0xf5_0000_0000), black_box(0xf5_0000_1000)).unwrap_or(usize::MAX) as u64),
        || tf2::overlap_bbox_2(&starts, &ends, bmin, bmax, black_box(0xf4_0000_0000), black_box(0xf4_0000_1000), black_box(0xf5_0000_0000), black_box(0xf5_0000_1000)).unwrap_or(usize::MAX) as u64,
    );

    // 6. subtract_trim (N=256 disjoint)
    let s256_r = starts[..256].to_vec();
    let e256_r = ends[..256].to_vec();
    let mut s256_b = starts[..256].to_vec();
    let mut e256_b = ends[..256].to_vec();
    let mut fl256 = vec![0u8; 256];
    bench_row(
        "subtract_trim N=256 miss",
        50_000,
        || {
            let mut ch = 0u64;
            for i in 0..256 {
                if s256_r[i] < 0xf4_0000_1000 && 0xf4_0000_0000 < e256_r[i] {
                    ch += 1;
                }
            }
            ch
        },
        None::<fn() -> u64>,
        || tf2::subtract_trim(&mut s256_b, &mut e256_b, black_box(0xf4_0000_0000), black_box(0xf4_0000_1000), &mut fl256).unwrap().changed,
    );
}
