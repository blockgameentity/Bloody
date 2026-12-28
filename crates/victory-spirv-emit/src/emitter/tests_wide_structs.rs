//! `VICTORY_WIDE_STRUCTS` and `VICTORY_SAT_FORMS`: the same words as without them, and no load off its alignment.

use victory_shader::guard_flat;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo, UsedResource};
use victory_shader::{ResourceType, RootType};
use victory_spirv::ops::Op;

use super::super::tests::{count, validate};
use super::super::tests_ptr::with_guard;
use super::super::tests_view_direct::{DATA, HEADER, Mem, ROOT, TABLE, layout};
use super::super::typed_format::{FORMAT_HIGH_SHIFT, FORMAT_LOW_SHIFT};
use super::super::{load_bounds, sim, smem_bounds};

fn set(name: &str, on: bool) {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var(name, if on { "1" } else { "0" }) };
}

fn structured(stride: u32) -> UsedResource {
    UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride, dwords: 4, user_data: 0, slot: 0 }
}

/// `access` (two words, into `n` registers from s12 or v4) through the view in `s[8:11]` with `v0 = index`, then a
/// store of each register to the root buffer.
fn module(access: [u32; 2], scalar: bool, index: u32, n: u32, used: Vec<UsedResource>) -> Vec<u8> {
    let mut code = vec![
        0xBE84_0300, 0xBE85_0380, // s4 = s0, s5 = 0
        0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0x7E00_0280 + index,      // v_mov_b32 v0, index
        access[0], access[1],
        0xBF8C_0000, // s_waitcnt
    ];
    if scalar {
        code.extend((0..n).map(|k| 0x7E08_020C + k + (k << 17))); // v_mov_b32 v(4+k), s(12+k)
    }
    code.extend([0x7E20_0202, 0x7E22_0203]); // v[16:17] = s[2:3], the root buffer
    for k in 0..n {
        code.extend([0xDC70_8000 | (4 * k), 0x007D_0010 | (4 + k) << 8, 0xBF8C_0000]); // global_store_dword v(4+k), v[16:17]
    }
    code.push(0xBF81_0000);
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 24,
        layout: layout(),
        used,
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    set("VICTORY_GUARD_FLAT", true);
    set("VICTORY_GUARD_TABLE_REGS", true);
    load_bounds::force(Some(true));
    smem_bounds::force(Some(smem_bounds::SmemMode::Exact));
    let m = with_guard(true, false, || crate::driver::translate_program(&program).expect("it translates").spirv);
    assert_eq!(validate(&m), None);
    m
}

/// `buffer_load_dwordx{n} v[4..], v0, s[8:11], 0 idxen offset:at`.
fn indexed(n: u32, at: u32) -> [u32; 2] {
    let op = [12, 13, 15, 14][n as usize - 1];
    [0xE000_2000 | op << 18 | at, 0x8002_0400]
}

/// `s_buffer_load_dwordx{4,8} s[12..], s[8:11], at`.
fn constant(n: u32, at: u32) -> [u32; 2] {
    [if n == 8 { 0xF42C_0304 } else { 0xF428_0304 }, 0xFA00_0000 | at]
}

/// The `n` words the load gave: a view of `len` bytes at `DATA + shift`, 256 bytes of it admitted, `word24` at +24.
fn loaded(m: &[u8], n: usize, len: u32, shift: u64, word24: u32) -> Vec<u64> {
    let mut mem = Mem::new(len, true, true, DATA + shift);
    mem.set(TABLE + 24, 4, u64::from(word24));
    for k in 0..64 {
        mem.set(DATA + 4 * k, 4, 0x100 + k);
    }
    guard_flat::update(&[], &[(TABLE, 0x1000), (DATA, 0x100), (ROOT, 0x100)], |page, word| {
        mem.set(HEADER + (guard_flat::AT + 4 * page) as u64, 4, u64::from(word));
    });
    sim::run_hooked(m, &[], &mut mem);
    let stored: Vec<u64> = mem.stores.into_iter().filter(|s| (ROOT..ROOT + 0x100).contains(&s.0)).map(|s| s.1).collect();
    assert!(stored.len() >= n, "every store lands: {stored:x?}");
    stored[..n].to_vec()
}

/// How many vector loads claim `align` bytes.
fn claims(m: &[u8], align: u32) -> usize {
    let list = victory_spirv::parse::parse(m).expect("it parses");
    let vectors: Vec<u32> = list.iter().filter(|i| i.op == Op::TypeVector as u32).map(|i| i.operands[0]).collect();
    list.iter()
        .filter(|i| i.op == Op::Load as u32 && i.operands.len() == 5 && i.operands[3] == 2 && i.operands[4] == align)
        .filter(|i| vectors.contains(&i.operands[0]))
        .count()
}

/// Both sides of one access: `(narrow, wide)`.
fn sides(access: [u32; 2], scalar: bool, index: u32, n: u32, stride: u32) -> (Vec<u8>, Vec<u8>) {
    super::force_floor();
    let side = |on| {
        set("VICTORY_WIDE_STRUCTS", on);
        module(access, scalar, index, n, vec![structured(stride)])
    };
    (side(false), side(true))
}

#[test]
fn an_element_read_by_index_gives_the_words_of_the_narrow_loads() {
    for stride in [16, 48, 8, 24, 56] {
        for n in 2..=4u32 {
            for at in (0..stride - 4 * n.min(stride / 4) + 1).step_by(4) {
                for index in [1, 3] {
                    let (old, new) = sides(indexed(n, at), false, index, n, stride);
                    let label = format!("stride {stride} x{n} +{at} [{index}]");
                    assert!(claims(&new, 4) < claims(&old, 4) || claims(&old, 4) == 0, "{label}");
                    for len in [stride * 4, stride * 2, 0] {
                        let words = loaded(&old, n as usize, len, 0, stride);
                        assert_eq!(loaded(&new, n as usize, len, 0, stride), words, "{label} len {len}");
                        // The fixture's own words, so that two wrong sides do not agree.
                        if len == stride * 4 && at + 4 * n <= stride && index * stride + at + 4 * n <= 0x100 {
                            let first = u64::from((index * stride + at) / 4) + 0x100;
                            assert_eq!(words, (first..first + u64::from(n)).collect::<Vec<_>>(), "{label}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn an_element_read_as_constants_gives_the_words_of_the_narrow_loads() {
    for stride in [16, 48, 24, 56] {
        for n in [4, 8] {
            for at in (0..36).step_by(4) {
                let (old, new) = sides(constant(n, at), true, 0, n, stride);
                assert!(claims(&new, 4) < claims(&old, 4), "stride {stride} x{n} +{at}");
                for len in [stride * 4, stride * 2, stride, 0] {
                    let words = loaded(&old, n as usize, len, 0, stride);
                    assert_eq!(loaded(&new, n as usize, len, 0, stride), words, "stride {stride} x{n} +{at} len {len}");
                }
            }
        }
    }
}

/// A view that breaks the rule, or a stamped stride that is not the container's: the row below, never off its alignment.
#[test]
fn a_view_off_its_alignment_reads_the_row_below() {
    let (_, new) = sides(indexed(4, 0), false, 1, 4, 16);
    assert_eq!(loaded(&new, 4, 64, 4, 16), [0x104, 0x105, 0x106, 0x107]);
    assert_eq!(loaded(&new, 4, 80, 0, 20), [0x104, 0x105, 0x106, 0x107]);
    let (_, new) = sides(constant(4, 16), true, 0, 4, 16);
    assert_eq!(loaded(&new, 4, 64, 4, 16), [0x104, 0x105, 0x106, 0x107]);
}

#[test]
fn other_strides_and_accesses_are_left_alone() {
    for stride in [4, 12, 20, 2044] {
        let (old, new) = sides(indexed(4, 0), false, 1, 4, stride);
        assert!(old == new, "stride {stride}");
        let (old, new) = sides(constant(4, 0), true, 0, 4, stride);
        assert!(old == new, "stride {stride}");
    }
    // One dword, and an offset in a register (`offen` too: v[0:1]).
    let (old, new) = sides(indexed(1, 0), false, 1, 1, 16);
    assert!(old == new);
    let offen = [indexed(4, 0)[0] | 1 << 12, indexed(4, 0)[1]];
    let (old, new) = sides(offen, false, 1, 4, 16);
    assert!(old == new);
}

/// `VICTORY_SAT_FORMS`: a typed load through a view that starts inside a dword, over every length around its end.
#[test]
fn a_typed_view_keeps_its_end_without_the_saturating_sum() {
    // `buffer_load_format_x v4, v0, s[8:11], 0 idxen` of an R8_UINT view: one channel, class 0, kind 3.
    let code = 3u32 << 4;
    let word24 = 1 | (code & 0xf) << FORMAT_LOW_SHIFT | (code >> 4) << FORMAT_HIGH_SHIFT;
    set("VICTORY_TYPED_FORMAT", true);
    set("VICTORY_SASS_SLIM", false);
    for index in [0, 1, 5] {
        let side = |on| {
            set("VICTORY_SAT_FORMS", on);
            module([0xE000_2000, 0x8002_0400], false, index, 1, vec![])
        };
        let (old, new) = (side(false), side(true));
        assert!(count(&new, Op::Select) < count(&old, Op::Select), "a select a site less");
        for shift in 0..4 {
            for len in [0, 1, 2, 3, 5, 6, 7, 64, u32::MAX - 1, u32::MAX] {
                let words = loaded(&old, 1, len, shift, word24);
                assert_eq!(loaded(&new, 1, len, shift, word24), words, "[{index}] +{shift} len {len}");
            }
        }
        let byte = |at: u64| (0x100 + at / 4) >> (8 * (at % 4)) & 0xff;
        assert_eq!(loaded(&new, 1, 64, 1, word24), [byte(u64::from(index) + 1)]);
    }
}

/// `ARCHDIFF_HASH=<hash,..>` (`ARCHDIFF_STAGE`): the programs each switch changes, and by how much. Prints; the changed
/// modules must be valid. `CENSUS_PART=<i>/<n>`: a share of them. Only counts are kept, and programs over 64 KiB of code are
/// left out: a translation of one is gigabytes.
#[test]
#[ignore = "reads the title's shaders.rpf"]
fn census() {
    use std::hash::{Hash, Hasher};

    use rayon::prelude::*;

    use super::super::archdiff::archive;
    let Some(data) = archive::open() else { return };
    let part = std::env::var("CENSUS_PART").unwrap_or_else(|_| "0/1".to_owned());
    let (i, n) = part.split_once('/').expect("i/n");
    let (i, n): (usize, usize) = (i.parse().expect("i"), n.parse().expect("n"));
    let found = archive::compute(&data, "", usize::MAX);
    drop(data);
    let total = found.len();
    let entries: Vec<_> = found.into_iter().filter(|e| e.program.code.len() <= 64 << 10).skip(i).step_by(n).collect();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().expect("a pool");
    // `(digest, narrow loads, selects)`; the switches are the process's, so one setting after the other.
    let all = |structs, sat| -> Vec<Option<(u64, usize, usize)>> {
        set("VICTORY_GUARD_FLAT", true);
        set("VICTORY_GUARD_TABLE_REGS", true);
        set("VICTORY_WIDE_STRUCTS", structs);
        set("VICTORY_SAT_FORMS", sat);
        let one = |e: &archive::Entry| {
            let m = crate::driver::translate_program(&e.program).ok()?.spirv;
            if structs || sat {
                assert_eq!(validate(&m), None, "{}", e.hash);
            }
            let mut digest = std::hash::DefaultHasher::new();
            m.hash(&mut digest);
            Some((digest.finish(), claims(&m, 4), count(&m, Op::Select)))
        };
        pool.install(|| entries.par_iter().map(one).collect())
    };
    let (base, structs, sat) = (all(false, false), all(true, false), all(false, true));
    let mut changed = [0; 2];
    for (k, e) in entries.iter().enumerate() {
        let (Some(b), Some(w), Some(s)) = (base[k], structs[k], sat[k]) else { continue };
        changed[0] += usize::from(b.0 != w.0);
        changed[1] += usize::from(b.0 != s.0);
        println!("{} narrow {} -> {}  selects {} -> {}  {}", e.hash, b.1, w.1, b.2, s.2, e.name);
    }
    println!("{} of {total} programs; WIDE_STRUCTS changes {}, SAT_FORMS {}", entries.len(), changed[0], changed[1]);
}
