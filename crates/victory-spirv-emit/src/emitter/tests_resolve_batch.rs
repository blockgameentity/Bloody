//! `VICTORY_RESOLVE_BATCH`: a module whose view records are fetched together stores the words of the one that makes a call for
//! each, and every address it reads is one the guard admits, the guard's own, or in the page of zeros.

use victory_shader::guard_flat::{AT, PAGES, ZEROS_AT, ZEROS_BYTES};
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use victory_spirv::ops::Op;

use super::super::tests::{count, validate};
use super::super::tests_ptr::with_guard;
use super::super::tests_view_direct::{DATA, HEADER, Mem, ROOT, TABLE, layout};
use super::super::{ptr_regs, sim};

/// Bytes the fixture's data and root ranges hold.
const REACH: u64 = 32;

fn set(name: &str, value: &str) {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var(name, value) };
}

/// Views 0 and 1 of the table are read, view 2 only if the word of view 0 is not 0, then a word of the root buffer; the four
/// words are stored to the root buffer.
fn module() -> Vec<u8> {
    set("VICTORY_GUARD_FLAT", "1");
    // The module as it comes in: the tests group it themselves.
    set("VICTORY_RESOLVE_BATCH", "0");
    let mut code: Vec<u32> = vec![
        0xBE84_0300, 0xBE85_0380, // s4 = s0, s5 = 0
        0xBE96_0380, // s22 = 0
        0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xBF8C_C07F,
        0xF420_0504, 0xFA00_0000, // s_buffer_load_dword s20, s[8:11], 0
        0xF408_0302, 0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
        0xBF8C_C07F,
        0xF420_0546, 0xFA00_0004, // s_buffer_load_dword s21, s[12:15], 4
        0xBF8C_C07F,
        0xBF06_8014, 0xBF85_0006, // s_cmp_eq_u32 s20, 0; s_cbranch_scc1 +6
        0xF408_0402, 0xFA00_0040, // s_load_dwordx4 s[16:19], s[4:5], 0x40
        0xBF8C_C07F,
        0xF420_0588, 0xFA00_0008, // s_buffer_load_dword s22, s[16:19], 8
        0xBF8C_C07F,
        0xF400_05C1, 0xFA00_000C, // s_load_dword s23, s[2:3], 12
        0xBF8C_C07F,
        0x7E10_0202, 0x7E12_0203, // v[8:9] = s[2:3]
    ];
    for k in 0..4 {
        // v10 = s(20 + k); global_store_dword v[8:9], v10 offset 4k
        code.extend([0x7E14_0214 + k, 0xDC70_8000 | (4 * k), 0x007D_0A08, 0xBF8C_0000]);
    }
    code.push(0xBF81_0000);
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 12,
        layout: layout(),
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let build = || with_guard(true, false, || crate::driver::translate_program(&program).expect("it translates").spirv);
    let m = ptr_regs::tests::forced(build);
    assert_eq!(validate(&m), None);
    m
}

/// A view as the stamp writes it: tag, bytes, address.
type View = (bool, u32, u64);

/// What `m` stores; fails on a load from anywhere it may not read.
fn stored(m: &[u8], views: [View; 3]) -> Vec<(u64, u64)> {
    let (tag, len, at) = views[0];
    let mut mem = Mem::new(len, tag, true, at);
    for (k, (tag, len, at)) in views.into_iter().enumerate().skip(1) {
        let slot = TABLE + 32 * k as u64;
        mem.set(slot, 4, if tag { 0x4549_5676 } else { 0 });
        mem.set(slot + 12, 4, u64::from(len));
        mem.set(slot + 16, 8, at);
    }
    sim::run_hooked(m, &[], &mut mem);
    let within = |a: u64, base: u64, bytes: u64| (base..base + bytes).contains(&a);
    for &a in &mem.loads {
        let ours = within(a, HEADER, 64) || within(a, HEADER + AT as u64, 4 * PAGES as u64);
        let zeros = within(a, HEADER + ZEROS_AT as u64, ZEROS_BYTES as u64);
        assert!(ours || zeros || within(a, TABLE, 0x1000) || within(a, DATA, REACH) || within(a, ROOT, REACH), "{a:#x}");
    }
    mem.stores.into_iter().filter(|s| s.0 != HEADER + 12).collect()
}

const VIEWS: [View; 7] = [
    (true, 32, DATA),
    (true, 4, DATA),
    (true, 0, DATA),
    (false, 32, DATA),
    (true, 32, 0x9000_0000),
    (true, 32, 0),
    (true, 32, DATA + 16),
];

#[test]
fn the_words_are_those_of_the_calls() {
    let old = module();
    for dwords in [8, 16, 40, 72] {
        let new = super::batch(&old, dwords, None).expect("there is something to group");
        assert_eq!(validate(&new), None);
        let calls = |m: &[u8]| count(m, Op::FunctionCall);
        println!("{dwords}: calls {} -> {}", calls(&old), calls(&new));
        assert!(calls(&new) < calls(&old));
        for a in VIEWS {
            for b in VIEWS {
                for c in VIEWS {
                    assert_eq!(stored(&old, [a, b, c]), stored(&new, [a, b, c]), "{dwords} {a:?} {b:?} {c:?}");
                }
            }
        }
    }
    let good = VIEWS[0];
    let words: Vec<u64> = stored(&old, [good; 3]).iter().map(|s| s.1).collect();
    assert_eq!(words, [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x0404_0404], "the fixture reads its views");
}

/// A pixel module is SPIR-V 1.3: it is grouped too, with selects between scalars only.
#[test]
fn an_older_module_is_grouped_too() {
    let mut old = module();
    old[4..8].copy_from_slice(&0x0001_0300u32.to_le_bytes());
    let new = super::batch(&old, 72, None).expect("there is something to group");
    for a in VIEWS {
        for b in VIEWS {
            assert_eq!(stored(&old, [a, b, a]), stored(&new, [a, b, a]), "{a:?} {b:?}");
        }
    }
}

/// In one group the records of all views stand before the first word of any of them.
#[test]
fn the_records_are_read_side_by_side() {
    let (old, good) = (module(), VIEWS[0]);
    let order = |m: &[u8]| {
        let mut mem = Mem::new(good.1, good.0, true, good.2);
        for k in 1..3 {
            mem.set(TABLE + 32 * k, 4, 0x4549_5676);
            mem.set(TABLE + 32 * k + 12, 4, 32);
            mem.set(TABLE + 32 * k + 16, 8, DATA);
        }
        sim::run_hooked(m, &[], &mut mem);
        let first_data = mem.loads.iter().position(|a| (DATA..DATA + REACH).contains(a)).expect("it reads data");
        let slots = |l: &[u64]| l.iter().filter(|a| (TABLE..TABLE + 96).contains(a)).map(|a| (a - TABLE) / 32).collect::<std::collections::BTreeSet<_>>();
        slots(&mem.loads[..first_data]).len()
    };
    assert_eq!(order(&old), 1);
    assert_eq!(order(&super::batch(&old, 72, None).expect("it groups")), 3);
}

/// A module that writes title memory is left alone, and the same module gives the same bytes twice.
#[test]
fn a_module_that_writes_memory_is_left_alone() {
    let m = module();
    assert!(super::run(&m, 72).is_none());
    assert_eq!(super::batch(&m, 72, None), super::batch(&m, 72, None));
}

/// `RESOLVE_BATCH_DIR=<dir of <hash>.spv>`: every module of it grouped, valid, and written beside it as `<hash>.new`.
#[test]
fn saved_modules() {
    let Ok(dir) = std::env::var("RESOLVE_BATCH_DIR") else { return };
    let dwords = std::env::var("RESOLVE_BATCH_DWORDS").ok().and_then(|v| v.parse().ok()).unwrap_or(super::DEFAULT_DWORDS);
    let mut paths: Vec<_> = std::fs::read_dir(dir).expect("the directory").map(|e| e.expect("an entry").path()).collect();
    paths.retain(|p| p.extension().is_some_and(|e| e == "spv"));
    std::thread::scope(|s| {
        for part in paths.chunks(paths.len().div_ceil(8).max(1)) {
            s.spawn(move || {
                for p in part {
                    let bytes = std::fs::read(p).expect("a module");
                    match super::run(&bytes, dwords) {
                        Some(new) => {
                            println!("{} {} -> {} calls, valid {:?}", p.display(), count(&bytes, Op::FunctionCall), count(&new, Op::FunctionCall), validate(&new));
                            std::fs::write(p.with_extension("new"), new).expect("it writes");
                        }
                        None => println!("{} unchanged", p.display()),
                    }
                }
            });
        }
    });
}
