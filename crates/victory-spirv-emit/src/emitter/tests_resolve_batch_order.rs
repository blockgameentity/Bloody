//! `VICTORY_RESOLVE_BATCH=all` in programs that write memory: records the console loads before its writes are fetched together
//! ahead of them, one it loads after a write is read after it, even where that write lands in the table.

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::super::sim::{self, mem::Hooks};
use super::super::tests::validate;
use super::super::tests_ptr::with_guard;
use super::super::tests_view_direct::{DATA, Mem, TABLE, layout};
use super::super::ptr_regs;

fn set(name: &str, value: &str) {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var(name, value) };
}

const WAIT: u32 = 0xBF8C_0000;
/// `s_load_dwordx4 s[12:15], s[4:5], 0x20`: view 1.
const VIEW1: [u32; 3] = [0xF408_0302, 0xFA00_0020, WAIT];
/// `s_buffer_load_dword s21, s[12:15], 4`.
const WORD1: [u32; 3] = [0xF420_0546, 0xFA00_0004, WAIT];
/// `global_store_dword v[4:5], v10 (0) offset 0x20`: view 1 loses its tag.
const KILL1: [u32; 3] = [0xDC70_8020, 0x007D_0A04, WAIT];

/// The parts between a prologue that reads view 0's first word into `s20` and an epilogue that stores `s20`, `s21`, `s25`.
fn program(before: &[u32], parts: &[u32]) -> NativeProgram {
    let mut code: Vec<u32> = vec![
        0xBE84_0300, 0xBE85_0380, // s4 = s0, s5 = 0
        0xBE95_0380, 0xBE98_0380, 0xBE99_0380, // s21 = s24 = s25 = 0
        0x7E08_0200, 0x7E0A_0280, 0x7E14_0280, // v4 = s0, v5 = 0, v10 = 0
        0x7E10_0202, 0x7E12_0203, // v[8:9] = s[2:3]
        0xF408_0202, 0xFA00_0000, WAIT, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    code.extend(before);
    code.extend([0xF420_0504, 0xFA00_0000, WAIT]); // s_buffer_load_dword s20, s[8:11], 0
    code.extend(parts);
    for (k, s) in [20, 21, 25].into_iter().enumerate() {
        code.extend([0x7E14_0200 + s, 0xDC70_8000 | (4 * k as u32), 0x007D_0A08, WAIT]);
    }
    code.push(0xBF81_0000);
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 12,
        layout: layout(),
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn module(p: &NativeProgram, batch: &str) -> Vec<u8> {
    set("VICTORY_GUARD_FLAT", "1");
    set("VICTORY_RESOLVE_BATCH", batch);
    let build = || with_guard(true, false, || crate::driver::translate_program(p).expect("it translates").spirv);
    let m = ptr_regs::tests::forced(build);
    assert_eq!(validate(&m), None);
    m
}

/// [`Mem`], and how many loads the first store found done.
struct Ordered {
    mem: Mem,
    before_store: Option<usize>,
}

impl Hooks for Ordered {
    fn storage(&mut self, set: u32, binding: u32) -> Option<Vec<u64>> {
        self.mem.storage(set, binding)
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        self.mem.load(address, bytes)
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        self.before_store.get_or_insert(self.mem.loads.len());
        self.mem.store(address, bytes, value);
    }
    fn lane(&self) -> u32 {
        0
    }
}

/// The three words stored at the end, and whether view 1's record was read before the first store.
fn run(m: &[u8]) -> ([u64; 3], bool) {
    let mut mem = Mem::new(32, true, true, DATA);
    mem.set(TABLE + 32, 4, 0x4549_5676);
    mem.set(TABLE + 32 + 12, 4, 32);
    mem.set(TABLE + 32 + 16, 8, DATA);
    let mut o = Ordered { mem, before_store: None };
    sim::run_hooked(m, &[], &mut o);
    let stores: Vec<u64> = o.mem.stores.iter().map(|s| s.1).collect();
    let early = o.mem.loads[..o.before_store.expect("it stores")].iter().any(|a| (TABLE + 32..TABLE + 64).contains(a));
    (stores[stores.len() - 3..].try_into().expect("three"), early)
}

fn native(p: &NativeProgram) -> super::Native {
    super::Native::of(&victory_shader::ir::build(&p.patched_code(), p.wave64, p.vgprs).expect("it decodes"))
}

/// `global_store_dword v[8:9], v10 offset 28`: into the root buffer.
const STORE: [u32; 3] = [0xDC70_801C, 0x007D_0A08, WAIT];

/// The console loads both views first and reads through the second after a store.
#[test]
fn a_record_loaded_before_the_store_is_fetched_with_the_others() {
    let p = program(&VIEW1, &[STORE, WORD1].concat());
    assert!(native(&p).early(0x20) && native(&p).early(0) && !native(&p).rereads);
    let (old, new) = (run(&module(&p, "0")), run(&module(&p, "all")));
    assert_eq!(old.0, [0x1111_1111, 0x2222_2222, 0]);
    assert_eq!(new, (old.0, true));
}

/// The console loads the record after a store that takes its tag away: the read stays behind it and finds no view.
#[test]
fn a_record_loaded_after_the_store_stays_behind_it() {
    let p = program(&[], &[&KILL1[..], &VIEW1, &WORD1].concat());
    assert!(!native(&p).early(0x20) && native(&p).early(0));
    for batch in ["0", "all", "all:1000"] {
        assert_eq!(run(&module(&p, batch)), ([0x1111_1111, 0, 0], false), "{batch}");
    }
    // The same program without the store reads the view.
    let p = program(&[], &[&VIEW1[..], &WORD1].concat());
    assert_eq!(run(&module(&p, "all")).0, [0x1111_1111, 0x2222_2222, 0]);
}

/// Round a loop: the store at its end is before the load at its start.
#[test]
fn a_record_loaded_in_a_loop_that_stores_is_late() {
    let step = [0x8019_1519, 0x8018_8118]; // s25 += s21; s24 += 1
    let body = [&VIEW1[..], &WORD1, &KILL1, &step].concat();
    // s_cmp_lg_u32 s24, 2; s_cbranch_scc1 to the body
    let tail = [0xBF07_8218, 0xBF85_0000 | (0xFFFF & (body.len() as u32 + 2).wrapping_neg())];
    let p = program(&[], &[&body[..], &tail].concat());
    assert!(!native(&p).early(0x20) && native(&p).early(0));
    let (old, new) = (run(&module(&p, "0")).0, run(&module(&p, "all")).0);
    println!("{old:x?}");
    assert_eq!(old, new);
}

/// `s_barrier` counts in a program that writes; a cache invalidation always; a load past the cache is late itself.
#[test]
fn what_the_console_may_see_change_is_late() {
    let barrier = [0xBF8A_0000];
    let p = program(&[], &[&barrier[..], &VIEW1, &WORD1].concat());
    assert!(!native(&p).early(0x20));
    let invalidate = [0xF480_0000, 0xFA00_0000]; // s_dcache_inv
    let p = program(&[], &[&invalidate[..], &VIEW1, &WORD1].concat());
    assert!(!native(&p).early(0x20) && native(&p).rereads);
    let glc = [VIEW1[0] | 1 << 16, VIEW1[1], VIEW1[2]];
    let p = program(&glc, &WORD1);
    assert!(!native(&p).early(0x20) && native(&p).early(0) && native(&p).rereads);
    // At an offset only a register knows: any record.
    let by_register = [VIEW1[0], 0x3000_0020, WAIT]; // soffset s24
    let p = program(&[], &[&STORE[..], &by_register, &WORD1].concat());
    assert!(!native(&p).early(0x20) && !native(&p).early(0));
}
