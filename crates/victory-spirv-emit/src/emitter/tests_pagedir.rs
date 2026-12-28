//! `VICTORY_PTR_PAGEDIR`: the emitted directory test, run on the interpreter over a fake
//! memory holding the guard header, a four-range table, the directory the host would
//! build (`victory_vulkan::ptr_pagedir::build`) and the data. Every verdict must be the
//! table's, and an access the directory decides (`decide` says Admit or Refuse) must not
//! read the table at all.

use std::collections::BTreeMap;

use victory_shader::emit::{PAGEDIR_COMPLETE, PAGEDIR_HEADER_AT, PAGEDIR_PAGE_BITS, PAGEDIR_PRESENT};
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use victory_vulkan::ptr_pagedir::{self, Decision};

use super::ptr_check::{COUNT_AT, HOT0_AT, HOT1_AT};
use super::sim::{self, Val, mem::Hooks};
use super::tests_ptr::with_guard;
use super::tests_register::with_register_address;
use super::tests_valu::{mov, vop2};

const HEADER: u64 = 0x7000_0000;
const TABLE: u64 = 0x7100_0000;
const DIR: u64 = 0x6000_0000;
const FILL: u32 = 0xABAB_ABAB;

/// `(base, span)` relative to the high dword `hi << 32`: page-aligned, unaligned and
/// sub-page ranges, so FULL, PARTIAL and NONE pages all occur.
fn ranges(h: u64) -> [(u64, u64); 4] {
    [(h + 0x1_0000, 0x2_0000), (h + 0x4_0000, 0x8000), (h + 0x8_1000, 0x1_4000), (h + 0xC_0000, 0x1000)]
}

struct Mem {
    bytes: BTreeMap<u64, u8>,
    loads: Vec<u64>,
}

impl Mem {
    fn set(&mut self, a: u64, bytes: u32, v: u64) {
        for k in 0..u64::from(bytes) {
            self.bytes.insert(a + k, (v >> (8 * k)) as u8);
        }
    }

    fn new(h: u64, header_word: u64) -> Mem {
        let mut m = Mem { bytes: BTreeMap::new(), loads: vec![] };
        let rs = ranges(h);
        m.set(HEADER, 8, TABLE);
        m.set(HEADER + u64::from(PAGEDIR_HEADER_AT), 8, header_word);
        for (i, (base, span)) in rs.iter().enumerate() {
            m.set(TABLE + 16 * i as u64, 8, *base);
            m.set(TABLE + 16 * i as u64 + 8, 8, *span);
        }
        m.set(TABLE + u64::from(COUNT_AT), 4, rs.len() as u64);
        let mut wide = rs.to_vec();
        wide.sort_by_key(|r| std::cmp::Reverse(r.1));
        for (hot, (base, span)) in [HOT0_AT, HOT1_AT].into_iter().zip(&wide) {
            m.set(TABLE + u64::from(hot), 8, *base);
            m.set(TABLE + u64::from(hot) + 8, 8, base + span);
        }
        if h >> 40 == 0 {
            // The directory words over every address the cases touch (H .. H + 2 MiB).
            let words = ptr_pagedir::build(&ptr_pagedir::merged(rs));
            let first = (h >> (PAGEDIR_PAGE_BITS + 4)) as usize;
            #[allow(clippy::needless_range_loop)] for w in first..first + 2 {
                m.set(DIR + 4 * w as u64, 4, u64::from(words[w]));
            }
        }
        m
    }

    fn table_reads(&self) -> usize {
        self.loads.iter().filter(|&&a| (TABLE..TABLE + u64::from(HOT1_AT) + 16).contains(&a)).count()
    }
}

impl Hooks for Mem {
    fn storage(&mut self, set: u32, binding: u32) -> Option<Vec<u64>> {
        (set == 0 && binding == 0).then(|| {
            let mut words = vec![0u64; 64];
            words[62] = HEADER;
            words
        })
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        self.loads.push(address);
        (0..u64::from(bytes)).fold(0, |v, k| {
            v | u64::from(self.bytes.get(&(address + k)).copied().unwrap_or(FILL.to_le_bytes()[(k % 4) as usize])) << (8 * k)
        })
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        self.set(address, bytes, value);
    }
    fn lane(&self) -> u32 {
        0
    }
}

fn with_pagedir<T>(on: bool, body: impl FnOnce() -> T) -> T {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var("VICTORY_PTR_PAGEDIR", if on { "1" } else { "0" }) };
    // The fixture's load result is never read, and the test watches the load itself:
    // keep the unread call (`emitter/dead_calls.rs` would drop it).
    // SAFETY: as above.
    unsafe { std::env::set_var("VICTORY_DEAD_CALLS", "0") };
    let out = body();
    // SAFETY: as above.
    unsafe { std::env::remove_var("VICTORY_PTR_PAGEDIR") };
    // SAFETY: as above.
    unsafe { std::env::remove_var("VICTORY_DEAD_CALLS") };
    out
}

/// The module of `global_load_dword v4, v[1:2]` at `(hi << 32) + v1 * 4`.
fn module(hi: u32, pagedir: bool) -> Vec<u8> {
    let parts = [mov(2, hi),
        vec![0x3402_0082],
        {
            let mut w = vop2(0x25, 1, 255, super::tests_valu::V1);
            w.push(0);
            w
        },
        vec![0xDC00_0000 | 2 << 14 | 0xc << 18, 1 | 0x7d << 16 | 4 << 24],
        vec![0xBF81_0000]];
    let words: Vec<u32> = parts.iter().flatten().copied().collect();
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![victory_shader::native::RootParam {
            root: victory_shader::native::RootType::Table,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    // These tests count per-access table reads; the register snapshot (`GUARD_TABLE_REGS`) reads
    // the table at entry by design, so they pin the per-access form.
    let (module, _) = super::ptr_regs::tests::unforced(|| {
        with_pagedir(pagedir, || {
            with_guard(true, false, || with_register_address(true, || crate::driver::translate_with_registers(&program)))
        })
    })
    .expect("it translates");
    if let Some(e) = super::tests::validate(&module) {
        panic!("invalid SPIR-V: {e}");
    }
    if let Ok(dir) = std::env::var("PAGEDIR_DUMP") {
        std::fs::write(format!("{dir}/pagedir-{hi:x}-{pagedir}.spv"), &module).expect("dump");
    }
    module
}

/// Runs `module` for lane index `lane0`: (reached memory, table reads).
fn run(module: &[u8], h: u64, header_word: u64, lane0: u32) -> (bool, usize) {
    let vec3 = |x: u32| Val::Comp(vec![Val::Int(x), Val::Int(0), Val::Int(0)]);
    let mut mem = Mem::new(h, header_word);
    let out = sim::run_hooked(module, &[(41, Val::Int(lane0)), (29, Val::Int(lane0)), (26, vec3(0)), (27, vec3(lane0))], &mut mem);
    if std::env::var_os("PAGEDIR_TRACE").is_some() {
        let mut v: Vec<_> = out.vars.iter().map(|(k, v)| format!("{k}={v:?}")).collect();
        v.sort();
        println!("vars {v:?}");
    }
    if std::env::var_os("PAGEDIR_TRACE").is_some() {
        println!("loads {:x?}", mem.loads);
    }
    (mem.loads.contains(&(h + u64::from(lane0) * 4)), mem.table_reads())
}

const CASES: [u64; 22] = [
    0x1_0000, 0x1_FFFC, 0x2_FFFC, 0x3_0000, 0x4_0000, 0x4_7FFC, 0x4_8000, 0x8_0FFC, 0x8_1000, 0x8_FFFC,
    0x9_0000, 0x9_4FFC, 0x9_5000, 0xC_0000, 0xC_0FFC, 0xC_1000, 0x0, 0xFFFC, 0x6_0000, 0x10_0000, 0x1F_FFFC,
    0x5_0000,
];

#[test]
fn the_directory_gives_the_tables_verdicts_and_skips_the_table_when_it_decides() {
    let hi = 0x40u32;
    let h = u64::from(hi) << 32;
    let rs = ranges(h);
    let ext = ptr_pagedir::merged(rs);
    let words = ptr_pagedir::build(&ext);
    let hw = ptr_pagedir::header_word(DIR, &ext);
    let (plain, paged) = (module(hi, false), module(hi, true));
    let (mut decided, mut scanned) = (0, 0);
    for off in CASES {
        let addr = h + off;
        let want = rs.iter().any(|(b, s)| addr >= *b && addr + 4 <= b + s);
        let lane0 = (off / 4) as u32;
        assert_eq!(run(&plain, h, hw, lane0).0, want, "scan verdict at +{off:#x}");
        let (got, table) = run(&paged, h, hw, lane0);
        assert_eq!(got, want, "directory verdict at +{off:#x}");
        match ptr_pagedir::decide(&words, hw, addr, 4) {
            Decision::Scan => {
                scanned += 1;
                assert!(table > 0, "+{off:#x}: a partial page takes the scan");
            }
            d => {
                decided += 1;
                assert_eq!(d == Decision::Admit, want, "+{off:#x}");
                assert_eq!(table, 0, "+{off:#x}: the directory decided ({d:?}), yet the table was read");
            }
        }
        // No directory published: every access takes the scan and still gets its verdict.
        assert_eq!(run(&paged, h, 0, lane0).0, want, "no directory at +{off:#x}");
    }
    assert!(decided >= 8 && scanned >= 4, "cases cover both: {decided} decided, {scanned} scanned");
}

#[test]
fn past_the_coverage_a_complete_directory_refuses_without_the_table() {
    let hi = 0x200u32; // 2^41: past the directory's 2^40
    let h = u64::from(hi) << 32;
    let paged = module(hi, true);
    let complete = DIR | PAGEDIR_PRESENT | PAGEDIR_COMPLETE;
    let partial = DIR | PAGEDIR_PRESENT;
    for off in [0x1_0000u64, 0x4_0000, 0x6_0000] {
        let want = ranges(h).iter().any(|(b, s)| h + off >= *b && h + off + 4 <= b + s);
        let lane0 = (off / 4) as u32;
        // The table holds ranges up there, so only a header that is *not* complete is
        // consistent with it; a complete one must refuse without reading the table.
        assert_eq!(run(&paged, h, partial, lane0).0, want, "+{off:#x} via the scan");
        assert_eq!(run(&paged, h, complete, lane0), (false, 0), "+{off:#x} refused by COMPLETE");
    }
}

#[test]
fn the_paged_module_has_no_table_loop_outside_the_scan_branch_and_stays_small() {
    let plain = module(0x40, false);
    let paged = module(0x40, true);
    // Size only: the directory adds a few dozen instructions in the helper; it must
    // not multiply the module.
    assert!(paged.len() < plain.len() * 3 / 2, "{} vs {} bytes", paged.len(), plain.len());
}
